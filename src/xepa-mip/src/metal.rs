//! A solve owns both channels. A new tree gets a new worker, so no
//! candidate can migrate between different presolve coordinates.
use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;

pub(super) struct Pool {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<usize>>,
    input: Option<mpsc::SyncSender<Vec<f64>>>,
    output: mpsc::Receiver<Vec<f64>>,
    seeded: bool,
}
impl Pool {
    pub fn spawn(p: &LpProblem, inc: Option<&[f64]>, end: Instant) -> Option<Self> {
        if p.num_cols + p.num_rows > 4_000_000
            || p.a_matrix.nnz() > 20_000_000
            || Instant::now() >= end
        {
            return None;
        }
        let p = p.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let quit = stop.clone();
        let (input, rx) = mpsc::sync_channel::<Vec<f64>>(1);
        let (tx, output) = mpsc::sync_channel(2);
        let first = inc.map(|x| x.to_vec());
        let parent = xepa_core::execution::token();
        let handle = thread::Builder::new()
            .name("xepa-metal-jump".into())
            .spawn(move || {
                let done = || {
                    quit.load(Ordering::Relaxed)
                        || parent.as_ref().is_some_and(|t| t.load(Ordering::Relaxed))
                        || Instant::now() >= end
                };
                let mut seed = first.unwrap_or_else(|| {
                    (0..p.num_cols)
                        .map(|j| 0f64.max(p.col_lower[j]).min(p.col_upper[j]))
                        .collect()
                });
                let mut checked = 0;
                let mut best = f64::INFINITY;
                for round in 0..2 {
                    if done() {
                        break;
                    }
                    let mut repairs = 0;
                    let result = xepa_gpu::metal::candidates(&p, &seed, end, done, |v| {
                        if done() || v.iter().any(|x| !x.is_finite()) {
                            return;
                        }
                        checked += 1;
                        let mut point = if is_integer_feasible(&p, &v) {
                            Some(v.clone())
                        } else {
                            heuristics::refine_recourse(&p, &v, false)
                        };
                        if point.is_none() && repairs < 2 && !done() {
                            repairs += 1;
                            let budget = end
                                .saturating_duration_since(Instant::now())
                                .min(Duration::from_millis(15));
                            point = trail::portfolio(&p, Some(&v), budget, best);
                        }
                        if let Some(x) = point
                            && is_integer_feasible(&p, &x)
                        {
                            let z = compute_objective(&p, &x);
                            if z.is_finite() && z < best && tx.try_send(x).is_ok() {
                                best = z
                            }
                        }
                    });
                    if result.is_none() || round != 0 || done() {
                        break;
                    }
                    // Exactly one root LP snapshot follows the initial burst.
                    // Drop disconnects this channel before joining the thread.
                    match rx.recv() {
                        Ok(x) => seed = x,
                        Err(_) => break,
                    }
                }
                checked
            })
            .ok()?;
        Some(Self {
            stop,
            handle: Some(handle),
            input: Some(input),
            output,
            seeded: false,
        })
    }
    pub fn poll(&mut self, solver: &mut MipSolver, start: &Instant) {
        if !self.seeded
            && let Some(x) = &solver.root_point
        {
            if let Some(tx) = self.input.take() {
                let _ = tx.try_send(x.clone());
            }
            self.seeded = true;
        }
        while let Ok(x) = self.output.try_recv() {
            if !is_integer_feasible(&solver.problem, &x) {
                continue;
            }
            let z = compute_objective(&solver.problem, &x);
            if z.is_finite() && z < solver.best_objective {
                let prior = solver.best_objective;
                solver.update_incumbent(x, z, start);
                if solver.best_objective < prior {
                    solver.stats.heuristic_solutions += 1;
                    eprintln!("  Metal incumbent {:.12e}", solver.best_objective);
                }
            }
        }
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        drop(self.input.take());
        if let Some(h) = self.handle.take()
            && let Ok(n) = h.join()
        {
            eprintln!("  Metal proposals checked {n}");
        }
    }
}

use xepa_gpu::metal::{Task, batch};
/// Lower bound on min sign*x[col] from an arbitrary multiplier. Every
/// product/sum is enclosed with directed rounding. A missing finite
/// endpoint makes the certificate unusable. There are no cutoff rows,
/// local box substitutions, or active tree cuts here.
pub(super) fn lower_bound(p: &LpProblem, col: usize, sign: i8, y: &[f64]) -> Option<f64> {
    if y.len() != p.num_rows || !matches!(sign, -1 | 1) || col >= p.num_cols {
        return None;
    }
    let mut bound = 0.;
    for (i, &a) in y.iter().enumerate() {
        if a == 0. {
            continue;
        }
        let end = if a > 0. {
            p.row_lower[i]
        } else {
            p.row_upper[i]
        };
        if !a.is_finite() || !end.is_finite() {
            return None;
        }
        bound = a.mul_add(end, bound).next_down();
        if !bound.is_finite() {
            return None;
        }
    }
    for j in 0..p.num_cols {
        let mut lo = if j == col { sign as f64 } else { 0. };
        let mut hi = lo;
        let (rows, vals) = p.a_matrix.col_slice(j);
        for (&i, &v) in rows.iter().zip(vals) {
            if y[i] == 0. || v == 0. {
                continue;
            }
            lo = (-v).mul_add(y[i], lo).next_down();
            hi = (-v).mul_add(y[i], hi).next_up();
            if !lo.is_finite() || !hi.is_finite() {
                return None;
            }
        }
        // Minimize over both the coefficient enclosure and the global box.
        if lo == 0. && hi == 0. {
            continue;
        }
        let (l, u) = (p.col_lower[j], p.col_upper[j]);
        if l > u
            || l.is_nan()
            || u.is_nan()
            || (!l.is_finite() && hi > 0.)
            || (!u.is_finite() && lo < 0.)
        {
            return None;
        }
        let at = |x: f64| {
            if x.is_finite() {
                let r = if x >= 0. { lo } else { hi };
                r.mul_add(x, bound).next_down()
            } else {
                bound
            }
        };
        bound = at(l).min(at(u));
        if !bound.is_finite() {
            return None;
        }
    }
    Some(bound)
}

pub(super) fn tighten(p: &mut LpProblem, max: usize, end: Instant) -> usize {
    if max == 0 || Instant::now() >= end || p.a_matrix.nnz() > 5_000_000 {
        return 0;
    }
    let mut vars: Vec<_> = (0..p.num_cols)
        .filter(|&j| {
            p.integrality[j] != Integrality::Continuous
                && p.col_upper[j] > p.col_lower[j]
                && p.a_matrix.col_ptrs[j + 1] > p.a_matrix.col_ptrs[j]
        })
        .collect();
    let key = |&j: &usize| {
        let width = (p.col_upper[j] - p.col_lower[j]).min(1e9);
        let max = p
            .a_matrix
            .col_slice(j)
            .1
            .iter()
            .map(|a| a.abs())
            .fold(0., f64::max);
        width.ln_1p() * max.ln_1p() * (p.a_matrix.col_ptrs[j + 1] - p.a_matrix.col_ptrs[j]) as f64
    };
    let n = max.min(vars.len()).min(256);
    if n == 0 {
        return 0;
    }
    if n < vars.len() {
        vars.select_nth_unstable_by(n, |a, b| key(b).total_cmp(&key(a)).then(a.cmp(b)));
        vars.truncate(n)
    }
    let mut count = 0;
    let mut tried = 0;
    for subset in vars.chunks(32) {
        if Instant::now() >= end || xepa_core::execution::cancelled() {
            break;
        }
        let tasks: Vec<_> = subset
            .iter()
            .flat_map(|&col| {
                [
                    Task::Extreme { col, sign: 1 },
                    Task::Extreme { col, sign: -1 },
                ]
            })
            .collect();
        let left = end.saturating_duration_since(Instant::now());
        let Some(points) = batch(p, &tasks, None, 96, end - left / 5, 0.) else {
            break;
        };
        for (&task, point) in tasks.iter().zip(points) {
            if Instant::now() >= end || xepa_core::execution::cancelled() {
                break;
            }
            let Task::Extreme { col, sign } = task else {
                continue;
            };
            tried += 1;
            if let Some(bound) = lower_bound(p, col, sign, &point.y)
                && bound.abs() < 1e12
            {
                let v = (bound - 1e-6).ceil();
                if sign == 1 && v > p.col_lower[col] && v <= p.col_upper[col] {
                    p.col_lower[col] = v;
                    count += 1;
                }
                if sign == -1 && -v < p.col_upper[col] && -v >= p.col_lower[col] {
                    p.col_upper[col] = -v;
                    count += 1;
                }
            }
        }
    }
    eprintln!("  Metal OBBT tightened {count} from {tried} directions");
    count
}

/// Only permute the CPU shortlist. We purposely use the base matrix
/// without the cut pool. Estimates cannot enter pseudocosts or pruning.
pub(super) fn rank(
    p: &LpProblem,
    box_at_node: &[(usize, f64, f64)],
    vars: &mut [usize],
    x: &[f64],
    end: Instant,
) {
    if vars.len() < 2
        || p.a_matrix.nnz() > 500_000
        || p.num_cols + p.num_rows > 100_000
        || Instant::now() >= end
    {
        return;
    }
    let mut local;
    let model = if box_at_node.is_empty() {
        p
    } else {
        local = p.clone();
        for &(j, l, u) in box_at_node {
            local.col_lower[j] = local.col_lower[j].max(l);
            local.col_upper[j] = local.col_upper[j].min(u);
        }
        &local
    };
    // Process candidates in GPU-sized chunks of up to 64 vars (128 directions per dispatch).
    let mut scores = Vec::with_capacity(2 * vars.len());
    for chunk in vars.chunks(64) {
        if Instant::now() >= end {
            return;
        }
        let mut tasks = Vec::with_capacity(2 * chunk.len());
        for &col in chunk {
            tasks.push(Task::Branch {
                col,
                lower: f64::NEG_INFINITY,
                upper: x[col].floor(),
            });
            tasks.push(Task::Branch {
                col,
                lower: x[col].ceil(),
                upper: f64::INFINITY,
            });
        }
        let Some(points) = batch(model, &tasks, Some(x), 32, end, 0.) else {
            return;
        };
        for pt in points {
            let obj = compute_objective(p, &pt.x);
            if !obj.is_finite() {
                return;
            }
            scores.push(obj);
        }
    }
    if Instant::now() >= end || scores.len() != 2 * vars.len() {
        return;
    }
    let base = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let mut order: Vec<_> = scores
        .chunks_exact(2)
        .zip(vars.iter())
        .map(|(v, &j)| ((v[0].min(v[1]) - base) + 0.1 * (v[0].max(v[1]) - base), j))
        .collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (j, (_, k)) in vars.iter_mut().zip(order) {
        *j = k
    }
    eprintln!("  Metal ranked {} candidates", vars.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    fn instance() -> LpProblem {
        LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str("NAME m\nROWS\n N obj\n G lo\n L hi\nCOLUMNS\n x lo 2 hi 1\n y lo -1 hi -1\nRHS\n r lo 2 hi 3\nBOUNDS\n LI b x -5\n UI b x 8\n LO b y -1\n UP b y 2\nENDATA\n").unwrap())
    }
    #[test]
    fn arbitrary_duals_never_cut_off_feasible_completions() {
        let mut p = instance();
        for a in -20..=20 {
            for b in -20..=20 {
                for s in [-1, 1] {
                    let y = [a as f64 / 7., b as f64 / 11.];
                    if let Some(v) = lower_bound(&p, 0, s, &y) {
                        for x in -5..=8 {
                            for t in -10..=20 {
                                let x = x as f64;
                                if is_integer_feasible(&p, &[x, t as f64 / 10.]) {
                                    assert!(v <= x * s as f64)
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(lower_bound(&p, 0, 1, &[f64::NAN, 0.]).is_none());
        p.col_lower[1] = f64::NEG_INFINITY;
        assert!(lower_bound(&p, 0, 1, &[0.5, 0.]).is_none());
    }
    #[cfg(target_os = "macos")]
    #[test]
    fn pool_shutdown_without_root_point() {
        let p = instance();
        let start = Instant::now();
        let pool = Pool::spawn(&p, None, start + Duration::from_secs(60)).unwrap();
        drop(pool);
        assert!(start.elapsed() < Duration::from_secs(10));
    }
    #[cfg(target_os = "macos")]
    #[test]
    fn metal_obbt_can_strengthen_both_integer_endpoints() {
        if !xepa_gpu::metal::available() {
            return;
        }
        let mut p = instance();
        let n = tighten(&mut p, 8, Instant::now() + Duration::from_secs(2));
        assert_eq!(n, 2);
        assert_eq!((p.col_lower[0], p.col_upper[0]), (1., 5.));
    }
}
