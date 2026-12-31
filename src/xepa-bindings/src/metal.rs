//! A reflected PDHG point is only a warm start. The final acceptance gate runs
//! entirely on the original unscaled problem and requires a simplex basis.
use super::*;
use xepa_gpu::metal::{Point, Precision, Task, batch_with_precision};
use xepa_simplex::session::{LpSession, check_solution};

#[derive(Clone, Copy)]
pub(super) enum Engine {
    Metal(Precision),
    Cpu,
}

impl Engine {
    pub(super) fn requested(cli: &Cli) -> Option<Self> {
        match cli.algorithm.as_str() {
            "metal" => Some(Self::Metal(if cli.metal_precision == "single" {
                Precision::Single
            } else {
                Precision::Adaptive
            })),
            "hpr" => Some(Self::Cpu),
            _ => None,
        }
    }
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Metal(_) => "Metal",
            Self::Cpu => "HPR",
        }
    }
    fn seed(self, p: &LpProblem, cli: &Cli, end: Instant) -> Option<Point> {
        let (steps, target) = (cli.metal_steps, cli.metal_tolerance);
        match self {
            Self::Cpu => xepa_gpu::reflected::proposal(p, None, steps, end, target),
            Self::Metal(precision) => {
                batch_with_precision(p, &[Task::Original], None, steps, end, target, precision)?
                    .pop()
            }
        }
    }
}

pub(super) fn attempt(
    p: &LpProblem,
    cli: &Cli,
    total: Instant,
    engine: Engine,
) -> Option<SimplexResult> {
    let budget = Duration::from_secs_f64(cli.time_limit).saturating_sub(total.elapsed());
    let start = Instant::now();
    let end = start.checked_add(budget)?;
    if budget < Duration::from_millis(50) {
        return None;
    }
    let deadline = start + (budget / 4).min(Duration::from_secs(20));
    let seed = engine.seed(p, cli, deadline)?;
    println!(
        "  {} steps {} residual {:.4e} wall {:.4}s compensated {}",
        engine.label(),
        seed.iterations,
        seed.residual,
        start.elapsed().as_secs_f64(),
        seed.compensated_iterations
    );
    let left = end.saturating_duration_since(Instant::now());
    let direct = cli.metal_finish == "direct";
    let warm = cli.metal_finish == "warm";
    // Avoid long speculative factorization on poorly identified faces.
    if !warm && !direct && seed.residual > 0.002 {
        return None;
    }
    let race = !warm && !direct && cli.threads.unwrap_or(1) > 1;
    // Retain time for the cold solver when the approximate seed is poor.
    let cap = if seed.residual > 0.1 {
        left / 8
    } else if seed.residual > 1e-3 {
        left / 3
    } else {
        left * 2 / 3
    };
    let finish = Instant::now().checked_add(cap)?.min(end);
    let remaining = move || {
        finish
            .saturating_duration_since(Instant::now())
            .as_secs_f64()
    };
    let original = p.clone();
    let verbose = cli.verbose;
    xepa_core::orchestrator::first_verified(if race { 2 } else { 1 }, move |i, stop| {
        let p = &original;
        // Factorization polls the execution token, while the public
        // crossover time limit is otherwise checked between LP phases.
        let _guard = Deadline::start(finish)?;
        let refine = warm || i == 1 || (!direct && !race && seed.residual > 1e-5);
        if execution::cancelled() || remaining() <= 0. {
            return None;
        }
        let refined;
        let (x, y) = if refine {
            let sieved = if seed.residual <= 2e-3 && p.num_cols >= 1024 {
                active_face_sieve(
                    p,
                    &seed.x,
                    &seed.y,
                    1024,
                    remaining() * 0.45,
                    verbose,
                    Some(stop),
                )
            } else {
                None
            };
            if let Some((sx, sy)) = sieved {
                refined = xepa_ipm::IPMResult {
                    status: IPMStatus::Optimal,
                    x: sx,
                    y: sy,
                    s: vec![],
                    bounds: None,
                    iterations: 0,
                    primal_objective: 0.,
                    dual_objective: 0.,
                    primal_infeasibility: 0.,
                    dual_infeasibility: 0.,
                    complementarity_gap: 0.,
                    solve_time_secs: 0.,
                };
                (&refined.x, &refined.y)
            } else {
                let solver = BoxedIpmSolver::new(IPMSettings {
                    max_iterations: 30,
                    tolerance: 1e-10,
                    verbose,
                    time_limit_secs: remaining() * 0.65,
                    ..Default::default()
                });
                refined = solver.solve_problem_warm(p, &seed.x, &seed.y, Some(stop));
                if verbose {
                    eprintln!(
                        "  Warm finish {:?} after {} steps in {:.4}s",
                        refined.status, refined.iterations, refined.solve_time_secs
                    )
                }
                if !matches!(
                    refined.status,
                    IPMStatus::Optimal | IPMStatus::MaxIterations
                ) || refined.x.len() != p.num_cols
                    || refined.y.len() != p.num_rows
                    || refined.x.iter().chain(&refined.y).any(|v| !v.is_finite())
                {
                    return None;
                }
                (&refined.x, &refined.y)
            }
        } else {
            (&seed.x, &seed.y)
        };
        if execution::cancelled() || remaining() <= 0. {
            return None;
        }
        let before = Instant::now();
        let mut lp = LpSession::new(p.clone());
        let left = remaining();
        if left <= 0. {
            return None;
        }
        let (count, mut r) = lp.crossover(x, y, left);
        if verbose {
            eprintln!(
                "  {} crossover warm={refine} columns={count} pivots={} wall={:.4}s",
                engine.label(),
                r.iterations,
                before.elapsed().as_secs_f64()
            )
        }
        if r.status != SimplexStatus::Optimal
            || (!lp.has_basis() && p.num_rows != 0)
            || !verified_primal(p, &mut r)
            || !check_solution(p, &r.x, &r.y)?.acceptable(1e-6)
        {
            return None;
        }
        Some(r)
    })
}

struct Deadline {
    signal: Option<std::sync::mpsc::Sender<()>>,
    task: Option<std::thread::JoinHandle<()>>,
}
impl Deadline {
    fn start(end: Instant) -> Option<Self> {
        let stop = execution::token()?;
        let (signal, rx) = std::sync::mpsc::channel();
        let task = std::thread::Builder::new()
            .name("xepa-finish-deadline".into())
            .spawn(move || {
                if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                    rx.recv_timeout(end.saturating_duration_since(Instant::now()))
                {
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            })
            .ok()?;
        Some(Self {
            signal: Some(signal),
            task: Some(task),
        })
    }
}
impl Drop for Deadline {
    fn drop(&mut self) {
        drop(self.signal.take());
        if let Some(t) = self.task.take() {
            let _ = t.join();
        }
    }
}

/// Refine the smaller LP where partition refinement finds repeated columns.
/// The quotient module checks the lifted point before original crossover.
pub(super) fn grouped(
    p: &LpProblem,
    cli: &Cli,
    end: Instant,
    engine: Engine,
) -> Option<(Vec<f64>, Vec<f64>, usize)> {
    let t = Instant::now();
    let budget = end.saturating_duration_since(t);
    if budget < Duration::from_millis(300) {
        return None;
    }
    let point = engine.seed(p, cli, t + (budget / 10).min(Duration::from_secs(1)))?;
    println!(
        "  {} steps {} residual {:.4e} grouped {}x{} wall {:.4}s compensated {}",
        engine.label(),
        point.iterations,
        point.residual,
        p.num_rows,
        p.num_cols,
        t.elapsed().as_secs_f64(),
        point.compensated_iterations
    );
    if point.residual > 0.002 {
        return None;
    }
    let solver = BoxedIpmSolver::new(IPMSettings {
        max_iterations: 24,
        tolerance: 1e-12,
        verbose: cli.verbose,
        time_limit_secs: (end.saturating_duration_since(Instant::now()).as_secs_f64() / 5.).min(3.),
        ..Default::default()
    });
    let r = solver.solve_problem_warm(p, &point.x, &point.y, execution::token().as_deref());
    (r.status == IPMStatus::Optimal && check_solution(p, &r.x, &r.y)?.acceptable(1e-7)).then_some((
        r.x,
        r.y,
        r.iterations,
    ))
}

/// Active-Face Dimension-Reduction Bridge for Metal HPR-LP warm starts.
///
/// Given a first-order point `(x, y)` with moderate residual, identifies
/// variables strongly pinned at a finite lower or upper bound (primal distance
/// `<= 1e-5` AND complementary reduced-cost margin `>= 1e-2 * max(|c_j|, 1)`).
/// When at least 30% of columns are strongly inactive, projects onto the
/// reduced active subproblem, solves it to `1e-10` with `BoxedIpmSolver`, and
/// lifts `(x_full, y_sub)` back to the original space for exact full-space
/// verification/crossover.
pub(super) fn active_face_sieve(
    p: &LpProblem,
    x: &[f64],
    y: &[f64],
    min_cols: usize,
    time_limit_secs: f64,
    verbose: bool,
    stop: Option<&std::sync::atomic::AtomicBool>,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let (m, n) = (p.num_rows, p.num_cols);
    if n < min_cols || m == 0 || x.len() != n || y.len() != m || time_limit_secs <= 0.02 {
        return None;
    }
    let sign = if p.sense == xepa_core::ObjSense::Minimize {
        1.0
    } else {
        -1.0
    };
    let mut active_cols = Vec::with_capacity(n);
    let mut fixed_val = vec![None::<f64>; n];
    let mut shift = vec![0.0_f64; m];
    let mut offset_shift = 0.0_f64;

    for j in 0..n {
        let (rows, vals) = p.a_matrix.col_slice(j);
        let mut at_y = 0.0_f64;
        for (&r, &v) in rows.iter().zip(vals.iter()) {
            at_y += v * y[r];
        }
        let rc = sign * (p.cost[j] - at_y);
        if !rc.is_finite() || !x[j].is_finite() {
            return None;
        }
        let margin = 1e-2 * p.cost[j].abs().max(1.0);
        let lo = p.col_lower[j];
        let hi = p.col_upper[j];
        let pin = if lo.is_finite() && (x[j] - lo).abs() <= 1e-5 && rc >= margin {
            Some(lo)
        } else if hi.is_finite() && (hi - x[j]).abs() <= 1e-5 && rc <= -margin {
            Some(hi)
        } else {
            None
        };
        if let Some(val) = pin {
            fixed_val[j] = Some(val);
            if val != 0.0 {
                offset_shift += p.cost[j] * val;
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    shift[r] += v * val;
                }
            }
        } else {
            active_cols.push(j);
        }
    }

    // Only project when active-face sieving achieves a meaningful (>= 30%) column reduction.
    if active_cols.is_empty() || active_cols.len() * 10 > n * 7 {
        return None;
    }

    let k = active_cols.len();
    // Prune rows that have zero remaining active columns so `A D A^T` shrinks
    // proportionally with the active face.
    let mut row_map = vec![usize::MAX; m];
    let mut active_rows = Vec::new();
    for &j in &active_cols {
        let (rows, _) = p.a_matrix.col_slice(j);
        for &r in rows {
            if row_map[r] == usize::MAX {
                row_map[r] = active_rows.len();
                active_rows.push(r);
            }
        }
    }
    if active_rows.is_empty() {
        return None;
    }
    let m_sub = active_rows.len();
    let mut sub_a = xepa_core::CscMatrix::empty(m_sub, k);
    let mut sub_lo = Vec::with_capacity(k);
    let mut sub_hi = Vec::with_capacity(k);
    let mut sub_cost = Vec::with_capacity(k);
    let mut sub_int = Vec::with_capacity(k);
    let mut x_seed = Vec::with_capacity(k);
    for (pos, &j) in active_cols.iter().enumerate() {
        let (rows, vals) = p.a_matrix.col_slice(j);
        for (&r, &v) in rows.iter().zip(vals.iter()) {
            sub_a.row_indices.push(row_map[r]);
            sub_a.values.push(v);
        }
        sub_a.col_ptrs[pos + 1] = sub_a.values.len();
        sub_lo.push(p.col_lower[j]);
        sub_hi.push(p.col_upper[j]);
        sub_cost.push(p.cost[j]);
        sub_int.push(p.integrality[j]);
        x_seed.push(x[j]);
    }
    let sub_rlo: Vec<f64> = active_rows
        .iter()
        .map(|&r| {
            let lo = p.row_lower[r];
            if lo.is_finite() { lo - shift[r] } else { lo }
        })
        .collect();
    let sub_rhi: Vec<f64> = active_rows
        .iter()
        .map(|&r| {
            let hi = p.row_upper[r];
            if hi.is_finite() { hi - shift[r] } else { hi }
        })
        .collect();
    let y_seed: Vec<f64> = active_rows.iter().map(|&r| y[r]).collect();

    let sub = LpProblem {
        name: String::new(),
        num_rows: m_sub,
        num_cols: k,
        a_matrix: sub_a,
        row_lower: sub_rlo,
        row_upper: sub_rhi,
        col_lower: sub_lo,
        col_upper: sub_hi,
        cost: sub_cost,
        integrality: sub_int,
        offset: p.offset + offset_shift,
        sense: p.sense,
        col_names: vec![],
        row_names: vec![],
    };

    let solver = BoxedIpmSolver::new(IPMSettings {
        max_iterations: 40,
        tolerance: 1e-10,
        verbose,
        time_limit_secs,
        ..Default::default()
    });
    let r = solver.solve_problem_warm(&sub, &x_seed, &y_seed, stop);
    if !matches!(r.status, IPMStatus::Optimal | IPMStatus::MaxIterations)
        || r.x.len() != k
        || r.y.len() != m_sub
        || r.x.iter().chain(&r.y).any(|v| !v.is_finite())
    {
        return None;
    }

    // Lift back to full original coordinates.
    let mut x_full = vec![0.0_f64; n];
    for (j, fv) in fixed_val.iter().enumerate() {
        if let Some(v) = fv {
            x_full[j] = *v;
        }
    }
    for (&j, &v) in active_cols.iter().zip(&r.x) {
        x_full[j] = v;
    }
    let mut y_full = vec![0.0_f64; m];
    for (&row, &val) in active_rows.iter().zip(&r.y) {
        y_full[row] = val;
    }

    // Check dual feasibility of omitted columns in exact f64. Reject the sieved
    // solve if many omitted columns became dual-infeasible (so caller falls back
    // to full-space warm IPM rather than handing crossover a bad face).
    let mut violated = 0usize;
    for (j, fv) in fixed_val.iter().enumerate() {
        let Some(val) = *fv else { continue };
        let (rows, vals) = p.a_matrix.col_slice(j);
        let mut at_y = 0.0_f64;
        for (&row, &a) in rows.iter().zip(vals.iter()) {
            at_y += a * y_full[row];
        }
        let rc = sign * (p.cost[j] - at_y);
        let at_lower = (val - p.col_lower[j]).abs() <= 1e-12;
        if (at_lower && rc < -1e-5) || (!at_lower && rc > 1e-5) {
            violated += 1;
            if violated > (n / 20).max(16) {
                return None;
            }
        }
    }
    if verbose {
        eprintln!(
            "  Active-face sieve reduced cols {n} -> {k}, rows {m} -> {m_sub} ({violated} omitted dual violations)"
        );
    }
    Some((x_full, y_full))
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::{CscMatrix, Integrality, ObjSense};

    #[test]
    fn active_face_sieve_reduces_dimension_and_recovers_exact_optimum() {
        // 4 rows, 40 columns: columns 0..4 are cheap active columns (cost 1),
        // columns 4..40 are expensive inactive columns (cost 100) pinned at lower bound 0
        // (and columns 36..40 pinned at upper bound 1 with cost -100).
        let m = 4usize;
        let n = 40usize;
        let mut a = CscMatrix::empty(m, n);
        let mut cost = vec![100.0; n];
        let col_lower = vec![0.0; n];
        let mut col_upper = vec![10.0; n];
        for j in 0..n {
            let r = j % m;
            a.row_indices.push(r);
            a.values.push(1.0);
            a.col_ptrs[j + 1] = a.values.len();
            if j < 4 {
                cost[j] = 1.0;
            } else if j >= 36 {
                cost[j] = -100.0;
                col_upper[j] = 1.0;
            }
        }
        let p = LpProblem {
            name: "sieve".into(),
            num_rows: m,
            num_cols: n,
            a_matrix: a,
            row_lower: vec![3.0; m],
            row_upper: vec![3.0; m],
            col_lower,
            col_upper,
            cost,
            integrality: vec![Integrality::Continuous; n],
            offset: 5.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        // Approximate first-order seed near optimum: x[0..4] = 2.0, x[4..36] = 1e-7, x[36..40] = 1.0 - 1e-7, y = [1.0; 4]
        let mut x_seed = vec![1e-7; n];
        for j in 0..4 {
            x_seed[j] = 2.0;
        }
        for j in 36..40 {
            x_seed[j] = 1.0 - 1e-7;
        }
        let y_seed = vec![1.0; m];

        let (x_out, y_out) = active_face_sieve(&p, &x_seed, &y_seed, 16, 5.0, false, None).unwrap();
        let check = check_solution(&p, &x_out, &y_out).unwrap();
        assert!(check.acceptable(1e-7), "check={check:?}");
        // Exact optimum: x[36..40] = 1.0 (-400), x[0..4] = 2.0 (+8), offset +5 => -387.0
        assert!(
            (check.objective - (-387.0)).abs() < 1e-6,
            "obj={}",
            check.objective
        );
    }
}
