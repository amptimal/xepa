//! Small primal neighborhoods in original coordinates. No dual information
//! leaves these restricted LPs. Always replay a move against the full MILP.
use super::{
    Duration, Instant, Integrality, LpProblem, ObjSense, compute_objective, is_integer_feasible,
};
use xepa_core::CscMatrix;
use xepa_simplex::{SimplexConfig, SimplexStatus, session::LpSession};

/// Reoptimize a continuous block for fixed structural decisions.
pub(super) fn recourse(p: &LpProblem, x: &[f64], free: &[usize], end: Instant) -> Option<Vec<f64>> {
    if free.is_empty()
        || free
            .iter()
            .any(|&j| p.integrality[j] != Integrality::Continuous)
    {
        return None;
    }
    trial(p, x, free, end, Fix::Recourse)
}

#[derive(Clone, Copy)]
enum Fix {
    Recourse,
    Restore,
    Nearest,
    Up,
}

fn trial(p: &LpProblem, x: &[f64], free: &[usize], end: Instant, fix: Fix) -> Option<Vec<f64>> {
    let mut fixed = x.to_vec();
    for &j in free {
        fixed[j] = 0.;
    }
    let mut activity = vec![0.; p.num_rows];
    p.a_matrix.matvec(&fixed, &mut activity);
    let mut rows = vec![];
    let mut map = vec![usize::MAX; p.num_rows];
    let (mut ii, mut jj, mut vv) = (vec![], vec![], vec![]);
    for (k, &j) in free.iter().enumerate() {
        let (ids, vals) = p.a_matrix.col_slice(j);
        for (&i, &v) in ids.iter().zip(vals) {
            if map[i] == usize::MAX {
                map[i] = rows.len();
                rows.push(i);
            }
            ii.push(map[i]);
            jj.push(k);
            vv.push(v);
        }
    }
    if rows.len() > 5000 || Instant::now() >= end {
        return None;
    }
    let n = free.len();
    let q = LpProblem {
        name: String::new(),
        num_rows: rows.len(),
        num_cols: n,
        a_matrix: CscMatrix::from_coo(&ii, &jj, &vv, rows.len(), n),
        cost: free.iter().map(|&j| p.cost[j]).collect(),
        col_lower: free.iter().map(|&j| p.col_lower[j]).collect(),
        col_upper: free.iter().map(|&j| p.col_upper[j]).collect(),
        row_lower: rows.iter().map(|&i| p.row_lower[i] - activity[i]).collect(),
        row_upper: rows.iter().map(|&i| p.row_upper[i] - activity[i]).collect(),
        offset: 0.,
        sense: ObjSense::Minimize,
        integrality: vec![Integrality::Continuous; n],
        row_names: vec![],
        col_names: vec![],
    };
    let mut session = LpSession::new(q);
    let passes = if matches!(fix, Fix::Restore) { 12 } else { 24 };
    for _ in 0..passes {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return None;
        }
        let r = session.solve(SimplexConfig {
            time_limit: left.as_secs_f64(),
            // A continuous recourse solve can contain several
            // thousand active route columns, even with few decisions.
            max_iterations: if matches!(fix, Fix::Recourse) {
                n.clamp(3000, 16000)
            } else {
                3000
            },
            ..Default::default()
        });
        if r.status != SimplexStatus::Optimal {
            return None;
        }
        let mut frac = vec![];
        for (k, &j) in free.iter().enumerate() {
            let z = r.x[k];
            if !z.is_finite() {
                return None;
            }
            if p.integrality[j] == Integrality::Continuous {
                fixed[j] = z;
            } else {
                fixed[j] = z.round();
                if (z - fixed[j]).abs() > 1e-7 {
                    frac.push((k, j));
                }
            }
        }
        if frac.is_empty() {
            return ((matches!(fix, Fix::Recourse)
                || compute_objective(p, &fixed) < compute_objective(p, x) - 1e-7)
                && is_integer_feasible(p, &fixed))
            .then_some(fixed);
        }
        if matches!(fix, Fix::Restore) {
            // Preserve a feasible completion by restoring incumbent values.
            for (k, j) in frac.into_iter().step_by(2) {
                let z = x[j].round();
                session.set_col_bounds(k, z, z);
            }
        } else {
            // Try a different completion, beginning with the coordinates closest
            // to an integer. A failed dive only abandons this local session.
            frac.sort_unstable_by(|&(a, _), &(b, _)| {
                let dist = |v: f64| (v - v.round()).abs();
                dist(r.x[a]).total_cmp(&dist(r.x[b]))
            });
            let divisor = if matches!(fix, Fix::Up) { 2 } else { 4 };
            for &(k, j) in frac.iter().take(frac.len().div_ceil(divisor)) {
                let z = if matches!(fix, Fix::Up) {
                    r.x[k].ceil()
                } else {
                    r.x[k].round()
                };
                if !z.is_finite() || z < p.col_lower[j] || z > p.col_upper[j] {
                    return None;
                }
                session.set_col_bounds(k, z, z);
            }
        }
    }
    None
}

pub(super) fn eligible(p: &LpProblem) -> bool {
    if p.sense != ObjSense::Minimize
        || !(96..=50000).contains(&p.num_cols)
        || p.num_rows > 50000
        || p.a_matrix.values.len() > 650000
    {
        return false;
    }
    p.integrality
        .iter()
        .filter(|&&k| k == Integrality::Continuous)
        .count()
        <= 3000
}

pub(super) fn improve(
    p: &LpProblem,
    seed: &[f64],
    guide: Option<&[f64]>,
    end: Instant,
) -> Option<Vec<f64>> {
    if !eligible(p)
        || Instant::now() >= end
        || seed.len() != p.num_cols
        || seed.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let (mut integer, continuous): (Vec<_>, Vec<_>) = (0..p.num_cols)
        .filter(|&j| p.col_lower[j] < p.col_upper[j])
        .partition(|&j| p.integrality[j] != Integrality::Continuous);
    if continuous.len() > 3000 || integer.is_empty() {
        return None;
    }
    let guide = guide.filter(|g| g.len() == p.num_cols && g.iter().all(|v| v.is_finite()));
    let csr = guide.map(|_| p.a_matrix.to_csr());
    let mut diff = vec![];
    let mut rng = 91379u64;
    let mut x = seed.to_vec();
    let mut better = false;
    let mut free = Vec::with_capacity(continuous.len() + 768);
    for pass in 0..64 {
        let now = Instant::now();
        if now >= end {
            break;
        }
        free.clear();
        // Periodically sample unrestricted columns so agreement at the
        // root cannot permanently lock any decision in place.
        if let (Some(g), Some(a)) = (guide, &csr) {
            diff.clear();
            diff.extend(
                integer
                    .iter()
                    .copied()
                    .filter(|&j| (x[j] - g[j]).abs() > 1e-6),
            );
            if !diff.is_empty() && pass % 8 != 7 {
                if pass % 3 != 0 {
                    linked(
                        p,
                        a,
                        &x,
                        g,
                        &diff,
                        [40, 96, 192, 384, 768][pass % 5],
                        &mut rng,
                        &mut free,
                    );
                } else {
                    free.extend(
                        continuous
                            .iter()
                            .copied()
                            .filter(|&j| (x[j] - g[j]).abs() > 1e-6),
                    );
                    let k = if pass % 5 == 0 && diff.len() <= 640 {
                        diff.len()
                    } else {
                        [64, 24, 48, 96, 192][pass % 5].min(diff.len())
                    };
                    for j in 0..k {
                        let at = j + next(&mut rng) % (diff.len() - j);
                        diff.swap(j, at);
                    }
                    free.extend_from_slice(&diff[..k]);
                }
                let fix = if pass % 4 == 0 || pass % 4 == 3 {
                    Fix::Restore
                } else if !continuous.is_empty() && pass % 4 == 1 {
                    Fix::Up
                } else {
                    Fix::Nearest
                };
                if let Some(v) = trial(p, &x, &free, end.min(now + Duration::from_millis(45)), fix)
                {
                    x = v;
                    better = true;
                }
                continue;
            }
        }
        free.extend(&continuous);
        if pass > 0 || free.is_empty() {
            let k = integer.len().min([32, 96, 192, 384][pass % 4]);
            for j in 0..k {
                let at = j + next(&mut rng) % (integer.len() - j);
                integer.swap(j, at);
            }
            free.extend_from_slice(&integer[..k]);
        }
        if let Some(v) = trial(
            p,
            &x,
            &free,
            end.min(now + Duration::from_millis(45)),
            Fix::Restore,
        ) {
            x = v;
            better = true;
        }
    }
    better.then_some(x)
}

fn next(s: &mut u64) -> usize {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*s >> 32) as usize
}
// Follow compensating movements through shared constraints. This is only
// a column selection rule. All other coordinates remain at the incumbent.
fn linked(
    p: &LpProblem,
    a: &xepa_core::CsrMatrix,
    x: &[f64],
    g: &[f64],
    diff: &[usize],
    size: usize,
    rng: &mut u64,
    free: &mut Vec<usize>,
) {
    let mut seen = vec![false; p.num_cols];
    let mut used = vec![false; p.num_rows];
    let mut read = 0;
    let anchor = diff[next(rng) % diff.len()];
    free.push(anchor);
    seen[anchor] = true;
    let mut work = 0;
    while read < free.len() && free.len() < size {
        let j = free[read];
        read += 1;
        let (rows, vals) = p.a_matrix.col_slice(j);
        let offset = next(rng);
        for h in 0..rows.len() {
            let at = (h + offset) % rows.len();
            let i = rows[at];
            if used[i] {
                continue;
            }
            used[i] = true;
            let dir = vals[at] * (g[j] - x[j]);
            let (js, cs) = a.row_slice(i);
            let offset = next(rng);
            work += js.len();
            if work > 80000 {
                return;
            }
            let mut taken = 0;
            for t in 0..js.len() {
                let k = (t + offset) % js.len();
                let v = js[k];
                if !seen[v]
                    && p.col_lower[v] < p.col_upper[v]
                    && (g[v] - x[v]).abs() > 1e-6
                    && dir * (g[v] - x[v]) * cs[k] < 0.
                {
                    seen[v] = true;
                    free.push(v);
                    if free.len() >= size {
                        return;
                    }
                    taken += 1;
                    if taken >= 6 {
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> LpProblem {
        LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME restricted\nROWS\n N obj\n E choice\n G cover\n L cap\nCOLUMNS\n x obj 1 choice 1\n x cover 3\n y choice 1\n z obj 5 cover 1\n z cap 1\n t cap 1\nRHS\n rhs choice 1 cover 3\n rhs cap 6\nBOUNDS\n BV b x\n BV b y\n UP b z 6\n FX b t 3\nENDATA\n").unwrap())
    }

    #[test]
    fn continuous_recourse_and_binary_move_use_fixed_contributions() {
        let p = model();
        let seed = vec![0., 1., 3., 3.];
        let end = Instant::now() + Duration::from_secs(2);
        assert!(is_integer_feasible(&p, &seed));
        assert!(trial(&p, &seed, &[2], end, Fix::Restore).is_none());
        let v = trial(&p, &seed, &[0, 1, 2], end, Fix::Restore).unwrap();
        assert!(is_integer_feasible(&p, &v));
        assert_eq!(v[3], 3.);
        assert!((compute_objective(&p, &v) - 1.).abs() < 1e-7);
        let v = trial(&p, &[1., 0., 2., 3.], &[2], end, Fix::Restore).unwrap();
        assert_eq!(v[2], 0.);
        assert_eq!(seed, [0., 1., 3., 3.]);
    }

    #[test]
    fn fractional_relaxation_and_expired_window_are_not_incumbents() {
        let mut p = model();
        p.row_lower[1] = 1.5;
        let seed = vec![1., 0., 0., 3.];
        assert!(is_integer_feasible(&p, &seed));
        // x=1/2 is cheaper, but restoring x=1 exhausts this neighborhood.
        assert!(
            trial(
                &p,
                &seed,
                &[0, 1, 2],
                Instant::now() + Duration::from_secs(2),
                Fix::Restore
            )
            .is_none()
        );
        assert!(trial(&p, &seed, &[0, 1, 2], Instant::now(), Fix::Restore).is_none());
    }

    #[test]
    fn coordinated_columns_follow_opposing_moves_only() {
        let p = model();
        let seed = [0., 1., 3., 3.];
        let guide = [0.8, 0.2, 0.6, 0.];
        let mut free = vec![];
        let mut rng = 42;
        linked(
            &p,
            &p.a_matrix.to_csr(),
            &seed,
            &guide,
            &[0],
            8,
            &mut rng,
            &mut free,
        );
        free.sort_unstable();
        assert_eq!(free, [0, 1, 2]);
        free.clear();
        linked(
            &p,
            &p.a_matrix.to_csr(),
            &seed,
            &guide,
            &[0],
            2,
            &mut rng,
            &mut free,
        );
        assert_eq!(free.len(), 2);
        assert_eq!(free[0], 0);
    }

    #[test]
    fn upward_dive_can_activate_a_binary_and_reoptimize_recourse() {
        let p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME charge\nROWS\n N obj\n G demand\nCOLUMNS\n x obj 1 demand 2\n z obj 10 demand 1\nRHS\n rhs demand 0.4\nBOUNDS\n BV b x\nENDATA\n"
        ).unwrap());
        let end = Instant::now() + Duration::from_secs(3);
        let seed = [0., 0.4];
        assert!(trial(&p, &seed, &[0, 1], end, Fix::Nearest).is_none());
        let z = trial(&p, &seed, &[0, 1], end, Fix::Up).unwrap();
        assert!(is_integer_feasible(&p, &z));
        assert_eq!(z, [1., 0.]);
        assert_eq!(seed, [0., 0.4]);
    }

    #[test]
    fn guided_repair_accepts_fractional_hints_but_checks_original_problem() {
        let mut mps = String::from("NAME pairs\nROWS\n N obj\n");
        for i in 0..50 {
            mps.push_str(&format!(" E r{i}\n"));
        }
        mps.push_str("COLUMNS\n");
        for i in 0..50 {
            mps.push_str(&format!(" x{i} obj 2 r{i} 1\n y{i} obj 1 r{i} 1\n"));
        }
        mps.push_str("RHS\n");
        for i in 0..50 {
            mps.push_str(&format!(" rhs r{i} 1\n"));
        }
        mps.push_str("BOUNDS\n");
        for i in 0..50 {
            mps.push_str(&format!(" BV b x{i}\n BV b y{i}\n"));
        }
        mps.push_str("ENDATA\n");
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(&mps).unwrap());
        let seed = [1., 0.].repeat(50);
        let guide = [0.25, 0.75].repeat(50);
        let run = |g: &[f64]| {
            improve(&p, &seed, Some(g), Instant::now() + Duration::from_secs(2)).unwrap()
        };
        let v = run(&guide);
        assert_eq!(v, [0., 1.].repeat(50));
        assert!(is_integer_feasible(&p, &v));
        // Incomplete and non-finite hints use the ordinary search.
        for g in [&guide[..8], &[f64::NAN; 100][..]] {
            let v = run(g);
            assert!(is_integer_feasible(&p, &v));
            assert!(compute_objective(&p, &v) < 100.);
        }
        assert!(improve(&p, &seed, Some(&guide), Instant::now()).is_none());
        assert!(
            improve(
                &p,
                &seed[..99],
                Some(&guide),
                Instant::now() + Duration::from_secs(1)
            )
            .is_none()
        );
        assert_eq!(seed, [1., 0.].repeat(50));
    }
}
