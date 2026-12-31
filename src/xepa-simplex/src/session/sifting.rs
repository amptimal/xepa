//! Column sifting for wide relaxations. Omitted variables remain at zero.
//! A restricted solve can supply a primal seed, never an infeasibility
//! certificate or a stopping bound. Price every excluded column and
//! verify the lifted basis against the original matrix before committing.
use super::{
    LpProblem, LpSession, ObjSense, SimplexBasis, SimplexConfig, SimplexResult, SimplexStatus,
    SimplexTiming, SolvePurpose, VarStatus, check_solution, price,
};
use std::time::Instant;
use xepa_core::{CscMatrix, execution};

fn restrict(p: &LpProblem, columns: &[usize]) -> LpProblem {
    let mut a = CscMatrix::empty(p.num_rows, columns.len());
    for (k, &j) in columns.iter().enumerate() {
        let (rows, values) = p.a_matrix.col_slice(j);
        a.row_indices.extend_from_slice(rows);
        a.values.extend_from_slice(values);
        a.col_ptrs[k + 1] = a.values.len();
    }
    let gather = |v: &[f64]| columns.iter().map(|&j| v[j]).collect();
    LpProblem {
        name: String::new(),
        num_rows: p.num_rows,
        num_cols: columns.len(),
        a_matrix: a,
        row_lower: p.row_lower.clone(),
        row_upper: p.row_upper.clone(),
        col_lower: gather(&p.col_lower),
        col_upper: gather(&p.col_upper),
        cost: gather(&p.cost),
        integrality: columns.iter().map(|&j| p.integrality[j]).collect(),
        offset: p.offset,
        sense: p.sense,
        col_names: vec![],
        row_names: vec![],
    }
}

fn lift(b: &SimplexBasis, n: usize, m: usize, map: impl Fn(usize) -> usize) -> SimplexBasis {
    let mut out = SimplexBasis::new(n + m, m);
    out.var_status[..n].fill(VarStatus::AtLower);
    let size = b.var_status.len() - m;
    for k in 0..size {
        out.var_status[map(k)] = b.var_status[k];
    }
    out.var_status[n..].copy_from_slice(&b.var_status[size..]);
    out.basic_vars = b
        .basic_vars
        .iter()
        .map(|&k| if k < size { map(k) } else { n + k - size })
        .collect();
    out.rebuild_index();
    out
}

/// Preserve the barrier's independent columns, including nonbasic
/// upper and free columns. Only a lower bound of zero can be omitted.
/// Reprice omitted columns after every restricted solve.
fn from_face(
    p: &LpProblem,
    b: &SimplexBasis,
    y: &[f64],
    active: &mut [bool],
    stopped: &impl Fn() -> bool,
) -> Option<(Vec<usize>, SimplexBasis)> {
    let (m, n) = (p.num_rows, p.num_cols);
    let mut queue = Vec::new();
    for j in 0..n {
        if j % 4096 == 0 && stopped() {
            return None;
        }
        if p.col_lower[j] != 0. || !matches!(b.var_status[j], VarStatus::AtLower | VarStatus::Fixed)
        {
            active[j] = true;
        } else if p.col_upper[j] > 0. {
            let rc = price(p, j, y);
            if !rc.is_finite() {
                return None;
            }
            if rc <= 0. {
                active[j] = true;
            } else {
                let (_, a) = p.a_matrix.col_slice(j);
                let norm: f64 = a.iter().map(|v| v.abs()).sum();
                if norm > 0. {
                    queue.push((rc / norm, j));
                }
            }
        }
    }
    let limit = m.saturating_mul(2);
    if queue.len() > limit {
        queue.select_nth_unstable_by(limit, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        queue.truncate(limit);
    }
    for (_, j) in queue {
        active[j] = true;
    }
    let columns: Vec<_> = (0..n).filter(|&j| active[j]).collect();
    if columns.len() > n / 2 {
        return None;
    }
    let size = columns.len();
    let mut basis = SimplexBasis::new(size + m, m);
    for (k, &j) in columns.iter().enumerate() {
        basis.var_status[k] = b.var_status[j];
    }
    basis.var_status[size..].copy_from_slice(&b.var_status[n..]);
    for &j in &b.basic_vars {
        basis.basic_vars.push(if j < n {
            columns.binary_search(&j).ok()?
        } else {
            size + (j - n)
        });
    }
    basis.rebuild_index();
    Some((columns, basis))
}

fn initial(p: &LpProblem, active: &mut [bool], stopped: &impl Fn() -> bool) -> Option<Vec<usize>> {
    // Retain nonzero lower bounds unconditionally. Favor low cost per
    // incident row and keep alternatives for rows with unusual support.
    const K: usize = 6;
    let mut choices = vec![[(f64::INFINITY, usize::MAX); K]; p.num_rows];
    for (j, keep) in active.iter_mut().enumerate() {
        if j % 4096 == 0 && stopped() {
            return None;
        }
        if p.a_matrix.col_slice(j).0.len() == 1
            || p.col_lower[j] != 0.
            || p.col_upper[j] <= 0.
            || p.cost[j] < 0.
        {
            *keep = true;
            continue;
        }
        let (rows, values) = p.a_matrix.col_slice(j);
        let score = p.cost[j] / (1 + rows.len()) as f64;
        for (&i, &a) in rows.iter().zip(values) {
            if (p.row_lower[i] > 0. && a <= 0.) || (p.row_upper[i] < 0. && a >= 0.) {
                continue;
            }
            let set = &mut choices[i];
            if score < set[K - 1].0 {
                let pos = set.partition_point(|&(s, _)| s <= score);
                set.copy_within(pos..K - 1, pos + 1);
                set[pos] = (score, j);
            }
        }
    }
    for (_, j) in choices.into_iter().flatten() {
        if j < p.num_cols {
            active[j] = true;
        }
    }
    Some((0..p.num_cols).filter(|&j| active[j]).collect())
}

impl LpSession {
    /// A restricted master is most useful when pricing many columns
    /// per row dominates the factorization. Supports general ultra-wide LPs
    /// (paired with GPU-accelerated column pricing when Metal is available).
    pub fn prefer_sifting(p: &LpProblem) -> bool {
        p.num_rows >= 32
            && p.num_cols >= 16_384
            && p.num_cols >= 8 * p.num_rows
            && p.a_matrix.nnz() <= 24 * p.num_cols
            && p.sense == ObjSense::Minimize
    }

    /// Try growing a restricted column set within the supplied budget.
    /// On failure the full session retains its original model and basis.
    pub fn try_sifting(&mut self, cfg: SimplexConfig) -> Option<SimplexResult> {
        self.sift_seeded_with_pricer(cfg, &mut 0, None, |_, _, _, _, _| None)
    }

    /// Try column sifting using an external pricer (such as Apple Silicon Metal
    /// GPU column pricing). If the external pricer returns `None` on a round,
    /// transparently falls back to exact CPU pricing for that round.
    pub fn try_sifting_with_pricer<F>(
        &mut self,
        cfg: SimplexConfig,
        pricer: F,
    ) -> Option<SimplexResult>
    where
        F: FnMut(&LpProblem, &[f64], &[bool], f64, &mut Vec<(f64, usize)>) -> Option<()>,
    {
        self.sift_seeded_with_pricer(cfg, &mut 0, None, pricer)
    }

    /// Budget up to a quarter of the time for sifting. Use an ordinary
    /// solve if the restricted master fails to yield a checked optimum.
    pub fn solve_with_sifting(&mut self, cfg: SimplexConfig) -> SimplexResult {
        self.solve_with_sifting_pricer(cfg, |_, _, _, _, _| None)
    }

    /// Same as `solve_with_sifting`, allowing a GPU/external column pricer.
    pub fn solve_with_sifting_pricer<F>(
        &mut self,
        mut cfg: SimplexConfig,
        pricer: F,
    ) -> SimplexResult
    where
        F: FnMut(&LpProblem, &[f64], &[bool], f64, &mut Vec<(f64, usize)>) -> Option<()>,
    {
        let start = Instant::now();
        let mut spent = 0;
        let mut probe = cfg.clone();
        probe.time_limit = (cfg.time_limit * 0.25).min(6.);
        if let Some(r) = self.sift_seeded_with_pricer(probe, &mut spent, None, pricer) {
            return r;
        }
        cfg.time_limit = (cfg.time_limit - start.elapsed().as_secs_f64()).max(0.);
        cfg.max_iterations = cfg.max_iterations.saturating_sub(spent);
        let mut r = self.solve(cfg);
        r.iterations += spent;
        r.solve_time = start.elapsed();
        r
    }

    pub(super) fn sift_seeded(
        &mut self,
        cfg: SimplexConfig,
        pivots: &mut usize,
        seed: Option<(&SimplexBasis, &[f64])>,
    ) -> Option<SimplexResult> {
        self.sift_seeded_with_pricer(cfg, pivots, seed, |_, _, _, _, _| None)
    }

    fn sift_seeded_with_pricer<F>(
        &mut self,
        mut cfg: SimplexConfig,
        pivots: &mut usize,
        seed: Option<(&SimplexBasis, &[f64])>,
        mut external_pricer: F,
    ) -> Option<SimplexResult>
    where
        F: FnMut(&LpProblem, &[f64], &[bool], f64, &mut Vec<(f64, usize)>) -> Option<()>,
    {
        let start = Instant::now();
        if self.has_basis() || self.extended.is_some() {
            return None;
        }
        let p = self.model();
        let (m, n) = (p.num_rows, p.num_cols);
        if p.integrality.len() != n
            || p.sense != ObjSense::Minimize
            || m == 0
            || n < 8 * m
            || cfg.time_limit <= 0.
            || cfg.time_limit.is_nan()
            || execution::cancelled()
            || cfg.max_iterations == 0
        {
            return None;
        }
        let limit = cfg.time_limit;
        let stopped = || start.elapsed().as_secs_f64() >= limit || execution::cancelled();
        // An incumbent cutoff is a property of the complete relaxation.
        cfg.dual_objective_limit = None;
        cfg.use_presolve = false;
        cfg.use_crash = false;
        let mut active = vec![false; n];
        let (mut columns, mut previous) = if let Some((b, y)) = seed {
            let (columns, basis) = from_face(p, b, y, &mut active, &stopped)?;
            (columns, Some(basis))
        } else {
            (initial(p, &mut active, &stopped)?, None)
        };
        let mut timing = SimplexTiming::default();
        for round in 0..24 {
            if columns.is_empty() || columns.len() > n / 2 || stopped() {
                return None;
            }
            let mut trial = Self::new(restrict(p, &columns));
            let purpose = if let Some(b) = previous.take() {
                if !trial.install(b) {
                    return None;
                }
                if round == 0 {
                    SolvePurpose::Crossover
                } else {
                    SolvePurpose::Sifting
                }
            } else {
                SolvePurpose::Session
            };
            cfg.time_limit = limit - start.elapsed().as_secs_f64();
            if cfg.time_limit <= 0. || cfg.max_iterations == 0 {
                return None;
            }
            let mut r = trial.solve_internal(cfg.clone(), purpose);
            *pivots += r.iterations;
            if r.status != SimplexStatus::Optimal || r.y.len() != m || r.x.len() != columns.len() {
                return None;
            }
            timing.accumulate(&r.timing);
            cfg.max_iterations = cfg.max_iterations.saturating_sub(r.iterations);
            let mut entering = Vec::new();
            let priced_externally =
                external_pricer(p, &r.y, &active, cfg.dual_tol, &mut entering).is_some();
            if !priced_externally {
                entering.clear();
                for (j, &in_use) in active.iter().enumerate() {
                    if j % 4096 == 0 && stopped() {
                        return None;
                    }
                    if !in_use {
                        let rc = price(p, j, &r.y);
                        if !rc.is_finite() {
                            return None;
                        }
                        if rc < -cfg.dual_tol.min(1e-9) {
                            entering.push((rc, j));
                        }
                    }
                }
            }
            if entering.is_empty() {
                let mut x = vec![0.; n];
                for (k, &j) in columns.iter().enumerate() {
                    x[j] = r.x[k];
                }
                let check = check_solution(p, &x, &r.y)?;
                if !check.satisfies(&cfg) {
                    return None;
                }
                let basis = lift(&r.basis, n, m, |k| columns[k]);
                if stopped() || !self.install(basis.clone()) {
                    return None;
                }
                r.basis = basis;
                r.objective = check.objective;
                r.x = x;
                r.iterations = *pivots;
                r.timing = timing;
                r.solve_time = start.elapsed();
                return Some(r);
            }
            let batch = m.clamp(64, 4096);
            if entering.len() > batch {
                entering
                    .select_nth_unstable_by(batch, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                entering.truncate(batch);
            }
            let size = columns.len() + entering.len();
            // Existing columns are a prefix of the next master.
            previous = Some(lift(&r.basis, size, m, |k| k));
            for (_, j) in entering {
                active[j] = true;
                columns.push(j);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::Integrality;

    // The cheap columns chosen by the seed are less productive than
    // column 63. Both rows must hold, and row 1 has the opposite sign.
    fn model() -> LpProblem {
        let (m, n) = (2, 64);
        let mut a = CscMatrix::empty(m, n);
        for j in 0..n {
            a.row_indices.extend([0, 1]);
            let scale = if j == n - 1 { 1. } else { 0.125 };
            a.values.extend([scale, -scale]);
            a.col_ptrs[j + 1] = a.values.len();
        }
        let mut cost = vec![1.; n];
        cost[n - 1] = 2.;
        LpProblem {
            name: String::new(),
            num_cols: n,
            num_rows: m,
            a_matrix: a,
            col_lower: vec![0.; n],
            col_upper: vec![2.; n],
            row_lower: vec![1., f64::NEG_INFINITY],
            row_upper: vec![f64::INFINITY, -0.5],
            cost,
            sense: ObjSense::Minimize,
            offset: 11.,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Continuous; n],
        }
    }

    #[test]
    fn barrier_face_preserves_order_and_reprices_omitted_columns() {
        // The cheap-looking columns have large coefficients in an
        // already slack row. The true optimum needs the omitted column.
        let mut p = model();
        for j in 0..8 {
            p.a_matrix.values[2 * j + 1] = -10.;
        }
        let mut lp = LpSession::new(p);
        let b = crate::crash::slack_basis(&lp.data);
        let dual = [0., 0.];
        let mut active = vec![false; lp.problem.num_cols];
        let (kept, basis) = from_face(&lp.problem, &b, &dual, &mut active, &|| false).unwrap();
        assert!(!active[63]);
        assert_eq!(basis.basic_vars.len(), 2);
        assert_eq!(
            lift(&basis, lp.problem.num_cols, 2, |j| kept[j]).basic_vars,
            b.basic_vars
        );
        let r = lp
            .sift_seeded(SimplexConfig::default(), &mut 0, Some((&b, &dual)))
            .unwrap();
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert!((r.objective - 13.).abs() < 1e-7);
        assert_eq!(r.basis.basic_vars.len(), 2);
        assert_eq!(r.x[63], 1.);
    }

    #[test]
    fn omitted_column_enters_and_lifted_basis_survives_an_edit() {
        let mut session = LpSession::new(model());
        let cfg = SimplexConfig {
            dual_objective_limit: Some(15.),
            ..Default::default()
        };
        let r = session.try_sifting(cfg).unwrap();
        assert_eq!(r.objective, 13.);
        assert_eq!(r.x[63], 1.);
        assert_eq!(r.basis.var_status[63], VarStatus::Basic);
        assert_eq!(r.basis.var_status.len(), 66);
        let saved = session.export_basis().unwrap();
        assert!(session.try_sifting(Default::default()).is_none());
        assert_eq!(session.export_basis(), Some(saved));
        session.set_col_bounds(63, 0., 0.);
        let edited = session.solve(Default::default());
        assert_eq!(edited.status, SimplexStatus::Optimal);
        assert_eq!(edited.objective, 19.);
    }

    #[test]
    fn infeasible_seed_interruption_and_iteration_cap_cannot_prove_infeasibility() {
        let mut p = model();
        p.col_upper.fill(1.);
        let mut session = LpSession::new(p);
        for cfg in [
            SimplexConfig {
                time_limit: 0.,
                ..Default::default()
            },
            SimplexConfig {
                max_iterations: 0,
                ..Default::default()
            },
            SimplexConfig::default(),
        ] {
            assert!(session.try_sifting(cfg).is_none());
            assert!(session.export_basis().is_none());
        }
        let r = session.solve_with_sifting(Default::default());
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert_eq!(r.objective, 13.);
    }

    #[test]
    fn fixed_nonzero_columns_are_never_dropped() {
        let mut p = model();
        p.col_lower[61] = 1.;
        p.col_upper[61] = 1.;
        p.cost[61] = 100.;
        let mut session = LpSession::new(p);
        let r = session.try_sifting(Default::default()).unwrap();
        assert_eq!(r.x[61], 1.);
        assert_eq!(r.objective, 112.75);
        assert!(
            check_solution(session.model(), &r.x, &r.y)
                .unwrap()
                .acceptable(1e-8)
        );
    }

    #[test]
    fn random_bounded_masters_match_full_solves() {
        let mut seed = 237u64;
        let mut draw = |n| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) % n
        };
        let mut accepted = 0;
        for _ in 0..512 {
            let mut p = model();
            for j in 0..p.num_cols {
                p.cost[j] = (draw(24u64) + 1) as f64;
                p.a_matrix.values[2 * j] = (1 + draw(9u64)) as f64;
                p.a_matrix.values[2 * j + 1] = -((1 + draw(11u64)) as f64);
            }
            p.row_lower[0] = 1. + draw(15u64) as f64;
            p.row_upper[1] = -1. - draw(15u64) as f64;
            let mut session = LpSession::new(p.clone());
            if let Some(r) = session.try_sifting(Default::default()) {
                let full = LpSession::new(p.clone()).solve(Default::default());
                assert_eq!(full.status, SimplexStatus::Optimal);
                assert!((full.objective - r.objective).abs() < 1e-7);
                assert!(check_solution(&p, &r.x, &r.y).unwrap().acceptable(1e-7));
                accepted += 1;
            }
        }
        assert!(accepted >= 500, "{accepted} of 512");
    }
}
