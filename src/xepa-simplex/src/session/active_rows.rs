//! Crossover by delayed row generation on tall LPs. Omit inactive
//! inequalities while pushing. Every omitted row gets a basic slack on
//! return. Only an original-matrix refactor and KKT check may accept it.
use super::*;
use xepa_core::{CscMatrix, execution};

impl LpSession {
    fn violation(&self, i: usize, x: &[f64]) -> f64 {
        let value: f64 = self.data.row(i).map(|(j, a)| a * x[j]).sum();
        (self.problem.row_lower[i] - value).max(value - self.problem.row_upper[i])
    }

    fn row_block(&self, ids: &[usize]) -> (CscMatrix, Vec<f64>, Vec<f64>) {
        let mut row = Vec::new();
        let mut col = Vec::new();
        let mut val = Vec::new();
        let mut lo = Vec::with_capacity(ids.len());
        let mut hi = Vec::with_capacity(ids.len());
        for (k, &i) in ids.iter().enumerate() {
            lo.push(self.problem.row_lower[i]);
            hi.push(self.problem.row_upper[i]);
            for (j, a) in self.data.row(i) {
                row.push(k);
                col.push(j);
                val.push(a);
            }
        }
        (
            CscMatrix::from_coo(&row, &col, &val, ids.len(), self.data.num_cols),
            lo,
            hi,
        )
    }

    pub(super) fn try_active_rows(
        &mut self,
        x: &[f64],
        y: &[f64],
        bounds: Option<(&[f64], &[f64])>,
        start: Instant,
        end: Instant,
    ) -> Option<(usize, SimplexResult)> {
        let p = &self.problem;
        let (m, n) = (p.num_rows, p.num_cols);
        if m < 4096
            || n == 0
            || m < 8 * n
            || n != x.len()
            || m != y.len()
            || x.iter().chain(y).any(|v| !v.is_finite())
        {
            return None;
        }
        let until = start + end.duration_since(start) / 2;
        let stopped = || Instant::now() >= until || execution::cancelled();
        let mut active = Vec::new();
        let mut scores = Vec::new();
        let mut priced = 0;
        for (i, &price) in y.iter().enumerate() {
            if i % 4096 == 0 && stopped() {
                return None;
            }
            let v = self.violation(i, x);
            if v > 1e-3 || !v.is_finite() {
                return None;
            }
            if p.row_lower[i] == p.row_upper[i] {
                active.push(i);
            } else if v >= -1e-6 || price.abs() > 1e-8 {
                priced += usize::from(price.abs() > 1e-8);
                scores.push((price.abs() / (1e-8 + (-v).max(0.)), i));
            }
        }
        if active.len() > 2 * n {
            return None;
        }
        // Keep redundant active inequalities in the first basis search.
        // A nearly square selection loses price information on degenerate
        // faces. Leave at least half the original rows out of the factor.
        let keep = (5 * n).min(m / 3) - active.len();
        // A sparse dual can already support a basis. Filling the block
        // with thousands of unpriced ties then costs many degenerate
        // pushes. Always separate all omitted rows after solving.
        if scores.len() > keep && (n..=2 * n).contains(&(priced + active.len())) {
            scores.retain(|&(_, i)| y[i].abs() > 1e-8);
        } else if scores.len() > keep {
            scores.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            scores.truncate(keep);
        }
        active.extend(scores.into_iter().map(|s| s.1));
        // A short list of active rows can leave an underdetermined
        // relaxation. On large blocks its simplex cleanup can cost more
        // than pushing against the complete row set.
        if active.is_empty() || (n >= 4096 && active.len() < n) || stopped() {
            return None;
        }
        active.sort_unstable();
        let mut included = vec![false; m];
        for &i in &active {
            included[i] = true;
        }
        let prices: Vec<_> = active.iter().map(|&i| y[i]).collect();
        let (a_matrix, row_lower, row_upper) = self.row_block(&active);
        let mut sub = LpSession::new(LpProblem {
            name: String::new(),
            num_cols: n,
            num_rows: active.len(),
            a_matrix,
            row_lower,
            row_upper,
            col_lower: p.col_lower.clone(),
            col_upper: p.col_upper.clone(),
            cost: p.cost.clone(),
            sense: p.sense,
            offset: p.offset,
            integrality: p.integrality.clone(),
            row_names: Vec::new(),
            col_names: Vec::new(),
        });
        let (_, mut trial) =
            sub.try_push(x, &prices, bounds, start, until, SolvePurpose::DelayedRows)?;
        let pushes = (trial.timing.primal_pushes, trial.timing.dual_pushes);
        let mut it = trial.iterations;
        // A degenerate face can expose only one new row per solve.
        // Bound the number of full-matrix separation scans as well as time.
        for _ in 0..32 {
            if stopped() {
                return None;
            }
            let mut add = Vec::new();
            for (i, &present) in included.iter().enumerate() {
                if i % 4096 == 0 && stopped() {
                    return None;
                }
                if !present && self.violation(i, &trial.x) > 1e-8 {
                    add.push(i);
                    if active.len() + add.len() > m / 2 {
                        return None;
                    }
                }
            }
            if add.is_empty() {
                let mut basis = SimplexBasis::new(n + m, m);
                basis.var_status[..n].copy_from_slice(&trial.basis.var_status[..n]);
                basis.var_status[n..].fill(VarStatus::Basic);
                for (k, &i) in active.iter().enumerate() {
                    basis.var_status[n + i] = trial.basis.var_status[n + k];
                }
                basis
                    .basic_vars
                    .extend((0..n + m).filter(|&j| basis.var_status[j] == VarStatus::Basic));
                if basis.basic_vars.len() != m {
                    return None;
                }
                basis.rebuild_index();
                let solver = DualSimplexSolver::with_defaults();
                let lu = solver.factorize_basis(&self.data, &basis)?;
                let old = self.state.replace((basis, lu));
                let Some(mut r) = self.reuse(&solver) else {
                    self.state = old;
                    return None;
                };
                self.extended = None;
                r.solve_time = start.elapsed();
                r.iterations = it;
                (r.timing.primal_pushes, r.timing.dual_pushes) = pushes;
                let count = r.basis.basic_vars.iter().filter(|&&j| j < n).count();
                return Some((count, r));
            }
            let (a, l, u) = self.row_block(&add);
            for &i in &add {
                included[i] = true;
            }
            active.extend(add);
            sub.append_rows(&a, &l, &u);
            trial = sub.solve(SimplexConfig {
                time_limit: until.checked_duration_since(Instant::now())?.as_secs_f64(),
                ..Default::default()
            });
            if trial.status != SimplexStatus::Optimal {
                return None;
            }
            it += trial.iterations;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn tall(sense: ObjSense) -> LpProblem {
        let m = 4100;
        let mut rhs = vec![100.; m];
        rhs[3] = 10.;
        rhs[m - 1] = 1.;
        LpProblem {
            name: "tall".into(),
            num_cols: 1,
            num_rows: m,
            a_matrix: CscMatrix {
                col_ptrs: vec![0, m],
                row_indices: (0..m).collect(),
                values: vec![1.; m],
                nrows: m,
                ncols: 1,
            },
            row_lower: vec![f64::NEG_INFINITY; m],
            row_upper: rhs,
            col_lower: vec![0.],
            col_upper: vec![20.],
            cost: vec![if sense == ObjSense::Minimize { -1. } else { 1. }],
            sense,
            offset: 0.,
            integrality: vec![xepa_core::Integrality::Continuous],
            row_names: vec![],
            col_names: vec![],
        }
    }

    #[test]
    fn sparse_prices_do_not_hide_a_tighter_unpriced_row() {
        let mut p = tall(ObjSense::Minimize);
        let m = p.num_rows;
        p.row_upper.fill(1.);
        p.row_upper[m - 1] -= 5e-7;
        let mut y = vec![0.; m];
        y[0] = -1.;
        let mut lp = LpSession::new(p);
        let start = Instant::now();
        let (_, r) = lp
            .try_active_rows(&[1.], &y, None, start, start + Duration::from_secs(5))
            .unwrap();
        assert!((r.x[0] - (1. - 5e-7)).abs() < 1e-10);
        assert_ne!(r.basis.var_status[m], VarStatus::Basic);
    }

    #[test]
    fn a_missing_constraint_in_an_appended_block_is_restored() {
        let mut lp = LpSession::new(tall(ObjSense::Maximize));
        let a = CscMatrix::from_coo(&[0], &[0], &[2.], 1, 1);
        lp.append_rows(&a, &[f64::NEG_INFINITY], &[1.5]);
        let mut y = vec![0.; lp.data.num_rows];
        y[3] = 1.;
        let t = Instant::now();
        let (_, r) = lp
            .try_active_rows(&[0.25], &y, None, t, t + Duration::from_secs(10))
            .unwrap();
        assert_eq!(r.x, [0.75]);
        assert_ne!(r.basis.var_status.last(), Some(&VarStatus::Basic));
        assert_eq!(r.basis.basic_vars.len(), 4101);
    }

    #[test]
    fn delayed_constraint_blocks_an_infeasible_restricted_optimum() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let p = tall(sense);
            let m = p.num_rows;
            let mut price = vec![0.; m];
            price[3] = p.cost[0];
            let mut lp = LpSession::new(p);
            let start = Instant::now();
            let (count, solution) = lp
                .try_active_rows(&[0.5], &price, None, start, start + Duration::from_secs(10))
                .unwrap();
            assert_eq!(count, 1);
            assert_eq!(solution.status, SimplexStatus::Optimal);
            assert_eq!(solution.basis.basic_vars.len(), m);
            assert_eq!(solution.x, [1.]);
            assert_eq!(solution.basis.var_status[1 + 3], VarStatus::Basic);
            assert_ne!(solution.basis.var_status[m], VarStatus::Basic);
            assert!(lp.reuse(&DualSimplexSolver::with_defaults()).is_some());
            assert!(
                lp.try_active_rows(&[1.], &price, None, start, start)
                    .is_none()
            );
            assert!(
                lp.try_active_rows(
                    &[f64::NAN],
                    &price,
                    None,
                    start,
                    start + Duration::from_secs(1)
                )
                .is_none()
            );
            assert!(lp.reuse(&DualSimplexSolver::with_defaults()).is_some());
        }
    }
}
