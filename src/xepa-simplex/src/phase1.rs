//! Dual Phase I in the homogeneous augmented system [A I] z = 0.
//!
//! For any price vector the minimum reduced cost over each artificial
//! interval is minus the corresponding dual violation. Boxed variables
//! have no sign restriction and contribute zero. Maximizing the sum
//! therefore minimizes the L1 dual infeasibility, without a big M.

use crate::{SimplexBasis, VarStatus, data::SimplexData};

/// Project the objective onto the normal cone of a crossover basis.
/// Keep c_B (hence B^-T c_B) and every compatible nonbasic cost. For a
/// wrong-sign price move the cost just to the breakpoint a_j^T y. This
/// makes the current nonbasic sides dual feasible without undoing the
/// primal pushes. The original objective must be restored before pricing
/// for optimality, checking an objective cutoff, or returning to the caller.
pub(super) fn project_costs(
    data: &mut SimplexData,
    basis: &SimplexBasis,
    y: &[f64],
    x: &mut [f64],
) -> Option<Vec<f64>> {
    let mut projected = None;
    for (j, (&status, value)) in basis.var_status.iter().zip(x).enumerate() {
        *value = match status {
            VarStatus::Basic => continue,
            VarStatus::Fixed | VarStatus::AtLower => data.lower[j],
            VarStatus::AtUpper => data.upper[j],
            VarStatus::FreeNonbasic => 0.,
        };
        if status == VarStatus::Fixed {
            continue;
        }
        let price = data.column_dot(j, y);
        let compatible = match status {
            VarStatus::AtLower => data.cost[j] >= price,
            VarStatus::AtUpper => data.cost[j] <= price,
            _ => data.cost[j] == price,
        };
        if !compatible {
            projected.get_or_insert_with(|| data.cost.clone())[j] = price;
        }
    }
    projected.map(|c| std::mem::replace(&mut data.cost, c))
}

pub(super) struct OriginalBounds {
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl OriginalBounds {
    pub(super) fn install(data: &mut SimplexData) -> Self {
        let lower = data
            .lower
            .iter()
            .map(|v| if v.is_finite() { 0. } else { -1. })
            .collect();
        let upper = data
            .upper
            .iter()
            .map(|v| if v.is_finite() { 0. } else { 1. })
            .collect();
        Self {
            lower: std::mem::replace(&mut data.lower, lower),
            upper: std::mem::replace(&mut data.upper, upper),
        }
    }

    pub(super) fn restore(self, data: &mut SimplexData) {
        data.lower = self.lower;
        data.upper = self.upper;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DualSimplexSolver, SimplexConfig, SimplexStatus, crash};

    #[test]
    fn projected_costs_preserve_sides_and_restore_on_interruption() {
        use crate::solve::RepairStart;
        let mut d = SimplexData::from_raw(
            1,
            2,
            &[0, 1, 2],
            &[0, 0],
            &[1., 1.],
            &[-1., 2.],
            &[0., 0.],
            &[f64::INFINITY, 1e12],
            &[2.],
            &[9.],
        );
        let original = d.cost.clone();
        for limit in [0, 1, 100] {
            let mut b = crash::slack_basis(&d);
            b.var_status[0] = VarStatus::AtLower;
            b.var_status[1] = VarStatus::AtUpper;
            let solver = DualSimplexSolver::new(SimplexConfig {
                use_perturbation: false,
                max_iterations: limit,
                ..Default::default()
            });
            let mut x = vec![0.; 3];
            let costs = project_costs(&mut d, &b, &[0.], &mut x).unwrap();
            assert_eq!(d.cost, vec![0.; 3]);
            assert_eq!(x, [0., 1e12, 0.]);
            d.cost = costs;
            let mut factors = solver.factorize_basis(&d, &b);
            let result =
                solver.repair_with_factors(&mut d, b, &mut factors, RepairStart::Crossover);
            assert_eq!(d.cost, original);
            if limit == 0 {
                assert_eq!(result.status, SimplexStatus::IterationLimit);
            }
            if limit == 100 {
                assert_eq!(result.status, SimplexStatus::Optimal);
                assert_eq!(result.x, [9., 0.]);
                assert_eq!(result.objective, -9.);
            }
        }
    }

    #[test]
    fn auxiliary_intervals_distinguish_all_domains_and_restore_exactly() {
        let inf = f64::INFINITY;
        let mut data = SimplexData::from_raw(
            1,
            4,
            &[0, 1, 2, 3, 4],
            &[0; 4],
            &[1.; 4],
            &[1.; 4],
            &[-2., -inf, 3., -inf],
            &[inf, 4., 8., inf],
            &[5.],
            &[inf],
        );
        let before = data.clone();
        let bounds = OriginalBounds::install(&mut data);
        assert_eq!(data.lower, [0., -1., 0., -1., -1.]);
        assert_eq!(data.upper, [1., 0., 0., 1., 0.]);
        bounds.restore(&mut data);
        assert_eq!(data.lower, before.lower);
        assert_eq!(data.upper, before.upper);
    }

    #[test]
    fn sign_repair_does_not_report_an_auxiliary_cutoff_or_leak_into_reuse() {
        let inf = f64::INFINITY;
        let mut data = SimplexData::from_raw(
            1,
            2,
            &[0, 1, 2],
            &[0, 0],
            &[1., 1.],
            &[-1., 2.],
            &[0., 0.],
            &[inf, 3.],
            &[2.],
            &[9.],
        );
        let before = data.clone();
        for limit in [1, 100] {
            let solver = DualSimplexSolver::new(SimplexConfig {
                max_iterations: limit,
                dual_objective_limit: Some(-5.),
                ..Default::default()
            });
            let basis = crash::slack_basis(&data);
            let r = solver.solve_with_factors(&mut data, basis, &mut None);
            assert_eq!(data.cost, before.cost);
            assert_eq!(data.lower, before.lower);
            assert_eq!(data.upper, before.upper);
            if limit == 1 {
                assert_eq!(r.status, SimplexStatus::IterationLimit);
            } else {
                assert_eq!(r.status, SimplexStatus::Optimal);
                assert_eq!(r.x, [9., 0.]);
                assert!(r.timing.phase_one_iterations > 0);
            }
        }
    }

    #[test]
    fn recession_requires_a_feasible_primal_point() {
        let inf = f64::INFINITY;
        for (rhs, expected) in [
            (1., SimplexStatus::Unbounded),
            (-1., SimplexStatus::Infeasible),
        ] {
            let r = DualSimplexSolver::with_defaults().solve(
                1,
                2,
                &[0, 0, 1],
                &[0],
                &[1.],
                &[-1., 0.],
                &[0., 0.],
                &[inf, inf],
                &[rhs],
                &[rhs],
            );
            assert_eq!(r.status, expected);
        }
    }
}
