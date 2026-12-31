//! Cost perturbation for degeneracy handling.
//!
//! Dual degeneracy occurs when multiple nonbasic variables have the same
//! reduced cost (ratio in the dual ratio test). This causes the simplex
//! method to cycle or stall. Small random perturbations to the objective
//! coefficients break ties and prevent cycling.
//!
//! The perturbation is removed after the simplex converges, and a few
//! "clean-up" iterations restore the exact optimal solution.

use crate::basis::{SimplexBasis, VarStatus};
use crate::data::SimplexData;

/// Apply cost perturbation to break dual degeneracy.
///
/// Perturbs the cost vector by small amounts scaled to problem data.
/// `scale` is a relative multiplier to `max(|c_j|)`, so typical values are
/// in `[1e-12, 1e-6]`.
/// Returns the perturbation vector (to be removed later).
pub fn apply_perturbation(data: &mut SimplexData, scale: f64) -> Vec<f64> {
    let n = data.num_total;
    let mut perturbation = vec![0.0; n];

    // Compute adaptive scale based on problem data and caller-requested level.
    let cost_max = data
        .cost
        .iter()
        .map(|&c| c.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let rel_scale = scale.clamp(1e-14, 1e-4);
    let base_scale = rel_scale * cost_max;

    for j in 0..n {
        // Per-variable perturbation scaled by max(1, |c_j|)
        let var_scale = data.cost[j].abs().max(1.0);
        let magnitude = base_scale * var_scale / cost_max;

        // Deterministic variation: different magnitudes per variable
        let variation = 1.0 + 0.1 * ((j * 7 + 13) % 17) as f64 / 17.0;

        // Alternate signs using a simple hash
        let sign = if (j * 31 + 7) % 2 == 0 { 1.0 } else { -1.0 };

        perturbation[j] = sign * magnitude * variation;
        data.cost[j] += perturbation[j];
    }

    perturbation
}

/// Apply direction-aware cost perturbation matching HiGHS methodology.
///
/// Unlike random-sign perturbation, this function uses signs that push
/// reduced costs FURTHER from zero, creating a dual feasibility buffer:
/// - AtLower variables (d_j >= 0): positive perturbation → d_j more positive
/// - AtUpper variables (d_j <= 0): negative perturbation → d_j more negative
/// - Boxed variables: use the current bound after all flips
/// - Free/Fixed/Basic: no perturbation
///
/// Must be called AFTER `initialize_dual_feasibility` has set variable statuses.
/// Only perturbs nonbasic costs, so duals (y) remain valid after this call.
///
/// Returns the perturbation vector (to be removed later).
pub fn apply_directed_perturbation(
    data: &mut SimplexData,
    basis: &SimplexBasis,
    scale: f64,
) -> Vec<f64> {
    let n = data.num_total;
    let mut perturbation = vec![0.0; n];

    // HiGHS-style base: cap very large costs with 4th root
    let mut max_abs_cost = data
        .cost
        .iter()
        .map(|&c| c.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    if max_abs_cost > 100.0 {
        max_abs_cost = max_abs_cost.sqrt().sqrt(); // 4th root
    }

    let base = scale * max_abs_cost;

    // Separate row (slack) perturbation scale (much smaller, like HiGHS)
    let row_base = scale * 1e-5; // 1e-5 relative to column perturbation

    for j in 0..n {
        let is_slack = j >= data.num_cols;

        // Determine perturbation sign based on variable status and bounds
        let desired_sign = match basis.var_status[j] {
            VarStatus::Basic | VarStatus::Fixed => continue,
            VarStatus::FreeNonbasic => continue, // HiGHS skips free vars
            VarStatus::AtLower => 1.0,
            VarStatus::AtUpper => -1.0,
        };

        // High-resolution deterministic variation in [0, 1) (splitmix64) to avoid
        // tie collisions on uniform-cost networks and set-partitioning LPs.
        let mut z = (j as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let variation = (z >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        let effective_base = if is_slack { row_base } else { base };
        let magnitude = (1.0 + variation) * (data.cost[j].abs() + 1.0) * effective_base;

        perturbation[j] = desired_sign * magnitude;
        data.cost[j] += perturbation[j];
    }

    perturbation
}

/// Remove cost perturbation (restore original costs).
pub fn remove_perturbation(data: &mut SimplexData, perturbation: &[f64]) {
    for j in 0..data.num_total {
        data.cost[j] -= perturbation[j];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flips_reverse_perturbations_without_changing_basic_or_free_costs() {
        let mut data = SimplexData::from_raw(
            1,
            4,
            &[0, 1, 2, 3, 4],
            &[0; 4],
            &[1.; 4],
            &[-3., 7., 0., 2.],
            &[0., 0., f64::NEG_INFINITY, 2.],
            &[5., 5., f64::INFINITY, 2.],
            &[0.],
            &[10.],
        );
        let mut basis = crate::crash::slack_basis(&data);
        basis.var_status[2] = VarStatus::FreeNonbasic;
        basis.var_status[3] = VarStatus::Fixed;
        for lower in [0, 1] {
            basis.var_status[lower] = VarStatus::AtLower;
            basis.var_status[1 - lower] = VarStatus::AtUpper;
            let old = data.cost.clone();
            let kick = apply_directed_perturbation(
                &mut data,
                &basis,
                crate::constants::PERTURBATION_KICK_SCALE,
            );
            assert!(data.cost[lower] > old[lower]);
            assert!(data.cost[1 - lower] < old[1 - lower]);
            assert_eq!(data.cost[2..], old[2..]);
            assert_eq!(kick[2..], [0.; 3]);
        }
    }
}
