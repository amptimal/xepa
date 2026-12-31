//! Bounded online control for restricted primal searches. These suggestions
//! never change the proof frontier, cut validity, or solution acceptance.

#[path = "branch_score.rs"]
mod branch_score;

/// Estimate the within-root rank of a fractional column. Only the order
/// in which to spend a limited strong-branching budget depends on this.
/// Neither the bound nor a branch decision is inferred from the score.
#[inline]
pub fn branch_rank(value: f64, degree: usize, cost: f64, lo: f64, hi: f64) -> f64 {
    branch_score::adjustment([
        (value - value.round()).abs(),
        degree as f64,
        cost.abs(),
        hi - lo,
        (value - lo).min(hi - value),
    ])
}

/// Keep the first-solution phase separate from improvement. Root agreement
/// indicates whether an incumbent leaves room for agreement-based fixings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Context {
    NoIncumbent,
    NearRoot,
    FarFromRoot,
}
impl Context {
    pub fn classify(agreement: Option<(usize, usize)>) -> Self {
        match agreement {
            None => Self::NoIncumbent,
            Some((fixed, n)) if n > 0 && fixed >= n - n / 4 => Self::NearRoot,
            _ => Self::FarFromRoot,
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Arm {
    trials: u32,
    reward: f64,
    // Radius levels are relative to the operator's original radius.
    level: i8,
}

/// One independent UCB table per context. A solver owns its table and
/// updates it in coordinator order, without clocks, locks or shared state.
pub struct NeighborhoodPolicy<const N: usize> {
    arms: [[Arm; N]; 3],
}
impl<const N: usize> Default for NeighborhoodPolicy<N> {
    fn default() -> Self {
        Self {
            arms: [[Arm::default(); N]; 3],
        }
    }
}

impl<const N: usize> NeighborhoodPolicy<N> {
    pub fn order(&self, context: Context) -> [usize; N] {
        let arms = &self.arms[context as usize];
        let total: f64 = arms.iter().map(|a| f64::from(a.trials)).sum();
        let bonus = 2. * (1. + total).ln();
        let score = arms.map(|a| {
            if a.trials == 0 {
                f64::INFINITY
            } else {
                let n = f64::from(a.trials);
                a.reward / n + (bonus / n).sqrt()
            }
        });
        let mut ids = std::array::from_fn(|i| i);
        ids.sort_unstable_by(|&i, &j| score[j].total_cmp(&score[i]).then(i.cmp(&j)));
        ids
    }

    /// Enlarge after improvement or exhausting a small neighborhood.
    /// Contract a neighborhood that exhausted its allowance fruitlessly.
    /// Reward early improvements more than equally valuable long searches.
    pub fn observe(
        &mut self,
        context: Context,
        arm: usize,
        gain: f64,
        nodes: usize,
        cap: usize,
        exhausted: bool,
    ) {
        if cap == 0 || !gain.is_finite() || gain < 0. {
            return;
        }
        let a = &mut self.arms[context as usize][arm];
        if a.trials == u32::MAX {
            a.trials /= 2;
            a.reward *= 0.5;
        }
        a.trials += 1;
        if gain > 0. {
            let quality = 0.5 + 0.5 * (gain * 100.).min(1.);
            a.reward += quality / (1. + nodes as f64 / cap as f64);
        }
        let step = if gain > 0. || exhausted { 1 } else { -1 };
        a.level = (a.level + step).clamp(-1, 1);
    }

    /// Stay inside the parent epoch's node and variable allowances. The
    /// initial visit uses the full budget, independent of the model scale.
    pub fn limits(
        &self,
        context: Context,
        arm: usize,
        nodes: usize,
        radius: usize,
    ) -> (usize, usize) {
        match self.arms[context as usize][arm].level {
            -1 => (nodes.div_ceil(2), radius.div_ceil(2)),
            1 => (nodes, radius.saturating_mul(2)),
            _ => (nodes, radius),
        }
    }
}

/// Hardware/engine lane identifiers for the Apple Silicon LP Mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LpLane {
    Barrier,
    DualSimplex,
    MetalHpr,
    CpuPdlp,
    PrimalSimplex,
}

/// Static features of an LP used by the microsecond compiled `LpMeshPolicy`.
#[derive(Clone, Copy, Debug)]
pub struct LpFeatures {
    pub num_rows: usize,
    pub num_cols: usize,
    pub nnz: usize,
    pub threads: usize,
    pub has_metal: bool,
}

/// Compiled LP Mesh lane allocation plan (`< 1 µs`, zero external dependencies).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LpMeshPlan {
    pub lanes: [LpLane; 4],
    pub num_lanes: usize,
    pub prefer_sifting: bool,
}

/// Microsecond compiled policy allocating CPU/AMX/Metal lanes across Barrier,
/// Dual Simplex, Primal Simplex, Metal HPR-LP, and GPU-Priced Sifting.
pub struct LpMeshPolicy;

impl LpMeshPolicy {
    #[inline]
    pub fn plan(f: LpFeatures) -> LpMeshPlan {
        let prefer_sifting = f.num_rows >= 32
            && f.num_cols >= 16_384
            && f.num_cols >= 8 * f.num_rows
            && f.nnz <= 24 * f.num_cols;
        let first_order = if f.has_metal && f.nnz >= 4_096 {
            LpLane::MetalHpr
        } else {
            LpLane::CpuPdlp
        };
        let wide_or_dense = f.nnz >= 100_000 || f.num_cols >= 4 * f.num_rows.max(1);
        let lanes = if wide_or_dense {
            [
                LpLane::Barrier,
                LpLane::DualSimplex,
                first_order,
                LpLane::PrimalSimplex,
            ]
        } else {
            [
                LpLane::DualSimplex,
                LpLane::Barrier,
                first_order,
                LpLane::PrimalSimplex,
            ]
        };
        // Never starve Barrier to 1 thread when running on 4-6 threads:
        // reserve at least 2 threads per lane where possible.
        let num_lanes = if f.threads >= 8 {
            4
        } else if f.threads >= 6 {
            3
        } else {
            2
        };
        LpMeshPlan {
            lanes,
            num_lanes,
            prefer_sifting,
        }
    }
}

/// Tree-wide compiled branching pre-ranker combining static bipartite features
/// (`branch_rank`) with dynamic pseudocost and conflict-activity signals (`< 1 µs`).
#[inline]
pub fn tree_branch_score(
    value: f64,
    degree: usize,
    cost: f64,
    lo: f64,
    hi: f64,
    ps_down: f64,
    ps_up: f64,
    conflict_activity: f64,
    depth: usize,
) -> f64 {
    let f_dn = (value - value.floor()).clamp(1e-6, 1.0 - 1e-6);
    let f_up = (value.ceil() - value).clamp(1e-6, 1.0 - 1e-6);
    let est_dn = (f_dn * ps_down.max(0.0)).max(1e-6);
    let est_up = (f_up * ps_up.max(0.0)).max(1e-6);
    // Scale-invariant Achterberg shifted product + normalized static GBDT + conflict VSIDS.
    let prod = est_dn.max(1e-6) * est_up.max(1e-6);
    let static_bonus = if depth <= 6 {
        (branch_rank(value, degree, cost, lo, hi) / (1.0 + depth as f64)).clamp(-2.0, 2.0)
    } else {
        0.0
    };
    let vsids = conflict_activity.max(0.0).ln_1p();
    prod * (1.0 + 0.15 * static_bonus + 0.25 * vsids) + 1e-6 * vsids
}

/// Compiled root cut-round stopping rule preventing tailing-off on plateaued LPs.
#[derive(Clone, Copy, Debug)]
pub struct CutRoundPolicy {
    pub max_rounds: usize,
    pub max_stalls: usize,
    pub min_rel_gain: f64,
}

impl Default for CutRoundPolicy {
    fn default() -> Self {
        Self {
            max_rounds: 20,
            max_stalls: 3,
            min_rel_gain: 1e-4,
        }
    }
}

impl CutRoundPolicy {
    /// Returns `true` if another root cut round is warranted.
    #[inline]
    pub fn should_continue(
        &self,
        round: usize,
        prev_bound: f64,
        new_bound: f64,
        cuts_added: usize,
        consecutive_stalls: &mut usize,
    ) -> bool {
        if round >= self.max_rounds || cuts_added == 0 {
            return false;
        }
        let scale = prev_bound.abs().max(new_bound.abs()).max(1.0);
        let rel_gain = (new_bound - prev_bound) / scale;
        if rel_gain >= self.min_rel_gain {
            *consecutive_stalls = 0;
            true
        } else {
            *consecutive_stalls += 1;
            *consecutive_stalls < self.max_stalls
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Context::*, *};
    #[test]
    fn independent_contexts_explore_before_reuse() {
        let mut p = NeighborhoodPolicy::<3>::default();
        assert_eq!(Context::classify(None), NoIncumbent);
        assert_eq!(Context::classify(Some((6, 8))), NearRoot);
        assert_eq!(Context::classify(Some((5, 8))), FarFromRoot);
        for arm in 0..3 {
            assert_eq!(p.order(NearRoot)[0], arm);
            p.observe(NearRoot, arm, if arm == 1 { 0.03 } else { 0. }, 3, 8, false);
        }
        assert_eq!(p.order(NearRoot), [1, 0, 2]);
        assert_eq!(p.order(FarFromRoot), [0, 1, 2]);
        assert_eq!(p.limits(NearRoot, 0, 7, 9), (4, 5));
        assert_eq!(p.limits(NearRoot, 1, 7, 9), (7, 18));
        assert_eq!(p.limits(NoIncumbent, 0, 7, 9), (7, 9));
    }
    #[test]
    fn effort_and_censored_reports() {
        let mut p = NeighborhoodPolicy::<2>::default();
        p.observe(NearRoot, 0, f64::NAN, 1, 5, false);
        p.observe(NearRoot, 0, 1., 1, 0, false);
        assert_eq!(p.limits(NearRoot, 0, 5, 8), (5, 8));
        p.observe(NearRoot, 0, 0.01, 5, 5, true);
        p.observe(NearRoot, 1, 0.01, 1, 5, false);
        assert_eq!(p.order(NearRoot), [1, 0]);
        p.observe(FarFromRoot, 0, 0., 1, 5, true);
        assert_eq!(p.limits(FarFromRoot, 0, 5, 8), (5, 16));
    }

    #[test]
    fn lp_mesh_policy_branch_scorer_and_cut_stopper() {
        let plan = LpMeshPolicy::plan(LpFeatures {
            num_rows: 200,
            num_cols: 40_000,
            nnz: 120_000,
            threads: 8,
            has_metal: true,
        });
        assert!(plan.prefer_sifting);
        assert_eq!(plan.num_lanes, 4);
        assert_eq!(plan.lanes[0], LpLane::Barrier);
        assert_eq!(plan.lanes[2], LpLane::MetalHpr);
        assert_eq!(plan.lanes[3], LpLane::PrimalSimplex);

        let s_high = tree_branch_score(0.5, 10, 5.0, 0.0, 1.0, 4.0, 4.0, 10.0, 2);
        let s_low = tree_branch_score(0.5, 10, 5.0, 0.0, 1.0, 0.1, 0.1, 0.0, 2);
        assert!(s_high > s_low);

        let policy = CutRoundPolicy::default();
        let mut stalls = 0;
        assert!(policy.should_continue(1, 10.0, 10.5, 4, &mut stalls));
        assert_eq!(stalls, 0);
        assert!(policy.should_continue(2, 10.5, 10.5, 4, &mut stalls));
        assert!(policy.should_continue(3, 10.5, 10.5, 4, &mut stalls));
        assert!(!policy.should_continue(4, 10.5, 10.5, 4, &mut stalls));
    }
}
