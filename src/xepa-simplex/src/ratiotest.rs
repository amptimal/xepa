//! Dual Harris ratio tests with optional bound flipping.
//! Both paths use the signed slack at the current nonbasic bound.

use crate::basis::{SimplexBasis, VarStatus};
use crate::constants::SINGULAR_TOL;
use crate::data::SimplexData;

#[derive(Clone, Copy, Debug)]
struct RatioCandidate {
    var: usize,
    alpha: f64,
    dj: f64,
    ratio: f64,
    bound_range: f64,  // upper - lower, for BFRT flipping
    status: VarStatus, // current status (AtLower, AtUpper, FreeNonbasic)
}

/// Workspace reused across ratio test calls to avoid repeated allocations.
pub struct RatioTestWorkspace {
    pub col_buf: Vec<f64>,
    candidates: Vec<RatioCandidate>,
    groups: Vec<(usize, usize)>,
    /// Pre-computed alpha values from row-wise PRICE (length num_total).
    pub alpha: Vec<f64>,
    /// Whether alpha values are valid (set by caller via row_price).
    pub alpha_valid: bool,
    /// Incrementally maintained reduced costs dj = c_j - y^T a_j (length num_total).
    pub work_dual: Vec<f64>,
    /// Whether work_dual is synchronized with current y and costs.
    pub work_dual_valid: bool,
}

impl RatioTestWorkspace {
    pub fn new(m: usize) -> Self {
        Self {
            col_buf: vec![0.0; m],
            candidates: Vec::new(),
            groups: Vec::new(),
            alpha: Vec::new(),
            alpha_valid: false,
            work_dual: Vec::new(),
            work_dual_valid: false,
        }
    }

    /// Initialize alpha and work_dual buffers for row-wise PRICE. Call once with num_total.
    pub fn init_alpha(&mut self, n_total: usize) {
        if self.alpha.len() < n_total {
            self.alpha.resize(n_total, 0.0);
        }
        if self.work_dual.len() < n_total {
            self.work_dual.resize(n_total, 0.0);
        }
    }
}

/// Result of the dual ratio test.
pub struct RatioTestResult {
    /// Index of the entering variable (original variable index).
    pub entering: usize,
    /// The tableau coefficient alpha_j for the entering variable (from BTRAN/row-wise).
    pub alpha: f64,
    /// Variables that were flipped during BFRT, with their new status.
    pub flipped: Vec<(usize, VarStatus)>,
    /// Net objective change from flips (for updating x_b).
    pub flip_delta: f64,
    /// Dual step size: dj_entering / alpha_entering.
    /// Used directly for dual update: y[i] += theta_dual * pivot_row[i]
    pub theta_dual: f64,
}

/// Compute adaptive alpha threshold based on LU update count.
/// Matches HiGHS: tighter threshold when factorization is fresh,
/// looser when many FT updates have accumulated (less accurate).
#[inline]
fn adaptive_alpha_threshold(update_count: usize) -> f64 {
    if update_count < 10 {
        1e-9
    } else if update_count < 20 {
        3e-8
    } else {
        1e-6
    }
}

/// Dual slack in the admissible direction. A dual-infeasible bound
/// blocks movement immediately, even when its reduced cost is large.
#[inline]
fn slack(status: VarStatus, dj: f64) -> f64 {
    match status {
        VarStatus::AtLower => dj.max(0.),
        VarStatus::AtUpper => (-dj).max(0.),
        _ => 0.,
    }
}

/// Bounds on the first and last Harris groups while pricing a pivot.
/// If one candidate alone covers the entire primal shortfall, the
/// walk stops no later than its group. That group's right edge cannot
/// exceed the candidate's own relaxed ratio. Keep ties for pivot choice.
struct Window {
    first: f64,
    last: f64,
}
impl Window {
    fn new() -> Self {
        Self {
            first: f64::INFINITY,
            last: f64::INFINITY,
        }
    }
    #[inline]
    fn admit(&mut self, ratio: f64, alpha: f64, width: f64, td: f64, delta: f64) -> bool {
        if ratio > self.last {
            return false;
        }
        let edge = ratio + td / alpha.abs();
        self.first = self.first.min(edge);
        if alpha.abs() * width >= delta {
            self.last = self.last.min(edge);
        }
        true
    }
}

/// Collect only the breakpoints needed to cover the outgoing infeasibility.
/// The coarse window is a partition, never a license to step across an
/// infinite range. Include the last Harris neighborhood in its entirety.
fn select_backward(
    candidates: &mut [RatioCandidate],
    groups: &mut Vec<(usize, usize)>,
    total_delta: f64,
    td: f64,
    mut window: f64,
) -> Option<RatioTestResult> {
    if candidates.is_empty() || total_delta <= 0. {
        return None;
    }
    groups.clear();
    let mut count = 0;
    let mut capacity = 0.;
    let mut first = true;
    loop {
        let mut next = f64::INFINITY;
        for i in count..candidates.len() {
            let c = candidates[i];
            if c.ratio <= window {
                capacity += c.alpha.abs() * c.bound_range;
                candidates.swap(i, count);
                count += 1;
            } else {
                next = next.min(c.ratio + td / c.alpha.abs());
            }
        }
        if count == candidates.len() || capacity >= total_delta {
            break;
        }
        first = false;
        window = next.max(window * 10.);
    }

    // The first edge is the global minimum relaxed ratio. Every
    // candidate inside it belongs to a single Harris group. Its strongest
    // pivot is independent of ordering and no earlier flip is possible.
    if first {
        let pool = &candidates[..count];
        let best = (0..count).max_by(|&i, &j| {
            pool[i]
                .alpha
                .abs()
                .total_cmp(&pool[j].alpha.abs())
                .then(pool[j].var.cmp(&pool[i].var))
        })?;
        return Some(pivot_result(pool[best], &[]));
    }
    select_groups(candidates, count, window, groups, total_delta, td)
}

fn select_groups(
    pool: &mut [RatioCandidate],
    mut count: usize,
    window: f64,
    groups: &mut Vec<(usize, usize)>,
    total_delta: f64,
    td: f64,
) -> Option<RatioTestResult> {
    let order = |a: &RatioCandidate, b: &RatioCandidate| {
        a.ratio.total_cmp(&b.ratio).then(a.var.cmp(&b.var))
    };
    pool[..count].sort_unstable_by(order);
    let mut start = 0;
    let mut movement = 0.;
    let mut largest = 0.0_f64;
    while start < count && movement < total_delta {
        let mut best = start;
        let mut end = start;
        let mut edge = f64::INFINITY;
        loop {
            while end < count && pool[end].ratio <= edge {
                let c = pool[end];
                let a = c.alpha.abs();
                edge = edge.min(c.ratio + td / a);
                movement += a * c.bound_range;
                if a > pool[best].alpha.abs()
                    || (a == pool[best].alpha.abs() && c.var < pool[best].var)
                {
                    best = end;
                }
                end += 1;
            }
            // A coarse window may end inside the final Harris group.
            // Its capacity alone cannot exclude a stronger pivot just
            // beyond the partition. The prefix stays in sorted order.
            if end < count
                || count == pool.len()
                || (movement >= total_delta
                    && (edge <= window || pool[count..].iter().all(|c| c.ratio > edge)))
            {
                break;
            }
            pool[count..].sort_unstable_by(order);
            count = pool.len();
        }
        largest = largest.max(pool[best].alpha.abs());
        groups.push((start, best));
        start = end;
    }
    let threshold = (0.1 * largest).min(1.);
    let &(limit, best) = groups
        .iter()
        .rev()
        .find(|&&(_, i)| pool[i].alpha.abs() > threshold)?;
    Some(pivot_result(pool[best], &pool[..limit]))
}

fn pivot_result(entering: RatioCandidate, preceding: &[RatioCandidate]) -> RatioTestResult {
    let theta_dual = if entering.ratio > 0. {
        entering.dj / entering.alpha
    } else {
        0.
    };
    let mut flipped = Vec::new();
    let mut flip_delta = 0.;
    if theta_dual != 0. {
        flipped.reserve(preceding.len());
        for c in preceding {
            debug_assert!(c.bound_range.is_finite());
            let (new, change) = match c.status {
                VarStatus::AtLower => (VarStatus::AtUpper, c.bound_range),
                VarStatus::AtUpper => (VarStatus::AtLower, -c.bound_range),
                _ => unreachable!("free variables block further movement"),
            };
            flipped.push((c.var, new));
            flip_delta += change * c.alpha;
        }
    }
    RatioTestResult {
        entering: entering.var,
        alpha: entering.alpha,
        flipped,
        flip_delta,
        theta_dual,
    }
}

/// Perform the Harris dual ratio test with Bound Flipping.
///
/// # Arguments
/// * `data` - Problem data
/// * `basis` - Current basis
/// * `y` - Current dual variables (length m)
/// * `pivot_row` - BTRAN result: e_{leave_pos}^T B^{-1} (length m)
/// * `leave_to_lower` - Direction the leaving variable moves
/// * `pivot_tol` - Minimum acceptable pivot magnitude
/// * `dual_tol` - Dual feasibility tolerance
/// * `update_count` - Number of FT updates since last refactorization
/// * `delta_primal` - Leaving variable infeasibility (x_B[leave] - target_bound)
///
/// Returns None if no entering variable found (dual unbounded = primal infeasible).
pub fn harris_ratio_test_bfrt(
    data: &SimplexData,
    basis: &SimplexBasis,
    y: &[f64],
    pivot_row: &[f64],
    leave_to_lower: bool,
    pivot_tol: f64,
    dual_tol: f64,
    update_count: usize,
    delta_primal: f64,
) -> Option<RatioTestResult> {
    let mut workspace = RatioTestWorkspace::new(data.num_rows);
    let candidate_vars: Vec<usize> = (0..data.num_total).collect();
    harris_ratio_test_bfrt_with_workspace(
        data,
        basis,
        &candidate_vars,
        y,
        pivot_row,
        leave_to_lower,
        pivot_tol,
        dual_tol,
        update_count,
        delta_primal,
        &mut workspace,
    )
}

/// Harris dual ratio test with BFRT using caller-provided workspace.
///
/// Three-stage algorithm:
/// 1. Build candidate list with adaptive Ta filtering and eligibility checks
/// 2. Walk candidates: flip flippable vars until first non-flippable or enough movement
/// 3. Select entering from remaining candidates with largest |alpha|
///
pub fn harris_ratio_test_bfrt_with_workspace(
    data: &SimplexData,
    basis: &SimplexBasis,
    candidate_vars: &[usize],
    y: &[f64],
    pivot_row: &[f64],
    leave_to_lower: bool,
    pivot_tol: f64,
    dual_tol: f64,
    update_count: usize,
    delta_primal: f64,
    workspace: &mut RatioTestWorkspace,
) -> Option<RatioTestResult> {
    debug_assert_eq!(workspace.col_buf.len(), data.num_rows);
    let candidates = &mut workspace.candidates;
    candidates.clear();

    let ta = adaptive_alpha_threshold(update_count).max(pivot_tol);
    let td = dual_tol;
    let total_delta = delta_primal.abs().max(1e-12);

    // ===== Stage 1: Find eligible candidates =====

    let use_precomputed = workspace.alpha_valid && workspace.alpha.len() >= data.num_total;

    let mut window = Window::new();
    for &j in candidate_vars {
        let status = basis.var_status[j];
        match status {
            VarStatus::Basic | VarStatus::Fixed => continue,
            _ => {}
        }

        let alpha_j = if use_precomputed {
            workspace.alpha[j]
        } else {
            data.column_dot(j, pivot_row)
        };

        if alpha_j.abs() < ta {
            continue;
        }

        let eligible = if leave_to_lower {
            match status {
                VarStatus::AtLower => alpha_j < -ta,
                VarStatus::AtUpper => alpha_j > ta,
                VarStatus::FreeNonbasic => true,
                _ => false,
            }
        } else {
            match status {
                VarStatus::AtLower => alpha_j > ta,
                VarStatus::AtUpper => alpha_j < -ta,
                VarStatus::FreeNonbasic => true,
                _ => false,
            }
        };

        if !eligible {
            continue;
        }

        let dj = if workspace.work_dual_valid {
            workspace.work_dual[j]
        } else {
            data.reduced_cost_from_dual(j, y)
        };
        let ratio = slack(status, dj) / alpha_j.abs();
        if !ratio.is_finite() {
            continue;
        }
        let bound_range = data.upper[j] - data.lower[j];

        if !window.admit(ratio, alpha_j, bound_range, td, total_delta) {
            continue;
        }
        candidates.push(RatioCandidate {
            var: j,
            alpha: alpha_j,
            dj,
            ratio,
            bound_range,
            status,
        });
    }

    select_backward(
        candidates,
        &mut workspace.groups,
        total_delta,
        td,
        window.first,
    )
}

/// Simple dual ratio test without BFRT (for fallback or debugging).
pub fn simple_ratio_test(
    data: &SimplexData,
    basis: &SimplexBasis,
    y: &[f64],
    pivot_row: &[f64],
    leave_to_lower: bool,
    pivot_tol: f64,
) -> Option<(usize, f64, f64)> {
    let mut workspace = RatioTestWorkspace::new(data.num_rows);
    let candidate_vars: Vec<usize> = (0..data.num_total).collect();
    simple_ratio_test_with_workspace(
        data,
        basis,
        &candidate_vars,
        y,
        pivot_row,
        leave_to_lower,
        pivot_tol,
        0.0,
        0,
        &mut workspace,
    )
}

/// Simple dual ratio test using caller-provided workspace.
/// Returns (entering_var, alpha, dj).
pub fn simple_ratio_test_with_workspace(
    data: &SimplexData,
    basis: &SimplexBasis,
    candidate_vars: &[usize],
    y: &[f64],
    pivot_row: &[f64],
    leave_to_lower: bool,
    pivot_tol: f64,
    dual_tol: f64,
    update_count: usize,
    workspace: &mut RatioTestWorkspace,
) -> Option<(usize, f64, f64)> {
    debug_assert_eq!(workspace.col_buf.len(), data.num_rows);
    let use_precomputed = workspace.alpha_valid && workspace.alpha.len() >= data.num_total;
    let candidates = candidate_vars.iter().map(|&j| {
        let alpha = if use_precomputed {
            workspace.alpha[j]
        } else {
            data.column_dot(j, pivot_row)
        };
        (j, alpha)
    });
    choose_simple(
        data,
        basis,
        candidates,
        y,
        leave_to_lower,
        pivot_tol,
        dual_tol,
        update_count,
        workspace,
    )
}

/// A single nonzero in the pivot row permits streaming the corresponding
/// CSR row directly, with its slack last. The caller checks uniqueness.
pub(crate) fn single_row_test(
    data: &SimplexData,
    basis: &SimplexBasis,
    i: usize,
    pi: f64,
    leave_to_lower: bool,
    pivot_tol: f64,
    dual_tol: f64,
    update_count: usize,
    workspace: &RatioTestWorkspace,
) -> Option<RatioTestResult> {
    debug_assert!(workspace.work_dual_valid);
    let candidates = data
        .row(i)
        .map(|(j, v)| (j, pi * v))
        .chain(std::iter::once((data.num_cols + i, pi)));
    let (entering, alpha, dj) = choose_simple(
        data,
        basis,
        candidates,
        &[],
        leave_to_lower,
        pivot_tol,
        dual_tol,
        update_count,
        workspace,
    )?;
    Some(RatioTestResult {
        entering,
        alpha,
        flipped: vec![],
        flip_delta: 0.,
        theta_dual: if alpha.abs() > SINGULAR_TOL {
            dj / alpha
        } else {
            0.
        },
    })
}

fn choose_simple(
    data: &SimplexData,
    basis: &SimplexBasis,
    candidates: impl Iterator<Item = (usize, f64)> + Clone,
    y: &[f64],
    leave_to_lower: bool,
    pivot_tol: f64,
    dual_tol: f64,
    update_count: usize,
    workspace: &RatioTestWorkspace,
) -> Option<(usize, f64, f64)> {
    let ta = adaptive_alpha_threshold(update_count).max(pivot_tol);
    let eligible_candidates = candidates.filter_map(|(j, alpha_j)| {
        let status = basis.var_status[j];
        let signed = if leave_to_lower { -alpha_j } else { alpha_j };
        let eligible = ((status == VarStatus::AtLower) & (signed > ta))
            | ((status == VarStatus::AtUpper) & (signed < -ta))
            | ((status == VarStatus::FreeNonbasic) & (alpha_j.abs() >= ta));
        if !eligible {
            return None;
        }
        let dj = if workspace.work_dual_valid {
            workspace.work_dual[j]
        } else {
            data.reduced_cost_from_dual(j, y)
        };

        let distance = slack(status, dj);
        Some((j, alpha_j, dj, distance))
    });
    // Harris pass one bounds movement with the relaxed dual tolerance.
    // Pass two takes the strongest pivot within that window. Both the
    // streamed singleton path and the general row use the same rule.
    let theta = eligible_candidates
        .clone()
        .map(|(_, a, _, d)| (d + dual_tol) / a.abs())
        .fold(f64::INFINITY, f64::min);
    eligible_candidates
        .filter(|&(_, a, _, d)| d / a.abs() <= theta)
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()).then_with(|| b.0.cmp(&a.0)))
        .map(|(j, a, dj, _)| (j, a, dj))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn select(candidates: &[RatioCandidate], delta: f64) -> Option<RatioTestResult> {
        let mut window = Window::new();
        let mut pool: Vec<_> = candidates
            .iter()
            .copied()
            .filter(|c| window.admit(c.ratio, c.alpha, c.bound_range, 1e-7, delta))
            .collect();
        select_backward(&mut pool, &mut Vec::new(), delta, 1e-7, window.first)
    }

    fn cand(
        var: usize,
        alpha: f64,
        dj: f64,
        bound_range: f64,
        status: VarStatus,
    ) -> RatioCandidate {
        RatioCandidate {
            var,
            alpha,
            dj,
            ratio: slack(status, dj) / alpha.abs(),
            bound_range,
            status,
        }
    }

    // ==================== bfrt_flip_and_select unit tests ====================
    // These test the core Stage 2+3 logic with hand-crafted candidate lists.
    // No SimplexData needed — fast, focused, and deterministic.

    #[test]
    fn a_blocker_keeps_its_relaxed_neighborhood_and_excludes_later_groups() {
        let mut w = Window::new();
        assert!(w.admit(1., 1e-8, 1e9, 1e-7, 2.));
        assert!(w.admit(11., 2., 1., 1e-7, 2.));
        assert!(!w.admit(11.0001, 100., 1., 1e-7, 2.));
        assert!(w.admit(0.5, 1., 1., 1e-7, 2.));
        assert_eq!(w.last, 11.);
        assert_eq!(w.first, 0.5000001);
    }

    #[test]
    fn last_relaxed_group_can_cross_the_coarse_window() {
        let c = |j, a: f64, r, w| cand(j, -a, r * a, w, VarStatus::AtLower);
        let row = [
            c(0, 1., 1., 1.),
            c(1, 1., 2., 1.),
            c(2, 1e-8, 9., 1e10),
            c(3, 3., 11., 1.),
        ];
        let r = select(&row, 4.).unwrap();
        assert_eq!(r.entering, 3);
        assert_eq!(
            r.flipped,
            [(0, VarStatus::AtUpper), (1, VarStatus::AtUpper)]
        );
    }

    #[test]
    fn partition_agrees_with_full_order_on_signed_and_tied_rows() {
        let mut state = 19u64;
        let mut random = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state >> 32
        };
        for trial in 0..2000 {
            let mut row = Vec::new();
            for j in 0..(1 + random() as usize % 257) {
                let sign = if random() % 2 == 0 { 1. } else { -1. };
                let a = sign * 10f64.powi((random() % 10) as i32 - 8);
                let r = if trial % 4 == 0 {
                    0.
                } else {
                    (random() % 31) as f64 + (random() % 3) as f64 * 1e-8
                };
                let width = if random() % 47 == 0 {
                    f64::INFINITY
                } else {
                    1. + (random() % 100) as f64
                };
                row.push(cand(
                    j,
                    a,
                    -a * r,
                    width,
                    if a < 0. {
                        VarStatus::AtLower
                    } else {
                        VarStatus::AtUpper
                    },
                ));
            }
            let delta = 1. + (random() % 500) as f64;
            let actual = select(&row, delta).unwrap();
            let len = row.len();
            let expected =
                select_groups(&mut row, len, f64::INFINITY, &mut vec![], delta, 1e-7).unwrap();
            assert_eq!(actual.entering, expected.entering);
            assert_eq!(actual.flipped, expected.flipped);
            assert_eq!(actual.flip_delta, expected.flip_delta);
            assert_eq!(actual.theta_dual, expected.theta_dual);
        }
    }

    #[test]
    fn backward_selection_includes_late_blockers_on_wide_rows() {
        let mut pool: Vec<_> = (0..12_000)
            .map(|j| cand(j, -1., 1. + j as f64, 1., VarStatus::AtLower))
            .collect();
        pool.push(cand(12_000, -2., 0.5, f64::INFINITY, VarStatus::AtLower));
        let pivot = select(&pool, 15_000.).unwrap();
        assert_eq!(pivot.entering, 12_000);
        assert!(pivot.flipped.is_empty());
        assert_eq!(pivot.theta_dual, -0.25);
    }

    #[test]
    fn test_flip_select_empty_candidates() {
        let result = select(&[], 1.0);
        assert!(result.is_none());
    }

    #[test]
    fn test_flip_select_single_nonflippable() {
        // One candidate: non-flippable (inf bound range), becomes entering.
        let candidates = [cand(5, -2.0, 0.1, f64::INFINITY, VarStatus::AtLower)];
        let r = select(&candidates, 1.0).expect("should find entering");
        assert_eq!(r.entering, 5);
        assert_eq!(r.alpha, -2.0);
        assert!(r.flipped.is_empty());
        assert_eq!(r.flip_delta, 0.0);
    }

    #[test]
    fn test_flip_select_single_flippable_becomes_entering() {
        // One candidate: flippable (bounded). All flipped → un-flip last as entering.
        let candidates = [cand(3, -1.5, 0.2, 10.0, VarStatus::AtLower)];
        let r = select(&candidates, 100.0).expect("should find entering");
        assert_eq!(r.entering, 3);
        assert_eq!(r.alpha, -1.5);
        assert!(r.flipped.is_empty());
    }

    #[test]
    fn test_flip_select_flippable_then_nonflippable() {
        // Flippable vars first, then non-flippable. Stops at first non-flippable.
        //
        // Sorted by ratio:
        //   var 20: ratio=0.10, alpha=-1.0, range=8 (flippable, AtLower)
        //   var 30: ratio=0.30, alpha=-0.5, range=4 (flippable, AtLower)
        //   var 10: ratio=0.50, alpha=-3.0, inf range (non-flippable)
        //
        // Walk: flip var 20, flip var 30, stop at var 10 (non-flippable).
        // entering_start=2. Search from 2: var 10 has alpha=3.0 → entering.
        let candidates = vec![
            cand(20, -1.0, 0.1, 8.0, VarStatus::AtLower),
            cand(30, -0.5, 0.15, 4.0, VarStatus::AtLower),
            cand(10, -3.0, 1.5, f64::INFINITY, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1000.0).expect("should find entering");

        assert_eq!(r.entering, 10, "non-flippable var 10 should be entering");
        assert_eq!(r.alpha, -3.0);
        assert_eq!(r.flipped.len(), 2, "vars 20 and 30 should be flipped");
        assert!(r.flipped.contains(&(20, VarStatus::AtUpper)));
        assert!(r.flipped.contains(&(30, VarStatus::AtUpper)));

        // flip_delta = 8*(-1.0) + 4*(-0.5) = -8 + -2 = -10
        assert!((r.flip_delta - (-10.0)).abs() < 1e-10);
    }

    #[test]
    fn test_flip_select_nonflippable_first_stops_walk() {
        // Non-flippable candidate sorted FIRST → no flips at all, it becomes entering.
        //
        //   var 10: ratio=0.05, alpha=-3.0, inf range (non-flippable) ← first!
        //   var 20: ratio=0.20, alpha=-1.0, range=8 (flippable)
        let candidates = vec![
            cand(10, -3.0, 0.1, f64::INFINITY, VarStatus::AtLower),
            cand(20, -1.0, 0.2, 8.0, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1000.0).expect("should find entering");

        assert_eq!(r.entering, 10, "non-flippable var 10 is first, stops walk");
        assert!(r.flipped.is_empty(), "no flips should happen");
        assert_eq!(r.flip_delta, 0.0);
    }

    #[test]
    fn test_flip_select_all_flippable_unflip_last() {
        // All candidates are bounded → all get flipped → un-flip last as entering.
        //   var 1: ratio=0.1, range=10, alpha=-2.0 (flippable)
        //   var 2: ratio=0.2, range=5, alpha=-1.0 (flippable)
        let candidates = vec![
            cand(1, -2.0, 0.1, 10.0, VarStatus::AtLower),
            cand(2, -1.0, 0.2, 5.0, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1000.0).expect("should find entering");

        // All were flipped. Un-flip last (var 2). Entering = var 2.
        assert_eq!(r.entering, 2);
        assert_eq!(r.alpha, -1.0);
        assert_eq!(r.flipped.len(), 1);
        assert!(r.flipped.contains(&(1, VarStatus::AtUpper)));
    }

    #[test]
    fn test_flip_select_entering_excluded_from_flips() {
        // Entering variable was a flip candidate that got un-flipped.
        let candidates = vec![
            cand(1, -2.0, 0.1, 10.0, VarStatus::AtLower),
            cand(2, -1.5, 0.15, 5.0, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1000.0).expect("should find entering");

        assert!(
            !r.flipped.iter().any(|&(v, _)| v == r.entering),
            "entering var {} must not be in flipped list {:?}",
            r.entering,
            r.flipped
        );
    }

    #[test]
    fn test_flip_select_free_variable_not_flippable() {
        // Free nonbasic variable: stops walk immediately, becomes entering.
        let candidates = vec![
            cand(1, -3.0, 0.1, f64::INFINITY, VarStatus::FreeNonbasic),
            cand(2, -1.0, 0.2, 8.0, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1000.0).expect("should find entering");

        assert_eq!(
            r.entering, 1,
            "free variable stops walk and becomes entering"
        );
        assert!(r.flipped.is_empty());
    }

    #[test]
    fn test_flip_select_harris_stops_flipping() {
        // The first column alone covers the violation. Flipping it
        // before the pivot would reverse the sign of the residual.
        let candidates = vec![
            cand(1, -2.0, 0.01, 100.0, VarStatus::AtLower),
            cand(2, -1.0, 0.50, 1.0, VarStatus::AtLower),
            cand(3, -0.5, 1.00, 1.0, VarStatus::AtLower),
        ];

        let r = select(&candidates, 10.0).expect("should find entering");

        assert_eq!(r.entering, 1);
        assert!(r.flipped.is_empty());
    }

    #[test]
    fn test_flip_select_harris_continues_when_not_enough_movement() {
        // Past harris threshold but not enough movement → keep flipping.
        //   var 1: ratio=0.01, range=2, alpha=-1.0 → movement=2 (not enough)
        //   var 2: ratio=0.50, range=3, alpha=-1.0 → movement=3 (total=5, still < 10)
        //   var 3: ratio=1.00, inf range, alpha=-0.5 → non-flippable → entering
        let candidates = vec![
            cand(1, -1.0, 0.01, 2.0, VarStatus::AtLower),
            cand(2, -1.0, 0.50, 3.0, VarStatus::AtLower),
            cand(3, -0.5, 1.00, f64::INFINITY, VarStatus::AtLower),
        ];

        let r = select(&candidates, 10.0).expect("should find entering");

        assert_eq!(r.entering, 3);
        assert_eq!(r.flipped.len(), 2);
        assert!(r.flipped.contains(&(1, VarStatus::AtUpper)));
        assert!(r.flipped.contains(&(2, VarStatus::AtUpper)));
    }

    #[test]
    fn test_flip_select_at_upper_flips_to_lower() {
        // AtUpper variable flips to AtLower; flip_amount is negative.
        let candidates = vec![
            cand(1, 2.0, 0.2, 6.0, VarStatus::AtUpper),
            cand(2, -3.0, 1.5, f64::INFINITY, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1000.0).expect("should find entering");

        assert_eq!(r.entering, 2);
        assert_eq!(r.flipped.len(), 1);
        assert!(
            r.flipped.contains(&(1, VarStatus::AtLower)),
            "AtUpper → AtLower"
        );

        // flip_amount for AtUpper = -range = -6, flip_delta = -6 * 2.0 = -12
        assert!((r.flip_delta - (-12.0)).abs() < 1e-10);
    }

    #[test]
    fn test_flip_select_mixed_direction_flips() {
        // Mix of AtLower and AtUpper flips before a non-flippable entering.
        //   var 10: AtLower, alpha=-1.0, range=8, ratio=0.1 → flip_amount=+8, delta=-8
        //   var 20: AtUpper, alpha=+2.0, range=6, ratio=0.2 → flip_amount=-6, delta=-12
        //   var 30: AtLower, alpha=-4.0, inf range, ratio=0.5 → entering
        let candidates = vec![
            cand(10, -1.0, 0.1, 8.0, VarStatus::AtLower),
            cand(20, 2.0, -0.4, 6.0, VarStatus::AtUpper),
            cand(30, -4.0, 2.0, f64::INFINITY, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1000.0).expect("should find entering");

        assert_eq!(r.entering, 30);
        assert_eq!(r.flipped.len(), 2);
        assert!(r.flipped.contains(&(10, VarStatus::AtUpper)));
        assert!(r.flipped.contains(&(20, VarStatus::AtLower)));

        // flip_delta = 8*(-1.0) + (-6)*(2.0) = -8 + -12 = -20
        assert!(
            (r.flip_delta - (-20.0)).abs() < 1e-10,
            "flip_delta={}",
            r.flip_delta
        );
    }

    #[test]
    fn test_flip_select_theta_dual_sign() {
        // theta_dual = dj / alpha. Verify sign is preserved correctly.
        let candidates = [cand(7, -3.0, 0.6, f64::INFINITY, VarStatus::AtLower)];
        let r = select(&candidates, 1.0).expect("should find entering");

        assert_eq!(r.entering, 7);
        assert!(
            (r.theta_dual - (-0.2)).abs() < 1e-12,
            "theta_dual={}",
            r.theta_dual
        );
    }

    #[test]
    fn nonflippable_blocker_limits_dual_step() {
        // All non-flippable: small alpha at low ratio, large alpha at high ratio.
        // Passing the first blocker would violate dual feasibility.
        let candidates = vec![
            cand(1, -0.001, 0.0001, f64::INFINITY, VarStatus::AtLower),
            cand(2, -5.0, 500.0, f64::INFINITY, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1.0).expect("should find entering");

        assert_eq!(r.entering, 1);
        assert_eq!(r.alpha, -0.001);
    }

    #[test]
    fn test_adaptive_alpha_threshold() {
        assert_eq!(adaptive_alpha_threshold(0), 1e-9);
        assert_eq!(adaptive_alpha_threshold(9), 1e-9);
        assert_eq!(adaptive_alpha_threshold(10), 3e-8);
        assert_eq!(adaptive_alpha_threshold(19), 3e-8);
        assert_eq!(adaptive_alpha_threshold(20), 1e-6);
        assert_eq!(adaptive_alpha_threshold(100), 1e-6);
    }

    // ==================== Integration tests with SimplexData ====================

    /// Build SimplexData from a dense row-major matrix.
    fn make_data(
        nrows: usize,
        ncols: usize,
        dense: &[f64],
        cost: &[f64],
        col_lower: &[f64],
        col_upper: &[f64],
        row_lower: &[f64],
        row_upper: &[f64],
    ) -> SimplexData {
        let mut col_ptrs = vec![0usize; ncols + 1];
        let mut row_indices = Vec::new();
        let mut values = Vec::new();
        for j in 0..ncols {
            col_ptrs[j] = row_indices.len();
            for i in 0..nrows {
                let v = dense[i * ncols + j];
                if v != 0.0 {
                    row_indices.push(i);
                    values.push(v);
                }
            }
        }
        col_ptrs[ncols] = row_indices.len();
        SimplexData::from_raw(
            nrows,
            ncols,
            &col_ptrs,
            &row_indices,
            &values,
            cost,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
        )
    }

    fn make_basis(num_total: usize, statuses: &[VarStatus], basic: &[usize]) -> SimplexBasis {
        let num_rows = basic.len();
        let mut basis = SimplexBasis::new(num_total, num_rows);
        basis.var_status = statuses.to_vec();
        basis.basic_vars = basic.to_vec();
        basis.rebuild_index();
        basis
    }

    #[test]
    fn test_bfrt_integration_no_eligible() {
        let data = make_data(1, 1, &[1.0], &[0.0], &[0.0], &[10.0], &[-1e20], &[1e20]);
        let basis = make_basis(2, &[VarStatus::AtLower, VarStatus::Basic], &[1]);
        let result =
            harris_ratio_test_bfrt(&data, &basis, &[0.0], &[1.0], true, 1e-7, 1e-7, 0, 1.0);
        assert!(result.is_none());
    }

    #[test]
    fn test_bfrt_integration_basic_and_fixed_skipped() {
        let data = make_data(
            1,
            3,
            &[-2.0, -1.0, -3.0],
            &[0.1, 0.2, 0.3],
            &[0.0, 5.0, 0.0],
            &[10.0, 5.0, f64::INFINITY],
            &[-1e20],
            &[1e20],
        );
        let basis = make_basis(
            4,
            &[
                VarStatus::Basic,
                VarStatus::Fixed,
                VarStatus::AtLower,
                VarStatus::Basic,
            ],
            &[0, 3],
        );
        let result =
            harris_ratio_test_bfrt(&data, &basis, &[0.0], &[1.0], true, 1e-7, 1e-7, 0, 1.0);
        let r = result.expect("var 2 should be eligible");
        assert_eq!(r.entering, 2);
    }

    #[test]
    fn test_bfrt_integration_leave_to_upper() {
        let data = make_data(
            1,
            2,
            &[2.0, -1.0],
            &[0.1, 0.2],
            &[0.0, 0.0],
            &[f64::INFINITY, 10.0],
            &[-1e20],
            &[1e20],
        );
        let basis = make_basis(
            3,
            &[VarStatus::AtLower, VarStatus::AtUpper, VarStatus::Basic],
            &[2],
        );
        let result =
            harris_ratio_test_bfrt(&data, &basis, &[0.0], &[1.0], false, 1e-7, 1e-7, 0, 1.0);
        let r = result.expect("should find entering");
        // AtUpper with positive reduced cost already violates the
        // sign condition. It blocks at zero before the lower candidate.
        assert_eq!(r.entering, 1);
        assert_eq!(r.theta_dual, 0.);
        assert!(r.flipped.is_empty());
    }

    #[test]
    fn test_bfrt_integration_alpha_threshold_filters() {
        let data = make_data(
            1,
            2,
            &[-2.0, -1e-7],
            &[0.1, 0.1],
            &[0.0, 0.0],
            &[f64::INFINITY, 10.0],
            &[-1e20],
            &[1e20],
        );
        let basis = make_basis(
            3,
            &[VarStatus::AtLower, VarStatus::AtLower, VarStatus::Basic],
            &[2],
        );
        let result =
            harris_ratio_test_bfrt(&data, &basis, &[0.0], &[1.0], true, 1e-7, 1e-7, 25, 1.0);
        let r = result.expect("var 0 should be eligible");
        assert_eq!(r.entering, 0);
        assert!(r.flipped.is_empty());
    }

    #[test]
    fn test_bfrt_integration_full_scenario() {
        // 2 rows, 3 structural cols, 2 slacks basic.
        // Var 0: AtLower [0,10], alpha=-2.0 → flippable
        // Var 1: AtLower [0, 5], alpha=-1.0 → flippable
        // Var 2: AtLower [0,∞), alpha=-0.5 → non-flippable, entering
        let data = make_data(
            2,
            3,
            &[-2.0, -1.0, -0.5, 0.0, 0.0, 0.0],
            &[0.1, 0.2, 0.3],
            &[0.0, 0.0, 0.0],
            &[10.0, 5.0, f64::INFINITY],
            &[-1e20, -1e20],
            &[1e20, 1e20],
        );
        let basis = make_basis(
            5,
            &[
                VarStatus::AtLower,
                VarStatus::AtLower,
                VarStatus::AtLower,
                VarStatus::Basic,
                VarStatus::Basic,
            ],
            &[3, 4],
        );

        let result = harris_ratio_test_bfrt(
            &data,
            &basis,
            &[0.0, 0.0],
            &[1.0, 0.0],
            true,
            1e-7,
            1e-7,
            0,
            100.0,
        );
        let r = result.expect("should find entering");

        // Ratios: var0=(0.1+td)/2≈0.05, var1=(0.2+td)/1≈0.2, var2=(0.3+td)/0.5≈0.6
        // Walk: flip var 0, flip var 1, stop at var 2 (non-flippable).
        assert_eq!(r.entering, 2);
        assert_eq!(r.alpha, -0.5);
        assert_eq!(r.flipped.len(), 2);
        assert!(r.flipped.contains(&(0, VarStatus::AtUpper)));
        assert!(r.flipped.contains(&(1, VarStatus::AtUpper)));

        // flip_delta = 10*(-2.0) + 5*(-1.0) = -20 + -5 = -25
        assert!((r.flip_delta - (-25.0)).abs() < 1e-10);

        // theta_dual = dj(2)/alpha(2) = 0.3 / (-0.5) = -0.6
        assert!((r.theta_dual - (-0.6)).abs() < 1e-12);
    }

    // ==================== bfrt_flip_and_select_backward unit tests ====================
    // These test the HiGHS-faithful 4-stage BFRT (grouping + backward selection).

    #[test]
    fn test_backward_empty_candidates() {
        let result = select(&[], 1.0);
        assert!(result.is_none());
    }

    #[test]
    fn test_backward_single_nonflippable() {
        // One candidate: non-flippable (inf range). Forms one group, entering from it.
        let candidates = [cand(5, -2.0, 0.1, f64::INFINITY, VarStatus::AtLower)];
        let r = select(&candidates, 1.0).expect("should find entering");
        assert_eq!(r.entering, 5);
        assert_eq!(r.alpha, -2.0);
        assert!(r.flipped.is_empty());
    }

    #[test]
    fn test_backward_single_flippable() {
        // One bounded candidate. Forms one group, enters from that group (no flips).
        let candidates = [cand(3, -1.5, 0.2, 10.0, VarStatus::AtLower)];
        let r = select(&candidates, 100.0).expect("should find entering");
        assert_eq!(r.entering, 3);
        assert_eq!(r.alpha, -1.5);
        assert!(
            r.flipped.is_empty(),
            "single candidate in first group = entering, no flips"
        );
    }

    #[test]
    fn test_backward_flippable_then_nonflippable() {
        // Flippable vars at low ratio, non-flippable at higher ratio.
        // Group formation depends on exact ratios and totalDelta.
        //
        // var 20: dj=0.1, alpha=-1.0, exact_ratio=0.1, harris_ratio=0.10+, range=8
        // var 30: dj=0.15, alpha=-0.5, exact_ratio=0.3, harris_ratio=0.30+, range=4
        // var 10: dj=1.5, alpha=-3.0, exact_ratio=0.5, harris_ratio=0.50+, range=inf
        //
        // With totalDelta=1000 (large), all groups formed.
        // Backward walk: group with var 10 (alpha=3.0 >= finalCompare) → entering.
        // Flip everything in earlier groups.
        let candidates = vec![
            cand(20, -1.0, 0.1, 8.0, VarStatus::AtLower),
            cand(30, -0.5, 0.15, 4.0, VarStatus::AtLower),
            cand(10, -3.0, 1.5, f64::INFINITY, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1000.0).expect("should find entering");

        assert_eq!(r.entering, 10, "non-flippable var 10 in last group");
        assert_eq!(r.alpha, -3.0);
        // Vars 20 and 30 should be in earlier groups and get flipped
        assert_eq!(r.flipped.len(), 2);
        assert!(r.flipped.contains(&(20, VarStatus::AtUpper)));
        assert!(r.flipped.contains(&(30, VarStatus::AtUpper)));
    }

    #[test]
    fn test_backward_early_termination_by_movement() {
        // totalDelta is small, so grouping stops early.
        // var A: dj=0.1, alpha=-2.0, exact=0.05, harris≈0.05, range=10 → movement=20
        // var B: dj=0.5, alpha=-1.0, exact=0.50, harris≈0.50, range=5
        // var C: dj=1.0, alpha=-3.0, exact=0.33, harris≈0.33, range=inf
        //
        // totalDelta=5. After collecting group with var A: totalChange=20 >= 5 → stop.
        // Only one group: {A}. alpha=2.0. finalCompare=min(0.1*2.0,1.0)=0.2.
        // 2.0 >= 0.2 → entering = A (no flips, first group).
        let candidates = vec![
            cand(1, -2.0, 0.1, 10.0, VarStatus::AtLower),
            cand(3, -3.0, 1.0, f64::INFINITY, VarStatus::AtLower),
            cand(2, -1.0, 0.5, 5.0, VarStatus::AtLower),
        ];

        let r = select(&candidates, 5.0).expect("should find entering");

        // HiGHS behavior: early termination means only var 1 is collected.
        // Entering from first (only) group = var 1. No flips.
        assert_eq!(r.entering, 1);
        assert!(
            r.flipped.is_empty(),
            "entering from first group → no flips before it"
        );
    }

    #[test]
    fn test_backward_selects_highest_ratio_group() {
        // Multiple groups formed. Backward walk picks highest-ratio group with good alpha.
        //
        // var 1: dj=0.1, alpha=-1.0, exact=0.1, harris≈0.10, range=8
        // var 2: dj=0.3, alpha=-0.5, exact=0.6, harris≈0.60, range=4
        // var 3: dj=0.5, alpha=-2.0, exact=0.25, harris≈0.25, range=6
        //
        // All finite ranges. totalDelta=1000 (large, collect all).
        // Stage 2 grouping:
        //   Pass 1 (selectTheta=0.10): var 1 exact=0.1<=0.10 → group 0 = {var1}
        //     totalChange = 1.0*8 = 8. remainTheta = min(0.25, 0.60) = 0.25
        //   Pass 2 (selectTheta=0.25): var 3 exact=0.25<=0.25 → group 1 = {var3}
        //     totalChange = 8 + 2.0*6 = 20. remainTheta = 0.60
        //   Pass 3 (selectTheta=0.60): var 2 exact=0.6<=0.60 → group 2 = {var2}
        //     totalChange = 20 + 0.5*4 = 22. Break (all collected).
        //
        // finalCompare = min(0.1*2.0, 1.0) = 0.2
        // Backward: group 2 (var2, alpha=0.5>=0.2) → entering = var 2
        // Flip everything in groups 0 and 1: vars 1 and 3.
        let candidates = vec![
            cand(1, -1.0, 0.1, 8.0, VarStatus::AtLower),
            cand(3, -2.0, 0.5, 6.0, VarStatus::AtLower),
            cand(2, -0.5, 0.3, 4.0, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1000.0).expect("should find entering");

        // Backward walk picks var 2 from the highest-ratio group
        assert_eq!(r.entering, 2, "backward walk picks highest-ratio group");
        assert_eq!(r.alpha, -0.5);
        // Vars 1 and 3 in earlier groups should be flipped
        assert_eq!(r.flipped.len(), 2);
        assert!(
            r.flipped.iter().any(|&(v, _)| v == 1),
            "var 1 should be flipped"
        );
        assert!(
            r.flipped.iter().any(|&(v, _)| v == 3),
            "var 3 should be flipped"
        );
    }

    #[test]
    fn test_backward_degenerate_no_flips() {
        // theta_dual == 0 → no flips (HiGHS line 305).
        // This happens when dj of entering is 0.
        let candidates = vec![
            cand(1, -2.0, 0.1, 10.0, VarStatus::AtLower),
            cand(2, -3.0, 0.0, f64::INFINITY, VarStatus::AtLower),
        ];

        let r = select(&candidates, 1.0).expect("should find entering");

        if r.theta_dual == 0.0 {
            assert!(r.flipped.is_empty(), "theta_dual=0 → no flips");
        }
    }

    #[test]
    fn streamed_ratio_agrees_with_scattered_pivot_and_slack() {
        let n = 1024;
        let dense: Vec<_> = (0..n).map(|j| if j % 2 == 0 { 1. } else { -1. }).collect();
        let data = make_data(
            1,
            n,
            &dense,
            &vec![0.; n],
            &vec![0.; n],
            &vec![2.; n],
            &[0.],
            &[1.],
        );
        let mut states = vec![VarStatus::AtLower; n + 1];
        states[0] = VarStatus::Basic;
        states[3] = VarStatus::Fixed;
        states[17] = VarStatus::FreeNonbasic;
        states[n] = VarStatus::AtUpper;
        let basis = make_basis(n + 1, &states, &[0]);
        let mut ws = RatioTestWorkspace::new(1);
        ws.init_alpha(n + 1);
        ws.alpha_valid = true;
        ws.work_dual_valid = true;
        for j in 0..n + 1 {
            ws.work_dual[j] = (j % 7) as f64;
        }
        for pi in [-1., 1., 1e-7] {
            data.row_price(&[pi], &mut ws.alpha);
            for lower in [false, true] {
                for count in [0, 14, 75] {
                    let stream =
                        single_row_test(&data, &basis, 0, pi, lower, 1e-8, 1e-7, count, &ws);
                    let basic = simple_ratio_test_with_workspace(
                        &data,
                        &basis,
                        &(0..=n).collect::<Vec<_>>(),
                        &[0.],
                        &[pi],
                        lower,
                        1e-8,
                        1e-7,
                        count,
                        &mut ws,
                    );
                    assert_eq!(
                        stream.map(|r| (r.entering, r.alpha)),
                        basic.map(|(j, a, _)| (j, a))
                    );
                }
            }
        }
    }
}
