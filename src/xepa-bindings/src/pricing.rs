//! Sparse LP pricing through reduced standard form. Only the crossover
//! point is speculative. The original LP supplies both the basis and KKT
//! acceptance test, exactly as it does for the boxed solver.
use super::{ObjSense, XepaModel};
use std::time::Instant;
use xepa_core::standard_form::to_standard_form;
use xepa_ipm::{CscMatrix, IPMSettings, IPMSolver, IPMStatus};
use xepa_presolve::Presolver;

pub(super) fn eligible(p: &XepaModel) -> bool {
    p.sense == ObjSense::Minimize
        && p.num_rows >= 10_000
        && p.num_cols <= p.num_rows.saturating_mul(2)
        && p.a_matrix.nnz() <= p.num_rows.saturating_mul(32)
}

pub(super) fn retry_standard(p: &XepaModel, status: IPMStatus) -> bool {
    matches!(status, IPMStatus::MaxIterations | IPMStatus::NumericalError)
        && p.sense == ObjSense::Minimize
        && (64..=4096).contains(&p.num_rows)
        && p.num_cols <= 8192
        && p.a_matrix.nnz() <= 200_000
        && !xepa_core::execution::cancelled()
}

/// A barrier point only supplies the initial basis. Sign errors on an
/// unbounded side can be repaired by a push, even when they would rule
/// out certifying the point itself. Never forward an infeasibility ray.
pub(super) fn usable_boxed_point(p: &XepaModel, point: &xepa_ipm::IPMResult) -> bool {
    if point.x.len() != p.num_cols
        || point.y.len() != p.num_rows
        || !point.x.iter().chain(&point.y).all(|v| v.is_finite())
    {
        return false;
    }
    match point.status {
        IPMStatus::CrossoverReady | IPMStatus::Optimal => true,
        IPMStatus::MaxIterations | IPMStatus::NumericalError => {
            point.iterations != 0
                && (0.0..=1e-4).contains(&point.primal_infeasibility)
                && (0.0..=1e-4).contains(&point.dual_infeasibility)
        }
        _ => false,
    }
}

// Spread the two trials across two decades so that the second trial
// can separate nearly coincident faces at the crossover threshold.
const RETRY_NORM: f64 = 100.;

/// Centering is cheap relative to repeated basis repairs on very large
/// penalty LPs. An estimate of normal-equation storage alone says nothing
/// about loss of resolution when restoring the original objective.
#[derive(Clone, Copy, Debug)]
struct Centering {
    iterations: usize,
    tolerance: f64,
    alternate_scale: bool,
}

impl Centering {
    fn for_problem(size: usize, norm: f64, large_fill: bool) -> Self {
        // The normalized residual uses 1 + ||c||. A relative tolerance
        // of 1e-9 can hide an absolute reduced cost above 1e-5 here.
        let expensive_cleanup = size > 2_000_000 && norm * 1e-9 > 1e-5;
        let refine = large_fill || expensive_cleanup;
        let tolerance = if refine && size > 2_000_000 && norm > 1. {
            1e-12
        } else {
            1e-9
        };
        Self {
            iterations: if refine {
                240
            } else if norm >= 1e6 {
                200
            } else {
                85
            },
            tolerance,
            alternate_scale: refine && norm > 1.,
        }
    }
}

pub(super) struct ReducedPoint {
    pub ps: xepa_presolve::PresolveResult,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

pub(super) struct Point {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub can_rescale: bool,
    pub reduction: Option<Box<ReducedPoint>>,
}

pub(super) fn point(p: &XepaModel, deadline: Instant, retry: bool) -> Option<Point> {
    // Preserve the sparse network. Aggressive substitutions can create
    // dense columns in both the normal and augmented systems.
    let ps = Presolver {
        enable_doubletons: false,
        enable_bound_tightening: true,
        max_passes: 4,
        ..Default::default()
    }
    .presolve_until(p, Some(deadline))?;
    if ps.infeasible || ps.unbounded || ps.reduced.num_rows == 0 || ps.reduced.num_cols == 0 {
        return None;
    }
    let sf = to_standard_form(&ps.reduced).into_matrix::<CscMatrix>();
    let a = &sf.a;
    let defaults = IPMSettings::default();
    // When the normal equations exceed the memory budget, the augmented
    // solve can stall near a box face with large penalty coefficients.
    // Reduce the initial cost norm and allow more centering steps.
    // Both paths use the same original-space acceptance tests.
    let large_fill = xepa_ipm::barrier::estimate_aat_memory(a).1 > defaults.memory_limit_bytes;
    let norm = sf.c.iter().map(|v| v.abs()).fold(0., f64::max);
    // A unit norm suppresses residuals on high-penalty LPs. Larger
    // scales can distinguish nearly coincident active faces on retry.
    let centering = Centering::for_problem(p.num_rows.saturating_add(p.num_cols), norm, large_fill);
    let mut can_rescale = centering.alternate_scale && !retry;
    let primary = if retry {
        RETRY_NORM
    } else if large_fill {
        1.
    } else {
        1000.
    };
    let attempt = |target: f64| {
        let scale = (norm / target).max(1.);
        let c: Vec<_> = sf.c.iter().map(|v| v / scale).collect();
        let solver = IPMSolver::new(IPMSettings {
            time_limit_secs: deadline
                .checked_duration_since(Instant::now())?
                .as_secs_f64(),
            max_iterations: centering.iterations,
            tolerance: centering.tolerance,
            ..IPMSettings::default()
        })
        .with_leaf_reduction()
        .with_adaptive_refinement();
        let ipm = match xepa_core::execution::token() {
            Some(stop) => solver.solve_with_cancel(a, &sf.b, &c, &stop),
            None => solver.solve(a, &sf.b, &c),
        };
        Some((ipm, scale))
    };
    let usable = |ipm: &xepa_ipm::IPMResult| {
        matches!(
            ipm.status,
            IPMStatus::Optimal | IPMStatus::MaxIterations | IPMStatus::NumericalError
        ) && ipm.iterations != 0
            && ipm.x.len() == a.num_cols
            && ipm.y.len() == a.num_rows
            && (0.0..=1e-6).contains(&ipm.primal_infeasibility)
            && (0.0..=1e-6).contains(&ipm.dual_infeasibility)
            && Instant::now() < deadline
            && !xepa_core::execution::cancelled()
    };
    let began = Instant::now();
    let (mut ipm, mut scale) = attempt(primary)?;
    if !usable(&ipm) {
        if !can_rescale
            || !matches!(
                ipm.status,
                IPMStatus::MaxIterations | IPMStatus::NumericalError
            )
            || xepa_core::execution::cancelled()
            || deadline.saturating_duration_since(Instant::now())
                <= began.elapsed().saturating_mul(2)
        {
            return None;
        }
        // Retry only an inconclusive attempt. Preserve the original cost
        // vector so rescaling introduces no compounded rounding error.
        drop(ipm);
        (ipm, scale) = attempt(RETRY_NORM)?;
        can_rescale = false;
        if !usable(&ipm) {
            return None;
        }
    }
    for price in &mut ipm.y {
        *price *= scale;
    }
    let mut y = ps.standard_price_hint(p.num_rows, &ipm.y)?;
    let reduced_x = sf.recover_original_solution(&ipm.x);
    let x = ps.postsolve(&reduced_x);
    ps.restore_singleton_prices(p, &x, &mut y);
    if x.iter().chain(&y).any(|v| !v.is_finite()) {
        return None;
    }
    // Inverting row substitutions and then taking the surviving rows
    // back out is not an inverse operation on dual vectors. Retain the
    // actual reduced iterate for crossover, including ranged-row prices.
    let first = std::env::var("XEPA_PRICING_REDUCED_FIRST").as_deref() == Ok("1");
    if std::env::var("XEPA_IPM_PROFILE").as_deref() == Ok("1") {
        eprintln!(
            "Pricing barrier {:?} steps={} dimensions={}x{} reduced={}x{} scale={} elapsed={:.3}s primal={:.3e} dual={:.3e}",
            ipm.status,
            ipm.iterations,
            p.num_rows,
            p.num_cols,
            ps.reduced.num_rows,
            ps.reduced.num_cols,
            scale,
            began.elapsed().as_secs_f64(),
            ipm.primal_infeasibility,
            ipm.dual_infeasibility
        );
    }
    let reduction = if (can_rescale || first)
        && !retry
        && ps.reduced.num_rows >= 64
        && ps.reduced.num_rows <= p.num_rows - p.num_rows / 5
    {
        let y = ps.reduced_standard_prices(&ipm.y)?;
        Some(Box::new(ReducedPoint {
            ps,
            x: reduced_x,
            y,
        }))
    } else {
        None
    };
    Some(Point {
        x,
        y,
        can_rescale,
        reduction,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Integrality, Status, XepaLpSession, XepaOptions};
    use std::time::Duration;

    #[test]
    fn high_penalty_centering_survives_a_change_in_factor_route() {
        for augmented in [false, true] {
            let plan = Centering::for_problem(2_500_000, 5e5, augmented);
            assert_eq!(plan.iterations, 240);
            assert_eq!(plan.tolerance, 1e-12);
            assert!(plan.alternate_scale);
        }
        for (size, cost) in [(2_500_000, 12.), (15_000, 5e5)] {
            let plan = Centering::for_problem(size, cost, false);
            assert_eq!(plan.iterations, 85);
            assert!(!plan.alternate_scale);
        }
    }

    fn blocks(n: usize) -> XepaModel {
        // Disjoint two-row blocks. Each unique optimum is (1, 2), with
        // both lower sides active and both marginal prices equal to 5000.
        let indices: Vec<_> = (0..n).collect();
        let rows: Vec<_> = (0..n).flat_map(|i| [i & !1, i | 1]).collect();
        let cols: Vec<_> = indices.iter().flat_map(|&i| [i, i]).collect();
        XepaModel {
            name: "price".into(),
            num_rows: n,
            num_cols: n,
            a_matrix: crate::CscMatrix::from_coo(
                &rows,
                &cols,
                &[1., 1., 1., 2.].repeat(n / 2),
                n,
                n,
            ),
            cost: [10_000., 15_000.].repeat(n / 2),
            col_lower: vec![0.; n],
            col_upper: vec![f64::INFINITY; n],
            row_lower: [3., 5.].repeat(n / 2),
            row_upper: vec![f64::INFINITY; n],
            offset: 13.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Continuous; n],
        }
    }

    #[test]
    fn alternate_formulation_only_after_an_inconclusive_small_barrier() {
        let mut p = blocks(64);
        assert!(retry_standard(&p, IPMStatus::MaxIterations));
        assert!(retry_standard(&p, IPMStatus::NumericalError));
        assert!(!retry_standard(&p, IPMStatus::Optimal));
        assert!(!retry_standard(&blocks(62), IPMStatus::MaxIterations));
        assert!(!retry_standard(&blocks(4098), IPMStatus::MaxIterations));
        p.sense = ObjSense::Maximize;
        assert!(!retry_standard(&p, IPMStatus::NumericalError));
    }

    #[test]
    fn alternate_crossover_checks_original_prices_and_respects_zero_time() {
        let mut session = XepaLpSession::new(blocks(64)).unwrap();
        let options = XepaOptions::default();
        assert!(session.alternate_point(options, 0.).is_none());
        assert!(!session.0.has_basis());
        let solved = session.alternate_point(options, 10.).unwrap();
        assert!(session.0.has_basis());
        assert_eq!(solved.y, vec![5000.; 64]);
    }

    #[test]
    fn direct_crossover_directions_still_require_original_basis_and_prices() {
        let n = 4096;
        let mut p = blocks(n);
        for i in 0..n {
            p.a_matrix.row_indices.push(i);
            p.a_matrix.values.push(1.);
            p.a_matrix.col_ptrs.push(p.a_matrix.values.len());
            p.cost.push(6000.);
            p.col_lower.push(0.);
            p.col_upper.push(3.);
            p.integrality.push(Integrality::Continuous);
        }
        p.a_matrix.ncols = n * 2;
        p.num_cols = n * 2;
        let mut session = XepaLpSession::new(p).unwrap();
        let options = XepaOptions {
            barrier: true,
            ..Default::default()
        };
        let r = session.solve(options).unwrap();
        assert_eq!(r.status, Status::Optimal);
        assert!(r.basis.is_some());
        assert_eq!(r.row_dual, vec![5000.; n]);
        assert_eq!(r.x[n..], vec![0.; n]);
        assert_eq!(r.objective, 20000. * n as f64 + 13.);
        session.change_cost(n, 4000.).unwrap();
        let edited = session.solve(options).unwrap();
        assert_eq!(edited.status, Status::Optimal);
        assert!(edited.objective < r.objective);
        assert_eq!(edited.row_dual[0], 4000.);
    }

    #[test]
    fn crossover_filters_unusable_and_terminal_points() {
        let p = blocks(2);
        let mut r = xepa_ipm::BoxedIpmSolver::new(IPMSettings::default())
            .solve_problem_for_crossover(&p, None);
        assert!(usable_boxed_point(&p, &r));
        r.status = IPMStatus::NumericalError;
        r.iterations = 3;
        r.primal_infeasibility = 1e-6;
        r.dual_infeasibility = 1e-6;
        assert!(usable_boxed_point(&p, &r));
        r.dual_infeasibility = 0.1;
        assert!(!usable_boxed_point(&p, &r));
        r.dual_infeasibility = 1e-6;
        for status in [
            IPMStatus::Infeasible,
            IPMStatus::Unbounded,
            IPMStatus::Cancelled,
            IPMStatus::TimeLimit,
            IPMStatus::MemoryLimit,
        ] {
            r.status = status;
            assert!(!usable_boxed_point(&p, &r));
        }
        r.status = IPMStatus::CrossoverReady;
        r.x[0] = f64::NAN;
        assert!(!usable_boxed_point(&p, &r));
        r.x[0] = 1.;
        r.y.pop();
        assert!(!usable_boxed_point(&p, &r));
    }

    #[test]
    fn lifted_crossover_restores_fixed_blocks_and_keeps_the_basis_for_edits() {
        let mut p = blocks(256);
        let x = [1., 2.].repeat(128);
        for (j, &v) in x.iter().enumerate().take(64) {
            p.col_lower[j] = v;
            p.col_upper[j] = v;
        }
        let ps = Presolver {
            enable_doubletons: false,
            enable_bound_tightening: false,
            max_passes: 4,
            ..Default::default()
        }
        .presolve(&p);
        assert_eq!(ps.reduced.num_rows, 192);
        let mut point = Point {
            x,
            y: vec![5000.; 256],
            can_rescale: true,
            reduction: Some(Box::new(ReducedPoint {
                x: ps.project_point(&[1., 2.].repeat(128)),
                y: vec![5000.; 192],
                ps,
            })),
        };
        let mut session = XepaLpSession::new(p).unwrap();
        let end = Instant::now() + Duration::from_secs(10);
        let lifted = session.cross_subproblem(&mut point, end).unwrap();
        assert_eq!(lifted.x, point.x);
        assert_eq!(lifted.basis.basic_vars.len(), 256);
        assert!(session.0.has_basis());
        assert!(point.reduction.is_none());
        session.change_cost(0, 10001.).unwrap();
        let edited = session.solve(XepaOptions::default()).unwrap();
        assert_eq!(edited.status, Status::Optimal);
        assert_eq!(edited.objective, 256. * 20000. + 14.);
        assert_eq!(edited.x, point.x);
    }

    #[test]
    fn sparse_price_hints_cross_to_an_original_basis_in_model_units() {
        let n = 10_000;
        let p = blocks(n);
        assert!(eligible(&p));
        assert!(point(&p, Instant::now(), false).is_none());
        let Point {
            x,
            y,
            can_rescale,
            reduction,
        } = point(&p, Instant::now() + Duration::from_secs(60), false).unwrap();
        assert!(!can_rescale && reduction.is_none());
        let retry = point(&p, Instant::now() + Duration::from_secs(60), true).unwrap();
        assert!(!retry.can_rescale);
        assert!(retry.y.iter().all(|v| (v - 5000.).abs() < 1e-2));
        assert!(
            x.chunks_exact(2)
                .all(|v| (v[0] - 1.).abs() < 1e-5 && (v[1] - 2.).abs() < 1e-5)
        );
        assert!(y.iter().all(|v| (v - 5000.).abs() < 1e-2));
        let mut session = XepaLpSession::new(p).unwrap();
        let opts = XepaOptions {
            barrier: true,
            threads: 2,
            seconds: 60.,
            ..Default::default()
        };
        let result = session.solve(opts).unwrap();
        assert_eq!(result.status, Status::Optimal);
        assert!(result.basis.is_some());
        assert_eq!(result.row_dual, vec![5000.; n]);
        assert_eq!(result.objective, 200_000_013.);
        session.change_cost(0, 11_000.).unwrap();
        assert_eq!(session.solve(opts).unwrap().objective, 200_001_013.);
    }
}
