//! Optional barrier seed for an expensive initial relaxation or stalled node. Neither an
//! IPM status nor a barrier objective is usable as a search bound. Only
//! a checked relaxation or a crossed basis reaches the node verifier.
use std::time::{Duration, Instant};
use xepa_core::{ObjSense, execution};
use xepa_ipm::{BoxedIpmSolver, IPMSettings, IPMStatus};
use xepa_simplex::{
    SimplexConfig, SimplexResult, SimplexStatus,
    session::{LpSession, check_solution},
};

// Sum of squared column lengths bounds the number of ordered pairs
// emitted by an explicit normal product, including repeated entries.
// Avoid starting a large symbolic analysis in a speculative short run.
// This is a work estimate, not a bound on factor fill or wall time.
fn affordable(ptrs: &[usize], seconds: f64) -> bool {
    let allowance = (seconds * 16_000_000.).min(400_000_000.) as u64;
    let mut pairs = 0_u64;
    for col in ptrs.windows(2) {
        let len = (col[1] - col[0]) as u64;
        pairs = pairs.saturating_add(len.saturating_mul(len));
        if pairs > allowance {
            return false;
        }
    }
    true
}

/// A MIP relaxation can be priced without a simplex basis. Public basic LP
/// solves still require crossover. A missing or weak certificate falls back
/// to the ordinary simplex path with the time spent here charged to it.
pub(super) fn point(p: &xepa_core::LpProblem, seconds: f64) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    if !(seconds >= 1.)
        || p.sense != ObjSense::Minimize
        || p.num_rows < 64
        || p.num_rows.max(p.num_cols) > 150_000
        || p.a_matrix.nnz() > 2_500_000
        || !affordable(&p.a_matrix.col_ptrs, seconds)
    {
        return None;
    }
    let ipm = BoxedIpmSolver::new(IPMSettings {
        max_iterations: 160,
        tolerance: 1e-11,
        time_limit_secs: (seconds * 0.60).min(40.),
        ..Default::default()
    });
    let r = ipm.solve_problem(p, execution::token().as_deref());
    if r.status != IPMStatus::Optimal || execution::cancelled() {
        return None;
    }
    let bound = super::relaxation::checked_point(p, &r.x, &r.y);
    if std::env::var_os("XEPA_MIP_PROGRESS").is_some() {
        eprintln!("  Interior root: checked lower support {bound:?}");
    }
    Some((r.x, r.y, bound?))
}

pub(super) fn attempt(
    session: &mut LpSession,
    cfg: &mut SimplexConfig,
    generate: bool,
) -> Option<SimplexResult> {
    let p = session.model();
    if cfg.time_limit < 1.0
        || cfg.time_limit.is_nan()
        || p.num_rows < 64
        || session.has_basis()
        || p.sense != ObjSense::Minimize
        || p.num_rows.max(p.num_cols) > 150_000
        || p.a_matrix.nnz() > 2_500_000
    {
        return None;
    }
    let mode = std::env::var("XEPA_MIP_ROOT_BARRIER").ok()?;
    if !matches!(mode.as_str(), "1" | "race") || !affordable(&p.a_matrix.col_ptrs, cfg.time_limit) {
        return None;
    }
    let started = Instant::now();
    let budget = Duration::from_secs_f64((cfg.time_limit * 0.60).min(20.));
    match mode.as_str() {
        "1" => {
            let result = cross(session, started + budget);
            cfg.time_limit = (cfg.time_limit - started.elapsed().as_secs_f64()).max(0.);
            result
        }
        // Do not replace an outer portfolio's cancellation token or
        // create an unbudgeted pool for a standalone session.
        "race"
            if execution::token().is_none()
                && rayon::current_thread_index().is_some()
                && rayon::current_num_threads() >= 2 =>
        {
            Some(race(session, cfg.clone(), generate, started, budget))
        }
        _ => None,
    }
}

fn verified(session: &LpSession, result: &SimplexResult) -> bool {
    let p = session.model();
    result.status == SimplexStatus::Optimal
        && session.has_basis()
        && result.objective.is_finite()
        && check_solution(p, &result.x, &result.y).is_some_and(|r| r.acceptable(1e-7))
        && super::relaxation::dual_bound(p, &result.y).is_some_and(|lower| {
            (result.objective - lower).abs() <= 1e-8 * result.objective.abs().max(1.)
        })
}

// The loser must never cancel the winner or mutate its basis. Run the
// ordinary solver in the tree session, then move a winning barrier basis
// into that same slot so the next cut or bound change stays incremental.
fn race(
    session: &mut LpSession,
    mut cfg: SimplexConfig,
    generate: bool,
    started: Instant,
    budget: Duration,
) -> SimplexResult {
    use std::sync::atomic::Ordering;
    let mut alternate = LpSession::new(session.model().clone());
    let stop = execution::Stop::default();
    let (simplex, barrier) = rayon::join(
        || {
            execution::with_stop(Some(stop.clone()), || {
                cfg.time_limit = (cfg.time_limit - started.elapsed().as_secs_f64()).max(0.);
                let result = if generate {
                    session.solve_with_row_generation(cfg)
                } else {
                    session.solve(cfg)
                };
                if verified(session, &result) {
                    stop.store(true, Ordering::Release);
                }
                result
            })
        },
        || {
            execution::with_stop(Some(stop.clone()), || {
                let r = cross(&mut alternate, started + budget)?;
                if verified(&alternate, &r) && !stop.swap(true, Ordering::AcqRel) {
                    Some(r)
                } else {
                    None
                }
            })
        },
    );
    if let Some(result) = barrier {
        *session = alternate;
        result
    } else {
        simplex
    }
}

/// Try a different algorithm on a stalled node before paying for another
/// cold simplex solve. Only the ordinary node verifier may price the result.
pub(super) fn recovery_budget(session: &LpSession, deadline: Option<Instant>) -> Option<Duration> {
    let now = Instant::now();
    let p = session.model();
    let remaining = deadline?.checked_duration_since(now)?;
    let allowance = (remaining / 4).min(Duration::from_secs(5));
    if allowance < Duration::from_millis(500)
        || p.num_rows < 128
        || p.num_rows.max(p.num_cols) > 50_000
        || p.a_matrix.nnz() > 500_000
        || !affordable(&p.a_matrix.col_ptrs, allowance.as_secs_f64())
    {
        return None;
    }
    Some(allowance)
}

pub(super) fn cross(session: &mut LpSession, deadline: Instant) -> Option<SimplexResult> {
    if execution::cancelled() || Instant::now() >= deadline {
        return None;
    }
    let p = session.model();
    let solver = BoxedIpmSolver::new(IPMSettings {
        max_iterations: 100,
        tolerance: 1e-10,
        time_limit_secs: deadline
            .checked_duration_since(Instant::now())?
            .as_secs_f64()
            * 0.82,
        ..Default::default()
    });
    let seed = solver.solve_problem_for_crossover(p, execution::token().as_deref());
    if !matches!(seed.status, IPMStatus::Optimal | IPMStatus::CrossoverReady)
        || execution::cancelled()
        || Instant::now() >= deadline
    {
        return None;
    }
    session
        .try_crossover(&seed.x, &seed.y, deadline)
        .map(|(_, r)| r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, atomic::AtomicBool};
    use xepa_core::{LpProblem, mps::parse_mps_str};

    #[test]
    fn symbolic_guard_accounts_for_column_density_and_remaining_time() {
        assert!(affordable(&[0, 4_000, 4_000], 1.));
        assert!(!affordable(&[0, 4_001], 1.));
        assert!(affordable(&[0, 4_001], 2.));
        assert!(!affordable(&[0, 20_001], f64::INFINITY));
        assert!(!affordable(&[0, usize::MAX], 20.));
    }

    fn model() -> LpSession {
        use std::fmt::Write;
        // Sparse crossover is enabled at 64 rows. Each binary pair
        // has the same unique LP optimum (0.5, 0).
        let mut mps = String::from("NAME fractional\nROWS\n N obj\n");
        for i in 0..64 {
            writeln!(mps, " G d{i}").unwrap();
        }
        mps.push_str("COLUMNS\n");
        for i in 0..64 {
            writeln!(mps, " x{i} obj 1 d{i} 2\n y{i} obj 3 d{i} 1").unwrap();
        }
        mps.push_str("RHS\n");
        for i in 0..64 {
            writeln!(mps, " r d{i} 1").unwrap();
        }
        mps.push_str("BOUNDS\n");
        for i in 0..64 {
            writeln!(mps, " BV b x{i}\n BV b y{i}").unwrap();
        }
        mps.push_str("ENDATA\n");
        LpSession::new(LpProblem::from_owned_mps(parse_mps_str(&mps).unwrap()))
    }

    #[test]
    fn interior_root_has_an_independent_bound_but_no_basic_claim() {
        let session = model();
        let p = session.model();
        let (x, y, lower) = point(p, 5.).unwrap();
        assert!(lower <= 32. && lower > 32. - 1e-6);
        assert!(check_solution(p, &x, &y).unwrap().primal <= 1e-7);
        assert!(!session.has_basis());
        assert!(point(p, 0.).is_none());
        execution::with_stop(Some(Arc::new(AtomicBool::new(true))), || {
            assert!(point(p, 5.).is_none());
        });
    }

    #[test]
    fn support_enclosure_handles_offsets_and_rejects_invalid_prices() {
        use crate::relaxation::point_bound;
        let mut p = model().model().clone();
        let price = vec![0.5; p.num_rows];
        for offset in [0., 1e9, -1e9] {
            p.offset = offset;
            let optimum = offset + 32.;
            let bound = point_bound(&p, &price, optimum).unwrap();
            assert!(bound <= optimum && bound >= optimum - 1e-6);
            let bad = vec![f64::NAN; p.num_rows];
            assert!(point_bound(&p, &bad, optimum).is_none());
            assert!(point_bound(&p, &price[1..], optimum).is_none());
            for y in [-2., 0., 0.4, 0.500000001, 3.] {
                let candidate = point_bound(&p, &vec![y; p.num_rows], optimum).unwrap();
                assert!(candidate <= optimum);
            }
        }
    }

    #[test]
    fn interruption_cannot_claim_a_bound_or_change_the_session() {
        let mut session = model();
        let limit = Instant::now() + Duration::from_secs(5);
        assert!(cross(&mut session, Instant::now()).is_none());
        execution::with_stop(Some(Arc::new(AtomicBool::new(true))), || {
            assert!(cross(&mut session, limit).is_none());
        });
        assert!(!session.has_basis());
        let r = session.solve(Default::default());
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert!((r.objective - 32.0).abs() < 1e-8);
    }

    #[test]
    fn checked_fractional_root_basis_is_reusable_for_branching() {
        let mut session = model();
        let root = cross(&mut session, Instant::now() + Duration::from_secs(5)).unwrap();
        assert!(session.has_basis());
        assert!(
            check_solution(session.model(), &root.x, &root.y)
                .unwrap()
                .acceptable(1e-7)
        );
        assert!((root.objective - 32.0).abs() < 1e-8);
        session.set_col_bounds(0, 0., 0.);
        let child = session.solve(Default::default());
        assert_eq!(child.status, SimplexStatus::Optimal);
        assert!((child.objective - 34.5).abs() < 1e-8);
    }

    #[test]
    fn racing_preserves_the_winners_basis_and_does_not_poison_the_pool() {
        execution::run(2, || {
            let mut session = model();
            let cfg = SimplexConfig {
                time_limit: 5.,
                ..Default::default()
            };
            let result = race(
                &mut session,
                cfg,
                false,
                Instant::now(),
                Duration::from_secs(3),
            );
            assert!(verified(&session, &result));
            assert!(!execution::cancelled());
            session.set_col_bounds(0, 1., 1.);
            let next = session.solve(Default::default());
            assert_eq!(next.status, SimplexStatus::Optimal);
            assert!((next.objective - 32.5).abs() < 1e-8);
        })
        .unwrap();
    }
}
