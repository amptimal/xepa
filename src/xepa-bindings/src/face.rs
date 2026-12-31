//! Move toward a vertex of a wide optimal face before sparse crossover.
//! The auxiliary problem supplies no solver status, objective or certificate.
use std::time::{Duration, Instant};
use xepa_core::{LpProblem, execution};
use xepa_ipm::{BoxedIpmSolver, IPMResult, IPMSettings, IPMStatus};
use xepa_simplex::{session::LpSession, solve::SimplexResult};

fn prices(point: &IPMResult) -> Option<(&[f64], &[f64])> {
    point
        .bounds
        .as_ref()
        .map(|b| (b.lower.as_slice(), b.upper.as_slice()))
}

fn interior(p: &LpProblem, x: &[f64]) -> usize {
    x.iter()
        .enumerate()
        .filter(|&(j, &v)| v - p.col_lower[j] > 1e-7 && p.col_upper[j] - v > 1e-7)
        .count()
}

fn toward_vertex(
    session: &mut LpSession,
    x: &[f64],
    original: &IPMResult,
    start: Instant,
    seconds: f64,
) -> Option<(usize, SimplexResult)> {
    let p = session.model();
    let (m, n) = (p.num_rows, p.num_cols);
    if original.status != IPMStatus::Optimal
        || m < 64
        || n < m.saturating_mul(8)
        || x.len() != n
        || original.y.len() != m
        || seconds <= 0.
        || !seconds.is_finite()
        || execution::cancelled()
        || session.has_basis()
    {
        return None;
    }
    // A vertex has at most m structural variables away from both
    // bounds. Only pay for a second barrier solve far above that rank.
    if !original.primal_objective.is_finite() || x.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let count = interior(p, x);
    if count <= 4 * m {
        return None;
    }
    // Resolve ties deterministically. The perturbation is deliberately
    // larger than barrier tolerances. A change in the original objective
    // rejects the point before it can seed an expensive push.
    let mut seed = 36_703_284_718_926_637_u64;
    let cost: Vec<_> = p
        .cost
        .iter()
        .map(|&c| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let signed = (seed >> 11) as f64 * 2f64.powi(-52) - 1.;
            c + 1e-2 * signed
        })
        .collect();
    // Reserve at least 40% for the original point if the trial fails.
    let end = start.checked_add(Duration::try_from_secs_f64(seconds * 0.6).ok()?)?;
    let budget = (seconds * 0.2 - start.elapsed().as_secs_f64()).max(0.);
    if budget == 0. {
        return None;
    }
    let solver = BoxedIpmSolver::new(
        IPMSettings {
            time_limit_secs: budget,
            tolerance: 1e-11,
            max_iterations: 100,
            ..Default::default()
        }
        .for_crossover(p),
    );
    let aux = solver.solve_auxiliary_for_crossover(p, &cost, execution::token().as_deref())?;
    if aux.status != IPMStatus::Optimal || aux.x.len() != n || interior(p, &aux.x) >= count / 2 {
        return None;
    }
    // This screen is a work-saving heuristic. Only a fresh factorization
    // and original-objective primal/dual checks can publish a solution.
    let change: f64 = p
        .cost
        .iter()
        .zip(x)
        .zip(&aux.x)
        .map(|((&c, &a), &b)| c * (a - b))
        .sum();
    if !change.is_finite() || change.abs() > 1e-7 * original.primal_objective.abs().max(1.) {
        return None;
    }
    session.try_face_crossover(&aux.x, &original.y, &aux.y, prices(&aux), end)
}

/// A tightly regularized augmented solve can find a different active
/// set on degenerate LPs. Reserve it for small failed crossover trials.
fn alternate_point(p: &LpProblem, seconds: f64) -> Option<(Vec<f64>, Vec<f64>)> {
    if !(128..=4096).contains(&p.num_rows)
        || p.num_cols > 8192
        || p.a_matrix.nnz() > 200_000
        || execution::cancelled()
    {
        return None;
    }
    let solver = BoxedIpmSolver::new(IPMSettings {
        time_limit_secs: seconds,
        tolerance: 1e-11,
        max_iterations: 150,
        linear_system: xepa_ipm::LinearSystemType::AugmentedSystem,
        primal_regularization: 1e-13,
        ..Default::default()
    });
    let point = solver.solve_problem_for_crossover(p, execution::token().as_deref());
    matches!(point.status, IPMStatus::Optimal | IPMStatus::CrossoverReady)
        .then_some((point.x, point.y))
}

/// Recover a basic solution in the session's original objective and units.
/// Both candidate solves and cleanup share the remaining wall budget.
pub fn crossover_from_barrier(
    session: &mut LpSession,
    x: &[f64],
    original: &IPMResult,
    seconds: f64,
) -> (usize, SimplexResult) {
    let start = Instant::now();
    if let Some(r) = toward_vertex(session, x, original, start, seconds) {
        return r;
    }
    session.crossover_with_retry(
        x,
        &original.y,
        prices(original),
        (seconds - start.elapsed().as_secs_f64()).max(0.),
        alternate_point,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::{CscMatrix, Integrality, ObjSense};

    // Each independent row has 16 interchangeable suppliers. Give
    // different rows different demands so the auxiliary LP has to
    // identify their individual vertices, including fractional ones.
    fn suppliers(sense: ObjSense) -> LpProblem {
        supplier_rows(sense, 64)
    }

    fn supplier_rows(sense: ObjSense, m: usize) -> LpProblem {
        let n = m * 16;
        let rhs: Vec<_> = (0..m).map(|i| 0.5 + (i % 7) as f64).collect();
        let costs: Vec<_> = (0..n).map(|j| 1. + (j / 16) as f64 / 128.).collect();
        LpProblem {
            name: String::new(),
            num_rows: m,
            num_cols: n,
            a_matrix: CscMatrix {
                nrows: m,
                ncols: n,
                col_ptrs: (0..=n).collect(),
                row_indices: (0..n).map(|j| j / 16).collect(),
                values: vec![1.; n],
            },
            row_lower: rhs.clone(),
            row_upper: rhs,
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            cost: costs,
            sense,
            offset: -2.,
            integrality: vec![Integrality::Continuous; n],
            col_names: vec![],
            row_names: vec![],
        }
    }

    fn seed(p: &LpProblem) -> IPMResult {
        let ipm = BoxedIpmSolver::new(IPMSettings {
            tolerance: 1e-11,
            ..Default::default()
        });
        ipm.solve_problem_for_crossover(p, None)
    }

    #[test]
    fn alternate_seed_needs_original_basis_verification() {
        assert!(alternate_point(&suppliers(ObjSense::Minimize), 1.).is_none());
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let p = supplier_rows(sense, 128);
            let mut session = LpSession::new(p);
            let mut called = false;
            let (_, result) =
                session.crossover_with_retry(&[], &[], None, 10., |model, seconds| {
                    called = true;
                    Some(alternate_point(model, seconds).unwrap())
                });
            assert!(called && session.has_basis());
            assert_eq!(result.status, xepa_simplex::SimplexStatus::Optimal);
            assert!(
                xepa_simplex::session::check_solution(session.model(), &result.x, &result.y)
                    .unwrap()
                    .acceptable(1e-8)
            );
            assert_eq!(interior(session.model(), &result.x), 128);
        }
    }

    #[test]
    fn auxiliary_objective_never_replaces_original_prices_or_costs() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let p = suppliers(sense);
            let point = seed(&p);
            assert_eq!(point.status, IPMStatus::Optimal);
            let mut lp = LpSession::new(p.clone());
            let (_, r) = toward_vertex(&mut lp, &point.x, &point, Instant::now(), 10.).unwrap();
            assert!(lp.has_basis());
            assert_eq!(r.status, xepa_simplex::SimplexStatus::Optimal);
            assert_eq!(lp.model().cost, p.cost);
            assert!(
                xepa_simplex::session::check_solution(&p, &r.x, &r.y)
                    .unwrap()
                    .acceptable(1e-8)
            );
            assert!((r.objective - point.primal_objective).abs() < 1e-6);
            for (i, &price) in r.y.iter().enumerate() {
                assert!((price - p.cost[16 * i]).abs() < 1e-9);
            }
            assert_eq!(interior(&p, &r.x), p.num_rows);
        }
    }

    #[test]
    fn interrupted_or_misaligned_hints_leave_the_session_cold() {
        let p = suppliers(ObjSense::Minimize);
        let mut point = seed(&p);
        let mut lp = LpSession::new(p.clone());
        let now = Instant::now();
        assert!(toward_vertex(&mut lp, &point.x, &point, now, 0.).is_none());
        assert!(
            lp.try_face_crossover(&point.x, &point.y, &[], None, now + Duration::from_secs(2))
                .is_none()
        );
        point.status = IPMStatus::NumericalError;
        assert!(toward_vertex(&mut lp, &point.x, &point, now, 10.).is_none());
        assert!(!lp.has_basis());
        assert_eq!(lp.model().cost, p.cost);
    }
}
