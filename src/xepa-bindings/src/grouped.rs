//! Shared cold LP path. The compressed solve only proposes a point.
//! The original matrix supplies both the certificate and any reusable basis.
use std::time::{Duration, Instant};
use xepa_core::{LpProblem, ObjSense, execution};
use xepa_ipm::{BoxedIpmSolver, IPMSettings, IPMStatus};
use xepa_simplex::quotient::{FoldPlan, Vertex};
use xepa_simplex::{
    SimplexConfig, SimplexResult, SimplexStatus,
    session::{LpSession, check_solution},
};

pub struct Point {
    pub x: Vec<f64>,
    pub prices: Vec<f64>,
    pub objective: f64,
    pub iterations: usize,
    lift: Option<(FoldPlan, Vertex)>,
}

pub fn eligible(p: &LpProblem) -> bool {
    p.sense == ObjSense::Minimize
        && p.num_rows >= 2048
        && p.num_cols >= 1024
        && p.a_matrix.nnz() <= 6_000_000
        && p.col_lower.iter().all(|x| x.is_finite())
        && !p.is_mip()
}

/// The optional seed runs on the same deadline as the CPU fallback.
/// Only request concentrated prices when an original basis is needed.
pub fn solve(
    p: &LpProblem,
    deadline: Instant,
    basis: bool,
    equilibrate: bool,
    seed: impl FnOnce(&LpProblem, bool, Instant) -> Option<(Vec<f64>, Vec<f64>, usize)>,
) -> Option<Point> {
    let now = Instant::now();
    let left = deadline.checked_duration_since(now)?.as_secs_f64();
    let limit = now + Duration::from_secs_f64((left * 0.80).min(25.));
    if execution::cancelled() || !eligible(p) {
        return None;
    }
    let mut vertex = None;
    let (x, prices, objective, iterations, plan) =
        xepa_simplex::quotient::with_partition(p, limit, basis, |q, _| {
            let (r, c) = (q.num_rows, q.num_cols);
            let barrier = r >= 8 * c || (c > 2 * r && r >= 512) || (c > 8000 && r > 4000);
            if let Some(v) = seed(&q, barrier, limit) {
                return Some(v);
            }
            if execution::cancelled() || Instant::now() >= limit {
                return None;
            }
            if !barrier {
                let mut session = LpSession::new(q);
                let v = session.solve(SimplexConfig {
                    equilibrate,
                    time_limit: limit.checked_duration_since(Instant::now())?.as_secs_f64(),
                    use_perturbation: false,
                    ..Default::default()
                });
                if v.status != SimplexStatus::Optimal {
                    return None;
                }
                if basis && let Some((columns, rows)) = session.export_basis() {
                    vertex = Some(Vertex {
                        x: v.x.clone(),
                        prices: vec![],
                        iterations: v.iterations,
                        columns,
                        rows,
                    });
                }
                return Some((v.x, v.y, v.iterations));
            }
            // Dense coupled columns or very tall reduced systems
            // favor barrier. Solve tightly before lifting prices.
            let run = |lp: &LpProblem| {
                let seconds = limit
                    .saturating_duration_since(Instant::now())
                    .as_secs_f64();
                if seconds == 0. || execution::cancelled() {
                    return None;
                }
                let solver = BoxedIpmSolver::new(IPMSettings {
                    tolerance: if r > c { 1e-10 } else { 1e-12 },
                    time_limit_secs: seconds,
                    max_iterations: 160,
                    ..Default::default()
                });
                Some(solver.solve_problem(lp, execution::token().as_deref()))
            };
            // For tall systems with large RHS, changes of units
            // can reduce cancellation when lifting to original rows.
            // x' = x / scale, objective' = objective / scale. Prices
            // stay unchanged. Verify in original units downstream.
            let mut finish = |q: LpProblem, x: Vec<f64>, y: Vec<f64>, it: usize| {
                if basis
                    && let Some(mut v) = xepa_simplex::quotient::sparse_vertex(q, &x, &y, limit)
                {
                    let prices = std::mem::take(&mut v.prices);
                    let extra = v.iterations;
                    vertex = Some(v);
                    return (x, prices, it + extra);
                }
                (x, y, it)
            };
            let mut iterations = 0;
            if r >= 8 * c {
                let largest = q
                    .row_lower
                    .iter()
                    .chain(&q.row_upper)
                    .copied()
                    .filter(|v| v.is_finite())
                    .map(f64::abs)
                    .fold(0., f64::max);
                if largest > 1000. && Instant::now() < limit {
                    let scale = largest / 1000.;
                    let mut scaled = q.clone();
                    for v in scaled
                        .col_lower
                        .iter_mut()
                        .chain(&mut scaled.col_upper)
                        .chain(&mut scaled.row_lower)
                        .chain(&mut scaled.row_upper)
                    {
                        *v /= scale;
                    }
                    scaled.offset /= scale;
                    let mut result = run(&scaled)?;
                    iterations = result.iterations;
                    if result.status == IPMStatus::Optimal {
                        for x in &mut result.x {
                            *x *= scale;
                        }
                        return Some(finish(q, result.x, result.y, iterations));
                    }
                }
            }
            let v = run(&q)?;
            (v.status == IPMStatus::Optimal).then(|| finish(q, v.x, v.y, iterations + v.iterations))
        })?;
    (!execution::cancelled() && Instant::now() < deadline).then_some(Point {
        x,
        prices,
        objective,
        iterations,
        lift: plan.zip(vertex),
    })
}

impl Point {
    /// A basis of the quotient is never a basis of the original LP.
    pub fn crossover(
        &self,
        session: &mut LpSession,
        deadline: Instant,
        tolerance: f64,
    ) -> Option<(usize, SimplexResult)> {
        if let Some((plan, vertex)) = &self.lift
            && let Some(answer) =
                plan.try_lift(vertex, session, deadline, tolerance, self.objective)
        {
            return Some(answer);
        }
        let left = deadline
            .checked_duration_since(Instant::now())?
            .as_secs_f64();
        if execution::cancelled() || left <= 0. {
            return None;
        }
        let (count, mut result) = session.crossover(&self.x, &self.prices, left);
        if result.status != SimplexStatus::Optimal
            || !session.has_basis()
            || !result.objective.is_finite()
            || execution::cancelled()
            || Instant::now() >= deadline
        {
            return None;
        }
        let check = check_solution(session.model(), &result.x, &result.y)?;
        let margin = 1e-7 * check.objective.abs().max(1.);
        if !check.acceptable(tolerance)
            || check.primal > 1e-7
            || (result.objective - check.objective).abs() > margin
            || (self.objective - check.objective).abs() > margin
        {
            return None;
        }
        result.objective = check.objective;
        Some((count, result))
    }
}
