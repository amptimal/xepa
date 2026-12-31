//! A common reversible reduction feeds isolated lanes. Only the coordinator
//! may write files, and only after a lane validates in original coordinates.
use super::*;
use xepa_presolve::{PresolveResult, Presolver};
use xepa_simplex::session::{LpSession, check_solution};

enum Candidate {
    Basic(SimplexResult),
    Interior(Vec<f64>, f64),
}

struct Portfolio {
    original: LpProblem,
    reduced: Option<PresolveResult>,
    cli: Cli,
    start: Instant,
    budget: f64,
}

impl Portfolio {
    fn left(&self) -> Option<f64> {
        let left = self.budget - self.start.elapsed().as_secs_f64();
        (left > 0. && !execution::cancelled()).then_some(left)
    }

    fn model(&self) -> &LpProblem {
        self.reduced
            .as_ref()
            .map_or(&self.original, |ps| &ps.reduced)
    }

    fn simplex(&self, time_limit: f64) -> DualSimplexSolver {
        DualSimplexSolver::new(SimplexConfig {
            equilibrate: !self.cli.no_scaling,
            time_limit,
            use_presolve: false,
            ..Default::default()
        })
    }

    fn basic(&self, mut r: SimplexResult) -> Option<Candidate> {
        self.left()?;
        let p = &self.original;
        if r.status != SimplexStatus::Optimal {
            return None;
        }
        if let Some(ps) = &self.reduced
            && !self
                .simplex(self.budget)
                .recover_basis(p, ps, &mut r, self.start)
        {
            return None;
        }
        if r.basis.basic_vars.len() != p.num_rows
            || !verified_primal(p, &mut r)
            || !check_solution(p, &r.x, &r.y)?.acceptable(1e-6)
        {
            return None;
        }
        Some(Candidate::Basic(r))
    }

    fn finish(
        &self,
        x: Vec<f64>,
        y: &[f64],
        bounds: Option<&xepa_ipm::BoundMultipliers>,
    ) -> Option<Candidate> {
        self.left()?;
        if self.cli.crossover || self.reduced.is_some() {
            let mut lp = LpSession::new(self.model().clone());
            let (_, r) = lp.crossover_with_prices(&x, y, crossover_prices(bounds), self.left()?);
            return self.basic(r);
        }
        let check = check_solution(&self.original, &x, y)?;
        (check.acceptable(1e-6) && check.primal <= 1e-7)
            .then_some(Candidate::Interior(x, check.objective))
    }

    fn attempt(
        &self,
        lane: xepa_core::policy::LpLane,
        stop: &std::sync::atomic::AtomicBool,
    ) -> Option<(&'static str, Candidate)> {
        let remaining = self.left()?;
        let p = self.model();
        let cross = self.cli.crossover || self.reduced.is_some();
        let r = match lane {
            xepa_core::policy::LpLane::Barrier => {
                let mut cli = self.cli.clone();
                cli.crossover = cross;
                let r = solve_barrier(p, &cli, remaining, None);
                if !matches!(r.ipm.status, IPMStatus::Optimal | IPMStatus::CrossoverReady) {
                    return None;
                }
                (
                    if cross { "IPM+Crossover" } else { "IPM" },
                    self.finish(r.x, &r.ipm.y, r.ipm.bounds.as_ref())?,
                )
            }
            xepa_core::policy::LpLane::DualSimplex => {
                let solver = self.simplex(remaining);
                ("DualSimplex", self.basic(solver.solve_lp(p))?)
            }
            xepa_core::policy::LpLane::MetalHpr => {
                let deadline =
                    Instant::now() + Duration::from_secs_f64((remaining * 0.65).min(60.0));
                let seed = xepa_gpu::metal::batch_with_precision(
                    p,
                    &[xepa_gpu::metal::Task::Original],
                    None,
                    self.cli.metal_steps,
                    deadline,
                    1e-6,
                    xepa_gpu::metal::Precision::Adaptive,
                )
                .and_then(|mut v| v.pop())?;
                if seed.residual > 2e-3 {
                    return None;
                }
                let rem = self.left()?;
                let (x, y) = if seed.residual > 1e-6 && p.num_cols >= 1024 {
                    metal::active_face_sieve(
                        p,
                        &seed.x,
                        &seed.y,
                        1024,
                        rem * 0.5,
                        self.cli.verbose,
                        Some(stop),
                    )
                    .unwrap_or((seed.x, seed.y))
                } else {
                    (seed.x, seed.y)
                };
                (
                    if cross {
                        "MetalHPR+Crossover"
                    } else {
                        "MetalHPR"
                    },
                    self.finish(x, &y, None)?,
                )
            }
            xepa_core::policy::LpLane::CpuPdlp => {
                let r = PdlpSolver::new(PdlpConfig {
                    max_iterations: 1_000_000,
                    primal_tol: 1e-7,
                    dual_tol: 1e-7,
                    gap_tol: 1e-7,
                    time_limit: Duration::from_secs_f64(remaining),
                    ..Default::default()
                })
                .solve_with_cancel(p, stop);
                if r.status != PdlpStatus::Optimal {
                    return None;
                }
                (
                    if cross { "PDLP+Crossover" } else { "PDLP" },
                    self.finish(r.x, &r.y, None)?,
                )
            }
            xepa_core::policy::LpLane::PrimalSimplex => {
                let solver = xepa_simplex::PrimalSimplexSolver::new(SimplexConfig {
                    equilibrate: !self.cli.no_scaling,
                    time_limit: remaining,
                    use_presolve: false,
                    ..Default::default()
                });
                ("PrimalSimplex", self.basic(solver.solve_lp(p))?)
            }
        };
        self.left()?;
        Some(r)
    }
}

pub(super) fn race_lp_solvers(p: &LpProblem, cli: &Cli, budget: f64) -> Result<bool> {
    let start = Instant::now();
    let reduced = if cli.no_presolve || p.is_mip() {
        None
    } else {
        let deadline = start.checked_add(Duration::from_secs_f64(budget));
        let mut presolver = Presolver::default();
        presolver.enable_doubletons = false;
        let ps = presolver.presolve_for_crossover(p, deadline, cli.threads.unwrap_or(3) as usize);
        ps.filter(|ps| {
            !ps.infeasible
                && !ps.unbounded
                && !ps.postsolve_stack.is_empty()
                && ps.reduced.num_rows > 0
                && ps.reduced.num_cols > 0
        })
    };
    let portfolio = Portfolio {
        original: p.clone(),
        reduced,
        cli: cli.clone(),
        start,
        budget,
    };
    let plan = xepa_core::policy::LpMeshPolicy::plan(xepa_core::policy::LpFeatures {
        num_rows: portfolio.model().num_rows,
        num_cols: portfolio.model().num_cols,
        nnz: portfolio.model().a_matrix.nnz(),
        threads: cli.threads.unwrap_or(3) as usize,
        has_metal: xepa_gpu::metal::available(),
    });
    let winner = xepa_core::orchestrator::first_verified(plan.num_lanes, move |i, stop| {
        portfolio.attempt(plan.lanes[i], stop)
    });
    let Some((solver, r)) = winner else {
        return Ok(false);
    };
    println!("  Portfolio winner: {solver}");
    match r {
        Candidate::Basic(mut r) => {
            write_basis(cli, &r)?;
            write_solution(cli, &r.x)?;
            r.solve_time = start.elapsed();
            report_simplex(cli, &r);
        }
        Candidate::Interior(x, objective) => {
            write_solution(cli, &x)?;
            cli.finish(
                format_args!(
                    "status=Optimal obj={objective:.15e} time={:.6} solver={solver}",
                    start.elapsed().as_secs_f64()
                ),
                true,
                false,
            );
        }
    }
    Ok(true)
}
