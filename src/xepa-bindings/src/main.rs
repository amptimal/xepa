//! Xepa Solve — CLI solver for LP/MIP problems.
//!
//! Usage: xepa-solve [OPTIONS] <problem.mps[.gz]>

mod metal;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;

use xepa_core::execution;
use xepa_core::lp::{Integrality, LpProblem};
use xepa_core::mps;
use xepa_gpu::pdlp::{PdlpConfig, PdlpSolver, PdlpStatus};
use xepa_ipm::{BoxedIpmSolver, IPMSettings, IPMStatus};
use xepa_mip::{MipConfig, MipResult, MipSolver, MipStatus};
use xepa_simplex::solve::{DualSimplexSolver, SimplexConfig, SimplexResult, SimplexStatus};

#[derive(Parser, Clone)]
#[command(name = "xepa-solve", version, about = "Xepa optimization solver")]
struct Cli {
    /// Path to MPS or MPS.GZ file
    problem: PathBuf,

    /// CPU worker budget for numerical kernels, LP portfolios and MIP search.
    #[arg(long, value_parser=clap::value_parser!(u16).range(1..=256))]
    threads: Option<u16>,

    /// MIP subtree scheduling. Steal enables work-stealing and live mid-epoch sharing.
    #[arg(long,default_value="steal",value_parser=["ordered","adaptive","steal"])]
    mip_parallel: String,

    /// Algorithm: auto, ipm, pdlp, hpr, metal, simplex, both, mip, commitment
    #[arg(long, default_value = "auto")]
    algorithm: String,

    /// Launch a bounded Metal incumbent worker during native MIP search.
    #[arg(long)]
    metal: bool,

    /// Test up to N integer columns for certified root tightening on Metal.
    #[arg(long, default_value_t = 0)]
    metal_obbt: usize,

    /// Score up to N candidates on Metal before CPU strong branching.
    #[arg(long, default_value_t = 0)]
    metal_rank: usize,

    /// Maximum reflected PDHG steps before the CPU LP finish.
    #[arg(long, visible_alias = "hpr-steps", default_value_t = 8192)]
    metal_steps: usize,

    /// Original-space target for transfer to CPU, never a proof tolerance.
    #[arg(long, visible_alias = "hpr-tolerance", default_value_t = 0.0001)]
    metal_tolerance: f64,

    /// Adaptive promotes strict Metal LP requests (target below 1e-5) to float pairs.
    #[arg(long,default_value="adaptive",value_parser=["adaptive","single"])]
    metal_precision: String,

    /// CPU finish for --algorithm metal or hpr. Auto races with extra threads.
    #[arg(long,visible_alias="hpr-finish",default_value="auto",value_parser=["auto","warm","direct"])]
    metal_finish: String,

    /// Finish a continuous auto or ipm solve with a sparse simplex basis.
    #[arg(long)]
    crossover: bool,

    /// Maximum candidates per node for time-budgeted reliability branching.
    /// Pass zero to disable branching probes explicitly.
    #[arg(long)]
    strong_candidates: Option<usize>,

    /// Relative MIP optimality gap in fractional units (0.01 means one percent).
    #[arg(long, default_value_t = 1e-4)]
    mip_rel_gap: f64,

    /// Stop MIP search after this many nodes. By default only the time
    /// and optimality limits apply. Zero permits no search nodes.
    #[arg(long, alias = "mip-node-limit")]
    node_limit: Option<usize>,

    /// Try history-first strong probing below the MIP root.
    #[arg(long)]
    probe_history: bool,

    /// Discount dense cuts in crowded MIP separation rounds.
    #[arg(long)]
    sparse_cuts: bool,

    /// Time limit in seconds
    #[arg(long, default_value = "120")]
    time_limit: f64,

    /// Use checked integer propagation and bounded block optimization.
    #[arg(long, conflicts_with = "no_presolve")]
    structure: bool,

    /// Screen initially slack inequalities and restore violated rows.
    #[arg(long)]
    working_set: bool,

    /// Skip dynamic programming when measuring root reductions.
    #[arg(long)]
    no_blocks: bool,

    /// Write the primal vector to a new file in column order, one value per line.
    #[arg(long)]
    solution_file: Option<PathBuf>,

    /// Write a positional LP basis to a new file (requires simplex finish).
    #[arg(long)]
    basis_file: Option<PathBuf>,

    /// Disable presolve
    #[arg(long)]
    no_presolve: bool,

    /// Request presolve before exploratory LP routes, including sparse relaxations.
    #[arg(long, conflicts_with = "no_presolve")]
    full_presolve: bool,

    /// Disable equilibration on direct simplex and barrier LP solves
    #[arg(long)]
    no_scaling: bool,

    /// Disable cutting planes in MIP
    #[arg(long)]
    no_cuts: bool,

    /// Verbose output
    #[arg(short, long)]
    verbose: bool,

    /// How to handle integer variables in LP solvers (simplex/ipm/pdlp):
    /// relax = treat as continuous (LP relaxation),
    /// lock = fix to the first integer at the lower bound, or use the upper bound if unbounded below
    #[arg(long, default_value = "relax", value_parser = ["relax", "lock"])]
    integer_handling: String,
}

impl Cli {
    // Check both destinations before parsing, including on limit and no-point exits.
    // The writers still use create_new to guard against a concurrent creator.
    fn check_outputs(&self) -> Result<()> {
        let mut previous = None;
        for path in [&self.solution_file, &self.basis_file]
            .into_iter()
            .flatten()
        {
            match path.symlink_metadata() {
                Ok(_) => anyhow::bail!("output already exists: {}", path.display()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
            let absolute = std::path::absolute(path)?;
            let parent = absolute
                .parent()
                .context("missing output directory")?
                .canonicalize()?;
            let dest = parent.join(absolute.file_name().context("missing output name")?);
            anyhow::ensure!(
                previous.as_ref() != Some(&dest),
                "solution and basis need distinct paths"
            );
            previous = Some(dest);
        }
        Ok(())
    }

    // Only report a file after the writer has successfully flushed it.
    fn finish(&self, fields: std::fmt::Arguments<'_>, point: bool, basis: bool) {
        println!(
            "Final: {fields} point_file={} basis_file={}",
            point && self.solution_file.is_some(),
            basis && self.basis_file.is_some()
        );
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let result = cli.check_outputs().and_then(|()| {
        if let Some(n) = cli
            .threads
            .or_else(|| (cli.algorithm == "both").then_some(3))
        {
            execution::run(n as usize, || solve(cli))?
        } else {
            solve(cli)
        }
    });
    if result.is_err() {
        println!("Final: status=Error point_file=false basis_file=false");
    }
    result
}

fn solve(mut cli: Cli) -> Result<()> {
    anyhow::ensure!(
        cli.mip_rel_gap.is_finite() && cli.mip_rel_gap >= 0.,
        "MIP relative gap must be finite and nonnegative"
    );
    anyhow::ensure!(
        cli.time_limit.is_finite() && cli.time_limit >= 0. && cli.time_limit < 1e12,
        "invalid time limit"
    );
    let total_start = Instant::now();

    let deadline = total_start.checked_add(Duration::from_secs_f64(cli.time_limit));
    let report_timeout = |cli: &Cli| {
        cli.finish(
            format_args!("status=TimeLimit solver=Preprocessing"),
            false,
            false,
        );
        println!("[Preprocessing]\n  Status: TimeLimit\n  Iterations: 0");
        println!(
            "\nTotal wall time: {:.3}s",
            total_start.elapsed().as_secs_f64()
        );
    };
    // ---- Parse ----
    let parse_start = Instant::now();
    let parsed = match mps::parse_mps_file_until(&cli.problem, deadline) {
        Err(mps::MpsError::TimeLimit) => {
            report_timeout(&cli);
            return Ok(());
        }
        result => result.with_context(|| format!("Failed to parse {}", cli.problem.display()))?,
    };
    let mut problem = LpProblem::from_owned_mps(parsed);
    problem
        .validate()
        .map_err(anyhow::Error::msg)
        .context("Invalid MPS model")?;
    // CLI solution and basis files are positional. Release the MPS labels
    // before building solver workspaces, without changing library imports.
    problem.row_names = Vec::new();
    problem.col_names = Vec::new();
    let parse_time = parse_start.elapsed();

    println!("=== Xepa Solver ===");
    if let Some(revision) = option_env!("XEPA_RELEASE_REVISION") {
        println!("Revision: {revision}");
    }
    println!(
        "Problem: {} ({} vars, {} cons, {} nnz)",
        problem.name,
        problem.num_cols,
        problem.num_rows,
        problem.a_matrix.values.len()
    );
    let n_int = problem
        .integrality
        .iter()
        .filter(|i| !matches!(i, Integrality::Continuous))
        .count();
    let is_mip = n_int > 0;
    let seed_engine = metal::Engine::requested(&cli);
    let seeded_lp = seed_engine.is_some();
    let mut grouped_seed = false;
    if seeded_lp {
        anyhow::ensure!(
            !is_mip,
            "--algorithm metal and hpr require a continuous LP. Use --metal for MIP heuristics."
        );
        anyhow::ensure!(
            cli.metal_tolerance.is_finite() && cli.metal_tolerance > 0. && cli.metal_steps > 0,
            "invalid reflected PDHG transfer settings"
        );
        cli.crossover = true;
        cli.algorithm = "auto".into();
    }
    if cli.basis_file.is_some() {
        anyhow::ensure!(
            matches!(cli.algorithm.as_str(), "simplex" | "auto" | "ipm" | "both")
                && (!is_mip || (cli.algorithm == "simplex" && cli.integer_handling == "relax")),
            "--basis-file requires an LP basis-producing algorithm"
        );
        cli.crossover |= cli.algorithm != "simplex";
    }
    anyhow::ensure!(
        !cli.crossover || (!is_mip && matches!(cli.algorithm.as_str(), "ipm" | "auto" | "both")),
        "--crossover requires a continuous LP and --algorithm ipm, auto or both"
    );
    if is_mip {
        println!("  Integer variables: {}", n_int);
    }
    println!("  Parse time: {:.3}s", parse_time.as_secs_f64());

    // Keep the flow incidence intact before general LP presolve.
    if (cli.algorithm == "simplex" || (cli.algorithm == "auto" && !is_mip))
        && !cli.working_set
        && !cli.structure
        && !cli.no_presolve
        && (!is_mip || cli.integer_handling == "relax")
        && xepa_simplex::linked::candidate(&problem)
        && let Some(result) =
            xepa_simplex::session::LpSession::new(problem.clone()).try_linked(cli.time_limit * 0.25)
    {
        write_solution(&cli, &result.x)?;
        println!("  Linked flow basis");
        write_basis(&cli, &result)?;
        report_simplex(&cli, &result);
        println!(
            "\nTotal wall time: {:.3}s",
            total_start.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    if cli.algorithm == "auto"
        && !is_mip
        && !cli.structure
        && !cli.working_set
        && !cli.no_presolve
        && (!seeded_lp || cli.metal_finish == "auto")
        && let Some(end) = deadline
    {
        let point = xepa_bindings::grouped::solve(
            &problem,
            end,
            cli.crossover,
            !cli.no_scaling,
            |q, barrier, limit| {
                grouped_seed = seeded_lp;
                if barrier {
                    metal::grouped(q, &cli, limit, seed_engine?)
                } else {
                    None
                }
            },
        );
        if let Some(point) = point {
            let it = point.iterations;
            if cli.crossover {
                let mut session = xepa_simplex::session::LpSession::new(problem.clone());
                if let Some((count, mut finish)) = point.crossover(&mut session, end, 1e-6) {
                    finish.solve_time = total_start.elapsed();
                    write_solution(&cli, &finish.x)?;
                    println!("  Grouped LP iterations: {it}");
                    println!("  Crossover seed: {count} structural columns");
                    write_basis(&cli, &finish)?;
                    report_simplex(&cli, &finish);
                    return Ok(());
                }
            } else {
                write_solution(&cli, &point.x)?;
                let objective = point.objective;
                let seconds = total_start.elapsed().as_secs_f64();
                println!(
                    "[Grouped LP]\n  Status: Optimal\n  Objective: {objective:.6e}\n  Iterations: {it}"
                );
                cli.finish(
                    format_args!(
                        "status=Optimal obj={objective:.15e} time={seconds:.3} solver=GroupedLP"
                    ),
                    true,
                    false,
                );
                println!("\nTotal wall time: {seconds:.3}s");
                return Ok(());
            }
        }
    }
    if let Some(engine) = seed_engine
        && !grouped_seed
    {
        if let Some(mut r) = metal::attempt(&problem, &cli, total_start, engine) {
            r.solve_time = total_start.elapsed();
            write_solution(&cli, &r.x)?;
            println!(
                "  {} seed finished with a verified CPU basis",
                engine.label()
            );
            write_basis(&cli, &r)?;
            report_simplex(&cli, &r);
            return Ok(());
        }
        if total_start.elapsed().as_secs_f64() >= cli.time_limit {
            report_timeout(&cli);
            return Ok(());
        }
        println!(
            "  {} path unavailable or inconclusive, resuming CPU solve",
            engine.label()
        );
    }
    // A checked restricted solve can already supply the requested
    // basic solution. Preserve explicit engine and presolve choices.
    if cli.algorithm == "auto"
        && !is_mip
        && !cli.no_presolve
        && !cli.full_presolve
        && !cli.working_set
        && !cli.structure
        && !seeded_lp
        && xepa_simplex::session::LpSession::prefer_sifting(&problem)
    {
        let mut session = xepa_simplex::session::LpSession::new(problem.clone());
        let remaining = cli.time_limit - total_start.elapsed().as_secs_f64();
        let sift_cfg = SimplexConfig {
            equilibrate: !cli.no_scaling,
            time_limit: (remaining * 0.25).min(6.),
            ..Default::default()
        };
        let mut gpu_pricer = if problem.num_cols >= 32_768 && xepa_gpu::metal::available() {
            xepa_gpu::metal::MetalColumnPricer::new(&problem)
        } else {
            None
        };
        let sifted = if let Some(pricer) = gpu_pricer.as_mut() {
            session.try_sifting_with_pricer(sift_cfg, |lp, y, active, tol, entering| {
                pricer.price_inactive(lp, y, active, tol, entering)
            })
        } else {
            session.try_sifting(sift_cfg)
        };
        if let Some(result) = sifted {
            write_solution(&cli, &result.x)?;
            println!("  Column sifting verified on the original LP");
            write_basis(&cli, &result)?;
            report_simplex(&cli, &result);
            println!(
                "\nTotal wall time: {:.3}s",
                total_start.elapsed().as_secs_f64()
            );
            return Ok(());
        }
    }
    // A requested basis cannot come from an interior point. For auto
    // and barrier, require the same verified crossover as --crossover.
    if cli.crossover && cli.algorithm == "auto" {
        cli.algorithm = "ipm".to_owned();
    }
    // Leave a simplex reserve after the barrier trial. An unsuccessful
    // attempt supplies no status, basis or bound to the simplex fallback.
    if cli.algorithm == "auto"
        && !is_mip
        && !cli.structure
        && !cli.working_set
        && !cli.crossover
        && barrier_trial(&problem)
    {
        let share = 0.5;
        let budget = (cli.time_limit - total_start.elapsed().as_secs_f64()).max(0.) * share;
        if budget > 0. {
            if cli.threads.unwrap_or(1) >= 2 && problem.a_matrix.nnz() <= 4_000_000 {
                if race_lp_solvers(&problem, &cli, budget)? {
                    println!(
                        "\nTotal wall time: {:.3}s",
                        total_start.elapsed().as_secs_f64()
                    );
                    return Ok(());
                }
            } else {
                let result = run_ipm(&problem, &cli, budget);
                if result.ipm.status == IPMStatus::Optimal {
                    write_solution(&cli, &result.x)?;
                    report_ipm(&cli, &result);
                    println!(
                        "\nTotal wall time: {:.3}s",
                        total_start.elapsed().as_secs_f64()
                    );
                    return Ok(());
                }
                if cli.verbose {
                    println!(
                        "Barrier attempt ended with {:?}, retrying simplex",
                        result.ipm.status
                    );
                }
            }
        }
    }

    // ---- Presolve ----
    // Only an explicit continuous relaxation may discard integrality.
    // Doubleton-heavy LPs can shrink substantially before basis construction.
    let may_reduce = !cli.no_presolve
        && !cli.structure
        && !cli.working_set
        && matches!(cli.algorithm.as_str(), "simplex" | "auto")
        && (!is_mip || (cli.algorithm == "simplex" && cli.integer_handling == "relax"));
    if may_reduce
        && cli.basis_file.is_none()
        && problem.num_rows >= 1024
        && problem.a_matrix.values.len() <= 10 * problem.num_rows
    {
        let point = if problem.cost.iter().filter(|&&v| v != 0.).take(2).count() <= 1 {
            let end = Instant::now() + Duration::from_millis(25);
            xepa_presolve::box_optimum::continuous(&problem, deadline.map_or(end, |d| d.min(end)))
        } else {
            None
        };
        if let Some(x) = point {
            let cost = compute_lp_objective(&problem, &x);
            if cost.is_finite() {
                if is_mip {
                    println!(
                        "  Integer handling: relax (treating {n_int} integer vars as continuous)"
                    );
                }
                write_solution(&cli, &x)?;
                let elapsed = total_start.elapsed().as_secs_f64();
                println!("[Presolve]\n  Status: Optimal\n  Iterations: 0");
                cli.finish(
                    format_args!(
                        "status=Optimal obj={cost:.15e} time={elapsed:.3} solver=Presolve"
                    ),
                    true,
                    false,
                );
                println!("\nTotal wall time: {elapsed:.3}s");
                return Ok(());
            }
        }
    }
    // On tall, sparse LPs, processing every constraint can consume the
    // entire budget. Try a checked solve on a growing subset first.
    if may_reduce
        && !is_mip
        && cli.algorithm == "auto"
        && !cli.full_presolve
        && prefer_row_generation(&problem)
    {
        let budget = ((cli.time_limit - total_start.elapsed().as_secs_f64()) * 0.35).min(6.);
        if budget > 0. {
            let mut session = xepa_simplex::session::LpSession::new(problem.clone());
            let remaining = (cli.time_limit - total_start.elapsed().as_secs_f64()).max(0.);
            if let Some(result) = session.try_row_generation(SimplexConfig {
                equilibrate: !cli.no_scaling,
                time_limit: budget.min(remaining),
                verbose: cli.verbose,
                ..Default::default()
            }) {
                write_solution(&cli, &result.x)?;
                println!("  Row generation verified on the original LP");
                write_basis(&cli, &result)?;
                report_simplex(&cli, &result);
                println!(
                    "\nTotal wall time: {:.3}s",
                    total_start.elapsed().as_secs_f64()
                );
                return Ok(());
            }
        }
    }
    // Only the explicitly requested continuous relaxation may pass this
    // gate. A MIP solve must keep its original types through dispatch.
    let doubletons = may_reduce && is_mip && prefer_relaxation_presolve(&problem);
    let trial = may_reduce
        && is_mip
        && !doubletons
        && sparse_relaxation_trial(
            problem.num_rows,
            problem.num_cols,
            problem.a_matrix.values.len(),
        );
    let relax_sparse = doubletons || trial || (may_reduce && is_mip && cli.full_presolve);
    if relax_sparse {
        problem.integrality.fill(Integrality::Continuous);
    }
    let presolve_result = if (may_reduce && (!is_mip || relax_sparse))
        || (cli.crossover && cli.algorithm != "both" && !cli.no_presolve)
    {
        let ps_start = Instant::now();
        let mut presolver = xepa_presolve::Presolver::default();
        if cli.crossover {
            presolver.max_passes = 4;
            presolver.enable_doubletons = false;
        }
        let reduce = if cli.crossover {
            xepa_presolve::Presolver::presolve_for_crossover
        } else {
            xepa_presolve::Presolver::presolve_until_with_threads
        };
        let Some(mut result) = reduce(
            &presolver,
            &problem,
            deadline,
            cli.threads.unwrap_or(1) as usize,
        ) else {
            report_timeout(&cli);
            return Ok(());
        };
        if cli.crossover {
            result.sparsify_equalities(deadline);
        }
        if result.infeasible
            || result.unbounded
            || (cli.algorithm != "simplex"
                && (result.reduced.num_rows == 0 || result.reduced.num_cols == 0))
            || (result.postsolve_stack.is_empty() && result.stats.sparsified_nonzeros == 0)
        {
            None
        } else {
            let ps_time = ps_start.elapsed();
            println!(
                "  Presolve: {} vars, {} cons -> {} vars, {} cons ({:.3}s)",
                problem.num_cols,
                problem.num_rows,
                result.reduced.num_cols,
                result.reduced.num_rows,
                ps_time.as_secs_f64()
            );
            Some(result)
        }
    } else {
        None
    };
    let mut work_problem =
        std::borrow::Cow::Borrowed(presolve_result.as_ref().map_or(&problem, |ps| &ps.reduced));

    // ---- Determine algorithm ----
    let algo = cli.algorithm.as_str();
    let effective_algo = if algo == "auto" {
        if is_mip { "mip" } else { "simplex" }
    } else {
        algo
    };

    // ---- Handle integer variables for LP solvers ----
    if is_mip && matches!(effective_algo, "simplex" | "ipm" | "pdlp") {
        match cli.integer_handling.as_str() {
            "relax" => {
                println!(
                    "  Integer handling: relax (treating {} integer vars as continuous)",
                    n_int
                );
                // Simplex/IPM already ignore integrality — no action needed.
            }
            "lock" => {
                println!(
                    "  Integer handling: lock (fixing {} integer vars within bounds)",
                    n_int
                );
                let work_problem = work_problem.to_mut();
                for j in 0..work_problem.num_cols {
                    if matches!(
                        work_problem.integrality[j],
                        Integrality::Integer | Integrality::Binary
                    ) {
                        let lo = work_problem.col_lower[j];
                        let hi = work_problem.col_upper[j];
                        if lo.ceil() > hi.floor() {
                            println!("[Integer lock]\n  Status: Infeasible");
                            cli.finish(
                                format_args!("status=Infeasible solver=IntegerLock"),
                                false,
                                false,
                            );
                            return Ok(());
                        }
                        let locked = if lo.is_finite() {
                            lo.ceil()
                        } else if hi.is_finite() {
                            hi.floor()
                        } else {
                            0.0
                        };
                        work_problem.col_lower[j] = locked;
                        work_problem.col_upper[j] = locked;
                    }
                }
            }
            other => anyhow::bail!("Unknown integer handling: {other}"),
        }
    }

    // ---- Solve ----
    println!("\n--- Solving with: {} ---", effective_algo);

    cli.time_limit = (cli.time_limit - total_start.elapsed().as_secs_f64()).max(0.);
    match effective_algo {
        "ipm" if cli.crossover => {
            let started = Instant::now();
            // Cross over in reduced coordinates and refactor in original units.
            let mut result = solve_barrier(&work_problem, &cli, cli.time_limit * 0.75, None);
            let x = if result.x.is_empty() {
                &result.ipm.x
            } else {
                &result.x
            };
            if x.len() != work_problem.num_cols || result.ipm.y.len() != work_problem.num_rows {
                if result.ipm.status == IPMStatus::Optimal {
                    result.ipm.status = IPMStatus::NumericalError;
                }
                report_ipm(&cli, &result);
            } else if started.elapsed().as_secs_f64() >= cli.time_limit {
                report_timeout(&cli);
            } else {
                let rows = work_problem.num_rows;
                // An unreduced model can move directly into the session.
                // Retain the input only when a reduced basis needs lifting.
                let (model, recovery) = match (work_problem, presolve_result.as_ref()) {
                    (std::borrow::Cow::Borrowed(_), None) => (problem, None),
                    (work, ps) => (work.into_owned(), ps.map(|ps| (problem, ps))),
                };
                let mut lp = xepa_simplex::session::LpSession::new(model);
                let left = cli.time_limit - started.elapsed().as_secs_f64();
                if left <= 0. {
                    report_timeout(&cli);
                    return Ok(());
                }
                let (count, mut finish) =
                    xepa_bindings::crossover_from_barrier(&mut lp, x, &result.ipm, left);
                println!("  Crossover seed: {count} structural columns");
                if finish.status == SimplexStatus::Optimal && !lp.has_basis() && rows > 0 {
                    finish.status = SimplexStatus::NumericalError;
                }
                drop(lp);
                if let Some((problem, ps)) = recovery {
                    let solver = DualSimplexSolver::new(SimplexConfig {
                        equilibrate: !cli.no_scaling,
                        time_limit: cli.time_limit,
                        ..Default::default()
                    });
                    if !solver.recover_basis(&problem, ps, &mut finish, started) {
                        let spent = finish.iterations;
                        let end = started.checked_add(Duration::from_secs_f64(cli.time_limit));
                        let recross = end.and_then(|end| {
                            if Instant::now() >= end || xepa_core::execution::cancelled() {
                                return None;
                            }
                            let lifted = ps.postsolve(x);
                            let mut prices = vec![0.; problem.num_rows];
                            for (&row, &y) in ps.row_mapping.iter().zip(&result.ipm.y) {
                                prices[row] = y;
                            }
                            for step in ps.postsolve_stack.iter().rev() {
                                step.restore_row_price(&mut prices, problem.sense)?;
                            }
                            ps.restore_singleton_prices(&problem, &lifted, &mut prices);
                            let mut original =
                                xepa_simplex::session::LpSession::new(problem.clone());
                            let (_, r) = original.try_crossover(&lifted, &prices, end)?;
                            (r.status == SimplexStatus::Optimal && original.has_basis())
                                .then_some(r)
                        });
                        if let Some(repaired) = recross {
                            finish = repaired;
                            println!("  Recovered original basis from lifted barrier point");
                        } else {
                            cli.time_limit =
                                (cli.time_limit - started.elapsed().as_secs_f64()).max(0.);
                            finish = run_simplex(&problem, &cli);
                            println!("  Retried original LP");
                        }
                        finish.iterations += spent;
                    }
                }
                if finish.status == SimplexStatus::Optimal {
                    write_solution(&cli, &finish.x)?;
                }
                finish.solve_time = started.elapsed();
                write_basis(&cli, &finish)?;
                report_simplex(&cli, &finish);
            }
        }
        "ipm" => {
            let result = run_ipm(&work_problem, &cli, cli.time_limit);
            if result.ipm.status == IPMStatus::Optimal {
                write_solution(&cli, &result.x)?;
            }
            report_ipm(&cli, &result);
        }
        "pdlp" => {
            let result = run_pdlp(&work_problem, &cli);
            if result.status == PdlpStatus::Optimal {
                write_solution(&cli, &result.x)?;
            }
            report_pdlp(&cli, &result);
        }
        "simplex" => {
            let started = Instant::now();
            let original_limit = cli.time_limit;
            if original_limit == 0. {
                report_timeout(&cli);
                return Ok(());
            }
            // A timeout on a productive reduced solve cannot justify a
            // cold restart. Keep the remaining budget for that solve. On
            // early failures, confirm on the input with whatever remains.
            let mut result = run_simplex(&work_problem, &cli);
            if let Some(ps) = &presolve_result {
                if result.status == SimplexStatus::Optimal {
                    // The reduced basis indexes a different matrix. Recover
                    // all statuses and prices before exposing the primal,
                    // even if the caller did not request a basis file.
                    let solver = DualSimplexSolver::new(SimplexConfig {
                        equilibrate: !cli.no_scaling,
                        time_limit: original_limit,
                        verbose: cli.verbose,
                        ..Default::default()
                    });
                    if !solver.recover_basis(&problem, ps, &mut result, started)
                        || !verified_primal(&problem, &mut result)
                    {
                        result.status = if started.elapsed().as_secs_f64() >= original_limit {
                            SimplexStatus::TimeLimit
                        } else {
                            SimplexStatus::NumericalError
                        };
                    }
                }
                if result.status != SimplexStatus::Optimal
                    && started.elapsed().as_secs_f64() < original_limit
                {
                    cli.time_limit = (original_limit - started.elapsed().as_secs_f64()).max(0.);
                    let iters = result.iterations;
                    result = run_simplex(&problem, &cli);
                    result.iterations += iters;
                    println!("  Retried original LP");
                }
            }
            result.solve_time = started.elapsed();
            if result.status == SimplexStatus::Optimal {
                println!("  Objective (original): {:.15e}", result.objective);
            }
            if result.status == SimplexStatus::Optimal {
                write_solution(&cli, &result.x)?;
            }
            if cli.verbose {
                println!("Timing {:?}", result.timing);
            }
            write_basis(&cli, &result)?;
            report_simplex(&cli, &result);
        }
        "commitment" => {
            anyhow::ensure!(
                !cli.no_presolve && !cli.no_blocks,
                "commitment recovery requires structural presolve"
            );
            let budget = Duration::from_secs_f64(cli.time_limit);
            #[cfg(feature = "uc")]
            let candidate = xepa_uc::commitment_start(&work_problem, budget);
            #[cfg(not(feature = "uc"))]
            let candidate: Option<(Vec<f64>, usize)> = {
                let _ = budget;
                None
            };
            if let Some((x, iterations)) = candidate {
                let obj = compute_lp_objective(&work_problem, &x);
                write_solution(&cli, &x)?;
                let elapsed = total_start.elapsed().as_secs_f64();
                cli.finish(format_args!("status=Feasible obj={obj:.15e} time={elapsed:.3} solver=Commitment iterations={iterations}"), true, false);
            } else {
                let status = if deadline.is_some_and(|t| Instant::now() >= t) {
                    "TimeLimit"
                } else {
                    "Unresolved"
                };
                cli.finish(
                    format_args!("status={status} solver=Commitment"),
                    false,
                    false,
                );
            }
        }
        "mip" | "both" if is_mip || effective_algo == "mip" => {
            let result = run_mip(&work_problem, &cli);
            if let Some(sol) = &result.solution {
                write_solution(&cli, &sol.x)?;
            }
            report_mip(&cli, &result, work_problem.sense);
        }
        "both" => {
            if !race_lp_solvers(&work_problem, &cli, cli.time_limit)? {
                let status = if deadline.is_some_and(|t| Instant::now() >= t) {
                    "TimeLimit"
                } else {
                    "Unresolved"
                };
                cli.finish(
                    format_args!("status={status} solver=Portfolio"),
                    false,
                    false,
                );
            }
        }
        _ => {
            anyhow::bail!(
                "Unknown algorithm: {}. Use: auto, ipm, pdlp, hpr, metal, simplex, both, mip, commitment",
                algo
            );
        }
    }

    println!(
        "\nTotal wall time: {:.3}s",
        total_start.elapsed().as_secs_f64()
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// MIP solving
// ---------------------------------------------------------------------------

/// Positional statuses follow the native row-dual convention. The row
/// variable is A x, whereas the internal simplex slack is -A x.
/// Avoid names (not necessarily unique or even present in an MPS file).
fn write_basis(cli: &Cli, result: &SimplexResult) -> Result<()> {
    use std::io::Write;
    use xepa_simplex::VarStatus::*;
    let Some(path) = &cli.basis_file else {
        return Ok(());
    };
    if result.status != SimplexStatus::Optimal {
        return Ok(());
    }
    let (n, m) = (result.x.len(), result.y.len());
    let b = &result.basis;
    anyhow::ensure!(
        b.var_status.len() == n + m
            && b.basic_vars.len() == m
            && b.var_status.iter().filter(|&&v| v == Basic).count() == m,
        "invalid LP basis dimensions"
    );
    let mut out = std::io::BufWriter::new(std::fs::File::create_new(path)?);
    writeln!(out, "XEPA_BASIS_V1 {n} {m}")?;
    for (j, &s) in b.var_status.iter().enumerate() {
        let code = match s {
            Basic => 1,
            Fixed => 0,
            FreeNonbasic => 3,
            AtLower => {
                if j < n {
                    0
                } else {
                    2
                }
            }
            AtUpper => {
                if j < n {
                    2
                } else {
                    0
                }
            }
        };
        out.write_all(&[code])?;
    }
    out.flush()?;
    Ok(())
}

fn write_solution(cli: &Cli, x: &[f64]) -> Result<()> {
    use std::io::Write;
    if let Some(path) = &cli.solution_file {
        let mut f = std::io::BufWriter::new(
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)?,
        );
        for v in x {
            writeln!(f, "{v:.17e}")?;
        }
        f.flush()?;
    }
    Ok(())
}

fn run_mip(problem: &LpProblem, cli: &Cli) -> MipResult {
    let start = Instant::now();
    let total_budget = Duration::from_secs_f64(cli.time_limit);
    let rem = total_budget.saturating_sub(start.elapsed());
    let mut res = run_mip_direct(problem, cli, rem);
    res.stats.time_elapsed = start.elapsed();
    res
}

fn mip_config(cli: &Cli, budget: Duration) -> MipConfig {
    MipConfig {
        node_limit: cli.node_limit.unwrap_or(usize::MAX),
        threads: cli.threads.unwrap_or(1) as usize,
        parallel_mode: match cli.mip_parallel.as_str() {
            "steal" => xepa_mip::ParallelMode::Steal,
            "adaptive" => xepa_mip::ParallelMode::Adaptive,
            _ => xepa_mip::ParallelMode::Ordered,
        },
        time_limit: budget,
        gap_tolerance: cli.mip_rel_gap,
        cuts_enabled: !cli.no_cuts,
        sparse_cuts: cli.sparse_cuts,
        metal: cli.metal,
        metal_obbt: cli.metal_obbt,
        metal_rank: cli.metal_rank,
        probe_history: cli.probe_history,
        strong_candidates: cli
            .strong_candidates
            .unwrap_or(MipConfig::default().strong_candidates),
        ..MipConfig::default()
    }
}

fn run_mip_direct(problem: &LpProblem, cli: &Cli, budget: Duration) -> MipResult {
    let config = mip_config(cli, budget);
    if cli.structure {
        #[cfg(feature = "uc")]
        let (result, stats) = if !cli.no_blocks {
            let mut plugin = xepa_uc::UcPlugin::new();
            xepa_mip::structure::solve(problem, config, Some(&mut plugin), None)
        } else {
            xepa_mip::structure::solve(problem, config, None, None)
        };
        #[cfg(not(feature = "uc"))]
        let (result, stats) = xepa_mip::structure::solve(problem, config, None, None);
        println!("  Structure {stats:?}");
        return result;
    }
    let mut solver = MipSolver::with_config(problem.clone(), config);
    if cli.no_presolve {
        solver.solve_without_presolve()
    } else {
        solver.solve()
    }
}

fn report_mip(cli: &Cli, result: &MipResult, sense: xepa_core::ObjSense) {
    if result.stats.commitment_cuts > 0 {
        println!("  Commitment cuts: {}", result.stats.commitment_cuts);
    }
    if result.stats.pattern_cuts > 0 {
        println!("  Pattern cuts: {}", result.stats.pattern_cuts);
    }
    if result.stats.benders.blocks > 0 {
        println!("  Benders {:?}", result.stats.benders);
    }
    let bound = if sense == xepa_core::ObjSense::Maximize {
        result.upper_bound
    } else {
        result.lower_bound
    };
    println!("  Branch probes: {}", result.stats.branch_probes);
    println!("  Tree GMI proposals: {}", result.stats.tree_gmi);
    println!("  Cut ray proofs: {}", result.stats.cut_ray_proofs);
    println!("  Probe reductions: {}", result.stats.probe_reductions);
    println!(
        "  Presolve passes: {} / tightened: {} / interrupted: {} / terminal verified: {} / retries: {}",
        result.stats.presolve_passes,
        result.stats.presolve_tightenings,
        result.stats.presolve_interrupted,
        result.stats.presolve_terminal_verified,
        result.stats.presolve_retries
    );
    println!(
        "  Inherited reductions: {}",
        result.stats.inherited_reductions
    );
    println!("  Portfolio LPs: {}", result.stats.portfolio_lps);
    println!(
        "  Root probes: {} / tightened columns: {} / implications: {}",
        result.stats.root_probes, result.stats.root_tightenings, result.stats.root_implications
    );
    println!(
        "  Aggregate MIR candidates: {} / implied chords: {}",
        result.stats.row_mir_candidates, result.stats.chord_candidates
    );
    if result.stats.restart_relaxed_rows > 0 {
        println!(
            "  Restart rows relaxed: {}",
            result.stats.restart_relaxed_rows
        );
    }
    if result.stats.root_columns_removed > 0 {
        println!(
            "  Restart columns removed: {}",
            result.stats.root_columns_removed
        );
    }
    println!(
        "  Domain deductions: {} / learned clauses: {} / symmetry generators: {} / tree cut rounds: {}",
        result.stats.domain_deductions,
        result.stats.learned_clauses,
        result.stats.symmetry_generators,
        result.stats.tree_cut_rounds
    );
    println!("  Learning: {:?}", result.stats.learning);
    if result.stats.parallel_batches > 0 {
        println!(
            "  Subtree pivots: {} / stolen nodes: {} / incumbent receives: {} / proof receives: {}",
            result.stats.subtree_pivots,
            result.stats.stolen_nodes,
            result.stats.incumbent_receives,
            result.stats.proof_receives
        );
        println!(
            "  Parallel node LPs: {} in {} batches",
            result.stats.parallel_nodes, result.stats.parallel_batches
        );
    }
    if result.stats.parallel_batches > 0 || result.stats.neighborhood_nodes > 0 {
        println!(
            "  Subtree nodes: {} / neighborhood nodes: {} / improvements: {}",
            result.stats.subtree_nodes,
            result.stats.neighborhood_nodes,
            result.stats.neighborhood_improvements
        );
    }
    println!("  Status: {:?}", result.status);

    if let Some(ref sol) = result.solution {
        println!("  Objective: {:.6e}", sol.objective);
    } else {
        println!("  Objective: N/A (no feasible solution found)");
    }

    println!("  Best bound: {:.6e}", bound);
    if result.gap.is_finite() {
        println!("  Gap: {:.4}%", result.gap * 100.0);
    } else {
        println!("  Gap: inf");
    }
    println!("  Nodes explored: {}", result.stats.nodes_explored);
    println!("  LP solves: {}", result.stats.lp_solves);
    println!(
        "  Initial node LP: {:.6}s",
        result.stats.initial_lp_time.as_secs_f64()
    );
    if let Some((before, after)) = result.stats.root_relaxation {
        println!(
            "  Root separation (min): {before:.12e} -> {after:.12e} in {:.6}s, projected covers: {}",
            result.stats.root_separation_time.as_secs_f64(),
            result.stats.projected_covers
        );
    }
    println!("  Cuts added: {}", result.stats.cuts_added);
    println!(
        "  Sparse MIR trials: {} / separated: {} / seconds: {:.6}",
        result.stats.sparse_trials,
        result.stats.sparse_separated,
        result.stats.sparse_time.as_secs_f64()
    );
    println!(
        "  Cut LP pivots: {} / refactors: {} / factor seconds: {:.6} / repair seconds: {:.6} / priced rows: {} / relative gain sum: {:.6}",
        result.stats.cut_lp_pivots,
        result.stats.cut_lp_refactors,
        result.stats.cut_lp_factor.as_secs_f64(),
        result.stats.cut_lp_time.as_secs_f64(),
        result.stats.priced_cuts,
        result.stats.cut_gain
    );
    println!(
        "  Candidates: {} / parked at root: {}",
        result.stats.cut_candidates, result.stats.root_retired
    );
    println!(
        "  Heuristic solutions: {}",
        result.stats.heuristic_solutions
    );
    println!(
        "  Nodes pruned: {} (bound) + {} (conflict)",
        result.stats.nodes_pruned, result.stats.nodes_pruned_conflict
    );
    println!("  Time: {:.3}s", result.stats.time_elapsed.as_secs_f64());

    // Emit Final: line for benchmark runner parsing
    let status_str = match result.status {
        MipStatus::Optimal => "Optimal",
        MipStatus::Feasible => "Feasible",
        MipStatus::Infeasible => "Infeasible",
        MipStatus::TimeLimit => "TimeLimit",
        MipStatus::NodeLimit => "NodeLimit",
        MipStatus::NotStarted => "NotStarted",
        MipStatus::Unresolved => "Unresolved",
        MipStatus::Unbounded => "Unbounded",
    };
    let obj_val = result
        .solution
        .as_ref()
        .map(|s| s.objective)
        .unwrap_or(f64::INFINITY);
    let time_val = result.stats.time_elapsed.as_secs_f64();
    cli.finish(
        format_args!(
            "status={} obj={:.15e} time={:.3} solver=MIP gap={:.6e} nodes={} bound={:.15e}",
            status_str, obj_val, time_val, result.gap, result.stats.nodes_explored, bound
        ),
        result.solution.is_some(),
        false,
    );
}

// ---------------------------------------------------------------------------
// LP solving helpers
// ---------------------------------------------------------------------------

/// Result from the IPM solver including standard-form conversion info.
struct IpmSolveResult {
    /// The raw IPM result (in standard-form space).
    ipm: xepa_ipm::IPMResult,
    /// Original-space objective value (corrected for shift offset and negation).
    original_objective: f64,
    x: Vec<f64>,
}

// Limit the extra sparse passes to moderate, fairly balanced matrices.
// On extremely wide LPs the extra scan can cost more than the solve.
fn sparse_relaxation_trial(m: usize, n: usize, nnz: usize) -> bool {
    m >= 1024 && n >= 1024 && n <= 4 * m && m <= 12 * n && nnz <= 12 * m.max(n) && nnz <= 2_000_000
}

fn prefer_relaxation_presolve(p: &LpProblem) -> bool {
    if p.num_rows < 1024 || p.a_matrix.values.len() > 6 * p.num_rows {
        return false;
    }
    let mut degree = vec![0u8; p.num_rows];
    for &i in &p.a_matrix.row_indices {
        degree[i] = degree[i].saturating_add(1);
    }
    (0..p.num_rows)
        .filter(|&i| degree[i] == 2 && p.row_lower[i] == p.row_upper[i])
        .count()
        >= p.num_rows / 4
}

fn prefer_row_generation(p: &LpProblem) -> bool {
    let m = p.num_rows;
    if m < 100_000
        || m < 2 * p.num_cols
        || p.a_matrix.values.len() > 8 * m
        || p.cost.iter().filter(|&&v| v != 0.).take(2).count() > 1
    {
        return false;
    }
    // Keep a substantial equality block but leave enough inequalities
    // for a smaller initial basis. Pure feasibility is also eligible.
    let eq = p
        .row_lower
        .iter()
        .zip(&p.row_upper)
        .filter(|(l, u)| l == u)
        .count();
    eq >= m / 100 && eq <= m / 3
}

/// Use a barrier trial for large systems when the projected normal
/// equations are sparse enough to assemble, or use the augmented system
/// for tall matrices. Leave time for a basic solution if the trial stalls.
fn barrier_trial(p: &LpProblem) -> bool {
    let (m, n) = (p.num_rows, p.num_cols);
    if m < 512 || p.a_matrix.nnz() == 0 {
        return false;
    }
    if m >= 2 * n {
        return true;
    }
    let mut pairs = 0_u64;
    let budget = 64 * p.a_matrix.nnz() as u64;
    for span in p.a_matrix.col_ptrs.windows(2) {
        let degree = (span[1] - span[0]) as u64;
        pairs = pairs.saturating_add(degree.saturating_mul(degree + 1) / 2);
        if pairs > budget {
            return false;
        }
    }
    true
}

fn run_ipm(problem: &LpProblem, cli: &Cli, budget: f64) -> IpmSolveResult {
    let start = Instant::now();
    let mut result = try_presolved_ipm(problem, cli, start, budget).unwrap_or_else(|| {
        let remaining = (budget - start.elapsed().as_secs_f64()).max(0.);
        solve_barrier(problem, cli, remaining, None)
    });
    result.ipm.solve_time_secs = start.elapsed().as_secs_f64();
    result
}

fn try_presolved_ipm(
    problem: &LpProblem,
    cli: &Cli,
    start: Instant,
    budget: f64,
) -> Option<IpmSolveResult> {
    if cli.no_presolve
        || cli.structure
        || cli.working_set
        || problem.sense != xepa_core::ObjSense::Minimize
        || problem.num_rows < 8192
        || problem.a_matrix.values.len() > 16 * problem.num_rows
        || budget <= 0.
    {
        return None;
    }

    // Treat the model as continuous before any reductions. Avoid equality
    // substitutions that can introduce dense columns into the KKT system.
    let mut relaxed = std::borrow::Cow::Borrowed(problem);
    if problem
        .integrality
        .iter()
        .any(|&v| v != Integrality::Continuous)
    {
        if cli.integer_handling != "relax" {
            return None;
        }
        relaxed.to_mut().integrality.fill(Integrality::Continuous);
    }
    let presolver = xepa_presolve::Presolver {
        max_passes: 4,
        enable_doubletons: false,
        ..Default::default()
    };
    let deadline = start.checked_add(Duration::from_secs_f64(budget * 0.15));
    let ps = presolver.presolve_until(&relaxed, deadline)?;
    let q = &ps.reduced;
    // Require a meaningful reduction. Confirm terminal statuses on the original LP.
    if ps.infeasible
        || ps.unbounded
        || q.num_rows == 0
        || q.num_cols == 0
        || q.a_matrix.values.len() > problem.a_matrix.values.len()
        || q.num_rows > problem.num_rows * 9 / 10
    {
        return None;
    }
    if cli.verbose {
        println!(
            "  IPM presolve: {} vars, {} cons, {} nnz ({:.3}s)",
            q.num_cols,
            q.num_rows,
            q.a_matrix.values.len(),
            start.elapsed().as_secs_f64()
        );
    }
    let remaining = (budget - start.elapsed().as_secs_f64()).max(0.);
    let candidate = solve_barrier(q, cli, remaining, Some((problem, &ps)));
    if matches!(
        candidate.ipm.status,
        IPMStatus::Optimal | IPMStatus::TimeLimit
    ) {
        return Some(candidate);
    }
    if cli.verbose {
        println!("  Retrying IPM on the original model");
    }
    None
}

fn crossover_prices(bounds: Option<&xepa_ipm::BoundMultipliers>) -> Option<(&[f64], &[f64])> {
    let b = bounds?;
    (std::env::var("XEPA_CROSSOVER_PRICES").as_deref() != Ok("0")).then_some((&b.lower, &b.upper))
}

fn solve_barrier(
    problem: &LpProblem,
    cli: &Cli,
    budget: f64,
    postsolve: Option<(&LpProblem, &xepa_presolve::PresolveResult)>,
) -> IpmSolveResult {
    let start = Instant::now();
    let settings = IPMSettings {
        equilibrate: !cli.no_scaling,
        max_iterations: 200,
        tolerance: if cli.crossover {
            1e-11
        } else {
            IPMSettings::default().tolerance
        },
        verbose: cli.verbose,
        time_limit_secs: (budget - start.elapsed().as_secs_f64()).max(0.),
        ..Default::default()
    };
    let solver = BoxedIpmSolver::new(if cli.crossover {
        settings.for_crossover(problem)
    } else {
        settings
    });
    let mut ipm = if cli.crossover {
        solver.solve_problem_for_crossover(problem, execution::token().as_deref())
    } else {
        solver.solve_problem(problem, execution::token().as_deref())
    };
    let mut obj = ipm.primal_objective;
    let mut x = Vec::new();
    if cli.crossover && ipm.status == IPMStatus::CrossoverReady {
        x = std::mem::take(&mut ipm.x);
    } else if ipm.status == IPMStatus::Optimal {
        x = std::mem::take(&mut ipm.x);
        let dual = ipm.dual_objective;
        let problem = if let Some((original, ps)) = postsolve {
            x = ps.postsolve(&x);
            original
        } else {
            problem
        };
        let activity = problem.a_matrix.checked_activity(&x);
        let feasible = activity
            .iter()
            .chain(&x)
            .zip(problem.row_lower.iter().chain(&problem.col_lower))
            .zip(problem.row_upper.iter().chain(&problem.col_upper))
            .all(|((&v, &l), &u)| v.is_finite() && v >= l - 1e-7 && v <= u + 1e-7);
        let cost = compute_lp_objective(problem, &x);
        if feasible
            && cost.is_finite()
            && (cost - obj).abs() <= 1e-6 * cost.abs().max(1.)
            && (cost - dual).abs() <= 1e-6 * cost.abs().max(1.)
        {
            obj = cost;
        } else {
            if cli.verbose {
                let violation = activity
                    .iter()
                    .chain(&x)
                    .zip(problem.row_lower.iter().chain(&problem.col_lower))
                    .zip(problem.row_upper.iter().chain(&problem.col_upper))
                    .map(|((&v, &l), &u)| (l - v).max(v - u))
                    .fold(0., f64::max);
                println!(
                    "  Original-space rejection: violation={violation} cost={cost} primal={obj} dual={dual}"
                );
            }
            ipm.status = IPMStatus::NumericalError;
        }
    }
    ipm.solve_time_secs = start.elapsed().as_secs_f64();
    IpmSolveResult {
        ipm,
        original_objective: obj,
        x,
    }
}

fn run_pdlp(problem: &LpProblem, cli: &Cli) -> xepa_gpu::pdlp::PdlpSolution {
    let config = PdlpConfig {
        max_iterations: 1_000_000,
        primal_tol: 1e-6,
        dual_tol: 1e-6,
        gap_tol: 1e-6,
        verbose: cli.verbose,
        log_frequency: 10_000,
        time_limit: Duration::from_secs_f64(cli.time_limit),
        ..Default::default()
    };
    let solver = PdlpSolver::new(config);
    solver.solve(problem)
}

fn report_ipm(cli: &Cli, result: &IpmSolveResult) {
    println!("[IPM]");
    println!("  Status: {:?}", result.ipm.status);
    println!("  Objective: {:.6e}", result.original_objective);
    println!("  Iterations: {}", result.ipm.iterations);
    println!("  Time: {:.3}s", result.ipm.solve_time_secs);
    println!(
        "  Primal infeas: {:.2e}, Dual infeas: {:.2e}, Gap: {:.2e}",
        result.ipm.primal_infeasibility,
        result.ipm.dual_infeasibility,
        result.ipm.complementarity_gap
    );
    if matches!(result.ipm.status, IPMStatus::Optimal) {
        cli.finish(
            format_args!(
                "status=Optimal obj={:.15e} time={:.3} solver=IPM",
                result.original_objective, result.ipm.solve_time_secs
            ),
            true,
            false,
        );
    } else {
        cli.finish(
            format_args!(
                "status={:?} time={:.3} solver=IPM",
                result.ipm.status, result.ipm.solve_time_secs
            ),
            false,
            false,
        );
    }
}

fn report_pdlp(cli: &Cli, result: &xepa_gpu::pdlp::PdlpSolution) {
    println!("[PDLP]");
    println!("  Status: {:?}", result.status);
    println!("  Objective: {:.6e}", result.objective);
    println!("  Iterations: {}", result.iterations);
    println!("  Time: {:.3}s", result.solve_time.as_secs_f64());
    println!(
        "  Primal res: {:.2e}, Dual res: {:.2e}, Gap: {:.2e}",
        result.primal_residual, result.dual_residual, result.duality_gap
    );
    if matches!(result.status, PdlpStatus::Optimal) {
        cli.finish(
            format_args!(
                "status=Optimal obj={:.15e} time={:.3} solver=PDLP",
                result.objective,
                result.solve_time.as_secs_f64()
            ),
            true,
            false,
        );
    } else {
        cli.finish(
            format_args!(
                "status={:?} time={:.3} solver=PDLP",
                result.status,
                result.solve_time.as_secs_f64()
            ),
            false,
            false,
        );
    }
}

fn verified_primal(p: &LpProblem, result: &mut SimplexResult) -> bool {
    if result.x.len() != p.num_cols {
        return false;
    }
    let activity = p.a_matrix.checked_activity(&result.x);
    let obj = compute_lp_objective(p, &result.x);
    if !obj.is_finite()
        || !result.objective.is_finite()
        || (obj - result.objective).abs() > 1e-7 * obj.abs().max(1.)
        || !activity
            .iter()
            .chain(&result.x)
            .zip(p.row_lower.iter().chain(&p.col_lower))
            .zip(p.row_upper.iter().chain(&p.col_upper))
            .all(|((&v, &l), &u)| v.is_finite() && v >= l - 1e-7 && v <= u + 1e-7)
    {
        return false;
    }
    result.objective = obj;
    true
}

fn run_simplex(problem: &LpProblem, cli: &Cli) -> SimplexResult {
    let config = SimplexConfig {
        equilibrate: !cli.no_scaling,
        time_limit: cli.time_limit,
        verbose: cli.verbose,
        ..SimplexConfig::default()
    };
    if cli.structure || cli.working_set {
        let (result, stats) = xepa_simplex::working::solve(problem, config, cli.working_set);
        println!("  Working {stats:?}");
        return result;
    }
    let solver = DualSimplexSolver::new(config);
    solver.solve_lp(problem)
}

fn report_simplex(cli: &Cli, result: &SimplexResult) {
    println!("[Simplex]");
    if result.timing.dual_pushes + result.timing.primal_pushes > 0 {
        println!(
            "  Crossover pivots: {} dual, {} primal",
            result.timing.dual_pushes, result.timing.primal_pushes
        );
    }
    println!("  Status: {}", result.status);
    println!("  Objective: {:.6e}", result.objective);
    println!("  Time: {:.3}s", result.solve_time.as_secs_f64());
    println!("  Iterations: {}", result.iterations);
    if result.status == SimplexStatus::Optimal {
        cli.finish(
            format_args!(
                "status=Optimal obj={:.15e} time={:.3} solver=Simplex",
                result.objective,
                result.solve_time.as_secs_f64()
            ),
            true,
            true,
        );
    } else {
        cli.finish(
            format_args!(
                "status={:?} time={:.3} solver=Simplex",
                result.status,
                result.solve_time.as_secs_f64()
            ),
            false,
            false,
        );
    }
}

fn compute_lp_objective(problem: &LpProblem, x: &[f64]) -> f64 {
    problem.objective_at(x)
}

mod lp_portfolio;
use lp_portfolio::race_lp_solvers;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timed_mip_has_no_implicit_node_limit() {
        let budget = Duration::from_secs(120);
        let default = Cli::parse_from(["xepa-solve", "model.mps"]);
        assert_eq!(mip_config(&default, budget).node_limit, usize::MAX);
        for limit in [0, 7, 1_000_000] {
            let cli = Cli::parse_from([
                "xepa-solve",
                "model.mps",
                "--node-limit",
                &limit.to_string(),
            ]);
            let cfg = mip_config(&cli, budget);
            assert_eq!(cfg.node_limit, limit);
            assert_eq!(cfg.time_limit, budget);
        }
        assert!(Cli::try_parse_from(["xepa-solve", "model.mps", "--node-limit", "-1"]).is_err());
    }

    #[test]
    fn relaxation_trial_limits_matrix_scans_and_skips_negligible_reductions() {
        assert!(sparse_relaxation_trial(8_000, 12_000, 60_000));
        assert!(!sparse_relaxation_trial(8_000, 12_000, 800_000));
        assert!(!sparse_relaxation_trial(2_000, 80_000, 100_000));
        assert!(!sparse_relaxation_trial(2_000_000, 2_000_000, 4_000_000));
    }

    #[test]
    fn barrier_relaxes_before_reduction_and_recovers_free_columns() {
        // min x+y with x+2y >= 1 and 2x+y >= 1. The continuous optimizer
        // is x=y=1/3. Every extra row x+z_i=2 determines a free variable.
        let n = 8192;
        let mut rows = vec![0, 0, 1, 1];
        let mut cols = vec![0, 1, 0, 1];
        let mut vals = vec![1., 2., 2., 1.];
        for i in 2..n {
            rows.extend([i, i]);
            cols.extend([0, i]);
            vals.extend([1., 1.]);
        }
        let mut lp = LpProblem {
            name: "relax".into(),
            num_rows: n,
            num_cols: n,
            a_matrix: xepa_core::CscMatrix::from_coo(&rows, &cols, &vals, n, n),
            cost: vec![0.; n],
            col_lower: vec![f64::NEG_INFINITY; n],
            col_upper: vec![f64::INFINITY; n],
            row_lower: vec![2.; n],
            row_upper: vec![2.; n],
            offset: 7.,
            sense: xepa_core::ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Continuous; n],
        };
        lp.integrality[0] = Integrality::Binary;
        lp.col_lower[..2].fill(0.);
        lp.col_upper[..2].fill(1.);
        lp.row_lower[..2].fill(1.);
        lp.row_upper[..2].fill(f64::INFINITY);
        lp.cost[..2].fill(1.);

        let mut cli = Cli::parse_from(["xepa-solve", "relax.mps", "--algorithm", "ipm"]);
        let result = try_presolved_ipm(&lp, &cli, Instant::now(), 30.).unwrap();
        assert_eq!(result.ipm.status, IPMStatus::Optimal);
        assert_eq!(lp.integrality[0], Integrality::Binary);
        assert_eq!(result.x.len(), n);
        assert!((result.original_objective - (7. + 2. / 3.)).abs() < 1e-7);
        assert!((result.x[0] - 1. / 3.).abs() < 1e-7);
        assert!(
            result.x[2..]
                .iter()
                .all(|&z| (z + result.x[0] - 2.).abs() < 1e-7)
        );

        assert!(try_presolved_ipm(&lp, &cli, Instant::now(), 0.).is_none());
        cli.no_presolve = true;
        assert!(try_presolved_ipm(&lp, &cli, Instant::now(), 30.).is_none());
        cli.no_presolve = false;
        cli.integer_handling = "lock".into();
        assert!(try_presolved_ipm(&lp, &cli, Instant::now(), 30.).is_none());
    }

    #[test]
    fn auto_row_generation_preserves_barrier_and_dense_objective_routes() {
        let n = 100_000;
        let mut lp = LpProblem {
            name: String::new(),
            num_rows: n,
            num_cols: 2,
            a_matrix: xepa_core::CscMatrix::empty(n, 2),
            cost: vec![0., 1.],
            col_lower: vec![0.; 2],
            col_upper: vec![10.; 2],
            row_lower: vec![0.; n],
            row_upper: vec![1.; n],
            offset: 0.,
            sense: xepa_core::ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Continuous; 2],
        };
        assert!(!prefer_row_generation(&lp));
        lp.row_upper[..5000].fill(0.);
        assert!(prefer_row_generation(&lp));
        lp.cost[0] = 1.;
        assert!(!prefer_row_generation(&lp));
        lp.cost[0] = 0.;
        lp.a_matrix = xepa_core::CscMatrix::from_coo(
            &(0..n).collect::<Vec<_>>(),
            &vec![0; n],
            &vec![1.; n],
            n,
            2,
        );
        assert!(barrier_trial(&lp));
        assert!(prefer_row_generation(&lp));
    }
}
