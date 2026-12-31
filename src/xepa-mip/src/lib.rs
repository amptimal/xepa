//! Xepa MIP Solver — Branch-and-bound with cutting planes, primal heuristics,
//! branching strategies, and conflict-driven clause learning.
//!
//! Key components:
//! - **Branch-and-bound**: Core tree search with best-first node selection
//! - **Branching**: Most fractional, reliability, strong, and hybrid strategies
//! - **Cutting planes**: Gomory, MIR, cover, and clique cuts
//! - **Primal heuristics**: Rounding, feasibility pump, diving, RINS
//! - **Conflict analysis**: CDCL-based learning from infeasible nodes

mod basis_cache;
mod benders;
mod decomposition;
mod patterns;
mod presolve_certificate;
pub use benders::BendersStats;
mod tree;
pub use tree::BoundPath;
mod activation_dive;
mod aggregate;
const DIAGNOSTIC: bool = cfg!(feature = "diagnostic-reductions");
mod box_face;
pub mod branching;
mod capacity;
mod capacity_cuts;
mod cardinality;
mod choice;
pub mod cmir;
pub mod conflict;
mod count_master;
mod cover_start;
mod cover_walk;
pub mod cuts;
mod discrete;
mod encoding;
mod exchange;
mod exchangeable;
mod general_cuts;
mod general_heuristics;
pub mod heuristics;
mod inequality;
mod integral;
mod inventory;
mod jump;
mod literals;
pub mod local_repair;
mod lookahead;
mod metal;
mod neighborhood;
mod packing_cliques;
mod packing_start;
mod parity;
mod partition;
pub mod plugin;
mod restart;
mod restricted;
mod row_mir;
pub mod safe_dual;
mod search;
mod selection;
mod sparse_mir;
pub mod structure;
pub mod transition_cuts;
pub use plugin::{DomainPlugin, DomainProposal};
mod tableau;
mod trail;
mod walk;

use branching::{BranchCandidate, BranchDirection, BranchingRule};
use conflict::{BoundChange, BoundType, ConflictAnalyzer};
use cuts::{CoverCutGenerator, Cut, CutPool};
use heuristics::{HeuristicManager, compute_objective, is_integer_feasible};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::{Duration, Instant};
use xepa_core::lp::{Integrality, LpProblem, ObjSense};

// ---------------------------------------------------------------------------
// LP Solver Trait
// ---------------------------------------------------------------------------

/// Status of an LP relaxation solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpStatus {
    /// Optimal solution found.
    Optimal,
    /// A certified lower bound met the cutoff. No primal is implied.
    Cutoff,
    /// Problem is infeasible.
    Infeasible,
    /// Problem is unbounded.
    Unbounded,
    /// Solver did not converge (numerical issues, iteration limit, etc.).
    Error,
    TimeLimit,
}

/// Result of an LP relaxation solve.
pub struct LpRelaxResult {
    /// Status of the solve.
    pub status: LpStatus,
    /// Solution vector (if optimal).
    pub solution: Vec<f64>,
    /// Verified minimization lower bound (if optimal).
    pub objective: f64,
}

/// Trait for LP solvers used at each branch-and-bound node.
///
/// Implementations must be able to solve LP relaxations of the original problem
/// with modified variable bounds (from branching) and additional constraints
/// (from cutting planes).
pub trait LpSolver {
    /// Only native sessions can be moved between parallel LP workers.
    #[doc(hidden)]
    fn native_mut(&mut self) -> Option<&mut NodeLp> {
        None
    }

    /// A private warm start for binary distance projection on the current node.
    #[doc(hidden)]
    fn projection_start(&self, _p: &LpProblem) -> Option<xepa_simplex::session::LpSession> {
        None
    }

    /// All nested solves, including primal heuristics, share one deadline.
    fn set_deadline(&mut self, _deadline: Option<Instant>) {}

    /// Optional incumbent cutoff for early dual-simplex node pruning.
    fn set_cutoff(&self, _cutoff: Option<f64>) {}

    /// Take a stopped root iterate for optional postprocessing. The
    /// primal and dual vectors are untrusted and must be checked separately.
    fn take_interrupted_root(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        None
    }

    /// Tree-only entry point. The model is immutable for the lifetime of
    /// this solver. Heuristics use solve_lp and can supply modified models.
    fn solve_node(&self, p: &LpProblem, b: &[(usize, f64, f64)], cuts: &[Cut]) -> LpRelaxResult {
        self.solve_lp(p, b, cuts)
    }

    /// Root-only separation. Custom LP solvers may omit tableau suggestions.
    fn tableau_cuts(&self, _solution: &[f64]) -> Vec<Cut> {
        vec![]
    }

    /// Only an ordering hint for primal searches.
    fn reduced_cost_hint(&self) -> Option<Vec<f64>> {
        None
    }

    /// Supply reduced costs only if they were certified together with this
    /// bound on the current node. Arbitrary basis prices cannot justify pruning.
    fn node_reduced_costs(&self, _bound: f64) -> Option<Vec<f64>> {
        None
    }

    /// Try to repair an activation pattern. A failed heuristic proves nothing.
    fn activation_seed(&self, _solution: &[f64], _budget: Duration) -> Option<Vec<f64>> {
        None
    }

    /// Return a certified lower bound or positive infinity for a proven
    /// infeasible or cutoff branch. Unknown results must return None.
    fn probe(&self, _p: &LpProblem, _bounds: &[(usize, f64, f64)], _cuts: &[Cut]) -> Option<f64> {
        None
    }

    /// A heuristic may borrow less time than the global tree budget.
    /// Native backends also pass this earlier deadline to the LP iterations.
    fn solve_lp_until(
        &self,
        problem: &LpProblem,
        bounds: &[(usize, f64, f64)],
        cuts: &[Cut],
        deadline: Option<Instant>,
    ) -> LpRelaxResult {
        if xepa_core::execution::cancelled() || deadline.is_some_and(|t| Instant::now() >= t) {
            return relaxation::failed(LpStatus::TimeLimit);
        }
        self.solve_lp(problem, bounds, cuts)
    }

    /// Solve the LP relaxation of the problem with given bound overrides and
    /// additional cut constraints.
    ///
    /// `problem`: The original MIP problem (used for constraints, objective, etc.)
    /// `bound_overrides`: Vec of (var_idx, new_lb, new_ub) from branching decisions.
    /// `cuts`: Additional cutting plane constraints to include.
    fn solve_lp(
        &self,
        problem: &LpProblem,
        bound_overrides: &[(usize, f64, f64)],
        cuts: &[Cut],
    ) -> LpRelaxResult;
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// How parallel workers exchange unfinished proof nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParallelMode {
    /// Ordered commitment in short, fixed node batches.
    #[default]
    Ordered,
    /// Larger ordered epochs constrained by measured simplex work.
    Adaptive,
    /// Allow asynchronous node stealing and verified incumbent exchange.
    Steal,
}

/// MIP solver configuration.
#[derive(Debug, Clone)]
pub struct MipConfig {
    /// Maximum wall-clock time (default: 1 hour).
    pub time_limit: Duration,
    /// Maximum number of nodes to explore.
    pub node_limit: usize,
    /// Relative MIP gap tolerance (default: 1e-4).
    pub gap_tolerance: f64,
    /// Absolute MIP gap tolerance.
    pub abs_gap_tolerance: f64,
    /// Maximum workers for presolve, root searches, node LPs and subtree search.
    pub threads: usize,
    /// Parallel subtree scheduling. Ordered epochs are the default.
    pub parallel_mode: ParallelMode,
    /// Whether to generate cutting planes.
    pub cuts_enabled: bool,
    /// Whether to run primal heuristics.
    pub heuristics_enabled: bool,
    /// Whether to use conflict analysis.
    pub conflict_enabled: bool,
    /// Maximum number of cut rounds at the root node.
    pub root_cut_rounds: usize,
    /// Upper limit for adaptive reliability probes per node.
    pub strong_candidates: usize,
    /// Prioritize the branching rule's nomination in shallow strong probes.
    pub probe_history: bool,
    /// Penalize dense cuts when more than 64 compete in a round.
    pub sparse_cuts: bool,
    /// Enable an independent Metal heuristic on Apple silicon.
    pub metal: bool,
    /// Number of root variables to consider for certified OBBT.
    pub metal_obbt: usize,
    /// Size of the advisory branching candidate list.
    pub metal_rank: usize,
}

impl Default for MipConfig {
    fn default() -> Self {
        Self {
            time_limit: Duration::from_secs(3600),
            node_limit: 1_000_000,
            gap_tolerance: 1e-4,
            abs_gap_tolerance: 1e-8,
            threads: 1,
            parallel_mode: ParallelMode::Steal,
            cuts_enabled: true,
            heuristics_enabled: true,
            conflict_enabled: true,
            root_cut_rounds: 20,
            strong_candidates: 16,
            probe_history: true,
            sparse_cuts: false,
            metal: false,
            metal_obbt: 0,
            metal_rank: 0,
        }
    }
}

impl MipConfig {
    /// Use the same absolute-gap test when setting a dual limit as when
    /// certifying the result. Subtraction can round away from the incumbent.
    fn cutoff(&self, incumbent: f64) -> f64 {
        let limit = incumbent - self.abs_gap_tolerance;
        if incumbent - limit > self.abs_gap_tolerance {
            limit.next_up()
        } else {
            limit
        }
    }
}

// ---------------------------------------------------------------------------
// Node
// ---------------------------------------------------------------------------

/// A node in the branch-and-bound tree.
#[derive(Debug, Clone)]
pub struct Node {
    /// Unique node identifier.
    pub id: usize,
    /// Depth in the B&B tree (root = 0).
    pub depth: usize,
    /// Lower bound (LP relaxation objective at this node).
    pub lower_bound: f64,
    /// Parent node ID (None for root).
    pub parent: Option<usize>,
    /// Variable that was branched on to create this node.
    pub branch_var: Option<usize>,
    pub branch_value: f64,
    /// Direction of the branch.
    pub branch_dir: BranchDirection,
    /// Local bound modifications: (var_idx, new_lb, new_ub).
    pub local_bounds: BoundPath,
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Node {}

/// Best-first ordering: nodes with LOWER bound are explored first (for minimization).
/// BinaryHeap is a max-heap, so we reverse the comparison.
impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        // Best-first: prefer lower bound (reverse for max-heap)
        other
            .lower_bound
            .partial_cmp(&self.lower_bound)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.depth.cmp(&other.depth)) // tie-break: deeper first (DFS-like)
    }
}

// ---------------------------------------------------------------------------
// Solution
// ---------------------------------------------------------------------------

/// A MIP solution.
#[derive(Debug, Clone)]
pub struct MipSolution {
    /// Variable values.
    pub x: Vec<f64>,
    /// Objective value.
    pub objective: f64,
    /// Number of B&B nodes explored to find this solution.
    pub node_count: usize,
    /// Relative MIP gap at the time of finding.
    pub gap: f64,
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

/// Proof-search events, including work inside proof subtrees.
/// Restricted primal jobs never contribute learned constraints.
#[derive(Default, Debug, Clone, Copy)]
pub struct LearningStats {
    pub propagation_conflicts: usize,
    pub uip_clauses: usize,
    pub lp_infeasible: usize,
    pub lp_clauses: usize,
    pub numeric_learned: usize,
    pub numeric_hits: usize,
    pub numeric_attempts: usize,
    pub clauses_retired: usize,
    pub numeric_retired: usize,
    pub numeric_candidates: usize,
}
impl LearningStats {
    fn merge(&mut self, other: Self) {
        self.propagation_conflicts += other.propagation_conflicts;
        self.uip_clauses += other.uip_clauses;
        self.lp_infeasible += other.lp_infeasible;
        self.lp_clauses += other.lp_clauses;
        self.numeric_learned += other.numeric_learned;
        self.numeric_hits += other.numeric_hits;
        self.numeric_attempts += other.numeric_attempts;
        self.clauses_retired += other.clauses_retired;
        self.numeric_retired += other.numeric_retired;
        self.numeric_candidates += other.numeric_candidates;
    }
}

/// MIP solver statistics.
#[derive(Debug, Clone)]
pub struct MipStats {
    pub benders: BendersStats,
    pub pattern_cuts: usize,
    pub commitment_cuts: usize,
    /// Total nodes explored.
    pub nodes_explored: usize,
    /// Nodes pruned by bound.
    pub nodes_pruned: usize,
    /// Nodes pruned by conflict clauses.
    pub nodes_pruned_conflict: usize,
    /// Total cutting planes added.
    pub cuts_added: usize,
    /// Candidate global GMI rows generated at descendant nodes.
    pub tree_gmi: usize,
    pub cut_ray_proofs: usize,
    /// Total feasible solutions found by heuristics.
    pub heuristic_solutions: usize,
    /// Total LP relaxations solved.
    pub lp_solves: usize,
    /// Time in the first node LP, including any retry without cuts.
    pub initial_lp_time: Duration,
    pub branch_probes: usize,
    /// One-sided probe deductions applied without allocating child nodes.
    pub probe_reductions: usize,
    /// Deductions reused after an incumbent improvement in a descendant.
    pub inherited_reductions: usize,
    /// Columns excluded from a restarted tree by a root price certificate.
    pub root_columns_removed: usize,
    pub restart_relaxed_rows: usize,
    pub root_tightenings: usize,
    pub presolve_passes: usize,
    pub presolve_tightenings: usize,
    pub presolve_interrupted: bool,
    pub presolve_terminal_verified: bool,
    pub presolve_retries: usize,
    pub root_implications: usize,
    pub root_probes: usize,
    /// LP attempts inside the concurrent root portfolio.
    pub portfolio_lps: usize,
    pub domain_deductions: usize,
    pub learned_clauses: usize,
    pub learning: LearningStats,
    pub symmetry_generators: usize,
    pub tree_cut_rounds: usize,
    pub root_retired: usize,
    pub cut_candidates: usize,
    pub row_mir_candidates: usize,
    pub chord_candidates: usize,
    pub sparse_trials: usize,
    pub sparse_separated: usize,
    pub sparse_time: Duration,
    pub cut_lp_pivots: usize,
    pub cut_lp_refactors: usize,
    pub cut_lp_factor: Duration,
    pub cut_lp_time: Duration,
    pub priced_cuts: usize,
    pub cut_gain: f64,
    /// Valid projected covers proposed before pool filtering.
    pub projected_covers: usize,
    /// Root objective in internal minimization units, before and after separation.
    pub root_relaxation: Option<(f64, f64)>,
    pub root_separation_time: Duration,
    pub parallel_batches: usize,
    pub parallel_nodes: usize,
    pub subtree_nodes: usize,
    /// Proof nodes acquired from another worker's deque.
    pub stolen_nodes: usize,
    /// Primal witnesses received by proof workers before an epoch ends.
    pub incumbent_receives: usize,
    /// Globally valid clauses and numeric conflicts imported during proof epochs.
    pub proof_receives: usize,
    /// Simplex iterations in the proof workers' tracked relaxations.
    pub subtree_pivots: usize,
    pub neighborhood_nodes: usize,
    pub neighborhood_improvements: usize,
    /// Total wall-clock time.
    pub time_elapsed: Duration,
}

impl MipStats {
    fn new() -> Self {
        Self {
            nodes_explored: 0,
            benders: BendersStats::default(),
            pattern_cuts: 0,
            commitment_cuts: 0,
            nodes_pruned: 0,
            nodes_pruned_conflict: 0,
            cuts_added: 0,
            tree_gmi: 0,
            cut_ray_proofs: 0,
            heuristic_solutions: 0,
            lp_solves: 0,
            initial_lp_time: Duration::ZERO,
            branch_probes: 0,
            probe_reductions: 0,
            inherited_reductions: 0,
            root_columns_removed: 0,
            restart_relaxed_rows: 0,
            root_tightenings: 0,
            presolve_passes: 0,
            presolve_tightenings: 0,
            presolve_interrupted: false,
            presolve_terminal_verified: false,
            presolve_retries: 0,
            root_implications: 0,
            root_probes: 0,
            portfolio_lps: 0,
            domain_deductions: 0,
            learned_clauses: 0,
            learning: Default::default(),
            symmetry_generators: 0,
            tree_cut_rounds: 0,
            root_retired: 0,
            cut_candidates: 0,
            row_mir_candidates: 0,
            chord_candidates: 0,
            sparse_trials: 0,
            sparse_separated: 0,
            sparse_time: Duration::ZERO,
            cut_lp_pivots: 0,
            cut_lp_refactors: 0,
            cut_lp_factor: Duration::ZERO,
            cut_lp_time: Duration::ZERO,
            priced_cuts: 0,
            cut_gain: 0.,
            projected_covers: 0,
            root_relaxation: None,
            root_separation_time: Duration::ZERO,
            parallel_batches: 0,
            parallel_nodes: 0,
            subtree_nodes: 0,
            stolen_nodes: 0,
            incumbent_receives: 0,
            proof_receives: 0,
            subtree_pivots: 0,
            neighborhood_nodes: 0,
            neighborhood_improvements: 0,
            time_elapsed: Duration::ZERO,
        }
    }
}

// ---------------------------------------------------------------------------
// MIP Result
// ---------------------------------------------------------------------------

/// Status of the MIP solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MipStatus {
    /// Proven optimal solution found.
    Optimal,
    /// Feasible solution found but not proven optimal.
    Feasible,
    /// Problem is infeasible (no feasible solution exists).
    Infeasible,
    /// Time limit reached.
    TimeLimit,
    /// Node limit reached.
    NodeLimit,
    /// Solver has not started.
    NotStarted,
    Unresolved,
    Unbounded,
}

/// Result of the MIP solver.
#[derive(Debug, Clone)]
pub struct MipResult {
    /// Solve status.
    pub status: MipStatus,
    /// Best solution found (if any).
    pub solution: Option<MipSolution>,
    /// Best lower bound.
    pub lower_bound: f64,
    /// Best upper bound (best objective).
    pub upper_bound: f64,
    /// Relative MIP gap.
    pub gap: f64,
    /// Solver statistics.
    pub stats: MipStats,
}

// ---------------------------------------------------------------------------
// Node result (internal)
// ---------------------------------------------------------------------------

enum CutPoint {
    Keep,
    Retry,
    Repair(Vec<f64>, f64),
}

/// Result of processing a single B&B node.
#[allow(dead_code)]
enum NodeResult {
    /// LP relaxation solved; solution is fractional.
    Fractional {
        solution: Vec<f64>,
        objective: f64,
        candidate: BranchCandidate,
        /// Exact LP-certified child lower bounds `[down, up]` from strong-branching probes only.
        certified_bounds: [Option<f64>; 2],
        forced: Vec<(usize, f64, f64)>,
    },
    /// LP relaxation solution is integer-feasible.
    IntegerFeasible {
        solution: Vec<f64>,
        objective: f64,
        bound: f64,
    },
    /// Node LP is infeasible.
    Infeasible,
    /// Node pruned by bound.
    Pruned,
    /// Node pruned by conflict clause.
    PrunedConflict,
    Interrupted,
    Reseparate,
    Unresolved(LpStatus),
}

// ---------------------------------------------------------------------------
mod diving;
mod domain;
mod implied;
mod lot_dive;
mod observer;
pub use observer::{CallbackAction, MipProgressEvent, TreeObserver};
mod parallel;
mod polish_start;
mod projection;
mod recourse_start;
pub mod relaxation;
mod root_barrier;
mod root_portfolio;
mod root_propagation;
mod separation;
mod subtree;
mod symmetry;
pub mod transfer;
use relaxation::NodeLp;
pub use relaxation::{RootMemory, SimpleLpSolver};

// MIP Solver
// ---------------------------------------------------------------------------

/// The main MIP branch-and-bound solver.
pub struct MipSolver {
    maximize: bool,
    /// Problem to solve.
    problem: std::sync::Arc<LpProblem>,
    /// Solver configuration.
    config: MipConfig,
    /// Node queue (priority queue ordered by lower bound).
    node_queue: BinaryHeap<Node>,
    /// Best known integer-feasible solution.
    best_solution: Option<MipSolution>,
    /// Best known upper bound (objective of best solution).
    best_objective: f64,
    /// Global lower bound.
    global_lower_bound: f64,
    /// Smallest certified bound discarded within the absolute gap.
    /// The incumbent need not have been attained in that subtree.
    cutoff_bound: f64,
    progress_start: Option<Instant>,
    /// Branching rule.
    branching_rule: Box<dyn BranchingRule>,
    /// Conflict analyzer.
    conflict_analyzer: ConflictAnalyzer,
    separator: Option<
        std::sync::Arc<(
            cmir::CmirSeparator,
            separation::Graph,
            general_cuts::GeneralCutCache,
        )>,
    >,
    cut_time: Duration,
    cut_progress: f64,
    sym: std::sync::Arc<symmetry::Symmetry>,
    previous: Option<Vec<f64>>,
    centers: subtree::Pool,
    payoff: [subtree::Payoff; 6],
    cut_policy: Option<Box<selection::Feedback>>,
    lns_policy: Option<Box<xepa_core::policy::NeighborhoodPolicy<6>>>,
    domain: domain::Domain,
    probe_time: Duration,
    probe_hits: usize,
    /// Heuristic manager.
    heuristic_manager: HeuristicManager,
    /// Solver statistics.
    stats: MipStats,
    /// Next node ID counter.
    next_node_id: usize,
    /// LP solver used for node relaxations.
    lp_solver: Box<dyn LpSolver>,
    /// Global cut pool: cuts active across all nodes.
    cut_pool: CutPool,
    separate_rows: bool,
    proposal: Option<(Vec<f64>, f64)>,
    implications: Vec<Cut>,
    structural_search: bool,
    native_presolve: bool,
    restricted_master: bool,
    restart_depth: u8,
    inventory: inventory::Inventory,
    lattice: Vec<i64>,
    // Primal guidance only. Never used to prune or to certify a bound.
    root_point: Option<Vec<f64>>,
    rounding: integral::Rounding,
}

impl MipSolver {
    /// Create a new MIP solver for the given problem (uses the native simplex backend).
    pub fn new(problem: LpProblem) -> Self {
        Self::with_config(problem, MipConfig::default())
    }

    /// Create a new MIP solver with custom configuration (uses the native simplex backend).
    pub fn with_config(problem: LpProblem, config: MipConfig) -> Self {
        let mut solver = Self::with_lp_solver(problem, config, Box::new(NodeLp::default()));
        solver.native_presolve = true;
        solver
    }

    /// Reuse an immutable session snapshot when no normalization is needed.
    /// Maximize and out-of-domain binary boxes follow the owned path.
    pub fn with_shared_config(problem: std::sync::Arc<LpProblem>, config: MipConfig) -> Self {
        if problem.sense == ObjSense::Maximize
            || problem.integrality.iter().enumerate().any(|(j, kind)| {
                *kind == xepa_core::Integrality::Binary
                    && (problem.col_lower[j] < 0. || problem.col_upper[j] > 1.)
            })
        {
            return Self::with_config(std::sync::Arc::unwrap_or_clone(problem), config);
        }
        let rounding = integral::Rounding::detect(&problem);
        let mut solver = Self::with_shared_model(
            problem,
            false,
            rounding,
            config,
            Box::new(NodeLp::default()),
        );
        solver.native_presolve = true;
        solver
    }

    /// Create a new MIP solver with a custom LP solver.
    pub fn with_lp_solver(
        problem: LpProblem,
        config: MipConfig,
        lp_solver: Box<dyn LpSolver>,
    ) -> Self {
        // Keep all tree bounds in minimization units.
        let mut problem = problem;
        problem.intersect_binary_bounds();
        let maximize = problem.sense == ObjSense::Maximize;
        if maximize {
            problem.sense = ObjSense::Minimize;
            problem.offset = -problem.offset;
            for c in &mut problem.cost {
                *c = -*c;
            }
        }
        let rounding = integral::Rounding::detect(&problem);
        Self::with_shared_model(
            std::sync::Arc::new(problem),
            maximize,
            rounding,
            config,
            lp_solver,
        )
    }

    fn with_shared_model(
        problem: std::sync::Arc<LpProblem>,
        maximize: bool,
        rounding: integral::Rounding,
        config: MipConfig,
        mut lp_solver: Box<dyn LpSolver>,
    ) -> Self {
        let cut_pool = CutPool::for_model(problem.num_rows);
        if let Some(native) = lp_solver.native_mut() {
            native.strict_proof = config.gap_tolerance <= 1e-8;
        }
        Self {
            root_point: None,
            rounding,
            problem,
            maximize,
            branching_rule: Box::new(branching::ReliabilityBranching::pooled()),
            config,
            node_queue: BinaryHeap::new(),
            best_solution: None,
            best_objective: f64::INFINITY,
            global_lower_bound: f64::NEG_INFINITY,
            cutoff_bound: f64::INFINITY,
            progress_start: None,

            conflict_analyzer: ConflictAnalyzer::new(10000),
            separator: None,
            cut_time: Duration::ZERO,
            cut_progress: 0.,
            sym: Default::default(),
            previous: None,
            centers: Default::default(),
            payoff: Default::default(),
            cut_policy: (std::env::var("XEPA_CUT_POLICY").as_deref() != Ok("0")).then(Box::default),
            lns_policy: None,
            domain: Default::default(),
            probe_time: Duration::ZERO,
            probe_hits: 0,
            heuristic_manager: HeuristicManager::new(),
            stats: MipStats::new(),
            next_node_id: 0,
            lp_solver,
            cut_pool,
            separate_rows: false,
            proposal: None,
            implications: Vec::new(),
            structural_search: false,
            native_presolve: false,
            restricted_master: false,
            restart_depth: 0,
            inventory: inventory::Inventory::default(),
            lattice: Vec::new(),
        }
    }

    /// Set a custom branching rule.
    pub fn set_branching_rule(&mut self, rule: Box<dyn BranchingRule>) {
        self.native_presolve = false;
        self.branching_rule = rule;
    }

    /// Decompose a block-angular model, with general B&C as fallback.
    pub fn solve_decomposed(&mut self) -> MipResult {
        if !self.native_presolve || !self.problem.is_mip() || self.config.node_limit == 0 {
            return self.solve_without_presolve();
        }
        benders::solve(self)
    }

    /// Supply reusable root factors for this invocation only. The next
    /// root must match the matrix and re-establish the bound independently.
    pub fn with_root_memory(
        &mut self,
        memory: &mut RootMemory,
        run: impl FnOnce(&mut Self) -> MipResult,
    ) -> MipResult {
        if let Some(lp) = self.lp_solver.native_mut() {
            *lp.root_memory.get_mut() = Some(std::mem::take(memory));
        }
        let result = run(self);
        if let Some(lp) = self.lp_solver.native_mut()
            && let Some(updated) = lp.root_memory.get_mut().take()
        {
            *memory = updated;
        }
        result
    }

    /// Solve the MIP.
    pub fn solve(&mut self) -> MipResult {
        if std::env::var("XEPA_BENDERS").as_deref() == Ok("1") {
            return self.solve_decomposed();
        }
        self.solve_standard()
    }

    fn solve_standard(&mut self) -> MipResult {
        let limit = self.config.time_limit;
        if !self.native_presolve
            || !self.problem.is_mip()
            || self.config.node_limit == 0
            || self.problem.num_rows < 32
            || self.problem.num_cols < 32
            || limit < Duration::from_millis(500)
            || self.best_solution.is_some()
        {
            return self.solve_without_presolve();
        }
        let start = Instant::now();
        // Charge all preprocessing to the request and preserve time for
        // the tree. A partial presolve contains a reversible prefix.
        let budget = limit / 10;
        if DIAGNOSTIC
            && let Some(result) =
                count_master::solve(self, start, budget.min(Duration::from_millis(100)))
        {
            return result;
        }
        if DIAGNOSTIC
            && self.config.heuristics_enabled
            && let Some((x, bound)) = cardinality::start(&self.problem, start + budget)
            && let Some(result) = self.close_at_bound(x, bound, start)
        {
            return result;
        }
        if DIAGNOSTIC
            && self.config.heuristics_enabled
            && let Some((x, bound)) = recourse_start::start(&self.problem, start + budget / 5)
            && let Some(result) = self.close_at_bound(x, bound, start)
        {
            return result;
        }
        let face_end = start + (budget / 3).min(Duration::from_millis(125));
        if DIAGNOSTIC && let Some(result) = box_face::search(self, start, face_end) {
            return result;
        }
        let clique_mode = std::env::var("XEPA_MIP_CLIQUE_BOUNDS");
        let strengthened =
            if DIAGNOSTIC && self.config.cuts_enabled && self.config.root_cut_rounds > 0 {
                choice::strengthen(&self.problem, start + budget / 3)
            } else if self.config.cuts_enabled
                && self.config.root_cut_rounds > 0
                && match clique_mode.as_deref() {
                    Ok("1") => true,
                    Ok("auto") | Err(std::env::VarError::NotPresent) => {
                        self.problem.a_matrix.nnz() <= 500_000
                            && self.problem.num_cols <= 100_000
                            && self.problem.num_rows <= 100_000
                    }
                    _ => false,
                }
            {
                // Pure binary cuts preserve the integral recourse certificate
                // used for price-based column elimination at restarts.
                let mixed = clique_mode.as_deref() == Ok("1")
                    || !integral::integral_recourse(&self.problem);
                implied::tighten(&self.problem, start + budget / 3, mixed)
            } else {
                None
            };
        let input = strengthened.as_ref().unwrap_or(&self.problem);
        let pooled = DIAGNOSTIC
            .then(|| capacity::pool(input, start + budget / 2))
            .flatten();
        let input = pooled.as_ref().map_or(input, |(q, _)| q);
        let folded = DIAGNOSTIC
            .then(|| exchangeable::fold(input, start + budget / 2))
            .flatten();
        if let Some(ps) = xepa_presolve::Presolver::default().presolve_until_with_threads(
            folded.as_ref().map_or(input, |(q, _)| q),
            Some(start + budget),
            self.config.threads,
        ) {
            self.stats.presolve_passes = ps.stats.passes;
            self.stats.presolve_tightenings = ps.stats.bounds_tightened;
            self.stats.presolve_interrupted = ps.stats.interrupted;
            if ps.infeasible || ps.unbounded {
                let status = if ps.infeasible && presolve_certificate::contradiction(&self.problem)
                {
                    self.global_lower_bound = f64::INFINITY;
                    MipStatus::Infeasible
                } else if ps.unbounded && presolve_certificate::recession(&self.problem) {
                    self.global_lower_bound = f64::NEG_INFINITY;
                    MipStatus::Unbounded
                } else {
                    self.stats.presolve_retries += 1;
                    return self.solve_remaining(start, limit);
                };
                self.stats.presolve_terminal_verified = true;
                self.stats.time_elapsed = start.elapsed();
                return self.build_result(status);
            }
            // Bound-only passes and strengthened rows can be valuable
            // even when presolve retains every original row and column.
            let mut tree = Self::with_config(ps.reduced.clone(), self.config.clone());
            tree.stats.lp_solves = self.stats.lp_solves;
            tree.stats.presolve_passes = self.stats.presolve_passes;
            tree.stats.presolve_tightenings = self.stats.presolve_tightenings;
            tree.stats.presolve_interrupted = self.stats.presolve_interrupted;
            // A reduced root can be reused only against the next reduced
            // matrix. Its row/column positions need not match the input.
            let mut memory = self
                .lp_solver
                .native_mut()
                .and_then(|lp| lp.root_memory.get_mut().take());
            let result = if let Some(mem) = memory.as_mut() {
                tree.with_root_memory(mem, |t| t.solve_remaining(start, limit))
            } else {
                tree.solve_remaining(start, limit)
            };
            if let Some(lp) = self.lp_solver.native_mut() {
                *lp.root_memory.get_mut() = memory;
            }
            // Even an unsuccessful lift consumes the shared node budget.
            self.stats = result.stats;
            // A stopped search may still carry a useful dual bound.
            if result.solution.is_none()
                && matches!(result.status, MipStatus::TimeLimit | MipStatus::NodeLimit)
            {
                self.global_lower_bound = result.lower_bound;
                self.stats.time_elapsed = start.elapsed();
                return self.build_result(result.status);
            }
            // Only accept a verified incumbent. In particular, a reduced
            // infeasibility or unboundedness claim is retried on the input.
            if let Some(sol) = result.solution {
                let mut x = ps.postsolve(&sol.x);
                for (v, &kind) in x.iter_mut().zip(&input.integrality) {
                    if kind != Integrality::Continuous && (*v - v.round()).abs() <= 1e-6 {
                        *v = v.round();
                    }
                }
                if folded
                    .as_ref()
                    .is_none_or(|(_, recovery)| recovery.lift(&mut x))
                    && pooled
                        .as_ref()
                        .is_none_or(|(_, recovery)| recovery.lift(&mut x))
                    && is_integer_feasible(&self.problem, &x)
                {
                    let cost = compute_objective(&self.problem, &x);
                    if cost.is_finite() {
                        // A failed numerical proof does not invalidate an
                        // independently feasible candidate. Preserve its
                        // cutoff even when the original rows need a retry.
                        if heuristics::valid_incumbent(&self.problem, &x) {
                            self.install_incumbent(x, cost);
                        } else {
                            self.update_incumbent(x, cost, &start);
                        }
                        if self.accept_reduced_proof(
                            result.status,
                            result.lower_bound,
                            sol.objective,
                            cost,
                        ) {
                            self.stats.time_elapsed = start.elapsed();
                            return self.build_result(result.status);
                        }
                    }
                }
            }
        }
        self.stats.presolve_retries += 1;
        self.solve_remaining(start, limit)
    }

    fn accept_reduced_proof(
        &mut self,
        status: MipStatus,
        bound: f64,
        reduced_cost: f64,
        original_cost: f64,
    ) -> bool {
        let tol = 1e-8 * original_cost.abs().max(1.);
        if !matches!(
            status,
            MipStatus::Optimal | MipStatus::TimeLimit | MipStatus::NodeLimit | MipStatus::Feasible
        ) || !reduced_cost.is_finite()
            || !original_cost.is_finite()
            || (original_cost - reduced_cost).abs() > tol
            || bound.is_nan()
            || bound > original_cost + tol
            || !self.best_objective.is_finite()
            || bound > self.best_objective + tol
        {
            return false;
        }
        let old = self.global_lower_bound;
        self.global_lower_bound = bound.min(self.best_objective);
        if status == MipStatus::Optimal && !self.certifies_incumbent() {
            self.global_lower_bound = old;
            return false;
        }
        true
    }

    /// Candidate generation cannot certify a tree. Check the incumbent in
    /// the original coordinates and use only an independent lower bound.
    fn close_at_bound(&mut self, x: Vec<f64>, bound: f64, start: Instant) -> Option<MipResult> {
        if !bound.is_finite()
            || !heuristics::valid_incumbent(&self.problem, &x)
            || xepa_core::execution::cancelled()
        {
            return None;
        }
        let cost = compute_objective(&self.problem, &x);
        let tolerance = self
            .config
            .abs_gap_tolerance
            .max(self.config.gap_tolerance * cost.abs());
        if !cost.is_finite() || cost < bound || cost - bound > tolerance {
            return None;
        }
        self.install_incumbent(x, cost);
        self.global_lower_bound = bound;
        self.stats.heuristic_solutions += 1;
        self.stats.time_elapsed = start.elapsed();
        Some(self.build_result(MipStatus::Optimal))
    }

    fn solve_remaining(&mut self, start: Instant, limit: Duration) -> MipResult {
        let budget = (limit.saturating_sub(start.elapsed()) / 40).min(Duration::from_millis(60));
        root_propagation::prepare(self, Instant::now() + budget);
        self.config.time_limit = limit.saturating_sub(start.elapsed());
        let mut result = self.solve_without_presolve();
        self.config.time_limit = limit;
        result.stats.time_elapsed = start.elapsed();
        result
    }

    /// Bypass general presolve for callers supplying their own reductions.
    pub fn solve_without_presolve(&mut self) -> MipResult {
        self.solve_with_root_rows(&[])
    }

    /// Reduce the next search budget to account for work done by the caller.
    pub fn cap_time_limit(&mut self, remaining: Duration) {
        self.config.time_limit = self.config.time_limit.min(remaining);
    }

    /// Supply an incumbent in original coordinates. Its objective is
    /// recomputed in the normalized minimization model.
    pub fn set_start(&mut self, x: Vec<f64>) -> bool {
        if x.len() != self.problem.num_cols || !is_integer_feasible(&self.problem, &x) {
            return false;
        }
        let value = compute_objective(&self.problem, &x);
        let before = self.best_objective;
        self.update_incumbent(x, value, &Instant::now());
        before > self.best_objective
    }

    /// Run an optional domain plugin (primal guide + optional certified lower
    /// bound) before general branch-and-cut. Every proposal is verified in
    /// original coordinates before updating the incumbent or global lower bound.
    pub fn solve_with_plugin(
        &mut self,
        plugin: &mut dyn DomainPlugin,
        hints: Option<&xepa_core::model::StructureHints>,
        mut callback: Option<&mut dyn FnMut(f64, f64, f64) -> bool>,
    ) -> MipResult {
        let start = Instant::now();
        let limit = self.config.time_limit;
        if limit.is_zero() || xepa_core::execution::cancelled() {
            return self.build_result(MipStatus::TimeLimit);
        }
        let skip = if self.maximize {
            Some("maximization")
        } else if !self.config.heuristics_enabled {
            Some("heuristics disabled")
        } else if self.config.node_limit == 0 {
            Some("zero node limit")
        } else if limit < Duration::from_secs(2) {
            Some("time limit below two seconds")
        } else {
            plugin.eligibility_error(&self.problem)
        };
        if let Some(reason) = skip {
            tracing::debug!(
                plugin = plugin.name(),
                reason,
                rows = self.problem.num_rows,
                cols = self.problem.num_cols,
                nnz = self.problem.a_matrix.nnz(),
                "Skipping domain plugin"
            );
            return match callback {
                Some(tick) => self.solve_monitored(tick),
                None => self.solve(),
            };
        }
        let mut stopped = |s: &Self| {
            callback.as_mut().is_some_and(|f| {
                f(
                    start.elapsed().as_secs_f64(),
                    s.best_objective,
                    s.global_lower_bound,
                )
            })
        };
        let interrupted = |s: &Self| {
            if s.best_solution.is_some() {
                MipStatus::Feasible
            } else {
                MipStatus::Unresolved
            }
        };
        if stopped(self) {
            return self.build_result(interrupted(self));
        }
        let p = &self.problem;
        let target = self.config.gap_tolerance;
        let deadline = start
            .checked_add(limit)
            .unwrap_or_else(|| start + Duration::from_secs(u32::MAX.into()));
        let proposal = xepa_core::execution::run(self.config.threads, || {
            plugin.seed(p, &p.a_matrix.to_csr(), hints, deadline, target)
        })
        .ok()
        .flatten();
        if std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "Xepa {} seed={:.3}s budget={:.3}s proposal={}",
                plugin.name(),
                start.elapsed().as_secs_f64(),
                limit.as_secs_f64(),
                proposal.is_some()
            );
        }
        if let Some(DomainProposal { x, lower_bound, .. }) = proposal
            && is_integer_feasible(&self.problem, &x)
        {
            let value = compute_objective(&self.problem, &x);
            self.update_incumbent(x, value, &start);
            if let Some(lower) = lower_bound.filter(|v| v.is_finite() && *v <= self.best_objective)
            {
                self.global_lower_bound = self.global_lower_bound.max(lower);
            }
            self.stats.time_elapsed = start.elapsed();
            let stop = stopped(self);
            if self.best_solution.is_some()
                && (self.gap() <= target
                    || self.best_objective - self.global_lower_bound
                        <= self.config.abs_gap_tolerance)
            {
                return self.build_result(MipStatus::Optimal);
            }
            if stop {
                return self.build_result(interrupted(self));
            }
        }
        let used = start.elapsed();
        // Even a zero-budget tree can trigger root preprocessing.
        if used >= limit || xepa_core::execution::cancelled() {
            self.stats.time_elapsed = used;
            return self.build_result(MipStatus::TimeLimit);
        }
        let remaining = limit.saturating_sub(used);
        if self.best_solution.is_some() && remaining < plugin.recovery_window(&self.problem, limit)
        {
            // The incumbent was checked above. Starting an unrestricted
            // root here can overrun the call before its first clock check.
            self.stats.time_elapsed = used;
            return self.build_result(MipStatus::Feasible);
        }
        self.config.time_limit = remaining;
        if std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "Xepa {} tree_budget={:.3}s",
                plugin.name(),
                self.config.time_limit.as_secs_f64()
            );
        }
        let mut result = if let Some(tick) = callback {
            self.solve_monitored(&mut |t, x, b| tick(used.as_secs_f64() + t, x, b))
        } else {
            self.solve_without_presolve()
        };
        self.config.time_limit = limit;
        result.stats.time_elapsed = start.elapsed();
        result
    }

    /// Coordinator-only callback. The two objectives are in user units.
    /// Return true to stop with the current bound and incumbent.
    pub fn solve_monitored(
        &mut self,
        mut callback: &mut dyn FnMut(f64, f64, f64) -> bool,
    ) -> MipResult {
        self.solve_observed(&mut callback)
    }

    /// Run the original-coordinate tree with synchronous callbacks. Keep
    /// the coordinator responsible for any requested node LP events.
    pub fn solve_observed(&mut self, callback: &mut dyn TreeObserver) -> MipResult {
        self.separate_rows = callback.separates_rows() && self.problem.is_mip();
        if self.separate_rows {
            // The original continuous fibers may have integral optima while
            // a later mandatory row makes the true recourse fractional.
            // Disable lifting before any child is enqueued or node pruned.
            // Keep it disabled while this solver may retain mandatory rows.
            self.rounding = integral::Rounding::Off;
        }
        if self.separate_rows
            && let Some(s) = self.best_solution.take()
        {
            self.proposal = Some((s.x, self.best_objective));
            self.best_objective = f64::INFINITY;
            self.lp_solver.set_cutoff(None);
        }
        let result = self.run_tree(&[], Some(callback));
        self.separate_rows = false;
        self.proposal = None;
        result
    }

    fn solve_with_root_rows(&mut self, deferred: &[Cut]) -> MipResult {
        self.run_tree(deferred, None)
    }

    fn run_tree(&mut self, deferred: &[Cut], progress: Option<&mut dyn TreeObserver>) -> MipResult {
        let start_time = Instant::now();
        self.root_point = None;
        self.progress_start = (!self.restricted_master
            && std::env::var("XEPA_MIP_PROGRESS").as_deref() == Ok("1"))
        .then_some(start_time);

        // The gap may have changed after construction, including on a
        // zero-gap proof restart. Refresh before any child LP is cloned.
        if let Some(native) = self.lp_solver.native_mut() {
            native.strict_proof = self.config.gap_tolerance <= 1e-8;
        }
        self.lp_solver
            .set_deadline(start_time.checked_add(self.config.time_limit));
        // If the problem has no integer variables, solve as LP
        if !self.problem.is_mip() {
            return self.solve_lp_only(start_time);
        }

        if self.native_presolve && self.config.metal_obbt > 0 {
            let budget = (self.config.time_limit / 12).min(Duration::from_secs(2));
            metal::tighten(
                std::sync::Arc::make_mut(&mut self.problem),
                self.config.metal_obbt,
                start_time + budget,
            );
        }

        if self.native_presolve
            && !self.structural_search
            && !self.restricted_master
            && progress.is_none()
            && self.restart_depth == 0
            && std::env::var("XEPA_ROOT_PORTFOLIO").as_deref() == Ok("1")
        {
            root_portfolio::prepare(self, start_time);
        }
        // Link and balance inequalities also apply without structural
        // routing. The routed tree already received these rows upstream.
        if DIAGNOSTIC
            && self.native_presolve
            && !self.structural_search
            && self.config.cuts_enabled
            && self.config.root_cut_rounds > 0
            && self.problem.num_rows <= 30000
            && self.problem.num_cols <= 30000
            && self.problem.num_integers() < self.problem.num_cols
            && self.problem.a_matrix.nnz() <= 500000
            && self.config.time_limit >= Duration::from_millis(500)
        {
            self.inventory =
                inventory::Inventory::recognize(&self.problem, &self.problem.a_matrix.to_csr());
            let initial = self.inventory.initial(4);
            if !initial.is_empty() {
                if self.config.heuristics_enabled && self.best_solution.is_none() {
                    let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 10)
                        .min(Duration::from_millis(400));
                    if let Some(x) = self
                        .inventory
                        .seed(&self.problem, self.config.threads, budget)
                    {
                        let z = compute_objective(&self.problem, &x);
                        self.update_incumbent(x, z, &start_time);
                    }
                }
                self.problem =
                    relaxation::augment_problem_with_cuts(&self.problem, &initial).into();
            }
        }
        let mut repaired_start = None;
        if self.config.heuristics_enabled
            && self.best_solution.is_none()
            && self.problem.num_cols >= 16
        {
            let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 25)
                .min(Duration::from_millis(120));
            let candidate = jump::repair(&self.problem, budget).or_else(|| {
                if !self.native_presolve || self.structural_search || self.problem.num_cols < 256 {
                    return None;
                }
                let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 40)
                    .min(Duration::from_millis(180));
                trail::linked(&self.problem, Instant::now() + budget)
            });
            if let Some(x) = candidate {
                let obj = compute_objective(&self.problem, &x);
                self.update_incumbent(x, obj, &start_time);
                if self.best_solution.is_some() {
                    self.stats.heuristic_solutions += 1;
                    repaired_start = Some(self.best_objective);
                }
            }
        }

        if self.structural_search
            && self.config.heuristics_enabled
            && let Some(inc) = self.best_solution.as_ref()
        {
            let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 3)
                .min(Duration::from_millis(6000));
            if DIAGNOSTIC
                && let Some(sol) = exchange::improve(&self.problem, &inc.x, Instant::now() + budget)
            {
                let cost = compute_objective(&self.problem, &sol);
                self.update_incumbent(sol, cost, &start_time);
                self.stats.heuristic_solutions += 1;
            }
        }

        // Preserve the singleton and two-row columns used by primal repair.
        // Add valid assignment cuts before creating the first LP session.
        if !deferred.is_empty() {
            self.problem = relaxation::augment_problem_with_cuts(&self.problem, deferred).into();
        }
        let mut cliques = if self.config.conflict_enabled {
            let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 50)
                .min(Duration::from_millis(40));
            literals::Cliques::build(&self.problem, &self.implications, Instant::now() + budget)
        } else {
            Default::default()
        };
        if self.config.conflict_enabled && self.native_presolve {
            self.domain.init(&self.problem);
        }
        if !self.separate_rows
            && self.native_presolve
            && self.config.cuts_enabled
            && self.problem.num_integers() >= 4
        {
            let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 100)
                .min(Duration::from_millis(30));
            self.sym = std::sync::Arc::new(symmetry::Symmetry::detect(
                &self.problem,
                Instant::now() + budget,
            ));
        }
        if DIAGNOSTIC
            && self.native_presolve
            && !self.structural_search
            && self.best_objective.is_finite()
            && self.config.cuts_enabled
            && self.config.root_cut_rounds > 0
        {
            let remaining = self.config.time_limit.saturating_sub(start_time.elapsed());
            let budget = if self.problem.a_matrix.nnz() > 100_000 {
                (remaining / 8).min(Duration::from_secs(1))
            } else {
                (remaining / 32).min(Duration::from_millis(240))
            };
            if let Some((bound, candidate)) =
                discrete::analyze(&self.problem, self.best_objective, Instant::now() + budget)
            {
                if self.config.heuristics_enabled
                    && let Some(x) = candidate
                {
                    let cost = compute_objective(&self.problem, &x);
                    let old = self.best_objective;
                    self.update_incumbent(x, cost, &start_time);
                    if self.best_objective < old {
                        self.stats.heuristic_solutions += 1;
                    }
                }
                self.global_lower_bound =
                    self.global_lower_bound.max(bound.min(self.best_objective));
            }
        }
        // Publish a finite box support before the first LP when possible.
        // Previous root multipliers are merely hints until priced against
        // the current rows, costs, domains and objective offset.
        if self.native_presolve && start_time.elapsed() < self.config.time_limit {
            let warm = self
                .lp_solver
                .native_mut()
                .and_then(|lp| lp.root_memory.get_mut().as_ref())
                .and_then(|mem| mem.reprice(&self.problem));
            for value in [safe_dual::box_bound(&self.problem), warm]
                .into_iter()
                .flatten()
            {
                if value.is_finite() && value <= self.best_objective {
                    self.global_lower_bound = self.global_lower_bound.max(value);
                }
            }
        }

        // Create root node
        let mut root = Node {
            id: self.next_node_id(),
            depth: 0,
            lower_bound: self.global_lower_bound,
            parent: None,
            branch_var: None,
            branch_value: 0.,
            branch_dir: BranchDirection::Down,
            local_bounds: BoundPath::default(),
        };
        self.sym.fix_root(root.local_bounds.append_to());
        self.node_queue.push(root);

        let status = self.search(
            start_time,
            &mut cliques,
            repaired_start,
            &mut subtree::Frontier::new(),
            false,
            progress,
        );
        self.stats.domain_deductions += self.domain.deductions;
        self.stats.learned_clauses += self.domain.count();
        self.stats.learning.merge(self.domain.stats);
        self.stats.symmetry_generators += self.sym.count();
        self.stats.time_elapsed = start_time.elapsed();
        self.build_result(status)
    }

    fn propagate_node(&mut self, n: &mut Node) -> bool {
        let count = n.local_bounds.len();
        let ok = self
            .domain
            .propagate(&self.problem, n.local_bounds.append_to());
        if let Some(j) = n.branch_var {
            self.branching_rule
                .observe_domain(j, n.local_bounds.len() - count, !ok);
        }
        ok
    }
    // Local workers run the same node processing and proof checks as the
    // coordinator. Only the coordinator can stop on the global relative gap.
    fn search(
        &mut self,
        start_time: Instant,
        cliques: &mut literals::Cliques,
        repaired_start: Option<f64>,
        frontier: &mut subtree::Frontier,
        worker: bool,
        mut progress: Option<&mut dyn TreeObserver>,
    ) -> MipStatus {
        let mut cursor = tree::Cursor::default();
        let mut last_cost = f64::INFINITY;
        let mut restart = restart::Schedule::default();
        // Refining an integral relaxation may change its primal objective
        // within tolerance. Retain its LP bound even after closing the node.
        let closed_bound = &mut frontier.closed;
        let unresolved_child = &mut frontier.unresolved;
        // Hybrid plunging: follow the preferred child to keep the warm simplex
        // basis hot and discover incumbents quickly, falling back to best-first.
        let next_plunge = &mut frontier.dives;
        let mut plunge_depth: usize = 0;
        let hybrid = std::env::var("XEPA_HYBRID_TREE").as_deref() != Ok("0");
        let mut selector = search::Selector::default();
        let serial_lns = !worker
            && self.native_presolve
            && self.config.threads == 1
            && self.config.heuristics_enabled
            && !self.separate_rows
            && progress.is_none()
            && self.problem.num_cols <= 50_000
            && self.problem.a_matrix.nnz() <= 650_000
            && std::env::var("XEPA_ADAPTIVE_LNS").as_deref() != Ok("0");
        if serial_lns {
            self.lns_policy.get_or_insert_with(Default::default);
        }
        let mut next_neighborhood = 128;
        let mut neighborhood_stride = 512usize;
        let mut neighborhood_round = 0;

        // Delaying the split can accelerate proofs but can also delay
        // incumbent discovery. Keep the alternative explicit until its
        // short-budget primal results hold up on the broader cohort.
        let warmup = self.config.threads > 1
            && self.config.heuristics_enabled
            && self.problem.num_cols >= 64
            && self.stats.nodes_explored == 0
            && std::env::var("XEPA_MIP_WARM_SPLIT").as_deref() == Ok("1");
        let use_subtrees = !worker
            && !progress.as_ref().is_some_and(|cb| cb.needs_node_events())
            && self.config.threads > 1
            && self.native_presolve
            && subtree::eligible(&self.problem);
        let mut gpu = if !worker
            && self.config.metal
            && self.config.heuristics_enabled
            && self.native_presolve
        {
            start_time
                .checked_add(self.config.time_limit)
                .and_then(|end| {
                    metal::Pool::spawn(
                        &self.problem,
                        self.best_solution.as_ref().map(|x| x.x.as_slice()),
                        end,
                    )
                })
        } else {
            None
        };
        let mut epoch = parallel::Epoch::default();
        // Commit every dispatched node before starting another epoch.
        loop {
            if let Some(pool) = &mut gpu {
                pool.poll(self, &start_time);
            }
            if let Some((x, cost)) = self.proposal.take()
                && let Some(cb) = progress.as_mut()
            {
                if self.screen_candidate(&mut **cb, x, cost).is_none() {
                    return MipStatus::Unresolved;
                }
            }
            if let Some(exchange) = &mut frontier.exchange {
                exchange.balance(self, next_plunge.len());
            }
            let need_serial_lns = self.best_solution.is_none()
                || !self.global_lower_bound.is_finite()
                || (self.best_objective - self.global_lower_bound)
                    > 0.02 * self.best_objective.abs().max(1.0);
            if serial_lns
                && need_serial_lns
                && self.stats.nodes_explored >= next_neighborhood
                && !(self.node_queue.is_empty() && next_plunge.is_empty())
            {
                let prev_best = self.best_objective;
                subtree::serial(self, cliques, start_time, neighborhood_round);
                neighborhood_round += 1;
                if self.best_objective < prev_best {
                    neighborhood_stride = 512;
                } else {
                    neighborhood_stride = (neighborhood_stride * 2).min(4096);
                }
                next_neighborhood = self
                    .stats
                    .nodes_explored
                    .saturating_add(neighborhood_stride);
            }
            self.discard_dominated_heap(start_time);
            *closed_bound = closed_bound.min(self.cutoff_bound);
            let before = self.stats.nodes_explored;
            let dispatch = !self.separate_rows
                && self.config.threads > 1
                && parallel::ready(
                    before,
                    self.node_queue.len() + next_plunge.len(),
                    self.stats.parallel_batches,
                    warmup,
                );
            if dispatch
                && use_subtrees
                && epoch.len() == 0
                && let Some(timeout) = epoch.subtrees(
                    self,
                    cliques,
                    next_plunge,
                    closed_bound,
                    unresolved_child,
                    start_time,
                )
            {
                plunge_depth = 0;
                if before / 1000 != self.stats.nodes_explored / 1000 {
                    self.log_progress(start_time, self.node_queue.len());
                }
                if timeout {
                    return MipStatus::TimeLimit;
                }
                if !self.node_queue.is_empty() && self.gap() <= self.config.gap_tolerance {
                    return MipStatus::Optimal;
                }
                continue;
            }
            let (mut node, mut prefetched) = if let Some((n, r)) = epoch.take(self) {
                (n, Some(r))
            } else if let Some(n) = next_plunge.pop_front() {
                (n, None)
            } else if let Some(n) =
                selector.pop(&mut self.node_queue, !hybrid || frontier.best_first)
            {
                plunge_depth = 0;
                (n, None)
            } else {
                break;
            };
            let queue_lb = self
                .node_queue
                .peek()
                .map_or(f64::INFINITY, |n| n.lower_bound);
            self.global_lower_bound = node
                .lower_bound
                .min(queue_lb)
                .min(*closed_bound)
                .min(epoch.bound())
                .min(parallel::minimum(next_plunge))
                .min(self.best_objective);
            self.global_lower_bound = restart.lift(self.global_lower_bound, self.best_objective);
            if let Some(tick) = progress.as_mut()
                && (self.best_objective != last_cost || self.stats.nodes_explored % 64 == 0)
            {
                last_cost = self.best_objective;
                let sign = if self.maximize { -1. } else { 1. };
                let event = MipProgressEvent {
                    seconds: start_time.elapsed().as_secs_f64(),
                    nodes: self.stats.nodes_explored,
                    incumbent: sign * last_cost,
                    bound: sign * self.global_lower_bound,
                };
                let best = self.best_solution.as_ref().map(|s| s.x.as_slice());
                match tick.progress(event, best) {
                    CallbackAction::Continue => {}
                    CallbackAction::Interrupt => {
                        self.node_queue.push(node);
                        return if best.is_some() {
                            MipStatus::Feasible
                        } else {
                            MipStatus::Unresolved
                        };
                    }
                    CallbackAction::InjectIncumbent(x) => {
                        self.set_start(x);
                    }
                }
            }
            // Check time limit
            if xepa_core::execution::cancelled() || start_time.elapsed() > self.config.time_limit {
                self.node_queue.push(node);
                return MipStatus::TimeLimit;
            }

            // A proof epoch may yield before exhausting its node quota.
            // Return the popped node exactly as on an ordinary node limit.
            let yield_worker = worker
                && self.config.parallel_mode != ParallelMode::Ordered
                && self
                    .lp_solver
                    .native_mut()
                    .is_some_and(|lp| lp.epoch_pivots.get() >= 100_000);
            if yield_worker || self.stats.nodes_explored >= self.config.node_limit {
                self.node_queue.push(node);
                return MipStatus::NodeLimit;
            }

            // Check if node can be pruned by bound
            if self.prune(node.lower_bound) {
                self.stats.nodes_pruned += 1;
                continue;
            }

            cursor.activate(&node.local_bounds);
            if prefetched.is_none() && self.best_objective.is_finite() {
                let cutoff = self.config.cutoff(self.best_objective);
                let count = node.local_bounds.apply_cutoff(cutoff, |v| self.prune(v));
                self.stats.inherited_reductions += count;
            }
            if prefetched.is_none()
                && (!self.sym.fix(node.local_bounds.append_to())
                    || !cliques.propagate(node.local_bounds.append_to()))
            {
                self.stats.nodes_pruned_conflict += 1;
                continue;
            }

            if prefetched.is_none()
                && self.config.conflict_enabled
                && self.lp_solver.native_mut().is_some()
                && !self.propagate_node(&mut node)
            {
                self.stats.nodes_pruned_conflict += 1;
                continue;
            }
            // Custom LP backends retain their own path-based analysis.
            if self.config.conflict_enabled && self.conflict_analyzer.num_clauses() > 0 {
                let (col_lower, col_upper) = self.get_effective_bounds(&node.local_bounds);
                if self.conflict_analyzer.should_prune(&col_lower, &col_upper) {
                    self.stats.nodes_pruned_conflict += 1;
                    continue;
                }
            }

            if prefetched.is_none()
                && let Some(parent) = node.parent
                && let Some(lp) = self.lp_solver.native_mut()
            {
                lp.restore_parent(parent);
            }
            // Process the node
            let is_root = node.depth == 0;
            if dispatch && prefetched.is_none() {
                prefetched = epoch.start(self, &node, cliques, next_plunge);
            }
            // While solving a batch the inherited node bound remains valid.
            let outcome = self.process_node(
                &mut node,
                is_root,
                &start_time,
                prefetched,
                cliques,
                &mut progress,
            );
            *closed_bound = closed_bound.min(self.cutoff_bound);
            match outcome {
                NodeResult::Reseparate => {
                    self.node_queue.push(node);
                    continue;
                }
                NodeResult::Interrupted => {
                    self.node_queue.push(node);
                    return MipStatus::Unresolved;
                }
                NodeResult::IntegerFeasible {
                    solution,
                    objective,
                    bound,
                } => {
                    if self.separate_rows
                        && let Some(cb) = progress.as_mut()
                    {
                        match self.screen_candidate(&mut **cb, solution, objective) {
                            Some(true) => *closed_bound = closed_bound.min(bound),
                            Some(false) => self.node_queue.push(node),
                            None => {
                                self.node_queue.push(node);
                                return MipStatus::Unresolved;
                            }
                        }
                        continue;
                    }
                    *closed_bound = closed_bound.min(bound);
                    // process_node has already rounded, repaired and validated
                    // this point. A second coordinate sweep can change the
                    // recourse cost after the proof tolerance was checked.
                    self.install_incumbent(solution, objective);
                }
                NodeResult::Fractional {
                    solution,
                    objective,
                    candidate,
                    certified_bounds,
                    ..
                } => {
                    if worker && let Some(j) = node.branch_var {
                        frontier.observations.push((
                            j,
                            node.branch_dir,
                            node.branch_value,
                            node.lower_bound,
                            objective,
                        ));
                    }
                    // Run heuristics: time-budgeted LP heuristics at root/periodically, fast rounding at every node
                    if self.config.heuristics_enabled {
                        if DIAGNOSTIC
                            && is_root
                            && (self.structural_search || self.native_presolve)
                            && (self.best_solution.is_none() || repaired_start.is_some())
                        {
                            let remaining =
                                self.config.time_limit.saturating_sub(start_time.elapsed());
                            let budget = (remaining / 10).min(Duration::from_millis(200));
                            if let Some(sol) =
                                partition::seed(&self.problem, &solution, budget, || {
                                    self.lp_solver.reduced_cost_hint()
                                })
                            {
                                let value = compute_objective(&self.problem, &sol);
                                self.update_incumbent(sol, value, &start_time);
                                self.stats.heuristic_solutions += 1;
                            }
                        }
                        if is_root && self.best_solution.is_none() {
                            let remaining =
                                self.config.time_limit.saturating_sub(start_time.elapsed());
                            let end = Instant::now() + (remaining / 4).min(Duration::from_secs(4));
                            if let Some(lp) = self.lp_solver.native_mut()
                                && let Some(x) = activation_dive::run(
                                    &self.problem,
                                    &solution,
                                    &lp.primal(&self.problem),
                                    &node.local_bounds,
                                    end,
                                )
                                && heuristics::valid_incumbent(&self.problem, &x)
                            {
                                let value = compute_objective(&self.problem, &x);
                                self.update_incumbent(x, value, &start_time);
                                self.stats.heuristic_solutions += 1;
                            }
                        }
                        let incumbent_ref = self.best_solution.as_ref().map(|s| s.x.as_slice());
                        let seeded_large = self.structural_search
                            && (self.problem.num_rows > 4096
                                || self.problem.a_matrix.values.len() >= 100_000)
                            && incumbent_ref.is_some()
                            && repaired_start != Some(self.best_objective)
                            // A costly early cover must not suppress LP-guided
                            // rounding when the relaxation costs less than half.
                            && !(is_root
                                && objective > 0.
                                && self.best_objective > 2. * objective
                                && self.problem.cost.iter().all(|&c| c > 0.)
                                && self.problem.col_lower.iter().all(|&v| v >= 0.)
                                && self.problem.col_upper.iter().all(|&v| v <= 1.)
                                && self.problem.num_integers() == self.problem.num_cols);
                        let remaining = self.config.time_limit.saturating_sub(start_time.elapsed());
                        let periodic_heur = self.stats.nodes_explored > 0
                            && self.stats.nodes_explored.is_multiple_of(256)
                            && (!worker || self.stats.nodes_explored >= 128);
                        let heur_sol = if !seeded_large && (is_root || periodic_heur) {
                            let heur_budget = if is_root {
                                (remaining / 8).min(Duration::from_millis(2000))
                            } else {
                                (remaining / 25).min(Duration::from_millis(200))
                            };
                            // Periodically spend one node's existing heuristic
                            // allowance on incumbent improvement. The trial is
                            // global and never supplies a bound for this node.
                            if !is_root
                                && !worker
                                && self.stats.nodes_explored > 0
                                && self.stats.nodes_explored.is_multiple_of(1024)
                                && let Some(seed) = incumbent_ref
                                && restricted::eligible(&self.problem)
                                && std::env::var("XEPA_PRIMAL_POLISH").as_deref() == Ok("1")
                            {
                                let end = Instant::now() + heur_budget;
                                trail::finish(
                                    &self.problem,
                                    Some(seed),
                                    Some(&solution),
                                    end,
                                    heur_budget / 8,
                                )
                            } else {
                                let trial = self
                                    .lp_solver
                                    .native_mut()
                                    .map(|lp| lp.primal(&self.problem));
                                let solver: &dyn LpSolver = match trial.as_ref() {
                                    Some(t) => t,
                                    None => self.lp_solver.as_ref(),
                                };
                                self.heuristic_manager.run_node(
                                    &self.problem,
                                    &solution,
                                    incumbent_ref,
                                    solver,
                                    &node.local_bounds,
                                    is_root,
                                    Some(heur_budget),
                                    diving::Hints {
                                        root: self.root_point.as_deref().or(Some(&solution)),
                                        incumbent: incumbent_ref,
                                        history: self.branching_rule.reliability_history(),
                                        domain: Some(&self.domain),
                                    },
                                )
                            }
                        } else {
                            use heuristics::{PrimalHeuristic, RoundingHeuristic};
                            RoundingHeuristic::new().run(&self.problem, &solution, incumbent_ref)
                        };
                        if let Some(sol) = heur_sol {
                            let heur_obj = compute_objective(&self.problem, &sol);
                            self.update_incumbent(sol, heur_obj, &start_time);
                            self.stats.heuristic_solutions += 1;
                        }
                    }

                    if is_root && self.native_presolve && self.problem.a_matrix.nnz() <= 150_000 {
                        self.stats.root_retired = self.age_cuts(&solution, true);
                    }
                    // Re-check bound pruning in case heuristics improved incumbent
                    if self.prune(objective) {
                        self.stats.nodes_pruned += 1;
                    } else {
                        // Branch and select plunging child if within plunge budget
                        // Keep searching for a stronger point while the
                        // pre-root repair is our only incumbent.
                        let max_plunge = if self.best_solution.is_none()
                            || repaired_start == Some(self.best_objective)
                        {
                            if self.problem.num_cols <= 2000 {
                                24
                            } else {
                                12
                            }
                        } else {
                            12
                        };
                        // Preserve early dives for primal discovery. After an
                        // incumbent exists, revisit the best bound frequently,
                        // with periodic deeper dives to refresh the incumbent.
                        let max_plunge = if self.best_solution.is_some()
                            && self.stats.nodes_explored >= 128
                            && self.stats.nodes_explored % 128 >= 16
                        {
                            2
                        } else {
                            max_plunge
                        };
                        let max_plunge = if hybrid {
                            search::plunge_limit(
                                self.best_solution.is_none()
                                    || repaired_start == Some(self.best_objective),
                                self.stats.nodes_explored,
                            )
                        } else {
                            max_plunge
                        };
                        if !worker
                            && progress.is_none()
                            && self.native_presolve
                            && !self.structural_search
                            && self.problem.num_cols >= restart::MIN_COLUMNS
                            && let Some(root) = restart.due(
                                is_root.then_some(objective),
                                self.best_objective,
                                self.stats.nodes_explored,
                            )
                            && let Some(status) =
                                self.restart_at_cutoff(start_time, root, &mut restart)
                        {
                            return status;
                        }
                        if !worker
                            && !is_root
                            && !self.separate_rows
                            && progress.is_none()
                            && self.config.conflict_enabled
                            && self.domain.unit_count() > 0
                            && self.global_lower_bound.is_finite()
                            && restart.general.should_restart(
                                self.stats.nodes_explored,
                                self.problem
                                    .integrality
                                    .iter()
                                    .filter(|&&t| t != Integrality::Continuous)
                                    .count(),
                                self.domain.unit_count(),
                                self.global_lower_bound,
                                self.domain.count(),
                            )
                        {
                            // True in-tree root restart: flush open nodes and re-seed a
                            // fresh root node preserving the proven global lower bound so
                            // accumulated global unit fixings and conflict clauses propagate
                            // from depth 0 across the entire search space.
                            self.node_queue.clear();
                            next_plunge.clear();
                            *closed_bound = f64::INFINITY;
                            let restart_root = Node {
                                id: self.next_node_id,
                                depth: 0,
                                lower_bound: self.global_lower_bound,
                                parent: None,
                                branch_var: None,
                                branch_value: 0.0,
                                branch_dir: BranchDirection::Down,
                                local_bounds: BoundPath::default(),
                            };
                            self.next_node_id += 1;
                            self.node_queue.push(restart_root);
                            plunge_depth = 0;
                            continue;
                        }
                        let rc_fixings = self.reduced_cost_fixings(&node, &solution, objective);
                        if hybrid && let Some(history) = self.branching_rule.reliability_history() {
                            node.local_bounds.estimate = objective
                                + history.completion_loss(
                                    &self.problem,
                                    &solution,
                                    candidate.variable,
                                );
                        } else {
                            node.local_bounds.estimate = objective;
                        }
                        if let Some(preferred) = self.branch_with_plunge(
                            &node,
                            &candidate,
                            certified_bounds,
                            objective,
                            &rc_fixings,
                            !frontier.best_first && plunge_depth < max_plunge,
                        ) {
                            if next_plunge.is_empty() {
                                plunge_depth += 1;
                            }
                            next_plunge.push_back(preferred);
                        }
                    }
                }
                NodeResult::Unresolved(reason) => {
                    if reason == LpStatus::TimeLimit
                        || start_time.elapsed() >= self.config.time_limit
                    {
                        self.node_queue.push(node);
                        return MipStatus::TimeLimit;
                    }
                    if is_root || !node.lower_bound.is_finite() {
                        if worker {
                            *closed_bound = closed_bound.min(node.lower_bound);
                            *unresolved_child = true;
                        }
                        return MipStatus::Unresolved;
                    }
                    // Continue on siblings without pruning the failed subtree.
                    // Carry its inherited bound through every gap computation,
                    // including tree exhaustion. Never learn a conflict here.
                    *closed_bound = closed_bound.min(node.lower_bound);
                    *unresolved_child = true;
                }
                NodeResult::Infeasible => {
                    // Learn from infeasibility
                    if self.config.conflict_enabled {
                        if let Some(lp) = self.lp_solver.native_mut() {
                            self.domain.stats.lp_infeasible += 1;
                            let augmented = lp.ray_model(&self.problem, self.cut_pool.cuts());
                            let scope = augmented.as_ref().unwrap_or(&self.problem);
                            lp.with_ray(|y| self.domain.ray(scope, y, &node.local_bounds));
                            let before = self.domain.count();
                            if let Some(c) = lp.explain(scope, &node.local_bounds) {
                                self.domain.add(&self.problem, c);
                                self.domain.stats.lp_clauses += self.domain.count() - before;
                            }
                        } else {
                            let bound_changes = self.build_bound_changes(&node);
                            self.conflict_analyzer.analyze_conflict(&bound_changes);
                        }
                    }
                }
                NodeResult::Pruned => {
                    self.stats.nodes_pruned += 1;
                }
                NodeResult::PrunedConflict => {
                    self.stats.nodes_pruned_conflict += 1;
                }
            }

            // A new incumbent or a certified lookahead bound can also
            // discard a child during branching, after the LP was solved.
            *closed_bound = closed_bound.min(self.cutoff_bound);
            cursor.reclaim(node.local_bounds);
            self.stats.nodes_explored += 1;

            // Update global lower bound across BOTH open queue and pending plunge node
            let open_lb = self
                .node_queue
                .peek()
                .map_or(f64::INFINITY, |n| n.lower_bound)
                .min(parallel::minimum(next_plunge))
                .min(epoch.bound());
            if open_lb.is_finite() {
                self.global_lower_bound = restart.lift(
                    open_lb.min(*closed_bound).min(self.best_objective),
                    self.best_objective,
                );
            }

            // Periodic progress logging
            if !worker && (self.stats.nodes_explored % 100 == 0 || self.stats.nodes_explored <= 5) {
                self.log_progress(
                    start_time,
                    self.node_queue.len() + epoch.len() + next_plunge.len(),
                );
            }

            // Check convergence
            if !worker
                && (!self.node_queue.is_empty() || !next_plunge.is_empty() || epoch.len() > 0)
                && self.gap() <= self.config.gap_tolerance
            {
                return MipStatus::Optimal;
            }
        }

        // Tree exhausted
        if self.best_solution.is_some() {
            self.global_lower_bound =
                restart.lift(self.best_objective.min(*closed_bound), self.best_objective);
            if self.best_objective - self.global_lower_bound <= self.config.abs_gap_tolerance
                || self.gap() <= self.config.gap_tolerance
            {
                MipStatus::Optimal
            } else {
                MipStatus::Unresolved
            }
        } else if *unresolved_child {
            self.global_lower_bound = *closed_bound;
            MipStatus::Unresolved
        } else {
            self.global_lower_bound = f64::INFINITY;
            MipStatus::Infeasible
        }
    }

    fn log_progress(&self, start_time: Instant, queued: usize) {
        if self.progress_start.is_none() {
            return;
        }
        let elapsed = start_time.elapsed().as_secs_f64();
        let ub_str = if self.best_solution.is_some() {
            format!("{:.6e}", self.best_objective)
        } else {
            "inf".to_string()
        };
        let gap_str = if self.gap().is_finite() {
            format!("{:.2}%", self.gap() * 100.0)
        } else {
            "inf".to_string()
        };
        eprintln!(
            "  [MIP] nodes={} queue={} LB={:.6e} UB={} gap={} cuts={} t={:.1}s",
            self.stats.nodes_explored,
            queued,
            self.global_lower_bound,
            ub_str,
            gap_str,
            self.stats.cuts_added,
            elapsed,
        );
    }

    /// Finish a rounded integer assignment in original coordinates.
    /// Coupled continuous columns can require a simultaneous move even
    /// when every coordinate by itself is blocked by a tight row.
    fn complete_incumbent(&self, x: &[f64], polish: bool, start: &Instant) -> Option<Vec<f64>> {
        // A repair on the base matrix can undo a mandatory lazy row.
        // Retrying that point without a new row would loop on the same LP.
        let allowed = |v: &[f64]| !self.separate_rows || self.cut_pool.respects_mandatory(v);
        if let Some(repaired) = heuristics::refine_recourse(&self.problem, x, polish)
            && allowed(&repaired)
        {
            return Some(repaired);
        }
        if self.separate_rows {
            let mut snapped = x.to_vec();
            for (j, &kind) in self.problem.integrality.iter().enumerate() {
                if kind != Integrality::Continuous {
                    snapped[j] = snapped[j].round();
                }
            }
            if heuristics::valid_incumbent(&self.problem, &snapped)
                && self.cut_pool.respects_mandatory(&snapped)
            {
                return Some(snapped);
            }
        }
        if heuristics::valid_incumbent(&self.problem, x) && allowed(x) {
            return Some(x.to_vec());
        }
        let left = self.config.time_limit.saturating_sub(start.elapsed());
        let end = Instant::now() + left.min(Duration::from_millis(100));
        if self.problem.num_rows > 5000 {
            return heuristics::project_recourse(&self.problem, x, end).filter(|v| allowed(v));
        }
        let mut fixed = x.to_vec();
        let mut free = Vec::new();
        for (j, &kind) in self.problem.integrality.iter().enumerate() {
            if kind == Integrality::Continuous {
                free.push(j);
            } else {
                fixed[j] = fixed[j].round();
            }
        }
        restricted::recourse(&self.problem, &fixed, &free, end)
            .filter(|v| allowed(v) && heuristics::valid_incumbent(&self.problem, v))
    }

    // An integral LP point does not close a node if its independently
    // repaired cost is still outside the allowed gap. Cuts may have a
    // small outward margin that matters at a near-zero objective.
    fn assess_cut_point(&self, r: &LpRelaxResult, start: &Instant) -> CutPoint {
        if r.status != LpStatus::Optimal
            || !r.objective.is_finite()
            || !is_integer_feasible(&self.problem, &r.solution)
        {
            return CutPoint::Keep;
        }
        let Some(x) = self.complete_incumbent(
            &r.solution,
            self.structural_search && self.config.heuristics_enabled,
            start,
        ) else {
            return CutPoint::Retry;
        };
        let value = compute_objective(&self.problem, &x);
        if !value.is_finite() {
            return CutPoint::Retry;
        }
        let cutoff = value.min(self.best_objective);
        let tolerance = self
            .config
            .abs_gap_tolerance
            .max(self.config.gap_tolerance * cutoff.abs());
        if cutoff - r.objective > tolerance {
            CutPoint::Repair(x, value)
        } else {
            CutPoint::Keep
        }
    }

    /// Process a single node: solve LP relaxation, apply cuts, check integrality.
    fn process_node(
        &mut self,
        node: &mut Node,
        is_root: bool,
        start_time: &Instant,
        mut prefetched: Option<LpRelaxResult>,
        cliques: &mut literals::Cliques,
        progress: &mut Option<&mut dyn TreeObserver>,
    ) -> NodeResult {
        // Reoptimize on the same basis, without a detour through the
        // queue, parent checkpoint or proof-worker dispatch. A bounded
        // chain preserves scheduling fairness. Custom LP or callback
        // clients retain the original branch and event sequence.
        let mut pass = 0;
        loop {
            let outcome = self.process_relaxation(
                node,
                is_root && pass == 0,
                start_time,
                prefetched.take(),
                cliques,
                progress,
                pass > 0,
            );
            let NodeResult::Fractional {
                ref forced,
                objective,
                ..
            } = outcome
            else {
                return outcome;
            };
            if forced.is_empty()
                || pass >= 8
                || progress.is_some()
                || self.lp_solver.native_mut().is_none()
                || start_time.elapsed() >= self.config.time_limit
                || xepa_core::execution::cancelled()
            {
                return outcome;
            }
            node.lower_bound = node.lower_bound.max(objective);
            node.local_bounds.append_to().extend_from_slice(forced);
            pass += 1;
            self.stats.probe_reductions += forced.len();
            if !cliques.propagate(node.local_bounds.append_to())
                || (self.config.conflict_enabled
                    && !self
                        .domain
                        .propagate(&self.problem, node.local_bounds.append_to()))
            {
                return NodeResult::PrunedConflict;
            }
        }
    }

    fn process_relaxation(
        &mut self,
        node: &mut Node,
        is_root: bool,
        start_time: &Instant,
        prefetched: Option<LpRelaxResult>,
        cliques: &mut literals::Cliques,
        progress: &mut Option<&mut dyn TreeObserver>,
        reoptimizing: bool,
    ) -> NodeResult {
        let root_timer = is_root.then(Instant::now);
        // Solve LP relaxation (with cuts if available)
        // While the root LP establishes the first proof bound, try an
        // independent discrete repair. Its output never supplies a bound.
        let mut proposal = None;
        let local_solve = prefetched.is_none();
        // Reserve a small part of the first relaxation for certifying
        // interrupted prices. Release it immediately for a completed LP.
        // Structural runs have a separate postprocessing budget.
        let restore = if local_solve
            && is_root
            && self.native_presolve
            && !self.structural_search
            && progress.is_none()
            && self.config.time_limit >= Duration::from_secs(1)
            && let Some(end) = start_time.checked_add(self.config.time_limit)
            && let Some(lp) = self.lp_solver.native_mut()
        {
            let left = end.saturating_duration_since(Instant::now());
            let reserve = (left / 100).min(Duration::from_millis(150));
            Some((lp.limit_deadline(end - reserve), end))
        } else {
            None
        };
        let lp_result = prefetched.unwrap_or_else(|| {
            let node = &*node;
            let active_cuts = self.cut_pool.cuts();
            self.stats.lp_solves += 1;
            if is_root
                && self.config.threads > 1
                && self.config.heuristics_enabled
                && self.best_solution.is_none()
                && self.problem.num_cols >= 96
                && let Some(native) = self.lp_solver.native_mut()
            {
                let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 40)
                    .min(Duration::from_millis(120));
                let token = xepa_core::execution::token();
                let p = &self.problem;
                let primal_stop = token.clone();
                let (lp, x) = rayon::join(
                    move || {
                        xepa_core::execution::with_stop(token, || {
                            native.solve_node(p, &node.local_bounds, active_cuts)
                        })
                    },
                    || {
                        xepa_core::execution::with_stop(primal_stop, || {
                            trail::portfolio(p, None, budget, f64::INFINITY)
                        })
                    },
                );
                proposal = x;
                return lp;
            }
            self.lp_solver
                .solve_node(&self.problem, &node.local_bounds, active_cuts)
        });

        if let Some((previous, end)) = restore {
            self.lp_solver.set_deadline(previous);
            if lp_result.status == LpStatus::TimeLimit && !xepa_core::execution::cancelled() {
                let prices = self.lp_solver.take_interrupted_root().map(|(_, y)| y);
                if let Some(bound) = safe_dual::interrupted(&self.problem, prices, end)
                    && bound <= self.best_objective
                {
                    // No status upgrade, pruning, or transfer of LP state.
                    self.global_lower_bound = self.global_lower_bound.max(bound);
                }
            }
        }

        // The incumbent can improve after a worker starts. Recheck the
        // certificate against the coordinator's cutoff before accepting it.
        if lp_result.status == LpStatus::Cutoff
            && lp_result.objective.is_finite()
            && self.prune(lp_result.objective)
        {
            return NodeResult::Pruned;
        }

        let active_cuts = self.cut_pool.cuts();
        let has_optional_cuts = active_cuts
            .iter()
            .any(|c| c.cut_type != cuts::CutType::Callback);
        // Epoch::take installs the producing LP session for a prefetched
        // result. Reject stale proofs when the cut prefix has changed.
        let certified = !active_cuts.is_empty()
            && lp_result.status == LpStatus::Infeasible
            && self
                .lp_solver
                .native_mut()
                .is_some_and(|lp| lp.certify_cut_ray(active_cuts));
        let retry = !certified
            && has_optional_cuts
            && lp_result.status != LpStatus::TimeLimit
            && (lp_result.status != LpStatus::Optimal
                || !matches!(
                    self.assess_cut_point(&lp_result, start_time),
                    CutPoint::Keep
                ));
        let lp_result = if retry {
            // Mandatory callback cuts define the true feasible set and must NEVER be dropped.
            let mandatory: Vec<Cut> = active_cuts
                .iter()
                .filter(|c| c.cut_type == cuts::CutType::Callback)
                .cloned()
                .collect();
            let fallback = self
                .lp_solver
                .solve_node(&self.problem, &node.local_bounds, &mandatory);
            self.stats.lp_solves += 1;
            fallback
        } else {
            lp_result
        };

        // Outward-rounded deductions can leave very narrow continuous
        // intervals. If both the warm and fresh basis failed, relax only
        // those derived intervals and retry on the original rows. Branch
        // decisions and discrete domain reductions remain in force.
        let lp_result = if lp_result.status == LpStatus::Error
            && self.lp_solver.native_mut().is_some()
            && node
                .local_bounds
                .iter()
                .any(|&(j, _, _)| self.problem.integrality[j] == Integrality::Continuous)
        {
            let discrete: Vec<_> = node
                .local_bounds
                .iter()
                .copied()
                .filter(|&(j, _, _)| self.problem.integrality[j] != Integrality::Continuous)
                .collect();
            self.stats.lp_solves += 1;
            self.lp_solver.solve_node(&self.problem, &discrete, &[])
        } else {
            lp_result
        };

        if let Some(start) = root_timer {
            self.stats.initial_lp_time = start.elapsed();
        }
        if let Some(x) = proposal {
            let cost = compute_objective(&self.problem, &x);
            self.update_incumbent(x, cost, start_time);
            if self.best_solution.is_some() {
                self.stats.heuristic_solutions += 1;
            }
        }
        match lp_result.status {
            LpStatus::Optimal
                if lp_result.objective.is_finite()
                    && lp_result.solution.len() == self.problem.num_cols
                    && lp_result.solution.iter().all(|v| v.is_finite()) => {}
            LpStatus::Cutoff
                if lp_result.objective.is_finite() && self.prune(lp_result.objective) =>
            {
                return NodeResult::Pruned;
            }
            LpStatus::Infeasible => return NodeResult::Infeasible,
            status => return NodeResult::Unresolved(status),
        }

        let mut objective = lp_result.objective;
        let mut solution = lp_result.solution;
        if let Some(cb) = progress.as_mut()
            && cb.stop_at_lp(&solution)
        {
            return if self.inject_rows(&mut **cb) {
                NodeResult::Reseparate
            } else {
                NodeResult::Interrupted
            };
        }

        if is_root
            && (self.structural_search
                || self.config.threads > 1
                || self.config.metal
                || self.lns_policy.is_some())
            && self.config.heuristics_enabled
            && (self.problem.num_cols <= 50000 || self.config.metal)
        {
            self.root_point = Some(solution.clone());
        }
        if !reoptimizing && let Some(j) = node.branch_var {
            self.branching_rule.update(
                j,
                node.branch_dir,
                node.branch_value,
                node.lower_bound,
                objective,
            );
        }
        // Check pruning by bound
        if self.prune(objective) {
            // Witzig–Gleixner dual-proof conflict analysis on bound-pruned nodes.
            if self.config.conflict_enabled
                && !is_root
                && self.best_solution.is_some()
                && !node.local_bounds.is_empty()
                && let Some(lp) = self.lp_solver.native_mut()
                && let Some(clause) = lp.explain_bound(
                    &self.problem,
                    &node.local_bounds,
                    self.config.cutoff(self.best_objective),
                )
            {
                let before = self.domain.count();
                self.domain.add(&self.problem, clause);
                self.domain.stats.lp_clauses += self.domain.count() - before;
            }
            return NodeResult::Pruned;
        }

        if is_root
            && self.native_presolve
            && self.config.heuristics_enabled
            && !self.separate_rows
            && self.best_solution.is_none()
        {
            let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 8)
                .min(Duration::from_millis(1200));
            if let Some(x) =
                activation_dive::support::dive(&self.problem, &solution, Instant::now() + budget)
            {
                let cost = compute_objective(&self.problem, &x);
                self.update_incumbent(x, cost, start_time);
                self.stats.heuristic_solutions += usize::from(self.best_solution.is_some());
                if self.prune(objective) {
                    return NodeResult::Pruned;
                }
            }
        }

        if is_root
            && self.structural_search
            && self.config.heuristics_enabled
            && (self.best_solution.is_none()
                || self.best_objective > objective + self.config.abs_gap_tolerance)
        {
            let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 18)
                .min(Duration::from_millis(380));
            // Preserve the dedicated exact-partition start and leave expensive
            // dense relaxations their time for LP-based rounding.
            if self.problem.a_matrix.values.len() <= 3_000_000
                && !(self.problem.num_cols <= 40000
                    && self
                        .problem
                        .row_lower
                        .iter()
                        .chain(&self.problem.row_upper)
                        .all(|&v| v == 1.))
                && let Some(x) =
                    trail::portfolio(&self.problem, Some(&solution), budget, self.best_objective)
            {
                let v = compute_objective(&self.problem, &x);
                self.update_incumbent(x, v, start_time);
                self.stats.heuristic_solutions += 1;
                if self.prune(objective) {
                    return NodeResult::Pruned;
                }
            }
            let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 10)
                .min(Duration::from_millis(300));
            let started = Instant::now();
            self.improve_cover(&solution, start_time, started + budget / 2);
            if DIAGNOSTIC {
                let repair_budget = if lot_dive::candidate(&self.problem) {
                    (self.config.time_limit.saturating_sub(start_time.elapsed()) / 6)
                        .min(Duration::from_secs(5))
                } else {
                    budget.saturating_sub(started.elapsed())
                };
                if let Some(sol) = self.lp_solver.activation_seed(&solution, repair_budget) {
                    let cost = compute_objective(&self.problem, &sol);
                    self.update_incumbent(sol, cost, &Instant::now());
                    self.stats.heuristic_solutions += 1;
                }
            }
        }

        if is_root
            && self.native_presolve
            && !self.structural_search
            && self.config.heuristics_enabled
        {
            // LP-guided ejection search can improve a cover even if a
            // greedy incumbent was already available before the root LP.
            if DIAGNOSTIC
                && self.problem.num_cols >= 4 * self.problem.num_rows
                && (4..=8192).contains(&self.problem.num_rows)
                && self.problem.cost.iter().all(|&c| c > 0.)
            {
                let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 20)
                    .min(Duration::from_millis(150));
                self.improve_cover(&solution, start_time, Instant::now() + budget);
                if self.prune(objective) {
                    return NodeResult::Pruned;
                }
            }

            if DIAGNOSTIC {
                let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 15)
                    .min(Duration::from_millis(1200));
                if let Some(x) = packing_start::start(
                    &self.problem,
                    &solution,
                    objective,
                    self.best_objective,
                    Instant::now() + budget,
                ) {
                    let cost = compute_objective(&self.problem, &x);
                    let previous = self.best_objective;
                    self.update_incumbent(x, cost, start_time);
                    self.stats.heuristic_solutions += usize::from(self.best_objective < previous);
                    if self.prune(objective) {
                        return NodeResult::Pruned;
                    }
                }
            }
        }
        // Charge an initial fixed-charge repair to the primal budget.
        // Keep the original LP point and basis available for separation.
        if DIAGNOSTIC
            && is_root
            && self.native_presolve
            && !self.structural_search
            && self.config.heuristics_enabled
            && self.best_solution.is_none()
            && self.problem.num_integers() < self.problem.num_cols
        {
            let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 25)
                .min(Duration::from_millis(200));
            if let Some(x) = self.lp_solver.activation_seed(&solution, budget) {
                let cost = compute_objective(&self.problem, &x);
                self.update_incumbent(x, cost, start_time);
            }
        }

        // A failed fixed-integer LP repair need not preclude a feasible
        // nearby assignment. Search reversible domains around the LP
        // point before spending the balance of the root budget on cuts.
        if is_root
            && self.native_presolve
            && !self.structural_search
            && self.config.heuristics_enabled
            && self.best_solution.is_none()
            && !is_integer_feasible(&self.problem, &solution)
        {
            let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 32)
                .min(Duration::from_millis(320));
            if let Some(x) =
                trail::portfolio(&self.problem, Some(&solution), budget, self.best_objective)
            {
                let value = compute_objective(&self.problem, &x);
                self.update_incumbent(x, value, start_time);
                if self.best_solution.is_some() {
                    self.stats.heuristic_solutions += 1;
                }
                if self.prune(objective) {
                    return NodeResult::Pruned;
                }
            }
        }

        // Each descendant cut must be derived on the global domains.
        // Node tableau multipliers must be reaggregated on original rows.
        let start_round = Instant::now();
        if !is_root
            && self.native_presolve
            && self.stats.nodes_explored > 0
            && self.stats.nodes_explored % 8 == 0
        {
            self.age_cuts(&solution, false);
        }
        let eligible = self.native_presolve
            && self.config.root_cut_rounds > 0
            && self.problem.a_matrix.values.len() <= 150000
            && self.cut_pool.room_for_round()
            && ((node.depth <= 2 && (self.stats.tree_cut_rounds < 2 || self.cut_progress > 0.))
                || (node.depth <= 12
                    && self.stats.nodes_explored > 0
                    && self.stats.nodes_explored % 16 == 0
                    && self.cut_progress > 0.))
            && self.cut_time < start_time.elapsed() / 8 + Duration::from_millis(25);
        if self.config.cuts_enabled && (is_root || eligible) {
            let before_round = objective;
            let max_rounds = if is_root {
                self.config.root_cut_rounds
            } else {
                1
            };
            let remaining = self.config.time_limit.saturating_sub(start_time.elapsed());
            // Charge separation in proportion to the cost of a relaxation.
            // Earn a larger budget when consecutive rounds improve the bound.
            let hard_end = start_round + remaining / if is_root { 4 } else { 40 };
            let quantum = self.stats.initial_lp_time.max(Duration::from_millis(25));
            let mut cut_deadline =
                hard_end.min(start_round + quantum * if is_root { 4 } else { 1 });
            // Degenerate bases can need multiple separators to move the
            // objective. Keep the last improving relaxation for rollback.
            let mut stalled = None;
            for _round in 0..max_rounds {
                if Instant::now() >= cut_deadline
                    || (is_root
                        && stalled.is_some()
                        && self.cut_policy.as_ref().is_some_and(|p| p.stop_root()))
                {
                    break;
                }
                if is_root && stalled.is_none() && self.cut_pool.len() > 192 {
                    self.age_cuts(&solution, false);
                }
                let round_begin = Instant::now();
                let gap_scale =
                    if self.best_objective.is_finite() && self.best_objective > objective {
                        self.best_objective - objective
                    } else {
                        before_round.abs().max(1.)
                    };
                let new_cuts = self.generate_cuts(&solution, is_root, cut_deadline);
                if new_cuts.is_empty() || Instant::now() >= cut_deadline {
                    break;
                }

                // Add cuts to the pool
                let pool_before = self.cut_pool.len();
                let mut added = 0;
                for cut in new_cuts {
                    // CutPool::add can reorder at capacity. Preserve the
                    // full old prefix until the new LP passes validation.
                    if self.cut_pool.is_full() {
                        break;
                    }
                    if self.cut_pool.add(cut, self.problem.num_cols) {
                        added += 1;
                    }
                }
                self.stats.cuts_added += added;

                if added == 0 {
                    break;
                }

                // Keep an expensive trial repair inside the separation
                // budget. A worker may already have an earlier deadline.
                let old_deadline = self
                    .lp_solver
                    .native_mut()
                    .map(|lp| lp.limit_deadline(cut_deadline));
                let measured = Instant::now();
                if let Some(lp) = self.lp_solver.native_mut() {
                    lp.start_cut_work(self.problem.num_rows + pool_before);
                }
                let all_cuts = self.cut_pool.cuts();
                let lp_result2 =
                    self.lp_solver
                        .solve_node(&self.problem, &node.local_bounds, all_cuts);
                self.stats.cut_lp_time += measured.elapsed();
                if let Some(lp) = self.lp_solver.native_mut() {
                    let work = lp.finish_cut_work();
                    self.stats.cut_lp_pivots += work.pivots;
                    self.stats.cut_lp_refactors += work.refactors;
                    self.stats.cut_lp_factor += work.factor;
                    if lp_result2.status == LpStatus::Optimal && work.prices.len() == added {
                        if let Some(policy) = self.cut_policy.as_mut() {
                            policy.observe(
                                is_root,
                                &self.cut_pool.cuts()[pool_before..],
                                &work.prices,
                                work.pivots,
                                work.refactors,
                                lp_result2.objective - objective,
                                gap_scale,
                            );
                        }
                        // A nonzero shadow price identifies a marginally
                        // useful row. Joint gains cannot be split uniquely.
                        self.stats.priced_cuts +=
                            work.prices.iter().filter(|v| v.abs() > 1e-9).count();
                    }
                }
                if let Some(old) = old_deadline {
                    self.lp_solver.set_deadline(old);
                }
                self.stats.lp_solves += 1;

                if lp_result2.status == LpStatus::Cutoff
                    && lp_result2.objective.is_finite()
                    && self.prune(lp_result2.objective)
                {
                    return NodeResult::Pruned;
                }
                if lp_result2.status == LpStatus::Infeasible
                    && self
                        .lp_solver
                        .native_mut()
                        .is_some_and(|lp| lp.certify_cut_ray(self.cut_pool.cuts()))
                {
                    self.stats.cut_ray_proofs += 1;
                    return NodeResult::Infeasible;
                }
                if lp_result2.status != LpStatus::Optimal {
                    // Cut-augmented LP failed numerically — roll back this round
                    // rather than keeping cuts that hurt LP stability.
                    self.cut_pool.truncate(pool_before);
                    if let Some(lp) = self.lp_solver.native_mut() {
                        lp.discard_prices();
                    }
                    self.stats.cuts_added = self.stats.cuts_added.saturating_sub(added);
                    break;
                }

                // A rounded cut may leave an almost-integral LP point
                // whose repaired cost still misses the proof tolerance.
                // Retain its primal improvement, then branch on the last
                // fractional relaxation instead of closing with a gap.
                let point = self.assess_cut_point(&lp_result2, start_time);
                if !matches!(point, CutPoint::Keep) {
                    if let CutPoint::Repair(x, value) = point {
                        self.install_incumbent(x, value);
                    }
                    self.cut_pool.truncate(pool_before);
                    if let Some(lp) = self.lp_solver.native_mut() {
                        lp.discard_prices();
                    }
                    self.stats.cuts_added = self.stats.cuts_added.saturating_sub(added);
                    break;
                }

                // Check if objective improved meaningfully (or became integer-feasible)
                let old_obj = objective;
                let gain = lp_result2.objective - old_obj;
                let min_gain = 1e-6 * old_obj.abs().max(1.0);
                if gain <= min_gain && !is_integer_feasible(&self.problem, &lp_result2.solution) {
                    let (round, _, _, _) = stalled
                        .get_or_insert_with(|| (_round, pool_before, objective, solution.clone()));
                    if _round - *round >= 3 || gain < -min_gain {
                        break;
                    }
                } else {
                    stalled = None;
                    if gain > min_gain {
                        // On a priced restart we already have a checked
                        // incumbent. Reward substantial gap closure with
                        // enough time to separate and reoptimize again.
                        // Measuring just the LP repair can starve the
                        // following round when separation dominates.
                        let cost = if is_root
                            && self.restart_depth > 0
                            && gain >= 0.05 * (self.best_objective - old_obj)
                        {
                            round_begin.elapsed().max(quantum) * 3
                        } else {
                            measured.elapsed().max(quantum)
                        };
                        cut_deadline = hard_end.min(cut_deadline + cost * 2);
                    }
                }

                objective = lp_result2.objective;
                solution = lp_result2.solution;
                if is_root
                    && self.config.heuristics_enabled
                    && self.stats.projected_covers > 0
                    && let Some(x) = aggregate::recover(
                        &self.problem,
                        &solution,
                        self.best_objective,
                        cut_deadline.min(Instant::now() + Duration::from_millis(40)),
                    )
                {
                    let old = self.best_objective;
                    let value = compute_objective(&self.problem, &x);
                    self.update_incumbent(x, value, start_time);
                    if self.best_objective < old {
                        self.stats.heuristic_solutions += 1;
                    }
                }

                // A verified incumbent can close the whole root even when
                // the relaxation's own near-integer vector fails repair.
                // Preserve the actual relaxation bound in the reported gap.
                if is_root
                    && let Some(inc) = &self.best_solution
                    && self.best_objective.abs() >= 1e-12
                    && (self.best_objective - objective).abs()
                        <= self.config.gap_tolerance * self.best_objective.abs()
                {
                    self.stats.root_relaxation = Some((before_round, objective));
                    self.stats.root_separation_time = start_round.elapsed();
                    return NodeResult::IntegerFeasible {
                        solution: inc.x.clone(),
                        objective: self.best_objective,
                        bound: objective,
                    };
                }
                if self.prune(objective) {
                    if is_root {
                        self.stats.root_relaxation = Some((before_round, objective));
                        self.stats.root_separation_time = start_round.elapsed();
                    }
                    return NodeResult::Pruned;
                }
            }
            if let Some((_, n, z, point)) = stalled {
                self.stats.cuts_added = self
                    .stats
                    .cuts_added
                    .saturating_sub(self.cut_pool.len() - n);
                self.cut_pool.truncate(n);
                // Never combine prices from a discarded LP with the
                // restored objective when reducing the child domains.
                if let Some(lp) = self.lp_solver.native_mut() {
                    lp.discard_prices();
                }
                objective = z;
                solution = point;
            }
            self.stats.cut_gain += (objective - before_round).max(0.) / before_round.abs().max(1.);
            if is_root {
                self.stats.root_relaxation = Some((before_round, objective));
                self.stats.root_separation_time = start_round.elapsed();
            } else {
                self.stats.tree_cut_rounds += 1;
                self.cut_time += start_round.elapsed();
                self.cut_progress +=
                    (objective - before_round).max(0.) / before_round.abs().max(1.);
            }
        }

        // A stronger root often leaves only a few fractional decisions.
        // Fix them on an isolated warm copy, and reoptimize the entire
        // continuous recourse. Never use its local dual for pruning.
        if is_root
            && self.native_presolve
            && self.config.heuristics_enabled
            && !self.separate_rows
            && self.problem.num_integers() < self.problem.num_cols
            && self
                .stats
                .root_relaxation
                .is_some_and(|(a, b)| b > a + 1e-8)
            && !is_integer_feasible(&self.problem, &solution)
        {
            let budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 100)
                .min(Duration::from_millis(60));
            if let Some(native) = self.lp_solver.native_mut()
                && let Some(x) = selection::repair(
                    &self.problem,
                    native,
                    &solution,
                    self.best_solution.as_ref().map(|s| s.x.as_slice()),
                    Instant::now() + budget,
                )
            {
                let cost = compute_objective(&self.problem, &x);
                let old = self.best_objective;
                self.update_incumbent(x, cost, start_time);
                self.stats.heuristic_solutions += usize::from(self.best_objective < old);
                if self.prune(objective) {
                    return NodeResult::Pruned;
                }
            }
        }

        // Check integrality
        if is_integer_feasible(&self.problem, &solution) {
            let incumbent = compute_objective(&self.problem, &solution);
            if (incumbent - objective).abs() > 1e-7 * incumbent.abs().max(1.) {
                return NodeResult::Unresolved(LpStatus::Error);
            }
            // Retain the certified LP bound. Only a repaired integer
            // point can supply the incumbent or close this node.
            let Some(solution) = self.complete_incumbent(
                &solution,
                self.structural_search && self.config.heuristics_enabled,
                start_time,
            ) else {
                return NodeResult::Unresolved(LpStatus::Error);
            };
            let incumbent = compute_objective(&self.problem, &solution);
            if !incumbent.is_finite() {
                return NodeResult::Unresolved(LpStatus::Error);
            }
            return NodeResult::IntegerFeasible {
                solution,
                objective: incumbent,
                bound: objective,
            };
        }

        if self.problem.num_rows >= 32
            && let Some(lp) = self.lp_solver.native_mut()
        {
            lp.remember(node.id);
        }
        // A split within an interchangeable block may only change the
        // assignment of ranks. Use the unmodified LP point for scoring.
        let fallback = self.branching_rule.select_preferred(
            &solution,
            &self.problem,
            objective,
            self.sym.ordered_members(),
        );
        let best = match self.lookahead(
            node,
            &solution,
            objective,
            fallback.as_ref(),
            start_time,
            cliques,
        ) {
            Ok(candidate) => candidate,
            Err(lookahead::Fathomed) => return NodeResult::Pruned,
        };
        if !best.proofs.is_empty() && self.lp_solver.native_mut().is_some() {
            node.local_bounds.remember(best.proofs);
        }
        if let Some(candidate) = best.candidate {
            let certified_bounds = [candidate.down_bound, candidate.up_bound];
            NodeResult::Fractional {
                solution,
                objective,
                candidate,
                certified_bounds,
                forced: best.forced,
            }
        } else if let Some(candidate) = fallback {
            NodeResult::Fractional {
                solution,
                objective,
                candidate,
                certified_bounds: [None, None],
                forced: vec![],
            }
        } else {
            NodeResult::Unresolved(LpStatus::Error)
        }
    }

    fn age_cuts(&mut self, solution: &[f64], reserve: bool) -> usize {
        if self.cut_pool.is_empty() {
            return 0;
        }
        if let Some(lp) = self.lp_solver.native_mut() {
            return lp.age_cuts(&mut self.cut_pool, solution, reserve);
        }
        if reserve {
            self.cut_pool.reserve_tree(solution, None)
        } else {
            let before = self.cut_pool.len();
            self.cut_pool.retire_inactive(solution, None);
            before - self.cut_pool.len()
        }
    }

    /// Generate cuts from all cut generators for the current LP solution.
    fn generate_cuts(&mut self, solution: &[f64], root: bool, deadline: Instant) -> Vec<Cut> {
        let (cmir, graph, gen_cuts) = &**self.separator.get_or_insert_with(|| {
            let c = cmir::CmirSeparator::new(&self.problem);
            let g = if self.problem.a_matrix.values.len() <= 500000 {
                separation::Graph::build(&self.problem, &c.csr)
            } else {
                Default::default()
            };
            let gc = general_cuts::GeneralCutCache::build(&self.problem);
            std::sync::Arc::new((c, g, gc))
        });
        let mut all_cuts = CoverCutGenerator::new().separate(&self.problem, solution, &cmir.csr);
        all_cuts.extend(parity::separate_cached(&self.problem, solution, &cmir.csr));
        all_cuts.extend(cmir.separate(&self.problem, solution, if root { 64 } else { 12 }));
        if root {
            let cuts = row_mir::separate(
                &self.problem,
                &cmir.csr,
                solution,
                deadline,
                self.restart_depth > 0,
            );
            self.stats.row_mir_candidates += cuts.len();
            all_cuts.extend(cuts);
        }
        if root && std::env::var("XEPA_CHORDS").as_deref() == Ok("1") {
            let cuts = implied::separate(&self.problem, &cmir.csr, solution, deadline);
            self.stats.chord_candidates += cuts.len();
            all_cuts.extend(cuts);
        }
        all_cuts.extend(graph.separate(solution));
        all_cuts.extend(gen_cuts.separate(
            &self.problem,
            &cmir.csr,
            solution,
            root,
            deadline.min(Instant::now() + Duration::from_millis(if root { 150 } else { 12 })),
        ));
        if !root && let Some(lp) = self.lp_solver.native_mut() {
            let cuts = lp.global_gmi(&self.problem, &cmir.csr, solution, deadline);
            self.stats.tree_gmi += cuts.len();
            all_cuts.extend(cuts);
        }
        if root {
            if std::env::var("XEPA_UC_CUTS").as_deref() == Ok("1") {
                let cuts = transition_cuts::separate(&self.problem, &cmir.csr, solution, deadline);
                self.stats.commitment_cuts += cuts.len();
                all_cuts.extend(cuts);
            }
            if std::env::var("XEPA_DW").as_deref() == Ok("1") {
                let pattern_cuts = patterns::separate(
                    &self.problem,
                    &cmir.csr,
                    solution,
                    deadline.min(Instant::now() + Duration::from_millis(15)),
                );
                self.stats.pattern_cuts += pattern_cuts.len();
                all_cuts.extend(pattern_cuts);
            }
            all_cuts.extend(graph.packing.separate(
                solution,
                deadline.min(Instant::now() + Duration::from_millis(15)),
            ));
            let mut projected = aggregate::projected(
                &self.problem,
                &cmir.csr,
                solution,
                deadline.min(Instant::now() + Duration::from_millis(30)),
            );
            projected.extend(aggregate::activation_covers(
                &self.problem,
                &cmir.csr,
                solution,
                deadline.min(Instant::now() + Duration::from_millis(25)),
            ));
            self.stats.projected_covers += projected.len();
            if self.native_presolve && self.config.conflict_enabled {
                for cut in &projected {
                    // The cover requires one nonzero integer. The negated
                    // literals forbid all of its columns being at most zero.
                    self.domain.add(
                        &self.problem,
                        cut.indices.iter().map(|&j| (2 * j + 1, 0.)).collect(),
                    );
                }
            }
            let few = projected.len() < 12;
            all_cuts.extend(projected);
            if few {
                all_cuts.extend(self.lp_solver.tableau_cuts(solution));
            }
        }
        // Use an auxiliary LP only on sparse mixed models. Spend a
        // bounded fraction of the separation budget and retry in the
        // shallow tree only if the root produced a violated inequality.
        if self.native_presolve
            && self.stats.projected_covers == 0
            && self.problem.num_cols <= 4 * self.problem.num_rows
            && ((root
                && self.stats.sparse_trials < 64
                && self.stats.sparse_time < Duration::from_millis(10))
                || (!root && self.stats.sparse_separated > 0 && self.stats.tree_cut_rounds < 2))
            && self.stats.sparse_time < Duration::from_millis(15)
        {
            let start = Instant::now();
            let end = deadline.min(start + Duration::from_millis(if root { 6 } else { 2 }));
            let mut found =
                sparse_mir::separate(&self.problem, &cmir.csr, solution, end, &mut self.stats);
            self.stats.sparse_time += start.elapsed();
            self.stats.sparse_separated += found.len();
            // Limit disruption of the warm basis when a single sparse
            // neighborhood produces many highly correlated inequalities.
            found.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
            found.truncate(if root { 3 } else { 1 });
            all_cuts.extend(found);
        }
        self.domain.separate(solution, &mut all_cuts);
        all_cuts.extend(self.inventory.separate(solution));
        for cut in &self.implications {
            let violation = cut.evaluate(solution) - cut.rhs;
            if violation > 1e-6 {
                let mut row = cut.clone();
                row.efficacy = violation / row.coefficients[1].hypot(1.);
                all_cuts.push(row);
            }
        }
        if !root {
            self.cut_pool.recall(solution, &mut all_cuts);
        }
        self.stats.cut_candidates += all_cuts.len();
        if let Some(policy) = self.cut_policy.as_ref() {
            policy.select(&self.problem, solution, root, &mut all_cuts, deadline);
            return all_cuts;
        }
        if !root {
            let norm = self
                .problem
                .cost
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-10);
            let cost = (self.cut_time.as_secs_f64() / (self.cut_progress + 0.001)).min(16.);
            for c in &mut all_cuts {
                let dot = c
                    .indices
                    .iter()
                    .zip(&c.coefficients)
                    .map(|(&j, &v)| self.problem.cost[j] * v)
                    .sum::<f64>();
                let parallel = dot.abs() / (norm * c.norm().max(1e-10));
                c.efficacy = c.normalized_efficacy(solution) * (1. + 0.25 * parallel)
                    / (1. + c.indices.len() as f64 * (1. + cost) / 128.).sqrt();
            }
            all_cuts.retain(|c| c.efficacy.is_finite() && c.efficacy > 1e-4);
            all_cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
            all_cuts.truncate(8);
        }
        if root
            && self.cut_pool.len() >= 128
            && all_cuts.len() > 32
            && (self.stats.projected_covers >= 512 || selection::tuning())
        {
            selection::select(&self.problem, solution, &mut all_cuts);
        }
        Self::rank_cuts(all_cuts, solution, self.config.sparse_cuts)
    }

    fn rank_cuts(mut all_cuts: Vec<Cut>, solution: &[f64], sparse: bool) -> Vec<Cut> {
        // For crowded rounds, compare cuts in the same units and discount
        // dense rows. Bound work added to each subsequent basis update.
        if sparse && all_cuts.len() > 64 {
            for cut in &mut all_cuts {
                let fill = 1. + cut.indices.len() as f64 / 64.;
                cut.efficacy = cut.normalized_efficacy(solution) / fill.sqrt();
            }
            all_cuts.retain(|cut| cut.efficacy.is_finite() && cut.efficacy > 0.);
        }
        all_cuts.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
        all_cuts.truncate(64);
        all_cuts
    }

    /// Compute reduced-cost bound fixings valid in this node's subtree.
    fn reduced_cost_fixings(
        &self,
        node: &Node,
        solution: &[f64],
        node_bound: f64,
    ) -> Vec<(usize, f64, f64)> {
        if self.best_solution.is_none() || !node_bound.is_finite() {
            return Vec::new();
        }
        let gap = self.best_objective - node_bound;
        if gap <= 0.0 {
            return Vec::new();
        }
        // Add a conservative numerical safety margin so tiny dual drift never cuts off an optimum.
        let safe_gap = gap + 1e-4 * self.best_objective.abs().max(1.0);
        let Some(rc) = self.lp_solver.node_reduced_costs(node_bound) else {
            return Vec::new();
        };
        if rc.len() < self.problem.num_cols {
            return Vec::new();
        }
        let (col_lo, col_hi) = self.get_effective_bounds(&node.local_bounds);
        let mut fixings = Vec::new();
        for j in 0..self.problem.num_cols {
            if self.problem.integrality[j] == Integrality::Continuous {
                continue;
            }
            let lo = col_lo[j];
            let hi = col_hi[j];
            if hi - lo <= 1e-6 {
                continue;
            }
            let rj = rc[j];
            if rj > 1e-4 && (solution[j] - lo).abs() <= 1e-6 && lo.is_finite() {
                // Column bounds need not be integral. Round the endpoint
                // after adding the permitted displacement.
                let new_hi = (lo + (safe_gap / rj).next_up()).next_up().floor().min(hi);
                if new_hi < hi - 1e-6 && new_hi >= lo {
                    fixings.push((j, lo, new_hi));
                }
            } else if rj < -1e-4 && (hi - solution[j]).abs() <= 1e-6 && hi.is_finite() {
                let new_lo = (hi - (safe_gap / (-rj)).next_up())
                    .next_down()
                    .ceil()
                    .max(lo);
                if new_lo > lo + 1e-6 && new_lo <= hi {
                    fixings.push((j, new_lo, hi));
                }
            }
            if fixings.len() >= 4096 {
                break;
            }
        }
        fixings
    }

    /// Create child nodes, returning a preferred child for immediate plunging
    /// and pushing any surviving sibling to the best-first queue.
    fn branch_with_plunge(
        &mut self,
        parent: &Node,
        candidate: &BranchCandidate,
        certified_bounds: [Option<f64>; 2],
        parent_bound: f64,
        extra_fixings: &[(usize, f64, f64)],
        allow_plunge: bool,
    ) -> Option<Node> {
        // Strengthen only the child bounds. Reduced-cost fixings and
        // branching estimates above need the raw relaxation objective.
        let lift = |v| self.rounding.child_bound(v);
        let completion_loss = (parent.local_bounds.estimate - parent_bound).max(0.);
        let parent_bound = lift(parent_bound.max(parent.lower_bound));
        let mut certified_bounds = certified_bounds;
        let var = candidate.variable;
        let val = candidate.value;
        let step = self.lattice.get(var).copied().unwrap_or(1) as f64;
        let (floor_val, ceil_val) = if step > 1. && val.abs() < 1e10 {
            (
                (val.floor() / step).floor() * step,
                (val.ceil() / step).ceil() * step,
            )
        } else {
            (val.floor(), val.ceil())
        };

        parent
            .local_bounds
            .strengthen(var, floor_val, ceil_val, &mut certified_bounds);
        let certified_bounds = certified_bounds.map(|b| b.map(lift));
        let down_pruned = certified_bounds[0]
            .is_some_and(|b| b == f64::INFINITY || (b.is_finite() && self.prune(b)));
        let up_pruned = certified_bounds[1]
            .is_some_and(|b| b == f64::INFINITY || (b.is_finite() && self.prune(b)));

        let children = parent.local_bounds.children(extra_fixings);
        let make_child = |id: usize, dir: BranchDirection, lo: f64, hi: f64, lb: f64| -> Node {
            Node {
                id,
                depth: parent.depth + 1,
                lower_bound: lb,
                parent: Some(parent.id),
                branch_var: Some(var),
                branch_value: val,
                branch_dir: dir,
                local_bounds: {
                    let mut path = children.child((var, lo, hi));
                    let predicted = match dir {
                        BranchDirection::Down => candidate.down_bound,
                        BranchDirection::Up => candidate.up_bound,
                    };
                    path.estimate = lb.max(predicted.unwrap_or(lb)) + completion_loss;
                    path
                },
            }
        };

        let down_node = if down_pruned {
            self.stats.nodes_pruned += 1;
            None
        } else {
            let lb = certified_bounds[0]
                .unwrap_or(parent_bound)
                .max(parent_bound);
            let id = self.next_node_id();
            Some(make_child(
                id,
                BranchDirection::Down,
                f64::NEG_INFINITY,
                floor_val,
                lb,
            ))
        };

        let up_node = if up_pruned {
            self.stats.nodes_pruned += 1;
            None
        } else {
            let lb = certified_bounds[1]
                .unwrap_or(parent_bound)
                .max(parent_bound);
            let id = self.next_node_id();
            Some(make_child(
                id,
                BranchDirection::Up,
                ceil_val,
                f64::INFINITY,
                lb,
            ))
        };

        match (down_node, up_node) {
            (None, None) => None,
            (Some(only), None) | (None, Some(only)) => Some(only),
            (Some(d), Some(u)) => {
                // Prefer the child with lower estimated bound (or closer to rounding) for plunging
                let prefer_up = match (
                    certified_bounds[0].or(candidate.down_bound),
                    certified_bounds[1].or(candidate.up_bound),
                ) {
                    (Some(db), Some(ub)) if (db - ub).abs() > 1e-6 => ub < db,
                    _ => (val - floor_val) > 0.5,
                };
                if allow_plunge {
                    if prefer_up {
                        self.node_queue.push(d);
                        Some(u)
                    } else {
                        self.node_queue.push(u);
                        Some(d)
                    }
                } else {
                    self.node_queue.push(d);
                    self.node_queue.push(u);
                    None
                }
            }
        }
    }

    fn improve_cover(&mut self, solution: &[f64], start_time: &Instant, end: Instant) {
        if !DIAGNOSTIC {
            return;
        }
        if let Some(sol) = neighborhood::guided_cover(&self.problem, solution, end) {
            let cost = compute_objective(&self.problem, &sol);
            if cost < self.best_objective {
                let previous = self.best_objective;
                self.update_incumbent(sol, cost, start_time);
                self.stats.heuristic_solutions += usize::from(self.best_objective < previous);
            }
        }
        let walk_budget = (self.config.time_limit.saturating_sub(start_time.elapsed()) / 12)
            .min(Duration::from_secs(8));
        if let Some(seed) = self.best_solution.as_ref()
            && let Some(sol) = cover_walk::improve(
                &self.problem,
                solution,
                &seed.x,
                Instant::now() + walk_budget,
                || self.lp_solver.reduced_cost_hint(),
            )
        {
            let cost = compute_objective(&self.problem, &sol);
            if cost < self.best_objective {
                let previous = self.best_objective;
                self.update_incumbent(sol, cost, start_time);
                self.stats.heuristic_solutions += usize::from(self.best_objective < previous);
            }
        }
    }

    /// Update the best known solution if the new one is better.
    fn update_incumbent(&mut self, solution: Vec<f64>, objective: f64, start_time: &Instant) {
        if !objective.is_finite() || !is_integer_feasible(&self.problem, &solution) {
            return;
        }
        let Some(solution) = self.complete_incumbent(
            &solution,
            self.structural_search && self.config.heuristics_enabled,
            start_time,
        ) else {
            return;
        };
        let objective = compute_objective(&self.problem, &solution);
        if !objective.is_finite() {
            return;
        }
        self.install_incumbent(solution, objective);
    }

    // The point and its objective have already been checked on this model.
    fn install_incumbent(&mut self, solution: Vec<f64>, objective: f64) {
        if self.lns_policy.is_some() && !self.separate_rows {
            self.centers.insert(&self.problem, &solution, objective);
        }
        // The gap tolerance applies to pruning, not incumbent selection.
        // Even one ulp can separate a certified point from a missed gap.
        let is_better = match self.problem.sense {
            ObjSense::Minimize => objective < self.best_objective,
            ObjSense::Maximize => objective > self.best_objective,
        };

        if is_better {
            if self.separate_rows {
                if self
                    .proposal
                    .as_ref()
                    .is_none_or(|(_, old)| objective < *old)
                    && self.cut_pool.respects_mandatory(&solution)
                {
                    self.proposal = Some((solution, objective));
                }
                return;
            }
            self.best_objective = objective;
            if let Some(start) = self.progress_start {
                eprintln!(
                    "  Tree incumbent t={:.6} nodes={} cost={:.15e} bound={:.15e}",
                    start.elapsed().as_secs_f64(),
                    self.stats.nodes_explored,
                    objective,
                    self.global_lower_bound
                );
            }
            self.lp_solver
                .set_cutoff(Some(self.config.cutoff(objective)));
            if self.config.threads >= 4 {
                self.previous = self.best_solution.take().map(|s| s.x);
            }
            self.best_solution = Some(MipSolution {
                x: solution,
                objective,
                node_count: self.stats.nodes_explored,
                gap: self.gap(),
            });

            // Bound checks at dequeue include plunges and prefetched
            // nodes. The heap minimum remains a valid lower bound, capped
            // by the incumbent. Rebuilding this heap here costs O(n log n).
        }
    }

    /// Internal tree objectives are always in minimization units.
    /// An absolute tolerance permits closing a node. It does not prove
    /// that its objective is at least the incumbent.
    fn prune(&mut self, lower_bound: f64) -> bool {
        let lower_bound = self.rounding.pruning_bound(lower_bound);
        let discard = lower_bound >= self.config.cutoff(self.best_objective);
        if discard && lower_bound < self.best_objective {
            self.cutoff_bound = self.cutoff_bound.min(lower_bound);
        }
        discard
    }

    /// A dominated minimum makes the whole best-bound heap obsolete.
    /// Release it in one pass before sizing a worker batch. Dives and
    /// dispatched nodes have separate bounds and remain live.
    fn discard_dominated_heap(&mut self, start: Instant) {
        if self.node_queue.len() < 32 || self.best_solution.is_none() {
            return;
        }
        let minimum = self.node_queue.peek().unwrap().lower_bound;
        let proof = self.rounding.pruning_bound(minimum);
        if proof >= self.config.cutoff(self.best_objective)
            && !xepa_core::execution::cancelled()
            && self.stats.nodes_explored < self.config.node_limit
            && start.elapsed() < self.config.time_limit
            && self.node_queue.iter().all(|n| n.lower_bound >= minimum)
        {
            self.cutoff_bound = self.cutoff_bound.min(proof);
            self.stats.nodes_pruned += self.node_queue.len();
            self.node_queue.clear();
        }
    }

    /// Compute the relative MIP gap.
    fn gap(&self) -> f64 {
        if self.best_solution.is_none() {
            return f64::INFINITY;
        }
        let ub = self.best_objective;
        let lb = self.global_lower_bound;

        if ub.abs() < 1e-12 {
            if lb.abs() < 1e-12 {
                return 0.0;
            }
            return f64::INFINITY;
        }

        ((ub - lb) / ub.abs()).abs()
    }

    /// Get effective bounds for a node, including local overrides.
    fn get_effective_bounds(&self, local_bounds: &[(usize, f64, f64)]) -> (Vec<f64>, Vec<f64>) {
        let mut col_lower = self.problem.col_lower.clone();
        let mut col_upper = self.problem.col_upper.clone();

        for &(j, lb, ub) in local_bounds {
            if j < col_lower.len() {
                if lb.is_finite() {
                    col_lower[j] = col_lower[j].max(lb);
                }
                if ub.is_finite() {
                    col_upper[j] = col_upper[j].min(ub);
                }
            }
        }

        (col_lower, col_upper)
    }

    /// Build bound changes for conflict analysis from a node's path.
    fn build_bound_changes(&self, node: &Node) -> Vec<BoundChange> {
        let mut changes = Vec::new();
        for (idx, &(var, lb, ub)) in node.local_bounds.iter().enumerate() {
            if lb.is_finite() && lb > self.problem.col_lower[var] + 1e-8 {
                changes.push(BoundChange {
                    var,
                    bound_type: BoundType::Lower,
                    old_value: self.problem.col_lower[var],
                    new_value: lb,
                    depth: idx + 1,
                    is_decision: true,
                });
            }
            if ub.is_finite() && ub < self.problem.col_upper[var] - 1e-8 {
                changes.push(BoundChange {
                    var,
                    bound_type: BoundType::Upper,
                    old_value: self.problem.col_upper[var],
                    new_value: ub,
                    depth: idx + 1,
                    is_decision: true,
                });
            }
        }
        changes
    }

    /// Generate a unique node ID.
    fn next_node_id(&mut self) -> usize {
        let id = self.next_node_id;
        self.next_node_id += 1;
        id
    }

    /// Solve as a pure LP (no integer variables).
    fn solve_lp_only(&mut self, start_time: Instant) -> MipResult {
        let lp_result = self.lp_solver.solve_lp(&self.problem, &[], &[]);
        self.stats.lp_solves += 1;
        self.stats.time_elapsed = start_time.elapsed();

        let status = match lp_result.status {
            LpStatus::Optimal
                if lp_result.objective.is_finite()
                    && is_integer_feasible(&self.problem, &lp_result.solution) =>
            {
                self.best_objective = compute_objective(&self.problem, &lp_result.solution);
                self.global_lower_bound = lp_result.objective;
                self.best_solution = Some(MipSolution {
                    x: lp_result.solution,
                    objective: self.best_objective,
                    node_count: 0,
                    gap: 0.,
                });
                MipStatus::Optimal
            }
            LpStatus::Infeasible => MipStatus::Infeasible,
            LpStatus::Unbounded => MipStatus::Unbounded,
            LpStatus::TimeLimit => MipStatus::TimeLimit,
            _ => MipStatus::Unresolved,
        };
        self.build_result(status)
    }

    fn certifies_incumbent(&self) -> bool {
        self.best_solution.is_some()
            && self.global_lower_bound.is_finite()
            && self.best_objective.is_finite()
            && (self.best_objective - self.global_lower_bound).abs()
                <= self
                    .config
                    .abs_gap_tolerance
                    .max(self.config.gap_tolerance * self.best_objective.abs())
    }

    fn build_result(&self, status: MipStatus) -> MipResult {
        let mut solution = self.best_solution.clone();
        let gap = self.gap();
        // Even specialized exits must certify the incumbent actually
        // installed after rounding and continuous repair.
        let status = match status {
            MipStatus::Feasible if solution.is_none() => MipStatus::Unresolved,
            MipStatus::Optimal if !self.certifies_incumbent() => MipStatus::Unresolved,
            other => other,
        };
        let (status, bound) = if status == MipStatus::Unresolved
            && solution.is_none()
            && self.problem.fixed_row_conflict()
        {
            (MipStatus::Infeasible, f64::INFINITY)
        } else {
            (status, self.global_lower_bound)
        };
        if let Some(sol) = &mut solution {
            sol.gap = gap;
            if self.maximize {
                sol.objective = -sol.objective;
            }
        }
        let (lower_bound, upper_bound) = if self.maximize {
            (-self.best_objective, -bound)
        } else {
            (bound, self.best_objective)
        };
        MipResult {
            status,
            solution,
            lower_bound,
            upper_bound,
            gap,
            stats: self.stats.clone(),
        }
    }
}

// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::lp::Integrality;
    use xepa_core::sparse::CscMatrix;

    #[test]
    fn expired_plugin_keeps_incumbent_without_opening_tree() {
        struct NoopPlugin;
        impl DomainPlugin for NoopPlugin {
            fn name(&self) -> &'static str {
                "noop"
            }
            fn eligibility_error(&self, _: &LpProblem) -> Option<&'static str> {
                None
            }
            fn seed(
                &mut self,
                _: &LpProblem,
                _: &xepa_core::CsrMatrix,
                _: Option<&xepa_core::model::StructureHints>,
                _: Instant,
                _: f64,
            ) -> Option<DomainProposal> {
                panic!("plugin should not run after expiry")
            }
        }
        let p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME limited\nROWS\n N obj\n G base\nCOLUMNS\n x obj 1 base 1\nRHS\n rhs base 1\nBOUNDS\n BV b x\nENDATA\n",
        ).unwrap());
        let mut solver = MipSolver::new(p);
        assert!(solver.set_start(vec![1.]));
        solver.cap_time_limit(Duration::ZERO);
        let mut plugin = NoopPlugin;
        let result = solver.solve_with_plugin(
            &mut plugin,
            None,
            Some(&mut |_, _, _| panic!("entered search")),
        );
        assert_eq!(result.status, MipStatus::TimeLimit);
        assert_eq!(result.stats.nodes_explored, 0);
        assert_eq!(result.solution.unwrap().x, vec![1.]);
    }

    #[test]
    fn recourse_repairs_must_keep_lazy_rows() {
        let p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME repair\nROWS\n N obj\n G base\nCOLUMNS\n x base 1\n t obj 1 base 1\nRHS\n rhs base 1\nBOUNDS\n BV b x\n UP b t 2\nENDATA\n",
        ).unwrap());
        let mut solver = MipSolver::new(p);
        solver.separate_rows = true;
        solver.cut_pool.append_mandatory(vec![cuts::Cut {
            indices: vec![1],
            coefficients: vec![1.],
            rhs: 1.5,
            sense: cuts::CutSense::Ge,
            cut_type: cuts::CutType::Callback,
            efficacy: 0.,
            age: 0,
        }]);
        let start = Instant::now();
        let repair = |x: &[f64]| solver.complete_incumbent(x, true, &start);
        // The cheapest base repair sets t to 0 or 1. Neither is allowed.
        assert!(repair(&[1., 0.]).is_none());
        assert!(repair(&[0., 0.]).is_none());
        assert_eq!(repair(&[1., 1.5]), Some(vec![1., 1.5]));
    }

    /// Simple binary knapsack:
    ///   max  5*x0 + 4*x1 + 3*x2
    ///   s.t. 2*x0 + 3*x1 + 2*x2 <= 5
    ///        x0, x1, x2 in {0, 1}
    ///
    /// Optimal: x0=1, x1=1, x2=0 (obj=9, weight=5)
    /// or       x0=1, x1=0, x2=1 (obj=8, weight=4)
    fn binary_knapsack() -> LpProblem {
        let rows = vec![0, 0, 0];
        let cols = vec![0, 1, 2];
        let vals = vec![2.0, 3.0, 2.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 3);

        LpProblem {
            name: "binary_knapsack".to_string(),
            num_rows: 1,
            num_cols: 3,
            a_matrix,
            cost: vec![-5.0, -4.0, -3.0], // negate for min
            col_lower: vec![0.0, 0.0, 0.0],
            col_upper: vec![1.0, 1.0, 1.0],
            row_lower: vec![f64::NEG_INFINITY],
            row_upper: vec![5.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["capacity".into()],
            integrality: vec![
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Binary,
            ],
        }
    }

    #[test]
    fn failed_reduced_proof_keeps_only_the_checked_incumbent() {
        let mut solver = MipSolver::new(binary_knapsack());
        solver.install_incumbent(vec![1., 1., 0.], -9.);
        for (status, bound, cost) in [
            (MipStatus::Unresolved, -9., -9.),
            (MipStatus::Optimal, -12., -9.),
            (MipStatus::Optimal, -9., -10.),
            (MipStatus::TimeLimit, -8., -9.),
            (MipStatus::NodeLimit, f64::NAN, -9.),
        ] {
            assert!(!solver.accept_reduced_proof(status, bound, cost, -9.));
            assert_eq!(solver.global_lower_bound, f64::NEG_INFINITY);
            assert_eq!(solver.best_objective, -9.);
        }
        assert!(solver.accept_reduced_proof(MipStatus::Optimal, -9., -9., -9.));
        assert_eq!(solver.global_lower_bound, -9.);
    }

    /// Simple set cover problem:
    ///   min  x0 + x1 + x2
    ///   s.t. x0 + x1       >= 1  (element 0 covered)
    ///             x1 + x2  >= 1  (element 1 covered)
    ///        x0      + x2  >= 1  (element 2 covered)
    ///        x0, x1, x2 in {0, 1}
    ///
    /// Optimal: x0=1, x1=1, x2=0 or x0=0, x1=1, x2=1 etc., obj=2
    fn set_cover() -> LpProblem {
        // rows: 0,0, 1,1, 2,2
        let rows = vec![0, 0, 1, 1, 2, 2];
        let cols = vec![0, 1, 1, 2, 0, 2];
        let vals = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 3, 3);

        LpProblem {
            name: "set_cover".to_string(),
            num_rows: 3,
            num_cols: 3,
            a_matrix,
            cost: vec![1.0, 1.0, 1.0],
            col_lower: vec![0.0, 0.0, 0.0],
            col_upper: vec![1.0, 1.0, 1.0],
            row_lower: vec![1.0, 1.0, 1.0],
            row_upper: vec![f64::INFINITY, f64::INFINITY, f64::INFINITY],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["e0".into(), "e1".into(), "e2".into()],
            integrality: vec![
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Binary,
            ],
        }
    }

    /// Simple assignment problem:
    ///   min  x0 + 2*x1
    ///   s.t. x0 + x1 = 1  (assign exactly one)
    ///        x0, x1 in {0, 1}
    ///
    /// Optimal: x0=1, x1=0, obj=1
    fn assignment() -> LpProblem {
        let rows = vec![0, 0];
        let cols = vec![0, 1];
        let vals = vec![1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 2);

        LpProblem {
            name: "assignment".to_string(),
            num_rows: 1,
            num_cols: 2,
            a_matrix,
            cost: vec![1.0, 2.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![1.0, 1.0],
            row_lower: vec![1.0],
            row_upper: vec![1.0], // equality
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into()],
            row_names: vec!["assign".into()],
            integrality: vec![Integrality::Binary, Integrality::Binary],
        }
    }

    /// Trivial infeasible problem:
    ///   min x0
    ///   s.t. x0 >= 2
    ///        x0 <= 1
    ///        x0 binary
    fn infeasible_mip() -> LpProblem {
        let rows = vec![0, 1];
        let cols = vec![0, 0];
        let vals = vec![1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 2, 1);

        LpProblem {
            name: "infeasible".to_string(),
            num_rows: 2,
            num_cols: 1,
            a_matrix,
            cost: vec![1.0],
            col_lower: vec![0.0],
            col_upper: vec![1.0],
            row_lower: vec![2.0, f64::NEG_INFINITY],
            row_upper: vec![f64::INFINITY, 1.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into()],
            row_names: vec!["lb".into(), "ub".into()],
            integrality: vec![Integrality::Binary],
        }
    }

    /// Pure LP (no integer variables).
    fn pure_lp() -> LpProblem {
        let rows = vec![0, 0];
        let cols = vec![0, 1];
        let vals = vec![1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 2);

        LpProblem {
            name: "pure_lp".to_string(),
            num_rows: 1,
            num_cols: 2,
            a_matrix,
            cost: vec![1.0, 1.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![10.0, 10.0],
            row_lower: vec![f64::NEG_INFINITY],
            row_upper: vec![5.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into()],
            row_names: vec!["c0".into()],
            integrality: vec![Integrality::Continuous, Integrality::Continuous],
        }
    }

    #[test]
    fn integral_epigraph_requires_integer_support_and_unit_slope() {
        use integral::Rounding;
        let mut p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N obj\n L cap\nCOLUMNS\n x cap 3\n y obj 1 cap -1\nRHS\n rhs cap 1\nBOUNDS\n BV b x\nENDATA\n").unwrap());
        assert_eq!(Rounding::detect(&p), Rounding::Children);
        p.offset = 0.5;
        assert_eq!(Rounding::detect(&p), Rounding::Off);
        p.offset = 0.;
        p.row_upper[0] = 1.5;
        assert_eq!(Rounding::detect(&p), Rounding::Off);
        p.row_upper[0] = 1.;
        p.a_matrix.values[1] = -2.;
        assert_eq!(Rounding::detect(&p), Rounding::Off);
        p.a_matrix.values[1] = -1.;
        p.integrality[0] = Integrality::Continuous;
        assert_eq!(Rounding::detect(&p), Rounding::Off);
    }

    #[test]
    fn solver_creation() {
        let problem = binary_knapsack();
        let solver = MipSolver::new(problem);
        assert!(solver.best_solution.is_none());
    }

    #[test]
    fn config_defaults() {
        let config = MipConfig::default();
        assert_eq!(config.time_limit, Duration::from_secs(3600));
        assert_eq!(config.node_limit, 1_000_000);
        assert!((config.gap_tolerance - 1e-4).abs() < 1e-10);
    }

    #[test]
    fn solve_assignment() {
        let problem = assignment();
        let mut solver = MipSolver::new(problem);
        let result = solver.solve();

        // Should find a feasible solution
        assert!(
            result.status == MipStatus::Optimal || result.status == MipStatus::Feasible,
            "Expected Optimal or Feasible, got {:?}",
            result.status
        );

        if let Some(ref sol) = result.solution {
            // Solution must be binary
            assert!(
                (sol.x[0] - sol.x[0].round()).abs() < 1e-4,
                "x0 should be integer"
            );
            assert!(
                (sol.x[1] - sol.x[1].round()).abs() < 1e-4,
                "x1 should be integer"
            );
            // Sum must be 1 (equality constraint)
            let sum = sol.x[0].round() + sol.x[1].round();
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "Assignment sum should be 1, got {sum}"
            );
        }
    }

    #[test]
    fn crowded_round_limits_fill_at_equal_efficacy() {
        let row = |n: usize| Cut {
            indices: (0..n).collect(),
            coefficients: vec![1.; n],
            rhs: (n as f64).sqrt(),
            sense: cuts::CutSense::Ge,
            efficacy: 1.,
            cut_type: cuts::CutType::MIR,
            age: 0,
        };
        let mut batch = vec![row(64); 64];
        batch.push(row(1));
        let cuts = MipSolver::rank_cuts(batch, &[0.; 64], true);
        assert_eq!(cuts.len(), 64);
        assert_eq!(cuts[0].indices.len(), 1);
    }

    #[test]
    fn solve_set_cover() {
        let problem = set_cover();
        let mut solver = MipSolver::new(problem.clone());
        let result = solver.solve();

        assert!(
            result.status == MipStatus::Optimal || result.status == MipStatus::Feasible,
            "Expected Optimal or Feasible, got {:?}",
            result.status
        );

        if let Some(ref sol) = result.solution {
            // Verify feasibility
            assert!(
                is_integer_feasible(&problem, &sol.x),
                "Solution should be integer feasible"
            );
            // Objective should be at most 3 (all ones is feasible)
            assert!(
                sol.objective <= 3.0 + 1e-4,
                "Objective {} should be <= 3",
                sol.objective
            );
        }
    }

    #[test]
    fn optimal_requires_the_installed_incumbent_and_its_bound() {
        let mut solver = MipSolver::new(binary_knapsack());
        assert_eq!(
            solver.build_result(MipStatus::Optimal).status,
            MipStatus::Unresolved
        );
        assert!(solver.set_start(vec![0.; 3]));
        solver.global_lower_bound = -1.;
        assert_eq!(
            solver.build_result(MipStatus::Optimal).status,
            MipStatus::Unresolved
        );
    }

    #[test]
    fn solve_knapsack() {
        let problem = binary_knapsack();
        let mut solver = MipSolver::new(problem.clone());
        let result = solver.solve();

        assert!(
            result.status == MipStatus::Optimal || result.status == MipStatus::Feasible,
            "Expected Optimal or Feasible, got {:?}",
            result.status
        );

        if let Some(ref sol) = result.solution {
            assert!(
                is_integer_feasible(&problem, &sol.x),
                "Solution should be integer feasible"
            );
        }
    }

    #[test]
    fn solve_infeasible() {
        let problem = infeasible_mip();
        let mut solver = MipSolver::new(problem);
        let result = solver.solve();

        // Should detect infeasibility
        assert!(
            result.status == MipStatus::Infeasible || result.status == MipStatus::NodeLimit,
            "Expected Infeasible or NodeLimit, got {:?}",
            result.status
        );
    }

    #[test]
    fn solve_pure_lp() {
        let problem = pure_lp();
        let mut solver = MipSolver::new(problem);
        let result = solver.solve();

        // Pure LP should solve directly
        assert_eq!(result.status, MipStatus::Optimal);
        assert!(result.solution.is_some());
    }

    #[test]
    fn cutoff_rounds_toward_incumbent_if_required() {
        let cfg = MipConfig::default();
        for cost in [-1e20, -51., -1., 0., 1., 51., 1e20] {
            let limit = cfg.cutoff(cost);
            assert!(limit <= cost && cost - limit <= cfg.abs_gap_tolerance);
            assert!(limit >= cost - cfg.abs_gap_tolerance);
        }
        assert_eq!(cfg.cutoff(f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn closing_at_negative_dual_limit_preserves_optimal_status() {
        // Differential seed 50790. -51 - 1e-8 rounds outside the tolerance.
        let a = CscMatrix::from_coo(
            &[
                0, 1, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 1, 3, 4, 1, 0, 2, 4, 1, 2, 3, 0, 1, 2, 4,
            ],
            &[
                0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8,
            ],
            &[
                -5., 3., -2., -6., -2., -4., 1., -6., -3., 2., -2., 6., 5., -5., -6., -6., -4., 3.,
                4., 2., 3., 2., 5., 3., -6., 3., -3.,
            ],
            5,
            9,
        );
        let p = LpProblem {
            name: "negative_limit".into(),
            num_rows: 5,
            num_cols: 9,
            a_matrix: a,
            cost: vec![4., -5., 7., 8., -1., 2., 2., 9., 3.],
            col_lower: vec![-5., -3., 1., -2., 2., 1., -4., -4., -2.],
            col_upper: vec![1., -1., 3., -1., 3., 1., 0., 0., -1.],
            row_lower: vec![5., f64::NEG_INFINITY, f64::NEG_INFINITY, 2., 28.],
            row_upper: vec![f64::INFINITY, 7., -1., 7., 32.],
            offset: 7.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Integer; 9],
        };
        let mut solver = MipSolver::new(p);
        solver.config.gap_tolerance = 0.;
        let result = solver.solve();
        assert_eq!(result.status, MipStatus::Optimal);
        assert_eq!(result.upper_bound, -51.);
        assert!(result.upper_bound - result.lower_bound <= solver.config.abs_gap_tolerance);
    }

    #[test]
    fn publish_improvements_at_the_absolute_gap_boundary() {
        // Differential seeds 164635, 194095 and 219765. The new objective
        // rounds to the old cutoff, but subtracting the two exceeds 1e-8.
        for value in [17., 38., -70. / 3.] {
            let mut model = set_cover();
            model.cost = vec![0., value + 1e-8, value];
            let mut solver = MipSolver::new(model);
            solver.config.gap_tolerance = 0.;
            let previous = value + 1e-8;
            assert!(previous - value > solver.config.abs_gap_tolerance);
            solver.install_incumbent(vec![1., 1., 0.], previous);
            solver.install_incumbent(vec![1., 0., 1.], value);
            solver.global_lower_bound = value;
            let result = solver.build_result(MipStatus::Optimal);
            assert_eq!(result.status, MipStatus::Optimal);
            assert_eq!(result.solution.unwrap().x, [1., 0., 1.]);
            assert_eq!(result.gap, 0.);
        }
    }

    #[test]
    fn proof_tolerance_tracks_live_options_in_both_directions() {
        for (before, after) in [(0., 0.01), (0.01, 0.)] {
            let mut solver = MipSolver::with_config(
                set_cover(),
                MipConfig {
                    gap_tolerance: before,
                    ..Default::default()
                },
            );
            solver.config.gap_tolerance = after;
            let result = solver.solve_with_root_rows(&[]);
            assert_eq!(result.status, MipStatus::Optimal);
            assert_eq!(
                solver.lp_solver.native_mut().unwrap().strict_proof,
                after == 0.
            );
        }
    }

    #[test]
    fn preserve_repaired_cut_point_when_closing_the_node() {
        // Differential seed 484445. A second coordinate sweep changes
        // two coupled continuous variables, doubling the proof gap.
        let inf = f64::INFINITY;
        let rows = [
            [5., 0., -3., 0., 0., 2.],
            [-5., 4., -3., 0., 0., 0.],
            [4., 0., 0., 0., 0., -2.],
            [-5., 3., 0., -5., 0., -4.],
            [-5., -1., 0., 0., 6., -2.],
            [0., 0., 1., -6., 0., 3.],
            [-2., -4., 0., 5., 0., 0.],
            [0., 6., -1., 5., 6., 4.],
            [-3., -3., 0., 0., 0., 0.],
        ];
        let (mut row, mut col, mut val) = (Vec::new(), Vec::new(), Vec::new());
        for (i, a) in rows.iter().enumerate() {
            for (j, &v) in a.iter().enumerate() {
                if v != 0. {
                    row.push(i);
                    col.push(j);
                    val.push(v);
                }
            }
        }
        let mut integrality = vec![Integrality::Continuous; 6];
        integrality[..2].fill(Integrality::Integer);
        let model = LpProblem {
            name: "coupled_cut".into(),
            num_rows: 9,
            num_cols: 6,
            a_matrix: CscMatrix::from_coo(&row, &col, &val, 9, 6),
            cost: vec![5., 5., 8., -2., 5., 8.],
            col_lower: vec![-1., -1., -1., -1., -4., 1.],
            col_upper: vec![5., -1., 3., 2., -1., 3.],
            row_lower: vec![-inf, -16., 2., -19., -inf, 11., -inf, -17., -inf],
            row_upper: vec![17., -11., inf, -15., -23., 12., 0., -12., -2.],
            offset: -10.,
            sense: ObjSense::Maximize,
            col_names: vec![],
            row_names: vec![],
            integrality,
        };
        let mut solver = MipSolver::new(model.clone());
        solver.config.gap_tolerance = 0.;
        let result = solver.solve();
        assert_eq!(result.status, MipStatus::Optimal);
        let solution = result.solution.unwrap();
        assert!(heuristics::valid_incumbent(&model, &solution.x));
        assert!((solution.objective - 1322. / 117.).abs() <= 1e-8);
        assert!(result.upper_bound - result.lower_bound <= solver.config.abs_gap_tolerance);
    }

    #[test]
    fn early_cutoff_reports_the_relaxation_interval() {
        // The triangle cover costs 1.5 with integer variables, 1.125
        // at the fractional vertex. This user tolerance admits either
        // the LP bound or a weaker cutoff certificate, never a zero gap.
        let mut model = set_cover();
        model.cost.fill(0.75);
        let mut solver = MipSolver::new(model);
        solver.config.abs_gap_tolerance = 0.5;
        solver.config.gap_tolerance = 0.;
        solver.config.cuts_enabled = false;
        solver.config.heuristics_enabled = false;
        assert!(solver.set_start(vec![1., 1., 0.]));
        let result = solver.solve_without_presolve();
        assert_eq!(result.status, MipStatus::Optimal);
        assert_eq!(result.upper_bound, 1.5);
        assert!(
            (1.0..=1.125).contains(&result.lower_bound),
            "{}",
            result.lower_bound
        );
        assert_eq!(result.gap, (1.5 - result.lower_bound) / 1.5);
    }

    #[test]
    fn tolerance_pruning_preserves_the_last_proven_bound() {
        for (maximize, count) in [(false, 1), (true, 1), (false, 512), (true, 512)] {
            let mut p = set_cover();
            if maximize {
                p.sense = ObjSense::Maximize;
                for cost in &mut p.cost {
                    *cost = -*cost;
                }
            }
            let mut solver = MipSolver::new(p);
            solver.config.abs_gap_tolerance = 0.25;
            solver.config.gap_tolerance = 0.;
            assert!(solver.set_start(vec![1., 1., 0.]));
            assert_eq!(solver.best_objective, 2.);
            for id in 0..count {
                solver.node_queue.push(Node {
                    id,
                    depth: 3,
                    lower_bound: if id == count - 1 { 1.875 } else { 3. },
                    parent: None,
                    branch_var: None,
                    branch_value: 0.,
                    branch_dir: BranchDirection::Down,
                    local_bounds: BoundPath::default(),
                });
            }
            // A single competitive sibling prevents wholesale deletion.
            let mut live = solver.node_queue.peek().unwrap().clone();
            live.id = count;
            live.lower_bound = 1.5;
            solver.node_queue.push(live);
            solver.discard_dominated_heap(Instant::now());
            assert_eq!(solver.node_queue.len(), count + 1);
            assert_eq!(solver.node_queue.pop().unwrap().id, count);
            assert_eq!(solver.cutoff_bound, f64::INFINITY);
            let mut frontier = subtree::Frontier::new();
            let status = solver.search(
                Instant::now(),
                &mut Default::default(),
                None,
                &mut frontier,
                false,
                None,
            );
            let result = solver.build_result(status);
            assert_eq!(result.status, MipStatus::Optimal);
            assert_eq!(result.stats.nodes_explored, 0);
            assert_eq!(result.stats.nodes_pruned, count);
            assert_eq!(result.gap, 0.0625);
            assert_eq!(frontier.closed, 1.875);
            let interval = (result.lower_bound, result.upper_bound);
            assert_eq!(interval, if maximize { (-2., -1.875) } else { (1.875, 2.) });
        }
    }

    #[test]
    fn node_ordering() {
        // Best-first: lower bound first
        let n1 = Node {
            id: 1,
            depth: 0,
            lower_bound: 5.0,
            parent: None,
            branch_var: None,
            branch_value: 0.,
            branch_dir: BranchDirection::Down,
            local_bounds: BoundPath::default(),
        };
        let n2 = Node {
            id: 2,
            depth: 1,
            lower_bound: 3.0,
            parent: None,
            branch_var: None,
            branch_value: 0.,
            branch_dir: BranchDirection::Down,
            local_bounds: BoundPath::default(),
        };

        let mut heap = BinaryHeap::new();
        heap.push(n1);
        heap.push(n2);

        // Should pop n2 first (lower bound = 3)
        let top = heap.pop().unwrap();
        assert_eq!(top.id, 2);
        assert!((top.lower_bound - 3.0).abs() < 1e-8);
    }

    #[test]
    fn stats_tracking() {
        let problem = assignment();
        let mut solver = MipSolver::new(problem);
        let result = solver.solve();

        assert!(result.stats.lp_solves > 0);
        assert!(result.stats.time_elapsed > Duration::ZERO);
    }

    #[test]
    fn node_limit_respected() {
        let problem = set_cover();
        let config = MipConfig {
            node_limit: 2,
            ..MipConfig::default()
        };
        let mut solver = MipSolver::with_config(problem, config);
        let result = solver.solve();

        assert!(
            result.stats.nodes_explored <= 3, // might process up to node_limit + 1
            "Should respect node limit"
        );
    }

    #[test]
    fn custom_branching_rule() {
        let problem = assignment();
        let mut solver = MipSolver::new(problem);
        solver.set_branching_rule(Box::new(branching::FirstFractional::new()));
        let result = solver.solve();

        assert!(result.status == MipStatus::Optimal || result.status == MipStatus::Feasible,);
    }

    #[test]
    fn gap_calculation() {
        let problem = assignment();
        let solver = MipSolver::new(problem);

        // Initially, gap should be infinity (no incumbent)
        assert_eq!(solver.gap(), f64::INFINITY);
    }

    #[test]
    fn reduced_cost_tightening_rounds_absolute_integer_endpoints() {
        struct Prices;
        impl LpSolver for Prices {
            fn node_reduced_costs(&self, bound: f64) -> Option<Vec<f64>> {
                assert_eq!(bound, 1.);
                Some(vec![1., -1.])
            }
            fn solve_lp(&self, _: &LpProblem, _: &[(usize, f64, f64)], _: &[Cut]) -> LpRelaxResult {
                unreachable!()
            }
        }
        let mut p = assignment();
        p.integrality.fill(Integrality::Integer);
        p.col_lower = vec![0.25, 0.];
        p.col_upper = vec![3., 2.75];
        let mut tree = MipSolver::with_lp_solver(p, MipConfig::default(), Box::new(Prices));
        tree.best_objective = 1.9;
        tree.best_solution = Some(MipSolution {
            x: vec![1., 2.],
            objective: 1.9,
            node_count: 0,
            gap: 1.,
        });
        let n = Node {
            id: 0,
            depth: 0,
            lower_bound: 1.,
            parent: None,
            branch_var: None,
            branch_value: 0.,
            branch_dir: BranchDirection::Down,
            local_bounds: BoundPath::default(),
        };
        let fixes = tree.reduced_cost_fixings(&n, &[0.25, 2.75], 1.);
        assert_eq!(fixes, vec![(0, 0.25, 1.), (1, 2., 2.75)]);
    }

    #[test]
    fn simple_lp_solver_feasible() {
        let problem = pure_lp();
        let result = SimpleLpSolver::solve_internal(&problem, &[]);
        assert_eq!(result.status, LpStatus::Optimal);
        assert!(result.objective.is_finite());
    }

    #[test]
    fn simple_lp_solver_with_bound_override() {
        let problem = pure_lp();
        // Force x0 >= 3 and x1 >= 3 => x0+x1 >= 6 > 5, infeasible
        let result = SimpleLpSolver::solve_internal(&problem, &[(0, 3.0, 10.0), (1, 3.0, 10.0)]);
        assert_eq!(result.status, LpStatus::Infeasible);
    }

    #[test]
    fn simple_lp_solver_infeasible_bounds() {
        let problem = pure_lp();
        // Set x0 lower > upper
        let result = SimpleLpSolver::solve_internal(&problem, &[(0, 5.0, 3.0)]);
        assert_eq!(result.status, LpStatus::Infeasible);
    }

    #[test]
    fn mip_solution_fields() {
        let sol = MipSolution {
            x: vec![1.0, 0.0],
            objective: 1.0,
            node_count: 5,
            gap: 0.0,
        };
        assert_eq!(sol.x.len(), 2);
        assert_eq!(sol.objective, 1.0);
        assert_eq!(sol.node_count, 5);
        assert_eq!(sol.gap, 0.0);
    }

    #[test]
    fn mip_stats_initial() {
        let stats = MipStats::new();
        assert_eq!(stats.nodes_explored, 0);
        assert_eq!(stats.nodes_pruned, 0);
        assert_eq!(stats.cuts_added, 0);
        assert_eq!(stats.lp_solves, 0);
    }

    #[test]
    fn decimal_cut_does_not_close_a_zero_cost_gap_by_rounding() {
        // Regression from the exact endpoint verifier, seed 418.
        let p = LpProblem::from_owned_mps(
            xepa_core::mps::parse_mps_str(
                r#"NAME decimal
OBJSENSE
 MIN
ROWS
 N obj
 L r0
 G r1
 L r2
 G r3
 L r4
 G r5
 L r6
COLUMNS
 x0 obj 2
 x0 r0 3.5
 x0 r1 0.6
 x0 r2 -0.5
 x0 r3 -1.1
 x0 r4 1.5
 x0 r5 -2.6
 x0 r6 3.3
 x1 obj 0
 x1 r0 -0.1
 x1 r1 4.5
 x1 r2 -1.4
 x1 r3 3.7
 x1 r4 -3.8
 x1 r5 -4.2
 x1 r6 -4.6
 x2 obj 1
 x2 r0 0.6
 x2 r1 -4.8
 x2 r2 0.5
 x2 r3 0.7
 x2 r4 -1.5
 x2 r5 -0.1
 x2 r6 2.1
 x3 obj 8
 x3 r0 2.4
 x3 r1 1.6
 x3 r2 -3.7
 x3 r3 -1.4
 x3 r4 3.6
 x3 r5 1.6
 x3 r6 3.5
 x4 obj -4
 x4 r0 -2.7
 x4 r1 2.6
 x4 r2 -1.2
 x4 r3 -3.6
 x4 r4 -4.4
 x4 r5 -3.3
 x4 r6 2.9
 x5 obj 7
 x5 r0 -0.2
 x5 r1 -2.1
 x5 r2 3.9
 x5 r3 2.4
 x5 r4 -2.7
 x5 r5 2.2
 x5 r6 2.2
RHS
 rhs r0 6.5
 rhs r1 7.6
 rhs r2 -1.1
 rhs r3 6.1
 rhs r4 -2.8
 rhs r5 -8.5
 rhs r6 2.6
BOUNDS
 UI b x0 2
 UI b x1 2
 UI b x2 1
 UI b x3 2
 UI b x4 1
 UP b x5 4
ENDATA
"#,
            )
            .unwrap(),
        );
        let (r, _) = structure::solve(&p, MipConfig::default(), None, None);
        assert_eq!(r.status, MipStatus::Optimal);
        assert!(r.upper_bound.abs() < 1e-8 && r.lower_bound.abs() < 1e-8);
        assert!(is_integer_feasible(&p, &r.solution.unwrap().x));
    }

    #[test]
    fn snapped_integer_reprices_continuous_recourse_before_cutoff() {
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n E r\nCOLUMNS\n x r 10\n y r 1 obj 3\nRHS\n b r 1\nBOUNDS\n BV b x\nENDATA\n"
        ).unwrap());
        let mut solver = MipSolver::new(p);
        solver.update_incumbent(vec![5e-7, 0.999995], 2.999985, &Instant::now());
        let s = solver.best_solution.unwrap();
        assert_eq!(s.x, vec![0., 1.]);
        assert_eq!(s.objective, 3.);
    }

    #[test]
    fn exact_integer_also_reprices_approximate_recourse() {
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n E r\nCOLUMNS\n x r 10\n y r 1 obj 3\nRHS\n b r 1\nBOUNDS\n BV b x\nENDATA\n"
        ).unwrap());
        let mut solver = MipSolver::new(p);
        solver.update_incumbent(vec![0., 0.9999992], 2.9999976, &Instant::now());
        assert_eq!(solver.best_solution.unwrap().objective, 3.);
    }

    #[test]
    fn correcting_recourse_keeps_the_relaxation_bound() {
        // A small residual becomes a large cost difference. Closing the
        // only node cannot turn the repaired primal cost into a proof.
        struct Approximate;
        impl LpSolver for Approximate {
            fn solve_lp(&self, _: &LpProblem, _: &[(usize, f64, f64)], _: &[Cut]) -> LpRelaxResult {
                LpRelaxResult {
                    status: LpStatus::Optimal,
                    solution: vec![0., 0.],
                    objective: 0.,
                }
            }
        }
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G r\nCOLUMNS\n x r 1 obj 20\n y r 1 obj 1000000\nRHS\n b r 0.0000005\nBOUNDS\n BV b x\nENDATA\n"
        ).unwrap());
        let mut m = MipSolver::with_lp_solver(
            p,
            MipConfig {
                cuts_enabled: false,
                heuristics_enabled: false,
                ..Default::default()
            },
            Box::new(Approximate),
        );
        m.structural_search = true;
        let result = m.solve();
        assert_eq!(result.status, MipStatus::Unresolved);
        assert_eq!(result.lower_bound, 0.);
        assert_eq!(result.solution.unwrap().objective, 0.5);
    }

    #[test]
    fn unresolved_child_preserves_bound_while_siblings_continue() {
        struct Fault {
            calls: std::cell::Cell<usize>,
            recover: bool,
        }
        impl LpSolver for Fault {
            fn solve_lp(&self, p: &LpProblem, b: &[(usize, f64, f64)], _: &[Cut]) -> LpRelaxResult {
                self.calls.set(self.calls.get() + 1);
                let solution = if b.is_empty() {
                    vec![1., 1. / 3., 1.]
                } else if self.calls.get() == 2 || !self.recover {
                    return LpRelaxResult {
                        status: LpStatus::Error,
                        objective: f64::NAN,
                        solution: vec![],
                    };
                } else if b.iter().any(|&(j, lo, _)| j == 1 && lo == 1.) {
                    vec![1., 1., 0.]
                } else {
                    vec![1., 0., 1.]
                };
                LpRelaxResult {
                    status: LpStatus::Optimal,
                    objective: compute_objective(p, &solution),
                    solution,
                }
            }
        }
        for recover in [false, true] {
            let mut problem = binary_knapsack();
            problem.cost[1] = -4.01;
            let mut m = MipSolver::with_lp_solver(
                problem,
                MipConfig {
                    strong_candidates: 0,
                    cuts_enabled: false,
                    heuristics_enabled: false,
                    ..Default::default()
                },
                Box::new(Fault {
                    calls: std::cell::Cell::new(0),
                    recover,
                }),
            );
            let r = m.solve();
            assert_eq!(r.status, MipStatus::Unresolved);
            assert_eq!(r.solution.is_some(), recover);
            assert_eq!(m.stats.nodes_explored, 3);
            assert!((r.lower_bound + 28.01 / 3.).abs() < 1e-9);
            assert_eq!(m.conflict_analyzer.num_clauses(), 0);
        }
    }

    #[test]
    fn stopped_native_root_reprices_untrusted_values_without_claiming_a_proof() {
        struct Stopped(NodeLp);
        impl LpSolver for Stopped {
            fn native_mut(&mut self) -> Option<&mut NodeLp> {
                Some(&mut self.0)
            }
            fn set_deadline(&mut self, deadline: Option<Instant>) {
                self.0.set_deadline(deadline);
            }
            fn take_interrupted_root(&self) -> Option<(Vec<f64>, Vec<f64>)> {
                // Includes an extra cut price, a NaN and an invalid point.
                Some((vec![99.; 3], vec![f64::NAN, 1e8]))
            }
            fn solve_lp(&self, _: &LpProblem, _: &[(usize, f64, f64)], _: &[Cut]) -> LpRelaxResult {
                LpRelaxResult {
                    status: LpStatus::TimeLimit,
                    solution: vec![99.; 3],
                    objective: 1e12,
                }
            }
        }
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let mut p = binary_knapsack();
            p.offset = 3.;
            p.sense = sense;
            if sense == ObjSense::Maximize {
                p.cost.iter_mut().for_each(|v| *v = -*v);
            }
            let mut solver = MipSolver::with_lp_solver(
                p,
                MipConfig {
                    heuristics_enabled: false,
                    time_limit: Duration::from_secs(2),
                    ..Default::default()
                },
                Box::new(Stopped(NodeLp::default())),
            );
            solver.native_presolve = true;
            let r = solver.solve_without_presolve();
            assert_eq!(r.status, MipStatus::TimeLimit);
            assert!(r.solution.is_none());
            if sense == ObjSense::Minimize {
                assert!(r.lower_bound.is_finite() && r.lower_bound <= -6.);
            } else {
                assert!(r.upper_bound.is_finite() && r.upper_bound >= 12.);
            }
            assert_eq!(r.stats.nodes_explored, 0);
        }
    }

    #[test]
    fn uncertain_relaxations_never_prune_or_prove() {
        struct Fault(LpStatus);
        impl LpSolver for Fault {
            fn solve_lp(&self, _: &LpProblem, _: &[(usize, f64, f64)], _: &[Cut]) -> LpRelaxResult {
                LpRelaxResult {
                    status: self.0,
                    solution: vec![],
                    objective: f64::NAN,
                }
            }
        }
        for status in [
            LpStatus::Error,
            LpStatus::Unbounded,
            LpStatus::Optimal,
            LpStatus::TimeLimit,
        ] {
            let mut m = MipSolver::with_lp_solver(
                binary_knapsack(),
                MipConfig::default(),
                Box::new(Fault(status)),
            );
            let result = m.solve();
            assert_eq!(
                result.status,
                if status == LpStatus::TimeLimit {
                    MipStatus::TimeLimit
                } else {
                    MipStatus::Unresolved
                }
            );
            assert_eq!(m.conflict_analyzer.num_clauses(), 0);
            assert!(result.gap.is_infinite());
        }
    }

    #[test]
    fn enumerate_binary_knapsacks_with_offsets() {
        for seed in 1..=64 {
            let mut p = binary_knapsack();
            p.offset = 13.;
            p.row_upper[0] = ((seed * 5) % 7) as f64 + 0.25;
            let maximize = seed % 2 == 0;
            let sign = if maximize { -1. } else { 1. };
            if maximize {
                p.sense = ObjSense::Maximize;
            }
            for j in 0..3 {
                p.cost[j] = sign * (((seed * (2 * j + 3)) % 13) as f64 - 9.);
            }
            let expected = (0..8)
                .map(|mask| (0..3).map(|j| ((mask >> j) & 1) as f64).collect::<Vec<_>>())
                .filter(|x| is_integer_feasible(&p, x))
                .map(|x| sign * compute_objective(&p, &x))
                .fold(f64::INFINITY, f64::min);
            for strong in [0, 3] {
                let r = MipSolver::with_config(
                    p.clone(),
                    MipConfig {
                        strong_candidates: strong,
                        cuts_enabled: strong == 0,
                        heuristics_enabled: strong == 0,
                        ..Default::default()
                    },
                )
                .solve();
                assert_eq!(r.status, MipStatus::Optimal, "seed {seed}");
                assert!(
                    (r.solution.unwrap().objective - sign * expected).abs() < 1e-7,
                    "seed {seed}"
                );
                assert!(r.gap < 1e-7 && (r.upper_bound - r.lower_bound).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn pseudocost_estimates_never_inflate_child_lower_bound() {
        let p = binary_knapsack();
        let mut solver = MipSolver::with_config(p, MipConfig::default());
        let parent = Node {
            id: 0,
            depth: 0,
            lower_bound: -10.0,
            parent: None,
            branch_var: None,
            branch_value: 0.0,
            branch_dir: BranchDirection::Down,
            local_bounds: BoundPath::default(),
        };
        // Candidate carries aggressive heuristic pseudocost estimates (higher than parent_bound),
        // but certified_bounds is [None, None] (no strong-branching LP probe was run).
        let candidate = BranchCandidate {
            variable: 0,
            value: 0.5,
            score: 1.0,
            down_bound: Some(100.0),
            up_bound: Some(200.0),
        };
        let preferred = solver
            .branch_with_plunge(&parent, &candidate, [None, None], -10.0, &[], true)
            .expect("preferred child");
        let queued = solver.node_queue.pop().expect("sibling child");
        assert!(
            (preferred.lower_bound - (-10.0)).abs() < 1e-12,
            "preferred child LB inflated by heuristic estimate: {}",
            preferred.lower_bound
        );
        assert!(
            (queued.lower_bound - (-10.0)).abs() < 1e-12,
            "queued child LB inflated by heuristic estimate: {}",
            queued.lower_bound
        );
    }
}
