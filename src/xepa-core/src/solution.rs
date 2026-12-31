//! Solution types for the Xepa solver.

use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Status of a solve attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolveStatus {
    /// Optimal solution found.
    Optimal,
    /// Problem is infeasible.
    Infeasible,
    /// Problem is unbounded.
    Unbounded,
    /// Time limit reached without proving optimality.
    TimeLimit,
    /// Solver encountered an error.
    Error,
    /// Solver has not yet started.
    NotStarted,
}

/// Which algorithm produced the solution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Algorithm {
    /// Xepa dual simplex (CPU, Rust)
    XepaSimplex,
    /// Xepa IPM / barrier (CPU, Rust)
    XepaIPM,
    /// cuOpt GPU barrier method
    CuOptBarrier,
    /// cuPDLP first-order GPU method
    CuPDLP,
    /// Xepa MIP solver (Rust)
    XepaMIP,
}

/// A solution returned by the Xepa solver.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Solution {
    /// Solve status.
    pub status: SolveStatus,
    /// Objective value (if feasible solution found).
    pub objective: Option<f64>,
    /// Variable values (if solution found).
    pub values: Option<Vec<f64>>,
    /// Which algorithm produced this solution.
    pub algorithm: Algorithm,
    /// Wall-clock time to solve.
    pub solve_time: Duration,
    /// Optimality gap (for MIP, 0.0 if proven optimal).
    pub gap: f64,
    /// Number of simplex iterations (if applicable).
    pub iterations: Option<u64>,
    /// Number of branch-and-bound nodes (if MIP).
    pub nodes: Option<u64>,
}
