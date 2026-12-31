//! Domain-specific MIP plugin contract.
//!
//! Keeps specialized structure detectors, primal guides, and Lagrangian bound
//! providers decoupled from `xepa-mip`'s general branch-and-cut core.
//!
//! Every proposal returned by a plugin is verified in original coordinates by
//! `MipSolver` before it can update an incumbent or global lower bound.
use std::time::{Duration, Instant};
use xepa_core::{CsrMatrix, LpProblem, model::StructureHints};

/// Checked primal candidate and optional certified lower bound from a plugin.
#[derive(Debug, Clone)]
pub struct DomainProposal {
    /// Primal assignment in original column order.
    pub x: Vec<f64>,
    /// Internal guide iterations (for telemetry only).
    pub iterations: usize,
    /// Optional lower bound in minimization units, certified over the full model.
    pub lower_bound: Option<f64>,
}

/// Optional domain plugin invoked before general branch-and-cut.
pub trait DomainPlugin: Send {
    /// Short identifier for logs and diagnostics.
    fn name(&self) -> &'static str;

    /// Return `Some(reason)` if this model is ineligible for the plugin.
    fn eligibility_error(&self, problem: &LpProblem) -> Option<&'static str>;

    /// Minimum remaining time needed before starting an unrestricted tree
    /// when the plugin already produced a checked incumbent.
    fn recovery_window(&self, _problem: &LpProblem, _limit: Duration) -> Duration {
        Duration::ZERO
    }

    /// Detect, verify, and solve/propose a checked primal point and optional
    /// certified lower bound within `deadline`.
    fn seed(
        &mut self,
        problem: &LpProblem,
        csr: &CsrMatrix,
        hints: Option<&StructureHints>,
        deadline: Instant,
        gap_target: f64,
    ) -> Option<DomainProposal>;
}
