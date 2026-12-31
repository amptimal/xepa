//! Xepa GPU — GPU-accelerated solvers and first-order LP methods.
//!
//! This crate provides:
//! - **PDLP**: A CPU implementation of the Primal-Dual Hybrid Gradient (PDHG) algorithm
//!   for solving large-scale linear programs. This is the same algorithm family used by
//!   Google's PDLP and NVIDIA's cuPDLP/cuPDLPx.
//! - **Metal**: macOS feasibility search and batched reflected PDHG proposals.
//!
//! The PDLP solver is particularly effective for:
//! - Very large LPs where simplex/IPM factorization is expensive
//! - Problems where moderate accuracy (1e-4 to 1e-6) is sufficient
//! - Warm-starting from a previous solution

pub mod barrier;
pub mod metal;
pub mod pdlp;
pub mod reflected;

pub use pdlp::{PdlpConfig, PdlpSolution, PdlpSolver, PdlpStatus, StepSizeRule};

/// Check if CUDA is available on this system.
pub fn cuda_available() -> bool {
    // TODO: Check for CUDA runtime
    false
}
