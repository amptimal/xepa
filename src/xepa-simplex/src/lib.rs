//! Xepa Simplex — Production-grade sparse dual simplex solver.
//!
//! Provides a high-performance dual simplex implementation with:
//! - Sparse LU factorization with Markowitz pivot selection
//! - Forrest-Tomlin rank-1 LU updates
//! - Hyper-sparse FTRAN/BTRAN for large sparse problems
//! - Dual Steepest Edge pricing with Devex fallback
//! - Harris ratio test with Bound Flipping (BFRT)
//! - Cost perturbation for degeneracy handling
//! - Triangular crash for initial basis
//!
//! Designed to replace HiGHS simplex in the Xepa solver race and handle
//! Mittelmann-scale LP benchmarks (10K-500K rows).

pub mod basis;
pub mod constants;
pub mod crash;
mod crossover;
pub mod data;
pub mod linked;
pub mod lu;
pub mod perturbation;
mod phase1;
pub mod pricing;
pub mod primal;
pub mod ratiotest;
mod recover;
pub mod scaling;
pub mod session;
pub mod solve;
mod terminal;
pub mod working;

pub use basis::{SimplexBasis, VarStatus};
pub use primal::PrimalSimplexSolver;
pub use solve::{DualSimplexSolver, SimplexConfig, SimplexResult, SimplexStatus};
pub mod quotient;
