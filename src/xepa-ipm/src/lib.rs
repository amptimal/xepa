//! Xepa Interior Point Method -- high-performance barrier solver.
//!
//! Uses a production-grade sparse Cholesky factorization for the normal equations,
//! with AMD fill-reducing ordering, symbolic/numeric factorization separation,
//! and dynamic regularization. Targets the IPM performance gap between HiGHS and COPT.
//!
//! # Algorithm
//!
//! Implements the **Mehrotra predictor-corrector** interior point method for
//! solving standard-form linear programs:
//!
//! ```text
//! min  c^T x
//! s.t. Ax = b
//!      x >= 0
//! ```
//!
//! Each iteration:
//! 1. Computes an affine-scaling (predictor) direction by solving the normal equations
//! 2. Estimates the centering parameter sigma via the Mehrotra heuristic
//! 3. Computes a combined centering-corrector direction
//! 4. Takes a step with fraction-to-boundary rule
//!
//! The bottleneck is the sparse Cholesky factorization of the m x m normal equations
//! matrix N = A * diag(x/s) * A^T, using AMD ordering and left-looking factorization.
//!
//! # Crossover
//!
//! The CLI uses sparse crossover in xepa-simplex::session::LpSession.
//!
//! # Usage
//!
//! ```rust
//! use xepa_ipm::barrier::{IPMSolver, IPMSettings, CscMatrix};
//!
//! // Define a simple LP: min -x1 - x2, s.t. x1 + x2 + x3 = 1, x >= 0
//! let a = CscMatrix {
//!     num_rows: 1,
//!     num_cols: 3,
//!     col_ptrs: vec![0, 1, 2, 3],
//!     row_indices: vec![0, 0, 0],
//!     values: vec![1.0, 1.0, 1.0],
//! };
//! let b = vec![1.0];
//! let c = vec![-1.0, -1.0, 0.0];
//!
//! let solver = IPMSolver::with_defaults();
//! let result = solver.solve(&a, &b, &c);
//! assert_eq!(result.status, xepa_ipm::barrier::IPMStatus::Optimal);
//! ```

#[cfg(xepa_accelerate)]
mod accelerate;
mod assembly;
pub mod augmented;
pub mod barrier;
pub mod boxed;
pub mod cholesky;
mod leaves;
mod ordering;
mod refine;
mod schur;
pub mod supernodal;

// Re-export primary types for convenience
pub use barrier::{
    BoundMultipliers, CscMatrix, IPMResult, IPMSettings, IPMSolver, IPMStatus, LinearSystemType,
};
pub use boxed::{BoxedIpmSolver, BoxedLpInput};
