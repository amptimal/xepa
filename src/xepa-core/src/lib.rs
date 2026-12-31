//! Shared model representation, I/O and cooperative execution.

pub mod certificate;
pub mod equilibration;
pub mod execution;
pub mod lp;
pub mod matrix;
pub mod model;
pub mod mps;
pub mod orchestrator;
pub mod policy;
pub mod problem;
pub mod solution;
pub mod sparse;
pub mod standard_form;

pub use lp::{Integrality, LpProblem, ObjSense};
pub use problem::Problem;
pub use solution::{Solution, SolveStatus};
pub use sparse::{CscMatrix, CsrMatrix};
