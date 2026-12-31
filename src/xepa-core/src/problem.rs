//! Problem representation and analysis for the Xepa solver.

use crate::lp::LpProblem;
use crate::mps;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Represents a linear or mixed-integer optimization problem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Problem {
    /// Problem name (from MPS file or user-provided)
    pub name: String,
    /// Number of variables
    pub num_vars: usize,
    /// Number of constraints
    pub num_constraints: usize,
    /// Number of integer variables (0 for pure LP)
    pub num_integers: usize,
    /// Number of non-zeros in constraint matrix
    pub num_nonzeros: usize,
    /// Problem file path (MPS format)
    pub file_path: Option<String>,
    /// The LP/MIP data (constraint matrix, bounds, etc.)
    #[serde(skip)]
    pub lp: Option<LpProblem>,
}

impl Problem {
    /// Load a problem from an MPS file.
    pub fn from_mps(path: &Path) -> anyhow::Result<Self> {
        let parsed = mps::parse_mps_file(path)?;
        let lp = LpProblem::from_parsed_mps(&parsed);
        let num_integers = lp
            .integrality
            .iter()
            .filter(|i| !matches!(i, crate::lp::Integrality::Continuous))
            .count();

        Ok(Self {
            name: parsed.name.clone(),
            num_vars: lp.a_matrix.ncols,
            num_constraints: lp.a_matrix.nrows,
            num_integers,
            num_nonzeros: lp.a_matrix.values.len(),
            file_path: Some(path.to_string_lossy().to_string()),
            lp: Some(lp),
        })
    }

    /// Whether this is a pure LP (no integer variables).
    pub fn is_lp(&self) -> bool {
        self.num_integers == 0
    }

    /// Whether this is a MIP (has integer variables).
    pub fn is_mip(&self) -> bool {
        self.num_integers > 0
    }

    /// Matrix density (fraction of non-zeros).
    pub fn density(&self) -> f64 {
        if self.num_vars == 0 || self.num_constraints == 0 {
            return 0.0;
        }
        self.num_nonzeros as f64 / (self.num_vars as f64 * self.num_constraints as f64)
    }
}
