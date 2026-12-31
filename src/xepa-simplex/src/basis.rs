//! Simplex basis representation with O(1) inverse mapping.

/// Position of a variable in the simplex tableau.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarStatus {
    /// Variable is in the basis.
    Basic,
    /// Nonbasic at lower bound.
    AtLower,
    /// Nonbasic at upper bound.
    AtUpper,
    /// Fixed (lower == upper) and nonbasic.
    Fixed,
    /// Free variable that is nonbasic (at zero).
    FreeNonbasic,
}

impl VarStatus {
    /// Convert between row activity and the signed slack s = -Ax.
    pub fn negated(self) -> Self {
        match self {
            Self::AtLower => Self::AtUpper,
            Self::AtUpper => Self::AtLower,
            other => other,
        }
    }

    /// Keep the structural basis when an edit removes a nonbasic side.
    pub(crate) fn with_bounds(self, lo: f64, hi: f64) -> Self {
        match self {
            Self::Basic => Self::Basic,
            _ if lo == hi => Self::Fixed,
            Self::AtUpper if hi.is_finite() => Self::AtUpper,
            _ if lo.is_finite() => Self::AtLower,
            _ if hi.is_finite() => Self::AtUpper,
            _ => Self::FreeNonbasic,
        }
    }
}

/// Basis information for warm starting and solution recovery.
#[derive(Debug, Clone)]
pub struct SimplexBasis {
    /// For each variable (0..num_total), its status.
    /// num_total = num_cols + num_rows (original vars + slacks).
    pub var_status: Vec<VarStatus>,
    /// Indices of basic variables (length m = num_rows).
    /// basic_vars[k] = j means variable j is basic in position k.
    pub basic_vars: Vec<usize>,
    /// Inverse map: basic_index[j] = k if variable j is basic in position k.
    /// basic_index[j] = usize::MAX if variable j is not basic.
    pub basic_index: Vec<usize>,
}

impl SimplexBasis {
    /// Create a new basis with the given dimensions.
    pub fn new(num_total: usize, num_rows: usize) -> Self {
        Self {
            var_status: vec![VarStatus::AtLower; num_total],
            basic_vars: Vec::with_capacity(num_rows),
            basic_index: vec![usize::MAX; num_total],
        }
    }

    /// Check if variable j is basic.
    #[inline]
    pub fn is_basic(&self, j: usize) -> bool {
        self.var_status[j] == VarStatus::Basic
    }

    /// Swap entering variable into the basis at position `leave_pos`,
    /// evicting the current occupant.
    pub fn pivot(&mut self, entering: usize, leave_pos: usize, leave_status: VarStatus) {
        let leaving = self.basic_vars[leave_pos];

        // Update leaving variable
        self.var_status[leaving] = leave_status;
        self.basic_index[leaving] = usize::MAX;

        // Update entering variable
        self.var_status[entering] = VarStatus::Basic;
        self.basic_vars[leave_pos] = entering;
        self.basic_index[entering] = leave_pos;
    }

    /// Rebuild the inverse map from basic_vars. Call after deserialization
    /// or manual modification of basic_vars.
    pub fn rebuild_index(&mut self) {
        let n = self.basic_index.len();
        self.basic_index.fill(usize::MAX);
        for (k, &j) in self.basic_vars.iter().enumerate() {
            debug_assert!(j < n, "basic var {j} out of range (n={n})");
            self.basic_index[j] = k;
        }
    }
}
