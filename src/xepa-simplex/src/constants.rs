//! Named constants for tolerances, thresholds, and tuning parameters.
//!
//! Centralizes magic numbers used across the simplex solver so they're
//! easy to find, understand, and tune.

// ---------------------------------------------------------------------------
// Problem size thresholds
// ---------------------------------------------------------------------------

/// Beyond this size, validate selected DSE rows by BTRAN and avoid the
/// quadratic, all-row refresh. Each accepted pivot still updates weights.
pub const DSE_REFRESH_THRESHOLD: usize = 3_000;

/// Small problems: cap FT updates at this for better numerical accuracy.
pub const SMALL_PROBLEM_MAX_FT: usize = 50;

/// Small problem threshold (rows).
pub const SMALL_PROBLEM_ROWS: usize = 500;

/// Large problem threshold (rows) for bumping minimum FT updates.
pub const LARGE_PROBLEM_ROWS: usize = 5000;

/// Minimum FT updates for large problems.
pub const LARGE_PROBLEM_MIN_FT: usize = 250;

/// Use partial ratio pricing for medium problems (m > this).
pub const PARTIAL_PRICING_THRESHOLD: usize = 1000;

/// Verbose logging interval (every N iterations).
pub const VERBOSE_LOG_INTERVAL: usize = 1000;

// ---------------------------------------------------------------------------
// Perturbation scales
// ---------------------------------------------------------------------------

/// Primary perturbation scale for directed cost perturbation.
/// Pushes reduced costs away from zero after dual initialization.
/// Too small (1e-10) invisible to dual_tol; too large (1e-6) breaks infeasibility detection.
pub const PERTURBATION_SCALE: f64 = 1e-8;

/// Re-perturbation scale (smaller than primary, used on second attempt).
pub const PERTURBATION_RE_SCALE: f64 = 1e-9;

/// Minimal perturbation for anti-cycling kicks during cleanup/recovery.
pub const PERTURBATION_KICK_SCALE: f64 = 1e-12;

// ---------------------------------------------------------------------------
// Numerical tolerances
// ---------------------------------------------------------------------------

/// Near-zero threshold for diagonal elements in LU / pivot denominators.
/// Values below this are treated as numerically singular.
pub const SINGULAR_TOL: f64 = 1e-30;

/// Near-zero threshold for detecting fixed/equal bounds (lo ≈ hi).
pub const FIXED_BOUND_TOL: f64 = 1e-12;

/// Minimum acceptable DSE/Devex weight (floor to prevent division explosion).
pub const WEIGHT_FLOOR: f64 = 1e-4;

/// Minimum weight for numerical stability in weight updates.
pub const WEIGHT_MIN: f64 = 1e-20;

/// Sparse skip threshold: elements below this in absolute value are
/// treated as zero in weight updates.
pub const SPARSE_ZERO_TOL: f64 = 1e-20;

/// Degenerate theta tolerance multiplier (applied to primal_tol).
pub const DEGENERATE_THETA_MULTIPLIER: f64 = 10.0;

/// Degenerate theta floor.
pub const DEGENERATE_THETA_FLOOR: f64 = 1e-12;

// ---------------------------------------------------------------------------
// Progress / stagnation detection
// ---------------------------------------------------------------------------

/// Infeasibility must decrease by this factor to count as progress.
pub const INFEAS_PROGRESS_RATIO: f64 = 0.95;

/// Leaving infeasibility must decrease by this factor to count as progress.
pub const LEAVE_PROGRESS_RATIO: f64 = 0.999;

/// DSE weight validation ratio: if updated_weight < this * computed_weight,
/// the weight is considered inaccurate and the row is re-selected.
pub const DSE_WEIGHT_VALIDATION_RATIO: f64 = 0.25;

/// DSE weight validation upper bound (ratio > this triggers correction).
pub const DSE_WEIGHT_VALIDATION_UPPER: f64 = 4.0;

// ---------------------------------------------------------------------------
// Crash
// ---------------------------------------------------------------------------

/// Minimum pivot magnitude for crash basis column selection.
pub const CRASH_PIVOT_TOL: f64 = 1e-4;

// ---------------------------------------------------------------------------
// LU factorization
// ---------------------------------------------------------------------------

/// Fill growth multiplier trigger for adaptive refactorization.
/// When fill exceeds initial_nnz * this, force refactorization.
pub const FILL_GROWTH_TRIGGER: f64 = 5.0;
