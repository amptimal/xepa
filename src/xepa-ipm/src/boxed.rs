//! Native boxed- and free-variable Interior Point Method (Mehrotra + Gondzio).
//!
//! Solves general linear programs directly in equality-with-box-bounds form:
//!
//! ```text
//! min  c^T x + offset
//! s.t. A x = b
//!      0 <= x_j <= u_j   (boxed)
//!      0 <= x_j          (non-negative)
//!      x_j free          (unbounded)
//! ```
//!
//! Unlike standard-form conversion (`standard_form.rs`), this avoids:
//! - Adding an equality row + slack column per finite upper bound
//! - Splitting free variables into `x+ - x-`
//! - Doubling ranged rows into two inequality rows
//!
//! Supports both:
//! - Static-pattern, zero-allocation Normal Equations (`A * Theta * A^T`) via `faer` LL^T
//! - Supernodal, zero-allocation Augmented System (`[-Theta^-1, A^T; A, delta I]`) via `faer` LDL^T
//! - Two Gondzio corrections by default, with an optional timing-based cap.

#[path = "border.rs"]
mod border;
#[path = "curvature.rs"]
mod curvature;
#[cfg(xepa_accelerate)]
#[path = "dense_normal.rs"]
mod dense_normal;
#[path = "fgmres.rs"]
mod fgmres;
#[path = "hsd.rs"]
mod hsd;
#[path = "pcg.rs"]
mod pcg;
#[path = "warm.rs"]
mod warm;

use curvature::{Curvature, Edge, Terms};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use tracing::{info, trace, warn};

use crate::augmented::{AugmentedSystemSolver, CompactDualSolver};
use crate::barrier::{
    BoundMultipliers, CscMatrix, IPMResult, IPMSettings, IPMStatus, LinearSystemType,
};
use crate::cholesky::{NormalEquationsBuilder, SparseCholesky};
use crate::schur::Schur;

/// Direct LP input for `BoxedIpmSolver`. The default matrix is borrowed.
pub struct BoxedLpInput<'a, A = &'a CscMatrix> {
    pub a: A,
    pub row_lower: &'a [f64],
    pub row_upper: &'a [f64],
    pub col_lower: &'a [f64],
    pub col_upper: &'a [f64],
    pub cost: &'a [f64],
    pub offset: f64,
    pub minimize: bool,
}

type View<'a> = BoxedLpInput<'a, crate::barrier::CscRef<'a>>;

impl<'a> BoxedLpInput<'a> {
    fn view(&self) -> View<'a> {
        View {
            a: self.a.into(),
            row_lower: self.row_lower,
            row_upper: self.row_upper,
            col_lower: self.col_lower,
            col_upper: self.col_upper,
            cost: self.cost,
            offset: self.offset,
            minimize: self.minimize,
        }
    }
}

impl<'a> From<&'a xepa_core::LpProblem> for View<'a> {
    fn from(p: &'a xepa_core::LpProblem) -> Self {
        Self {
            a: (&p.a_matrix).into(),
            row_lower: &p.row_lower,
            row_upper: &p.row_upper,
            col_lower: &p.col_lower,
            col_upper: &p.col_upper,
            cost: &p.cost,
            offset: p.offset,
            minimize: p.sense == xepa_core::ObjSense::Minimize,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum VarKind {
    NonNeg,
    Boxed(f64), // upper bound u > 0 (lower bound shifted to 0)
    Free,
}

#[derive(Debug, Clone, Copy)]
enum ColMap {
    Fixed(f64),
    Shifted { idx: usize, shift: f64 },
    Flipped { idx: usize, upper: f64 },
    Free { idx: usize },
}

struct BoxedForm {
    a: CscMatrix,
    b: Vec<f64>,
    c: Vec<f64>,
    kinds: Vec<VarKind>,
    col_map: Vec<ColMap>,
    row_map: Vec<Option<std::num::NonZeroUsize>>,
    #[allow(dead_code)]
    num_orig_cols: usize,
    /// Number of non-slack (structural) columns in `a` (`0..n_vars`); slacks occupy `n_vars..a.num_cols`.
    n_vars: usize,
    /// For each row `i in 0..a.num_rows`, `Some(slack_col)` if row `i` has an inequality/ranged slack.
    row_slack_col: Vec<Option<usize>>,
    obj_offset: f64,
    sign: f64, // +1.0 for Minimize, -1.0 for Maximize
    has_free: bool,
    num_boxed: usize,
}

#[path = "upper.rs"]
mod upper;

impl BoxedForm {
    // The barrier owns one matrix. Read original coefficients from
    // the borrowed input for refinement and final residuals. Dividing a
    // rounded scaled coefficient by its scales would lose information.
    fn original_entries(&self, input: &View<'_>, mut visit: impl FnMut(usize, usize, f64)) {
        for (j, map) in self.col_map.iter().enumerate() {
            let (column, sign) = match *map {
                ColMap::Fixed(_) => continue,
                ColMap::Flipped { idx, .. } => (idx, -1.),
                ColMap::Shifted { idx, .. } | ColMap::Free { idx } => (idx, 1.),
            };
            for k in input.a.col_ptrs[j]..input.a.col_ptrs[j + 1] {
                let value = input.a.values[k];
                if value != 0.
                    && let Some(row) = self.row_map[input.a.row_indices[k]]
                {
                    visit(row.get() - 1, column, sign * value);
                }
            }
        }
        // Slack signs are invariant under positive Ruiz factors.
        for j in self.n_vars..self.a.num_cols {
            let k = self.a.col_ptrs[j];
            visit(self.a.row_indices[k], j, self.a.values[k].signum());
        }
    }

    fn equilibrate(&mut self, rows: &[f64], cols: &[f64]) {
        for (j, &scale) in cols.iter().enumerate() {
            for p in self.a.col_ptrs[j]..self.a.col_ptrs[j + 1] {
                self.a.values[p] = self.a.values[p] * rows[self.a.row_indices[p]] * scale;
            }
        }
    }

    /// A removed row has no internal multiplier. Decode the compact
    /// one-based representation here for warm starts and both solvers.
    fn mapped_rows(&self) -> impl ExactSizeIterator<Item = Option<usize>> + '_ {
        self.row_map.iter().map(|entry| entry.map(|v| v.get() - 1))
    }

    /// Reuse the two work vectors. Structural columns retain their order
    /// under elimination, so each live index is at most its original
    /// position. Expanding backwards never overwrites an unread entry.
    fn multipliers(
        &self,
        reduced: &[f64],
        mut lower: Vec<f64>,
        mut upper: Vec<f64>,
    ) -> BoundMultipliers {
        let n = self.col_map.len();
        lower.resize(n, 0.);
        upper.resize(n, 0.);
        for (j, map) in self.col_map.iter().enumerate().rev() {
            (lower[j], upper[j]) = match *map {
                ColMap::Fixed(_) => {
                    let r = self.sign * reduced[j];
                    (r.max(0.), (-r).max(0.))
                }
                ColMap::Free { .. } => (0., 0.),
                ColMap::Flipped { idx, .. } => (0., lower[idx]),
                ColMap::Shifted { idx, .. } => {
                    let t = if matches!(self.kinds[idx], VarKind::Boxed(_)) {
                        upper[idx]
                    } else {
                        0.
                    };
                    (lower[idx], t)
                }
            };
        }
        BoundMultipliers { lower, upper }
    }

    /// An analytically solved box has no interior multipliers.
    fn exact_multipliers(&self, reduced: &[f64]) -> BoundMultipliers {
        let mut lower = vec![0.; self.n_vars];
        let mut upper = vec![0.; self.n_vars];
        for (&r, map) in reduced.iter().zip(&self.col_map) {
            let price = self.sign * r;
            match *map {
                ColMap::Shifted { idx, .. } => {
                    lower[idx] = price.max(0.);
                    upper[idx] = (-price).max(0.);
                }
                ColMap::Flipped { idx, .. } => lower[idx] = (-price).max(0.),
                _ => {}
            }
        }
        self.multipliers(reduced, lower, upper)
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

// A few expensive bounded variables can dominate the projected
// dual. Shifting every slack by its worst negative entry then gives
// the cheap variables an unnecessarily large complementarity gap.
// For nonnegative costs, zero row prices already give nonnegative
// reduced costs. Use this start only with a sparse expensive block.
fn separated_costs(c: &[f64], kinds: &[VarKind]) -> bool {
    if c.len() < 8192 {
        return false;
    }
    let mut boxes = 0;
    let mut peak = 0_f64;
    for (&v, &kind) in c.iter().zip(kinds) {
        match kind {
            VarKind::NonNeg if (0.0..=1.0).contains(&v) => {}
            VarKind::Boxed(u) if v.is_finite() && v >= 0. && u.is_finite() && u >= 1e-8 => {
                boxes += 1;
                peak = peak.max(v);
            }
            _ => return false,
        }
    }
    peak >= 1000. && boxes <= c.len() / 100
}

/// A fixed absolute multiplier on a very loose upper bound contributes
/// u * t to the dual objective. Detect when many such terms can dominate
/// the starting gap even though the model has modest right-hand sides.
fn wide_intervals(kinds: &[VarKind], rhs_norm: f64) -> bool {
    let threshold = 65536. * rhs_norm.max(1.);
    kinds.len() >= 8192
        && kinds
            .iter()
            .filter(|k| matches!(k, VarKind::Boxed(u) if u.is_finite() && *u >= threshold))
            .count()
            >= kinds.len().div_ceil(16)
}

/// Bound the contribution of each artificial price floor to x*z or w*t.
#[inline]
fn price_floor(distance: f64, wide: bool) -> f64 {
    // A single remote bound also matters on a small LP, including
    // one solved as a representative of many independent copies.
    if wide || distance >= 65536. {
        1e-16 / distance.max(1.)
    } else {
        1e-16
    }
}

fn build_boxed_form(input: &View<'_>) -> Result<BoxedForm, IPMStatus> {
    let m_orig = input.a.num_rows;
    let n_orig = input.a.num_cols;
    let sign = if input.minimize { 1.0 } else { -1.0 };

    let mut rl = input.row_lower.to_vec();
    let mut ru = input.row_upper.to_vec();
    let mut obj_offset = sign * input.offset;

    let mut col_map = Vec::with_capacity(n_orig);
    let mut kinds: Vec<VarKind> = Vec::with_capacity(n_orig + m_orig);
    let mut c_new: Vec<f64> = Vec::with_capacity(n_orig + m_orig);
    let mut has_free = false;
    let mut num_boxed = 0usize;

    for j in 0..n_orig {
        let lo = input.col_lower[j];
        let hi = input.col_upper[j];
        let cj = sign * input.cost[j];

        if lo > hi + 1e-9 {
            return Err(IPMStatus::Infeasible);
        }

        let lo_fin = lo.is_finite();
        let hi_fin = hi.is_finite();

        if lo_fin && hi_fin && (hi - lo) <= 1e-12 {
            let val = 0.5 * (lo + hi);
            col_map.push(ColMap::Fixed(val));
            if val != 0.0 {
                obj_offset += cj * val;
                for p in input.a.col_ptrs[j]..input.a.col_ptrs[j + 1] {
                    let i = input.a.row_indices[p];
                    let delta = input.a.values[p] * val;
                    if rl[i].is_finite() {
                        rl[i] -= delta;
                    }
                    if ru[i].is_finite() {
                        ru[i] -= delta;
                    }
                }
            }
            continue;
        }

        let idx = kinds.len();

        if lo_fin && hi_fin {
            let span = hi - lo;
            kinds.push(VarKind::Boxed(span));
            num_boxed += 1;
            c_new.push(cj);
            col_map.push(ColMap::Shifted { idx, shift: lo });
            if lo != 0.0 {
                obj_offset += cj * lo;
                for p in input.a.col_ptrs[j]..input.a.col_ptrs[j + 1] {
                    let i = input.a.row_indices[p];
                    let delta = input.a.values[p] * lo;
                    if rl[i].is_finite() {
                        rl[i] -= delta;
                    }
                    if ru[i].is_finite() {
                        ru[i] -= delta;
                    }
                }
            }
        } else if lo_fin {
            kinds.push(VarKind::NonNeg);
            c_new.push(cj);
            col_map.push(ColMap::Shifted { idx, shift: lo });
            if lo != 0.0 {
                obj_offset += cj * lo;
                for p in input.a.col_ptrs[j]..input.a.col_ptrs[j + 1] {
                    let i = input.a.row_indices[p];
                    let delta = input.a.values[p] * lo;
                    if rl[i].is_finite() {
                        rl[i] -= delta;
                    }
                    if ru[i].is_finite() {
                        ru[i] -= delta;
                    }
                }
            }
        } else if hi_fin {
            kinds.push(VarKind::NonNeg);
            c_new.push(-cj);
            col_map.push(ColMap::Flipped { idx, upper: hi });
            if hi != 0.0 {
                obj_offset += cj * hi;
                for p in input.a.col_ptrs[j]..input.a.col_ptrs[j + 1] {
                    let i = input.a.row_indices[p];
                    let delta = input.a.values[p] * hi;
                    if rl[i].is_finite() {
                        rl[i] -= delta;
                    }
                    if ru[i].is_finite() {
                        ru[i] -= delta;
                    }
                }
            }
        } else {
            kinds.push(VarKind::Free);
            has_free = true;
            c_new.push(cj);
            col_map.push(ColMap::Free { idx });
        }
    }

    // Only presence matters. Avoid allocating another index per entry or
    // repeating the structural mapping already captured in col_map.
    let mut present = vec![false; m_orig];
    for (j, map) in col_map.iter().enumerate() {
        if !matches!(map, ColMap::Fixed(_)) {
            for p in input.a.col_ptrs[j]..input.a.col_ptrs[j + 1] {
                if input.a.values[p] != 0.0 {
                    present[input.a.row_indices[p]] = true;
                }
            }
        }
    }

    // Classify rows: skip free rows and empty feasible rows; add 1 slack for inequality/ranged rows
    // Store one-based indices so that absent rows occupy no extra word.
    let mut row_map = vec![None; m_orig];
    let mut b_new: Vec<f64> = Vec::with_capacity(m_orig);
    let n_vars = kinds.len();
    let mut row_slack_col = Vec::with_capacity(m_orig);
    let mut slack_signs = Vec::new();

    for i in 0..m_orig {
        let lo = rl[i];
        let hi = ru[i];
        let lo_fin = lo.is_finite();
        let hi_fin = hi.is_finite();
        if !lo_fin && !hi_fin {
            continue;
        }
        if lo_fin && hi_fin && lo > hi + 1e-9 {
            return Err(IPMStatus::Infeasible);
        }
        if !present[i] {
            if (lo_fin && 0.0 < lo - 1e-7) || (hi_fin && 0.0 > hi + 1e-7) {
                return Err(IPMStatus::Infeasible);
            }
            continue;
        }

        let r_new = b_new.len();
        row_map[i] = std::num::NonZeroUsize::new(r_new + 1);
        if lo_fin && hi_fin && (hi - lo) <= 1e-12 {
            b_new.push(0.5 * (lo + hi));
            row_slack_col.push(None);
            continue;
        }
        b_new.push(if lo_fin { lo } else { hi });
        row_slack_col.push(Some(kinds.len()));
        slack_signs.push(if lo_fin { -1_i8 } else { 1 });
        if lo_fin && hi_fin {
            num_boxed += 1;
            kinds.push(VarKind::Boxed(hi - lo));
        } else {
            kinds.push(VarKind::NonNeg);
        }
    }
    drop((rl, ru, present));
    let m_new = b_new.len();
    let n_total = kinds.len();
    c_new.resize(n_total, 0.);
    let mut col_ptrs = Vec::with_capacity(n_total + 1);
    let mut row_indices = Vec::with_capacity(input.a.values.len() + slack_signs.len());
    let mut values = Vec::with_capacity(input.a.values.len() + slack_signs.len());
    col_ptrs.push(0);

    for (j, map) in col_map.iter().enumerate() {
        let f = match map {
            ColMap::Fixed(_) => continue,
            ColMap::Flipped { .. } => -1.,
            ColMap::Shifted { .. } | ColMap::Free { .. } => 1.,
        };
        for p in input.a.col_ptrs[j]..input.a.col_ptrs[j + 1] {
            let v = input.a.values[p];
            if v == 0.0 {
                continue;
            }
            if let Some(r_new) = row_map[input.a.row_indices[p]] {
                row_indices.push(r_new.get() - 1);
                values.push(f * v);
            }
        }
        col_ptrs.push(row_indices.len());
    }

    for (row, &column) in row_slack_col.iter().enumerate() {
        if let Some(j) = column {
            debug_assert_eq!(col_ptrs.len(), j + 1);
            row_indices.push(row);
            values.push(f64::from(slack_signs[j - n_vars]));
            col_ptrs.push(row_indices.len());
        }
    }

    Ok(BoxedForm {
        a: CscMatrix {
            num_rows: m_new,
            num_cols: n_total,
            col_ptrs,
            row_indices,
            values,
        },
        b: b_new,
        c: c_new,
        kinds,
        col_map,
        row_map,
        num_orig_cols: n_orig,
        n_vars,
        row_slack_col,
        obj_offset,
        sign,
        has_free,
        num_boxed,
    })
}

fn ruiz_equilibration(a: &CscMatrix, rounds: usize) -> (Vec<f64>, Vec<f64>) {
    use xepa_core::equilibration::{Mode, ruiz};
    let factors = ruiz(a, Mode::Boxed, rounds, || false).expect("uninterruptible equilibration");
    (factors.rows, factors.cols)
}

fn choose_normal_equations(a: &CscMatrix, has_free: bool, settings: &IPMSettings) -> bool {
    match settings.linear_system {
        LinearSystemType::NormalEquations => !has_free,
        LinearSystemType::AugmentedSystem => false,
        LinearSystemType::Auto => {
            if has_free || a.num_rows == 0 {
                return false;
            }
            let m = a.num_rows;
            let n = a.num_cols;
            let mut max_cdeg = 0usize;
            let mut aat_pairs = 0u64;
            for j in 0..n {
                let deg = a.col_ptrs[j + 1] - a.col_ptrs[j];
                if deg > max_cdeg {
                    max_cdeg = deg;
                }
                aat_pairs = aat_pairs.saturating_add((deg as u64) * (deg as u64));
            }
            let nnz = a.values.len().max(1) as u64;
            // Reject normal equations if a dense column would create a huge clique
            if max_cdeg > 256 && (max_cdeg as u64) * (max_cdeg as u64) > 8 * nnz {
                return false;
            }
            // Account for assembly and the triangular factor separately.
            // Repeated products still cost work even if they land in
            // the same triangle entry. Keep symbolic checks authoritative.
            let rows = m as u128;
            let products = (aat_pairs as u128 + nnz as u128) / 2;
            let triangle = products.min(rows * (rows + 1) / 2);
            let factor = (5 * triangle).min(rows * (rows + 1) / 2);
            let bytes = 16 * (triangle + factor) + 32 * rows + 8 * nnz as u128;
            let work = products + factor * (factor / rows);
            let augmented = augmented_cost(m, n, a.nnz());
            if bytes > settings.memory_limit_bytes as u128 || work > augmented.1.saturating_mul(4) {
                return false;
            }
            // Prefer normal equations only when A A^T is clearly sparse
            // (low average column degree and small pairs-per-row). High-degree
            // or QAP-like graphs (qap15, nug08-3rd) suffer heavy Cholesky fill
            // in A A^T compared to the bipartite augmented system.
            let avg_pairs_per_row = aat_pairs / (m.max(1) as u64);
            let kkt_nnz = nnz.saturating_add((m + n) as u64);
            m <= n
                && (aat_pairs <= kkt_nnz.saturating_mul(4)
                    || avg_pairs_per_row <= 32
                    || n >= m.saturating_mul(8))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KktMode {
    #[cfg(xepa_accelerate)]
    Native(bool, usize),
    #[cfg(xepa_accelerate)]
    NativeNormal(usize),
    #[cfg(xepa_accelerate)]
    Dense(usize),
    Normal,
    Split,
    CompactDual,
    PartialDual(usize),
    Augmented,
}

impl KktMode {
    /// Native symbolic analysis has no interrupt callback. On multi-million
    /// column systems it can consume an entire short solve before the first
    /// pivot. Reserve direct analysis for longer runs or an explicit request.
    fn exceeds_analysis_window(self, variables: usize, entries: usize, seconds: f64) -> bool {
        #[cfg(xepa_accelerate)]
        if matches!(self, Self::Native(..) | Self::NativeNormal(..)) {
            return variables >= 4_000_000
                && entries >= 16_000_000
                && seconds <= (entries as f64 / 500_000.).min(60.);
        }
        #[cfg(not(xepa_accelerate))]
        let _ = (variables, entries, seconds);
        false
    }
}

fn slice_structural_a(a_eq: &CscMatrix, n_vars: usize) -> CscMatrix {
    let nnz_vars = a_eq.col_ptrs[n_vars];
    CscMatrix {
        num_rows: a_eq.num_rows,
        num_cols: n_vars,
        col_ptrs: a_eq.col_ptrs[..=n_vars].to_vec(),
        row_indices: a_eq.row_indices[..nnz_vars].to_vec(),
        values: a_eq.values[..nnz_vars].to_vec(),
    }
}

/// Removing a degree-d inequality inserts a clique of roughly d²
/// ordered pairs in A' W A. Keep its multiplier when a small explicit
/// block removes at least two thirds of the ordered pairs. This leaves
/// room for additional triangular solves and crossover. Selection only changes
/// systems that already qualify for compact factorization.
fn compact_mode(
    degrees: &[u64],
    slacks: &[Option<usize>],
    inequalities: usize,
    requested: Option<usize>,
) -> Option<KktMode> {
    const MAX_PAIRS: u64 = 40_000_000;
    let cutoff = requested.unwrap_or(64);
    let mut full = 0_u64;
    let mut reduced = 0_u64;
    let mut widest = 0;
    let mut retained = 0;
    for (&degree, slack) in degrees.iter().zip(slacks) {
        if slack.is_none() {
            continue;
        }
        widest = widest.max(degree);
        let pairs = degree.saturating_mul(degree);
        full = full.saturating_add(pairs);
        if degree > cutoff as u64 {
            retained += 1;
        } else {
            reduced = reduced.saturating_add(pairs);
        }
    }
    let compact = full <= MAX_PAIRS && widest <= 512;
    if (1..=512).contains(&cutoff)
        && retained > 0
        && retained <= inequalities / 8
        && reduced <= MAX_PAIRS
        && (requested.is_some() || (compact && reduced <= full / 3))
    {
        Some(KktMode::PartialDual(cutoff))
    } else {
        compact.then_some(KktMode::CompactDual)
    }
}

fn choose_kkt_mode(
    a_eq: &CscMatrix,
    n_vars: usize,
    row_slack_col: &[Option<usize>],
    has_free: bool,
    settings: &IPMSettings,
) -> KktMode {
    let m = a_eq.num_rows;
    match settings.linear_system {
        LinearSystemType::NormalEquations => {
            if !has_free && m > 0 {
                KktMode::Normal
            } else {
                KktMode::Augmented
            }
        }
        LinearSystemType::AugmentedSystem => KktMode::Augmented,
        LinearSystemType::Auto => {
            if m == 0 {
                return KktMode::Augmented;
            }
            #[cfg(xepa_accelerate)]
            if let Ok(opt) = std::env::var("XEPA_IPM_NATIVE")
                && matches!(opt.as_str(), "metis" | "amd")
            {
                return KktMode::Native(opt == "metis", settings.memory_limit_bytes);
            }
            #[cfg(xepa_accelerate)]
            if !has_free
                && std::env::var_os("XEPA_IPM_NATIVE").is_none()
                && dense_normal::Dense::eligible(a_eq, settings.memory_limit_bytes)
            {
                return KktMode::Dense(settings.memory_limit_bytes);
            }
            if !has_free
                && match std::env::var("XEPA_IPM_DENSE_COLUMNS").as_deref() {
                    Ok("0") => false,
                    Ok("1") => Schur::candidates(a_eq, settings.memory_limit_bytes).is_some(),
                    _ => Schur::automatic(a_eq, settings.memory_limit_bytes),
                }
            {
                return KktMode::Split;
            }
            // Check if CompactDual (eliminating inequality rows into n_vars x n_vars block)
            // dramatically shrinks the KKT dimension on strongly tall inequality LPs (e.g. ex10).
            let m_ineq = row_slack_col.iter().filter(|s| s.is_some()).count();
            let m_eq = m - m_ineq;
            if m_ineq >= n_vars.saturating_mul(2) && (n_vars + m_eq) * 2 <= (n_vars + m) {
                // Estimate A_ineq^T A_ineq pairs from inequality row degrees
                let mut rdeg = vec![0u64; m];
                for j in 0..n_vars {
                    for p in a_eq.col_ptrs[j]..a_eq.col_ptrs[j + 1] {
                        rdeg[a_eq.row_indices[p]] += 1;
                    }
                }
                let requested = std::env::var("XEPA_IPM_PARTIAL_DUAL")
                    .ok()
                    .and_then(|s| s.parse().ok());
                if let Some(mode) = compact_mode(&rdeg, row_slack_col, m_ineq, requested) {
                    return mode;
                }
            }
            if choose_normal_equations(a_eq, has_free, settings) {
                #[cfg(xepa_accelerate)]
                {
                    // Amortize dissection and converted index storage on
                    // wide systems with a sparse normal product.
                    let select = match std::env::var("XEPA_IPM_NATIVE").as_deref() {
                        Ok("normal") => true,
                        Ok(_) => false,
                        Err(_) => {
                            m >= 1024
                                && n_vars >= m
                                && (m < 50_000
                                    || a_eq.col_ptrs.windows(2).all(|p| p[1] - p[0] <= 32))
                        }
                    };
                    if select {
                        return KktMode::NativeNormal(settings.memory_limit_bytes);
                    }
                }
                KktMode::Normal
            } else {
                // Large indefinite systems can overwhelm memory before
                // the first numeric pivot. Accelerate exposes its storage
                // estimate after dissection, before allocating the factors.
                #[cfg(xepa_accelerate)]
                if prefer_native(
                    n_vars,
                    m,
                    a_eq.col_ptrs[n_vars],
                    settings.memory_limit_bytes,
                ) && std::env::var_os("XEPA_IPM_NATIVE").is_none()
                {
                    return KktMode::Native(true, settings.memory_limit_bytes);
                }
                KktMode::Augmented
            }
        }
    }
}

/// Estimate factor storage and multiply-adds before symbolic analysis.
/// A level of nested dissection adds roughly one adjacency width to
/// a front. Cap it at the full dimension. These estimates only order
/// the backends, each of which checks its symbolic allocation separately.
fn augmented_cost(n: usize, m: usize, nnz: usize) -> (u128, u128) {
    let dim = (n as u128 + m as u128).max(1);
    let degree = (2 * nnz as u128).div_ceil(dim);
    let width = (1 + degree * (1 + dim.ilog2() as u128)).min(dim);
    let entries = dim.saturating_mul(width);
    let bytes = entries
        .saturating_mul(16)
        .saturating_add(128 * dim + 32 * nnz as u128);
    (bytes, entries.saturating_mul(width))
}

fn prefer_native(n: usize, m: usize, nnz: usize, budget: usize) -> bool {
    let (bytes, work) = augmented_cost(n, m, nnz);
    bytes > budget as u128 / 4 || work > 10_000_000_000
}

fn aptp_requested() -> bool {
    std::env::var("XEPA_IPM_APTP").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

enum AugBackend {
    Rust(AugmentedSystemSolver),
    Aptp(crate::supernodal::AugmentedAptp),
    #[cfg(xepa_accelerate)]
    Native(crate::accelerate::Native, CscMatrix, usize),
}
impl AugBackend {
    fn factorize_with_row_diag(&mut self, inv: &[f64], diag: &[f64]) -> Result<(), String> {
        #[cfg(xepa_accelerate)]
        if let Self::Native(f, a, budget) = self {
            if f.factor(inv, diag) {
                return Ok(());
            }
            if prefer_native(a.num_cols, a.num_rows, a.nnz(), *budget) {
                return Err("native LDLT failed on large augmented system".into());
            }
            if aptp_requested() {
                if let Ok(aptp) = crate::supernodal::AugmentedAptp::new(a, a.num_cols, a.num_rows) {
                    *self = Self::Aptp(aptp);
                } else {
                    *self = Self::Rust(
                        AugmentedSystemSolver::with_budget(a, a.num_cols, a.num_rows, &[], *budget)
                            .map_err(|e| e.to_string())?,
                    );
                }
            } else {
                *self = Self::Rust(
                    AugmentedSystemSolver::with_budget(a, a.num_cols, a.num_rows, &[], *budget)
                        .map_err(|e| e.to_string())?,
                );
            }
        }
        match self {
            Self::Rust(f) => f.factorize_with_row_diag(inv, diag),
            Self::Aptp(f) => f.factorize_with_row_diag(inv, diag),
            #[cfg(xepa_accelerate)]
            Self::Native(..) => unreachable!(),
        }
    }
    fn solve_mut(&mut self, rhs: &[f64], out: &mut [f64]) {
        match self {
            Self::Rust(f) => f.solve_mut(rhs, out),
            Self::Aptp(f) => f.solve_mut(rhs, out),
            #[cfg(xepa_accelerate)]
            Self::Native(f, _, _) => f.solve(rhs, out),
        }
    }
}

pub(crate) enum NormalBackend {
    Rust(SparseCholesky),
    #[cfg(xepa_accelerate)]
    Native(crate::accelerate::Native, usize),
}

fn factor_status(error: crate::ordering::FactorError) -> IPMStatus {
    match error {
        crate::ordering::FactorError::MemoryLimit => IPMStatus::MemoryLimit,
        crate::ordering::FactorError::Analysis(error) => {
            warn!("factor analysis failed: {error}");
            IPMStatus::NumericalError
        }
    }
}

impl NormalBackend {
    fn new(a: &CscMatrix, reg: f64, _mode: KktMode, budget: usize) -> Result<Self, IPMStatus> {
        #[cfg(xepa_accelerate)]
        if let KktMode::NativeNormal(budget) = _mode {
            use crate::accelerate::{AnalysisError, Native};
            match Native::normal(a, reg, budget) {
                Ok(f) => return Ok(Self::Native(f, budget)),
                Err(AnalysisError::MemoryLimit) => return Err(IPMStatus::MemoryLimit),
                Err(AnalysisError::Unsupported) => {}
            }
        }
        SparseCholesky::with_budget(a, reg, budget)
            .map(Self::Rust)
            .map_err(factor_status)
    }
    fn refactorize_with_reg(&mut self, a: &CscMatrix, reg: f64) -> Result<f64, String> {
        match self {
            Self::Rust(f) => f.refactorize_with_reg(a, reg),
            #[cfg(xepa_accelerate)]
            Self::Native(f, budget) => {
                if f.refactorize(a, reg) {
                    return Ok(reg);
                }
                *self = Self::Rust(
                    SparseCholesky::with_budget(a, reg, *budget).map_err(|e| e.to_string())?,
                );
                match self {
                    Self::Rust(f) => Ok(f.applied_shift()),
                    _ => unreachable!(),
                }
            }
        }
    }
    pub(crate) fn solve_mut(&mut self, rhs: &[f64], out: &mut [f64]) {
        match self {
            Self::Rust(f) => f.solve_mut(rhs, out),
            #[cfg(xepa_accelerate)]
            Self::Native(f, _) => f.direct(rhs, out),
        }
    }
}

struct RetainedSlack {
    col: usize,
    coefficient: f64,
    theta: f64,
}

enum KktSolver<'a> {
    #[cfg(xepa_accelerate)]
    Dense(dense_normal::Dense),
    Border(Box<border::Border>),
    Iterative(pcg::Pcg<'a>),
    Normal {
        builder: NormalEquationsBuilder,
        split: Option<Schur>,
        chol: NormalBackend,
        theta: Vec<f64>,
        rhs_m: Vec<f64>,
        tmp_n: Vec<f64>,
        at_dy: Vec<f64>,
        res_m: Vec<f64>,
        corr_m: Vec<f64>,
        refine: bool,
        base_reg: f64,
    },
    CompactDual {
        solver: CompactDualSolver,
        /// Indexed by rows in the explicit dual block. An equality
        /// contributes no slack diagonal and has no direction to recover.
        retained: Vec<Option<RetainedSlack>>,
        n_vars: usize,
        /// Per inequality row `ir` (indexed `0..m_ineq`): `(orig_row, slack_col, s_val)`.
        ineq_meta: Vec<(usize, usize, f64)>,
        /// Effective `theta_s` and `w_ineq = 1 / (s_val^2 * theta_s)` cached from last `factorize`.
        theta_s_eff: Vec<f64>,
        w_ineq: Vec<f64>,
        rhs_y_eff: Vec<f64>,
        tmp_ineq: Vec<f64>,
        rhs: Vec<f64>,
        sol: Vec<f64>,
        dual_reg: f64,
    },
    Augmented {
        aug: AugBackend,
        n_vars: usize,
        /// Per row `i in 0..m`: `Some((slack_col, s_val))` if row `i` has an eliminated slack.
        row_slack: Vec<Option<(usize, f64)>>,
        /// Cached `theta_s[i] = 1 / theta_inv[slack_col]` from last `factorize`.
        theta_s: Vec<f64>,
        row_diag: Vec<f64>,
        rhs: Vec<f64>,
        sol: Vec<f64>,
        dual_reg: f64,
    },
}

impl KktSolver<'_> {
    #[cfg(test)]
    fn new(
        a_eq: &CscMatrix,
        n_vars: usize,
        row_slack_col: &[Option<usize>],
        mode: KktMode,
        base_reg: f64,
    ) -> Result<Self, IPMStatus> {
        Self::with_couplings(a_eq, n_vars, row_slack_col, mode, base_reg, &[], usize::MAX)
    }

    fn with_couplings(
        a_eq: &CscMatrix,
        n_vars: usize,
        row_slack_col: &[Option<usize>],
        mode: KktMode,
        base_reg: f64,
        edges: &[Edge],
        budget: usize,
    ) -> Result<Self, IPMStatus> {
        let m = a_eq.num_rows;
        let n = a_eq.num_cols;

        #[cfg(xepa_accelerate)]
        if let KktMode::Dense(budget) = mode {
            return dense_normal::Dense::for_matrix(a_eq, budget, base_reg).map(Self::Dense);
        }

        // Extract exact scaled slack coefficient `s_val` for every inequality row.
        let row_slack: Vec<Option<(usize, f64)>> = row_slack_col
            .iter()
            .map(|opt| {
                opt.map(|s_col| {
                    let s_val = a_eq.values[a_eq.col_ptrs[s_col]];
                    (s_col, s_val)
                })
            })
            .collect();

        let normal = matches!(mode, KktMode::Normal | KktMode::Split);
        #[cfg(xepa_accelerate)]
        let normal = normal || matches!(mode, KktMode::NativeNormal(_));
        if normal {
            let split = if mode == KktMode::Split {
                Some(Schur::new(
                    Schur::candidates(a_eq, usize::MAX).ok_or(IPMStatus::NumericalError)?,
                    m,
                ))
            } else {
                None
            };
            let mut builder = NormalEquationsBuilder::excluding(
                a_eq,
                split.as_ref().map_or(&[], |s| s.cols.as_slice()),
            );
            let ones = vec![1.0; n];
            let normal = builder.fill(a_eq, &ones, 0.0);
            let init_reg = base_reg.clamp(1e-12, 1e-8);
            match NormalBackend::new(normal, init_reg, mode, budget) {
                Ok(chol) => {
                    let init_reg = match &chol {
                        NormalBackend::Rust(f) => f.applied_shift(),
                        #[cfg(xepa_accelerate)]
                        NormalBackend::Native(..) => init_reg,
                    };
                    return Ok(Self::Normal {
                        builder,
                        split,
                        chol,
                        theta: vec![1.0; n],
                        rhs_m: vec![0.0; m],
                        tmp_n: vec![0.0; n],
                        at_dy: vec![0.0; n],
                        res_m: vec![0.0; m],
                        corr_m: vec![0.0; m],
                        refine: true,
                        base_reg: init_reg,
                    });
                }
                Err(IPMStatus::MemoryLimit) => return Err(IPMStatus::MemoryLimit),
                Err(_) => {
                    // Fall back seamlessly to slack-eliminated augmented system
                }
            }
        }

        let a_struct = slice_structural_a(a_eq, n_vars);

        if matches!(mode, KktMode::CompactDual | KktMode::PartialDual(_)) {
            let mut is_ineq: Vec<bool> = row_slack.iter().map(|s| s.is_some()).collect();
            if let KktMode::PartialDual(limit) = mode {
                let mut degree = vec![0usize; m];
                for &row in &a_struct.row_indices {
                    degree[row] += 1;
                    if degree[row] > limit {
                        is_ineq[row] = false;
                    }
                }
            }
            let compact = CompactDualSolver::with_budget(&a_struct, &is_ineq, budget);
            if matches!(compact, Err(crate::ordering::FactorError::MemoryLimit)) {
                return Err(IPMStatus::MemoryLimit);
            }
            if let Ok(solver) = compact {
                let m_eq = solver.eq_rows().len();
                let m_ineq = solver.ineq_rows().len();
                let ineq_meta: Vec<(usize, usize, f64)> = solver
                    .ineq_rows()
                    .iter()
                    .map(|&orig_row| {
                        let (s_col, s_val) = row_slack[orig_row].unwrap();
                        (orig_row, s_col, s_val)
                    })
                    .collect();
                let dim = n_vars + m_eq;
                let retained = solver
                    .eq_rows()
                    .iter()
                    .map(|&i| {
                        row_slack[i].map(|(col, coefficient)| RetainedSlack {
                            col,
                            coefficient,
                            theta: 0.,
                        })
                    })
                    .collect();
                return Ok(Self::CompactDual {
                    retained,
                    solver,
                    n_vars,
                    ineq_meta,
                    theta_s_eff: vec![1.0; m_ineq],
                    w_ineq: vec![1.0; m_ineq],
                    rhs_y_eff: vec![0.0; m_ineq],
                    tmp_ineq: vec![0.0; m_ineq],
                    rhs: vec![0.0; dim],
                    sol: vec![0.0; dim],
                    dual_reg: 1e-9,
                });
            }
        }

        // Slack-eliminated Augmented system: dimension (n_vars + m) instead of (n_vars + n_slacks + m)
        let portable = || {
            if aptp_requested() && edges.is_empty() {
                if let Ok(aptp) = crate::supernodal::AugmentedAptp::new(&a_struct, n_vars, m) {
                    return Ok(AugBackend::Aptp(aptp));
                }
            }
            AugmentedSystemSolver::with_budget(&a_struct, n_vars, m, edges, budget)
                .map(AugBackend::Rust)
                .map_err(factor_status)
        };
        let aug = match mode {
            #[cfg(xepa_accelerate)]
            KktMode::Native(metis, budget) => {
                use crate::accelerate::{AnalysisError, Native};
                match Native::new(&a_struct, metis, budget) {
                    Ok(f) => AugBackend::Native(f, a_struct, budget),
                    Err(AnalysisError::MemoryLimit) => return Err(IPMStatus::MemoryLimit),
                    Err(AnalysisError::Unsupported)
                        if prefer_native(n_vars, m, a_struct.nnz(), budget) =>
                    {
                        return Err(IPMStatus::NumericalError);
                    }
                    Err(AnalysisError::Unsupported) => portable()?,
                }
            }
            _ => portable()?,
        };
        Ok(Self::Augmented {
            aug,
            n_vars,
            row_slack,
            theta_s: vec![1.0; m],
            row_diag: vec![1e-8; m],
            rhs: vec![0.0; n_vars + m],
            sol: vec![0.0; n_vars + m],
            dual_reg: 1e-9,
        })
    }

    fn tag(&self) -> &'static str {
        match self {
            #[cfg(xepa_accelerate)]
            Self::Dense(_) => "dense-normal",
            Self::Border(_) => "border",
            Self::Iterative(_) => "pcg",
            Self::Normal { split: Some(_), .. } => "smw",
            #[cfg(xepa_accelerate)]
            Self::Normal {
                chol: NormalBackend::Native(..),
                ..
            } => "accelerate-normal",
            Self::Normal { .. } => "neq",
            Self::CompactDual { .. } => "cdl",
            #[cfg(xepa_accelerate)]
            Self::Augmented {
                aug: AugBackend::Native(..),
                ..
            } => "accelerate",
            Self::Augmented {
                aug: AugBackend::Aptp(..),
                ..
            } => "aptp",
            Self::Augmented { .. } => "aug",
        }
    }

    fn factorize(&mut self, a: &CscMatrix, theta_inv: &[f64]) -> Result<(), String> {
        match self {
            #[cfg(xepa_accelerate)]
            Self::Dense(solver) => solver.factorize(a, theta_inv),
            Self::Border(solver) => solver.factorize(theta_inv),
            Self::Iterative(solver) => solver.prepare(a, theta_inv),
            Self::Normal {
                builder,
                split,
                chol,
                theta,
                base_reg,
                ..
            } => {
                // Consistent primal regularization: theta = 1 / theta_inv without inconsistent clipping.
                for (dst, &inv) in theta.iter_mut().zip(theta_inv.iter()) {
                    *dst = 1.0 / inv;
                }
                let normal = builder.fill(a, theta, 0.0);
                // Try current small regularization first; only escalate if factorization fails.
                let mut reg = (*base_reg).max(1e-12);
                for _ in 0..6 {
                    if let Ok(applied) = chol.refactorize_with_reg(normal, reg)
                        && split
                            .as_mut()
                            .is_none_or(|s| s.factor(a, theta_inv, chol).is_ok())
                    {
                        *base_reg = applied;
                        return Ok(());
                    }
                    reg *= 10.0;
                }
                let applied = chol.refactorize_with_reg(normal, reg)?;
                if let Some(s) = split {
                    s.factor(a, theta_inv, chol)?;
                }
                *base_reg = applied;
                Ok(())
            }
            Self::CompactDual {
                solver,
                retained,
                n_vars,
                ineq_meta,
                theta_s_eff,
                w_ineq,
                dual_reg,
                ..
            } => {
                // Keep w_cap very high (1e15) so tight active inequalities are never clipped
                // while still preventing overflow in A_ineq^T W A_ineq.
                let w_cap = 1e15_f64;
                for (ir, &(_, s_col, s_val)) in ineq_meta.iter().enumerate() {
                    let s2 = s_val * s_val;
                    let raw_w = theta_inv[s_col] / s2;
                    let w = raw_w.min(w_cap);
                    w_ineq[ir] = w;
                    theta_s_eff[ir] = 1.0 / (s2 * w);
                }
                for row in retained.iter_mut().flatten() {
                    row.theta = theta_inv[row.col].recip();
                }
                solver.factorize_diagonal(&theta_inv[..*n_vars], w_ineq, |i| {
                    retained[i].as_ref().map_or(*dual_reg, |row| {
                        *dual_reg + row.coefficient * row.coefficient * row.theta
                    })
                })
            }
            Self::Augmented {
                aug,
                n_vars,
                row_slack,
                theta_s,
                row_diag,
                dual_reg,
                ..
            } => {
                for i in 0..row_slack.len() {
                    if let Some((s_col, s_val)) = row_slack[i] {
                        let ts = 1.0 / theta_inv[s_col];
                        theta_s[i] = ts;
                        row_diag[i] = s_val * s_val * ts + *dual_reg;
                    } else {
                        theta_s[i] = 0.0;
                        row_diag[i] = *dual_reg;
                    }
                }
                aug.factorize_with_row_diag(&theta_inv[..*n_vars], row_diag)
            }
        }
    }

    /// Solve:
    ///   -Theta^{-1} dx + A^T dy = rhs_x
    ///    A          dx + d   dy = rhs_y
    fn solve(
        &mut self,
        a: &CscMatrix,
        rhs_x: &[f64],
        rhs_y: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
    ) -> Result<(), IPMStatus> {
        let m = a.num_rows;
        let n = a.num_cols;
        match self {
            #[cfg(xepa_accelerate)]
            Self::Dense(solver) => return solver.solve(a, rhs_x, rhs_y, dx, dy),
            Self::Border(solver) => return solver.solve(a, rhs_x, rhs_y, dx, dy),
            Self::Iterative(solver) => return solver.solve(a, rhs_x, rhs_y, dx, dy),
            Self::Normal {
                builder,
                split,
                chol,
                theta,
                rhs_m,
                tmp_n,
                at_dy,
                res_m,
                corr_m,
                refine,
                ..
            } => {
                // Normal eq RHS: r_normal = rhs_y + A * (theta .* rhs_x)
                for j in 0..n {
                    tmp_n[j] = theta[j] * rhs_x[j];
                }
                if let Some(s) = split.as_ref() {
                    for &j in &s.cols {
                        tmp_n[j] = 0.;
                    }
                }
                a.mul_vec(tmp_n, rhs_m);
                for i in 0..m {
                    rhs_m[i] += rhs_y[i];
                }

                // Direct solve
                chol.solve_mut(rhs_m, dy);
                if let Some(s) = split {
                    s.solve_border(a, dy, Some(rhs_x));
                }

                // Up to 3 steps of residual-guarded iterative refinement against unregularized A * Theta * A^T
                let mut prev_res = f64::INFINITY;
                let passes = if *refine { 4 } else { 0 };
                for step in 0..passes {
                    // Keep the incumbent in dy until the trial is checked.
                    // Otherwise even the last correction can return a much
                    // worse residual on a nearly singular normal system.
                    let trial: &[f64] = if step == 0 { dy } else { corr_m };
                    res_m.fill(0.0);
                    let norm = &builder.normal;
                    for j in 0..m {
                        let dyj = trial[j];
                        for p in norm.col_ptrs[j]..norm.col_ptrs[j + 1] {
                            let i = norm.row_indices[p];
                            let v = norm.values[p];
                            res_m[i] += v * dyj;
                            if i != j {
                                res_m[j] += v * trial[i];
                            }
                        }
                    }
                    let mut max_res = split
                        .as_mut()
                        .map_or(0., |s| s.residual(a, theta, trial, rhs_x, res_m));
                    let mut accurate = max_res <= 1e-11;
                    for i in 0..m {
                        let r = rhs_m[i] - res_m[i];
                        res_m[i] = r;
                        let a_r = r.abs();
                        if !a_r.is_finite() {
                            max_res = f64::INFINITY;
                            break;
                        }
                        max_res = max_res.max(a_r);
                        accurate &= a_r <= 1e-11 * (1.0 + rhs_m[i].abs());
                    }
                    if !max_res.is_finite() || max_res >= prev_res {
                        break;
                    }
                    if step > 0 {
                        dy.copy_from_slice(corr_m);
                        if let Some(s) = split.as_mut() {
                            s.accept();
                        }
                    }
                    if accurate || step == 3 || max_res >= prev_res * 0.9 {
                        break;
                    }
                    prev_res = max_res;
                    chol.solve_mut(res_m, corr_m);
                    if let Some(s) = split {
                        s.solve_border(a, corr_m, None);
                    }
                    for i in 0..m {
                        corr_m[i] += dy[i];
                    }
                }

                // Recover dx = theta .* (A^T dy - rhs_x)
                a.mul_transpose_vec(dy, at_dy);
                for j in 0..n {
                    dx[j] = theta[j] * (at_dy[j] - rhs_x[j]);
                }
                if let Some(s) = split.as_ref() {
                    s.recover(dx);
                }
            }
            Self::CompactDual {
                solver,
                retained,
                n_vars,
                ineq_meta,
                theta_s_eff,
                w_ineq,
                rhs_y_eff,
                tmp_ineq,
                rhs,
                sol,
                ..
            } => {
                let nv = *n_vars;
                // 1. Eliminate inequality slacks into rhs_y_eff, then form -w_ineq * rhs_y_eff
                for (ir, &(orig_row, s_col, s_val)) in ineq_meta.iter().enumerate() {
                    let eff = rhs_y[orig_row] + s_val * theta_s_eff[ir] * rhs_x[s_col];
                    rhs_y_eff[ir] = eff;
                    tmp_ineq[ir] = -w_ineq[ir] * eff;
                }
                // 2. rhs[0..nv] = rhs_x[0..nv] - A_ineq^T (w_ineq .* rhs_y_eff)
                rhs[..nv].copy_from_slice(&rhs_x[..nv]);
                solver.add_at_ineq(tmp_ineq, &mut rhs[..nv]);
                // 3. Shift explicit rows by the eliminated slack RHS.
                for (er, &orig_row) in solver.eq_rows().iter().enumerate() {
                    rhs[nv + er] = rhs_y[orig_row];
                    if let Some(row) = &retained[er] {
                        rhs[nv + er] += row.coefficient * row.theta * rhs_x[row.col];
                    }
                }
                // 4. Recover the retained row multipliers and slack directions.
                solver.solve_mut(rhs, sol);
                dx[..nv].copy_from_slice(&sol[..nv]);
                for (er, &orig_row) in solver.eq_rows().iter().enumerate() {
                    dy[orig_row] = sol[nv + er];
                    if let Some(row) = &retained[er] {
                        dx[row.col] = row.theta * (row.coefficient * dy[orig_row] - rhs_x[row.col]);
                    }
                }
                // 5. Recover the eliminated rows from the structural direction.
                solver.mul_a_ineq(&dx[..nv], tmp_ineq);
                for (ir, &(orig_row, s_col, s_val)) in ineq_meta.iter().enumerate() {
                    let dy_i = w_ineq[ir] * (rhs_y_eff[ir] - tmp_ineq[ir]);
                    dy[orig_row] = dy_i;
                    dx[s_col] = theta_s_eff[ir] * (s_val * dy_i - rhs_x[s_col]);
                }
            }
            Self::Augmented {
                aug,
                n_vars,
                row_slack,
                theta_s,
                rhs,
                sol,
                ..
            } => {
                let nv = *n_vars;
                rhs[..nv].copy_from_slice(&rhs_x[..nv]);
                for i in 0..m {
                    rhs[nv + i] = if let Some((s_col, s_val)) = row_slack[i] {
                        rhs_y[i] + s_val * theta_s[i] * rhs_x[s_col]
                    } else {
                        rhs_y[i]
                    };
                }
                aug.solve_mut(rhs, sol);
                dx[..nv].copy_from_slice(&sol[..nv]);
                dy.copy_from_slice(&sol[nv..]);
                for i in 0..m {
                    if let Some((s_col, s_val)) = row_slack[i] {
                        dx[s_col] = theta_s[i] * (s_val * dy[i] - rhs_x[s_col]);
                    }
                }
            }
        }
        Ok(())
    }

    fn relax_regularization(&mut self, base_floor: f64, augmented_floor: f64) {
        match self {
            #[cfg(xepa_accelerate)]
            Self::Dense(solver) => solver.reg = (solver.reg * 0.5).max(1e-12),
            Self::Border(solver) => solver.reg = (solver.reg * 0.7).max(1e-10),
            Self::Iterative(solver) => solver.reg = (solver.reg * 0.5).max(1e-12),
            Self::Normal { base_reg, .. } => {
                *base_reg = (*base_reg * 0.5).max(base_floor.min(1e-12));
            }
            Self::CompactDual { dual_reg, .. } => {
                *dual_reg = (*dual_reg * 0.7).max(1e-10);
            }
            Self::Augmented { dual_reg, .. } => {
                *dual_reg = (*dual_reg * 0.7).max(augmented_floor);
            }
        }
    }

    /// Only a caller that will refactor and check the resulting basis
    /// may hand off the last finite iterate after a failed Newton step.
    fn failed_step(&mut self, offer_seed: bool) -> Option<IPMStatus> {
        if offer_seed {
            return Some(IPMStatus::CrossoverReady);
        }
        (!self.bump_regularization()).then_some(IPMStatus::NumericalError)
    }

    fn bump_regularization(&mut self) -> bool {
        match self {
            #[cfg(xepa_accelerate)]
            Self::Dense(solver) => {
                solver.reg *= 10.;
                solver.reg <= 1e-2
            }
            Self::Border(solver) => {
                solver.reg *= 10.;
                solver.reg <= 1e-3
            }
            Self::Iterative(solver) => {
                solver.reg *= 10.;
                solver.reg <= 1e-3
            }
            Self::Normal { base_reg, .. } => {
                *base_reg *= 10.0;
                *base_reg <= 1e-1
            }
            Self::CompactDual { dual_reg, .. } => {
                *dual_reg *= 10.0;
                *dual_reg <= 1e-2
            }
            Self::Augmented { dual_reg, .. } => {
                *dual_reg *= 10.0;
                *dual_reg <= 1e-2
            }
        }
    }
}

// A repeated block diagonal equality system separates exactly. Test all
// bounds, costs and CSC entries before reusing a solution. Restrict this
// reduction to equalities so the internal slack vector has no appended
// inequality columns and can be tiled in the same order.
fn identical_copies(input: &View<'_>) -> Option<usize> {
    let a = input.a;
    let (m, n, z) = (a.num_rows, a.num_cols, a.values.len());
    if m < 2 || n < 2 || z == 0 || input.row_lower != input.row_upper || !input.offset.is_finite() {
        return None;
    }
    // Test larger multiplicities first. Adjacent copies must have the
    // same column offsets and row indices shifted by one block.
    (2..=m.min(n).min(256)).rev().find(|&count| {
        if m % count != 0 || n % count != 0 || z % count != 0 {
            return false;
        }
        let (r, c, k) = (m / count, n / count, z / count);
        input.offset / count as f64 * count as f64 == input.offset
            && a.col_ptrs[c] == k
            && input.row_lower[r..] == input.row_lower[..m - r]
            && input.cost[c..] == input.cost[..n - c]
            && input.col_lower[c..] == input.col_lower[..n - c]
            && input.col_upper[c..] == input.col_upper[..n - c]
            && a.values[k..] == a.values[..z - k]
            && a.col_ptrs[c..]
                .iter()
                .zip(a.col_ptrs)
                .all(|(&v, &u)| u.checked_add(k) == Some(v))
            && a.row_indices[..k].iter().all(|&i| i < r)
            && a.row_indices[k..]
                .iter()
                .zip(a.row_indices)
                .all(|(&v, &u)| u.checked_add(r) == Some(v))
    })
}

/// Native box-bounded and free-variable IPM solver.
pub struct BoxedIpmSolver {
    settings: IPMSettings,
}

impl BoxedIpmSolver {
    pub fn new(settings: IPMSettings) -> Self {
        Self { settings }
    }

    pub fn with_defaults() -> Self {
        Self {
            settings: IPMSettings::default(),
        }
    }

    pub fn solve(&self, input: &BoxedLpInput<'_>, cancel: Option<&AtomicBool>) -> IPMResult {
        self.run(&input.view(), cancel, false, None, None, false)
    }

    /// Solve using the homogeneous embedding. On certificate exits, y
    /// separates the row and column boxes (Infeasible), or x is an
    /// improving recession direction (Unbounded). Trivial preprocessing
    /// exits may return an empty certificate.
    pub fn solve_homogeneous(
        &self,
        input: &BoxedLpInput<'_>,
        cancel: Option<&AtomicBool>,
    ) -> IPMResult {
        self.run(&input.view(), cancel, false, None, None, true)
    }

    /// For callers that will certify a basis independently. A stalled
    /// near-optimal point remains uncertified and never reports Optimal
    /// unless it also passes the usual IPM convergence tests.
    pub fn solve_for_crossover(
        &self,
        input: &BoxedLpInput<'_>,
        cancel: Option<&AtomicBool>,
    ) -> IPMResult {
        self.run(&input.view(), cancel, true, None, None, false)
    }

    /// Start from original variables and row prices. Invalid or remote
    /// guesses fall back to normal initialization. Verify as for a cold solve.
    pub fn solve_warm(
        &self,
        input: &BoxedLpInput<'_>,
        x: &[f64],
        y: &[f64],
        cancel: Option<&AtomicBool>,
    ) -> IPMResult {
        self.run(&input.view(), cancel, false, Some((x, y)), None, false)
    }

    /// Minimize c'x + 1/2 x' diag(q) x over a bounded-row model.
    /// The Hessian contributes to the existing diagonal Newton block,
    /// preserving the symbolic pattern of both normal and augmented solves.
    pub fn solve_diagonal_qp(
        &self,
        input: &BoxedLpInput<'_>,
        q: &[f64],
        cancel: Option<&AtomicBool>,
    ) -> Result<IPMResult, &'static str> {
        self.diagonal(&input.view(), q, cancel)
    }

    /// Solve a native relaxation with an additional diagonal Hessian.
    pub fn solve_problem_diagonal(
        &self,
        problem: &xepa_core::LpProblem,
        q: &[f64],
        cancel: Option<&AtomicBool>,
    ) -> Result<IPMResult, &'static str> {
        self.diagonal(&View::from(problem), q, cancel)
    }

    fn diagonal(
        &self,
        input: &View<'_>,
        q: &[f64],
        cancel: Option<&AtomicBool>,
    ) -> Result<IPMResult, &'static str> {
        if !input.minimize
            || q.len() != input.a.num_cols
            || q.iter().any(|v| !v.is_finite() || *v < 0.)
        {
            return Err("expected a nonnegative diagonal Hessian for minimization");
        }
        let terms = Terms {
            diagonal: q,
            edges: &[],
        };
        Ok(self.run(input, cancel, false, None, Some(terms), false))
    }

    /// Continuous relaxation with a validated symmetric Hessian. The fixed
    /// off-diagonal block enters symbolic analysis and every Newton solve.
    pub fn solve_problem_quadratic(
        &self,
        problem: &xepa_core::LpProblem,
        q: &xepa_core::model::SparseHessian,
        cancel: Option<&AtomicBool>,
    ) -> Result<IPMResult, &'static str> {
        let input = View::from(problem);
        if !input.minimize || q.diagonal().len() != problem.num_cols {
            return Err("expected minimization and a matching Hessian dimension");
        }
        let terms = Terms {
            diagonal: q.diagonal(),
            edges: q.couplings(),
        };
        let timer = Instant::now();
        let result = self.run(&input, cancel, false, None, Some(terms), false);
        if matches!(
            result.status,
            IPMStatus::MaxIterations | IPMStatus::NumericalError
        ) && !q.couplings().is_empty()
            && let Some(recovered) =
                curvature::recover(problem, q, &self.settings, &result, timer, cancel)
        {
            return Ok(recovered);
        }
        Ok(result)
    }

    /// Borrow a native model without cloning its sparse matrix. Integrality
    /// flags are ignored, as for any LP relaxation.
    pub fn solve_problem(
        &self,
        problem: &xepa_core::LpProblem,
        cancel: Option<&AtomicBool>,
    ) -> IPMResult {
        self.run(&View::from(problem), cancel, false, None, None, false)
    }

    /// Borrow a native model and solve via the Homogeneous Self-Dual embedding.
    pub fn solve_problem_homogeneous(
        &self,
        problem: &xepa_core::LpProblem,
        cancel: Option<&AtomicBool>,
    ) -> IPMResult {
        self.run(&View::from(problem), cancel, false, None, None, true)
    }

    /// As in `solve_for_crossover`, the caller must certify the resulting basis.
    pub fn solve_problem_for_crossover(
        &self,
        problem: &xepa_core::LpProblem,
        cancel: Option<&AtomicBool>,
    ) -> IPMResult {
        self.run(&View::from(problem), cancel, true, None, None, false)
    }

    /// Solve an auxiliary LP using the original sparse model and a
    /// borrowed replacement objective. Its prices are only ranking hints.
    pub fn solve_auxiliary_for_crossover(
        &self,
        problem: &xepa_core::LpProblem,
        cost: &[f64],
        cancel: Option<&AtomicBool>,
    ) -> Option<IPMResult> {
        if cost.len() != problem.num_cols || cost.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let view = View {
            cost,
            ..View::from(problem)
        };
        Some(self.run(&view, cancel, true, None, None, false))
    }

    /// Warm start from a native LP and model-order primal and dual prices.
    pub fn solve_problem_warm(
        &self,
        problem: &xepa_core::LpProblem,
        x: &[f64],
        y: &[f64],
        cancel: Option<&AtomicBool>,
    ) -> IPMResult {
        self.run(
            &View::from(problem),
            cancel,
            false,
            Some((x, y)),
            None,
            false,
        )
    }

    fn run(
        &self,
        input: &View<'_>,
        cancel: Option<&AtomicBool>,
        crossover: bool,
        seed: Option<(&[f64], &[f64])>,
        quadratic: Option<Terms<'_>>,
        homogeneous: bool,
    ) -> IPMResult {
        let timer = Instant::now();
        let n_orig = input.a.num_cols;
        let m_orig = input.a.num_rows;

        let interrupted = || {
            if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
                Some(IPMStatus::Cancelled)
            } else if timer.elapsed().as_secs_f64() >= self.settings.time_limit_secs {
                Some(IPMStatus::TimeLimit)
            } else {
                None
            }
        };
        if let Some(status) = interrupted() {
            return empty_result(n_orig, m_orig, status, timer);
        }

        if !homogeneous
            && quadratic.is_none()
            && m_orig >= 4096
            && let Some(count) = identical_copies(input)
        {
            let n = n_orig / count;
            let m = m_orig / count;
            let z = input.a.col_ptrs[n];
            let one = View {
                a: crate::barrier::CscRef {
                    num_cols: n,
                    num_rows: m,
                    col_ptrs: &input.a.col_ptrs[..=n],
                    row_indices: &input.a.row_indices[..z],
                    values: &input.a.values[..z],
                },
                row_lower: &input.row_lower[..m],
                row_upper: &input.row_upper[..m],
                col_lower: &input.col_lower[..n],
                col_upper: &input.col_upper[..n],
                cost: &input.cost[..n],
                offset: input.offset / count as f64,
                minimize: input.minimize,
            };
            let mut settings = self.settings.clone();
            // For short, moderately wide copies, avoid forming the
            // denser normal equations when the backend is automatic.
            if settings.linear_system == LinearSystemType::Auto
                && n >= m
                && n <= 4 * m
                && z >= 2 * n
                && z <= 4 * n
            {
                settings.linear_system = LinearSystemType::AugmentedSystem;
            }
            settings.time_limit_secs -= timer.elapsed().as_secs_f64();
            let mut result = Self::new(settings).run(&one, cancel, false, None, None, false);
            result.x = result.x.repeat(count);
            result.y = result.y.repeat(count);
            result.s = result.s.repeat(count);
            result.primal_objective *= count as f64;
            result.dual_objective *= count as f64;
            if result.status == IPMStatus::Optimal
                && (!result.primal_objective.is_finite() || !result.dual_objective.is_finite())
            {
                result.status = IPMStatus::NumericalError;
            }
            result.solve_time_secs = timer.elapsed().as_secs_f64();
            return result;
        }

        let mut form = match build_boxed_form(input) {
            Ok(f) => f,
            Err(status) => return empty_result(n_orig, m_orig, status, timer),
        };

        let m = form.a.num_rows;
        let n = form.a.num_cols;

        let hessian = quadratic.map(|q| Curvature::transform(q, &mut form));

        // A separable box has a closed form. Cross terms can couple
        // variables even if all constraint rows disappeared.
        if m == 0 && (form.n_vars == 0 || quadratic.is_none_or(|q| q.edges.is_empty())) {
            let mut x_orig = vec![0.0; n_orig];
            let mut obj = form.obj_offset;
            for (j, map) in form.col_map.iter().enumerate() {
                if let Some(q) = quadratic.map(|terms| terms.diagonal)
                    && q[j] > 0.
                {
                    let v = (-input.cost[j] / q[j]).clamp(input.col_lower[j], input.col_upper[j]);
                    x_orig[j] = v;
                    let base = match *map {
                        ColMap::Fixed(_) => continue,
                        ColMap::Shifted { shift, .. } => shift,
                        ColMap::Flipped { upper, .. } => upper,
                        ColMap::Free { .. } => 0.,
                    };
                    obj += (v - base) * (input.cost[j] + 0.5 * q[j] * (v + base));
                    continue;
                }
                match *map {
                    ColMap::Fixed(v) => x_orig[j] = v,
                    ColMap::Shifted { idx, shift } => {
                        let cj = form.c[idx];
                        match form.kinds[idx] {
                            VarKind::Boxed(u) => {
                                let xv = if cj < 0.0 { u } else { 0.0 };
                                x_orig[j] = shift + xv;
                                obj += cj * xv;
                            }
                            VarKind::NonNeg => {
                                if cj < -1e-12 {
                                    return empty_result(
                                        n_orig,
                                        m_orig,
                                        IPMStatus::Unbounded,
                                        timer,
                                    );
                                }
                                x_orig[j] = shift;
                            }
                            VarKind::Free => unreachable!(),
                        }
                    }
                    ColMap::Flipped { idx, upper } => {
                        let cj = form.c[idx];
                        if cj < -1e-12 {
                            return empty_result(n_orig, m_orig, IPMStatus::Unbounded, timer);
                        }
                        x_orig[j] = upper;
                    }
                    ColMap::Free { idx } => {
                        if form.c[idx].abs() > 1e-12 {
                            return empty_result(n_orig, m_orig, IPMStatus::Unbounded, timer);
                        }
                        x_orig[j] = 0.0;
                    }
                }
            }
            let final_obj = form.sign * obj;
            let mut reduced = input.cost.to_vec();
            if let Some(q) = quadratic {
                q.accumulate(&x_orig, &mut reduced);
            }
            return IPMResult {
                bounds: Some(form.exact_multipliers(&reduced)),
                x: x_orig,
                y: vec![0.0; m_orig],
                s: reduced,
                status: IPMStatus::Optimal,
                iterations: 0,
                primal_objective: final_obj,
                dual_objective: final_obj,
                primal_infeasibility: 0.0,
                dual_infeasibility: 0.0,
                complementarity_gap: 0.0,
                solve_time_secs: timer.elapsed().as_secs_f64(),
            };
        }

        if m == 0
            && let Some(q) = quadratic
            && let Some(result) =
                q.box_optimum(input, &form, self.settings.tolerance, interrupted, timer)
        {
            return result;
        }

        // Ruiz equilibration
        let (row_scale, col_scale) = if self.settings.equilibrate {
            ruiz_equilibration(&form.a, 10)
        } else {
            (vec![1.; m], vec![1.; n])
        };
        if self.settings.equilibrate {
            form.equilibrate(&row_scale, &col_scale);
        }
        let a_eq = &form.a;
        // In a homogeneous cone with a single normalization row the
        // primal mass is spread over many variables. Change its units
        // so positive entries stay clear of the absolute interior floor.
        // No boxed upper bound may be present. Prices are unchanged.
        let mass = if self.settings.equilibrate
            && quadratic.is_none()
            && form.has_free
            && n >= 8 * m
            && n >= 8192
            && !form.kinds.iter().any(|k| matches!(k, VarKind::Boxed(_)))
            && form.b.iter().filter(|&&b| b != 0.).count() == 1
            && norm_inf(&form.b) == 1.
        {
            (n.next_power_of_two() as f64).min(1048576.)
        } else {
            1.
        };
        let b_eq: Vec<f64> = (0..m).map(|i| form.b[i] * row_scale[i] * mass).collect();
        let primal_scale = if mass == 1. {
            std::borrow::Cow::Borrowed(col_scale.as_slice())
        } else {
            std::borrow::Cow::Owned(col_scale.iter().map(|s| s / mass).collect::<Vec<_>>())
        };
        let c_eq: Vec<f64> = (0..n).map(|j| form.c[j] * col_scale[j]).collect();
        let q_eq = hessian.as_ref().map(|d| d.scaled(&col_scale));
        let edges = q_eq.as_ref().map_or(&[][..], |q| q.edges.as_slice());
        let adjacency = q_eq.as_ref().and_then(|q| q.terms().adjacency());
        let kinds_eq: Vec<VarKind> = (0..n)
            .map(|j| match form.kinds[j] {
                VarKind::Boxed(u) => VarKind::Boxed(u / col_scale[j]),
                other => other,
            })
            .collect();

        let kkt_mode = choose_kkt_mode(
            a_eq,
            form.n_vars,
            &form.row_slack_col,
            form.has_free,
            &self.settings,
        );

        if let Some(status) = interrupted() {
            return empty_result(n_orig, m_orig, status, timer);
        }
        let policy = std::env::var("XEPA_IPM_ITERATIVE").unwrap_or_default();
        let auto = edges.is_empty() && self.settings.linear_system == LinearSystemType::Auto;
        let prefer_iterative = auto
            && policy.is_empty()
            && std::env::var("XEPA_IPM_BORDER").as_deref() != Ok("1")
            && (pcg::prefer_matrix_free(a_eq, self.settings.memory_limit_bytes)
                || (kkt_mode.exceeds_analysis_window(
                    form.n_vars,
                    a_eq.nnz(),
                    self.settings.time_limit_secs - timer.elapsed().as_secs_f64(),
                ) && std::env::var_os("XEPA_IPM_NATIVE").is_none()
                    && std::env::var_os("XEPA_IPM_ORDER").is_none()));
        #[cfg(xepa_accelerate)]
        let prefer_iterative = prefer_iterative && !matches!(kkt_mode, KktMode::Dense(_));
        let system = pcg::select(
            auto,
            &policy,
            prefer_iterative,
            || {
                if auto
                    && std::env::var("XEPA_IPM_BORDER").as_deref() == Ok("1")
                    && let Some(mut blocks) =
                        border::Border::analyze(a_eq, self.settings.memory_limit_bytes)
                {
                    blocks.refinement_steps = self.settings.refinement_steps;
                    return Ok(KktSolver::Border(Box::new(blocks)));
                }
                KktSolver::with_couplings(
                    a_eq,
                    form.n_vars,
                    &form.row_slack_col,
                    if edges.is_empty() {
                        kkt_mode
                    } else {
                        KktMode::Augmented
                    },
                    self.settings.primal_regularization,
                    edges,
                    self.settings.memory_limit_bytes,
                )
            },
            || {
                pcg::Pcg::new(
                    a_eq,
                    self.settings.memory_limit_bytes,
                    self.settings.primal_regularization,
                    &interrupted,
                )
                .map(KktSolver::Iterative)
            },
        );
        let mut kkt = match system {
            Ok(k) => k,
            Err(e) => {
                warn!("Boxed IPM KKT init failed: {}", e);
                let status = interrupted().unwrap_or(e);
                return empty_result(n_orig, m_orig, status, timer);
            }
        };
        // Symbolic dissection can consume an entire short run.
        if let Some(status) = interrupted() {
            return empty_result(n_orig, m_orig, status, timer);
        }

        if self.settings.verbose {
            eprintln!(
                "  Boxed IPM: orig={}x{} -> eq={}x{} (nnz={}, boxed={}, free={}), solver={}",
                m_orig,
                n_orig,
                m,
                n,
                a_eq.values.len(),
                form.num_boxed,
                form.has_free,
                kkt.tag()
            );
        }

        let embedding = |kinds| hsd::Embedding {
            a: a_eq,
            b: &b_eq,
            c: &c_eq,
            kinds,
            form: &form,
            input,
            row_scale: &row_scale,
            primal_scale: &primal_scale,
            col_scale: &col_scale,
        };
        if homogeneous
            || (quadratic.is_none()
                && seed.is_none()
                && std::env::var("XEPA_IPM_HSD").as_deref() == Ok("1"))
        {
            let embedding = embedding(&kinds_eq);
            let first = embedding.solve(&self.settings, &mut kkt, timer, interrupted);
            // Eliminating tight rows squares the condition number.
            // A retry shares the original deadline and iteration count.
            if first.status != IPMStatus::NumericalError
                || self.settings.linear_system != LinearSystemType::Auto
                || first.iterations >= self.settings.max_iterations
                || interrupted().is_some()
            {
                return first;
            }
            let mut settings = self.settings.clone();
            settings.max_iterations -= first.iterations;
            if let KktSolver::Iterative(pcg) = &mut kkt {
                // An allocation refusal must never lead back to an
                // unbounded direct factor. Restart in the same workspace
                // with a stronger positive shift for dependent constraints.
                pcg.reg = pcg.reg.sqrt().min(1e-4);
                let mut result = embedding.solve(&settings, &mut kkt, timer, interrupted);
                result.iterations += first.iterations;
                return result;
            }
            if !matches!(kkt, KktSolver::CompactDual { .. })
                || prefer_native(
                    form.n_vars,
                    m,
                    a_eq.col_ptrs[form.n_vars],
                    settings.memory_limit_bytes,
                )
            {
                return first;
            }
            drop(kkt);
            let mut augmented = match KktSolver::with_couplings(
                a_eq,
                form.n_vars,
                &form.row_slack_col,
                KktMode::Augmented,
                settings.primal_regularization,
                &[],
                settings.memory_limit_bytes,
            ) {
                Ok(kkt) => kkt,
                Err(e) => return empty_result(n_orig, m_orig, interrupted().unwrap_or(e), timer),
            };
            let mut result = embedding.solve(&settings, &mut augmented, timer, interrupted);
            result.iterations += first.iterations;
            return result;
        }

        // Only an explicitly requested augmented crossover seed can use
        // a smaller proximal term after the normal initialization.
        let augmented_floor = if crossover
            && quadratic.is_none()
            && self.settings.linear_system == LinearSystemType::AugmentedSystem
            && self.settings.primal_regularization.is_finite()
            && self.settings.primal_regularization > 0.
        {
            self.settings.primal_regularization.clamp(1e-13, 1e-10)
        } else {
            1e-10
        };

        // Complementarity count
        let n_comp: usize = kinds_eq
            .iter()
            .map(|k| match k {
                VarKind::Free => 0,
                VarKind::NonNeg => 1,
                VarKind::Boxed(_) => 2,
            })
            .sum();

        let norm_b = norm_inf(&b_eq).max(1.);
        let wide =
            crossover && quadratic.is_none() && seed.is_none() && wide_intervals(&kinds_eq, norm_b);
        // Starting point via unit-diagonal KKT solve
        let (mut x, w, mut y, mut z, t) = seed
            .and_then(|point| {
                warm::interior(
                    &form,
                    a_eq,
                    &b_eq,
                    &c_eq,
                    &kinds_eq,
                    &row_scale,
                    &primal_scale,
                    point,
                )
            })
            .inspect(|_| {
                if self.settings.verbose {
                    eprintln!("  Warm boxed start accepted")
                }
            })
            .or_else(|| {
                if quadratic.is_some() || seed.is_some() || n < 8 * m || n < 8192 {
                    return None;
                }
                warm::central(a_eq, &b_eq, &c_eq, &kinds_eq, form.n_vars)
            })
            .unwrap_or_else(|| {
                let initial_q = q_eq.as_ref().filter(|_| !edges.is_empty());
                self.compute_initial_point(a_eq, &b_eq, &c_eq, &kinds_eq, &mut kkt, initial_q, wide)
            });

        if let Some(status) = interrupted() {
            return empty_result(n_orig, m_orig, status, timer);
        }
        let norm_c = norm_inf(&c_eq).max(1.0);
        let norm_u = kinds_eq.iter().fold(1.0_f64, |acc, k| match *k {
            VarKind::Boxed(u) => acc.max(u),
            _ => acc,
        });

        let protect = quadratic.is_none() && separated_costs(&c_eq, &kinds_eq);
        let upper = upper::Upper::new(&kinds_eq);
        drop(kinds_eq);
        let mut w = upper.pack(w);
        let mut t = upper.pack(t);

        // Pre-allocated iteration workspaces
        let mut r_b = vec![0.0; m];
        let mut r_c = vec![0.0; n];
        let mut r_u = vec![0.0; upper.slots()];
        let mut rhs_x = vec![0.0; n];
        let mut zero_y = vec![0.0; m];
        let mut theta_inv = vec![0.0; n];
        // The LP operator below omits off-diagonal Hessian couplings. Diagonal
        // QPs only shift the diagonal block and can use the same Krylov
        // refinement when the barrier becomes ill-conditioned.
        let mut krylov = if edges.is_empty() && !matches!(kkt, KktSolver::Iterative(_)) {
            fgmres::Workspace::for_lp(&self.settings, n, m).map(|ws| (ws, vec![0.; n]))
        } else {
            None
        };

        let mut dx_aff = vec![0.0; n];
        let mut dw_aff = vec![0.0; upper.slots()];
        let mut dy_aff = vec![0.0; m];
        let mut dz_aff = vec![0.0; n];
        let mut dt_aff = vec![0.0; upper.slots()];

        let mut dx = vec![0.0; n];
        let mut dw = vec![0.0; upper.slots()];
        let mut dy = vec![0.0; m];
        let mut dz = vec![0.0; n];
        let mut dt = vec![0.0; upper.slots()];

        let mut ddx = vec![0.0; n];
        let mut ddw = vec![0.0; upper.slots()];
        let mut ddy = vec![0.0; m];
        let mut ddz = vec![0.0; n];
        let mut ddt = vec![0.0; upper.slots()];

        let mut dx_try = vec![0.0; n];
        let mut dw_try = vec![0.0; upper.slots()];
        let mut dz_try = vec![0.0; n];
        let mut dt_try = vec![0.0; upper.slots()];

        let mut iterations = 0usize;
        let mut status = IPMStatus::MaxIterations;
        if augmented_floor < 1e-10
            && let KktSolver::Augmented { dual_reg, .. } = &mut kkt
        {
            *dual_reg = augmented_floor;
        }
        let mut prev_mu = f64::MAX;
        let mut stag_count = 0u32;
        let mut near = 0;
        // A late regularized step can lose absolute feasibility even as
        // the normalized residual stays small. Keep one complete earlier
        // point only for the existing stagnation exit on separated costs.

        let mut saved = None;

        let tol = self.settings.tolerance;
        // Timing-dependent iteration choices stay opt-in for reproducibility.
        let adaptive = std::env::var("XEPA_IPM_ADAPTIVE_CORRECTORS").as_deref() != Ok("0");
        let mut ratio = 0.0;

        for iter in 0..self.settings.max_iterations {
            if let Some(reason) = interrupted() {
                status = reason;
                iterations = iter;
                break;
            }

            iterations = iter + 1;

            // Residuals
            a_eq.mul_vec(&x, &mut r_b);
            for i in 0..m {
                r_b[i] = b_eq[i] - r_b[i];
            }
            a_eq.mul_transpose_vec(&y, &mut r_c);
            let mut comp_sum = 0.0;
            let mut dual_u_term = 0.0;
            for j in 0..n {
                let slot = upper.slot(j);
                match upper.kind(j) {
                    VarKind::Free => {
                        r_c[j] = c_eq[j] - r_c[j];
                        r_u[slot] = 0.0;
                    }
                    VarKind::NonNeg => {
                        r_c[j] = c_eq[j] - r_c[j] - z[j];
                        r_u[slot] = 0.0;
                        comp_sum += x[j] * z[j];
                    }
                    VarKind::Boxed(u) => {
                        r_c[j] = c_eq[j] - r_c[j] - z[j] + t[slot];
                        r_u[slot] = u - x[j] - w[slot];
                        comp_sum += x[j] * z[j] + w[slot] * t[slot];
                        dual_u_term += u * t[slot];
                    }
                }
            }
            let quadratic_cost = q_eq
                .as_ref()
                .map_or(0., |d| d.terms().accumulate(&x, &mut r_c));
            let mu = if n_comp > 0 {
                comp_sum / n_comp as f64
            } else {
                0.0
            };

            let p_inf = norm_inf(&r_b) / norm_b;
            let u_inf = norm_inf(&r_u) / norm_u;
            let d_inf = norm_inf(&r_c) / norm_c;
            let p_obj = dot(&c_eq, &x) + quadratic_cost;
            let d_obj = dot(&b_eq, &y) - dual_u_term - quadratic_cost;
            let gap = (p_obj - d_obj).abs();
            let obj_scale = p_obj.abs().max(d_obj.abs()).max(1.0);

            if self.settings.verbose {
                eprintln!(
                    "Iter {:3} ({}): pObj={:+.8e}  dObj={:+.8e}  pInf={:.2e}  dInf={:.2e}  mu={:.2e}",
                    iter,
                    kkt.tag(),
                    form.sign * (p_obj + form.obj_offset),
                    form.sign * (d_obj + form.obj_offset),
                    p_inf.max(u_inf),
                    d_inf,
                    mu
                );
            }
            trace!(iter, p_obj, d_obj, p_inf, d_inf, mu, "Boxed IPM iteration");

            // Total complementarity relative to the objective gives a
            // scale-independent check even for large absolute objectives.
            if p_inf <= tol * 10.0
                && u_inf <= tol * 10.0
                && d_inf <= tol
                && (mu <= tol * mass || comp_sum <= obj_scale * tol)
                && gap <= obj_scale * tol
            {
                // Verify original-space primal feasibility before stopping
                if self.original_feasible(input, &form, &mut x, &primal_scale, tol * 10.) {
                    status = IPMStatus::Optimal;
                    break;
                }
            }

            // Eliminating many inequality slacks can leave scaled dual
            // residuals on a plateau long after complementarity vanishes.
            // Offer this point only to a caller that will certify a basis.
            if crossover
                && matches!(
                    kkt,
                    KktSolver::CompactDual { .. } | KktSolver::Augmented { .. }
                )
                && m >= 50_000
                && p_inf.max(u_inf) <= 1e-10
                && d_inf <= 1e-7
                && mu <= 1e-9
                && gap <= 1e-8 * obj_scale
                && comp_sum <= 1e-8 * obj_scale
            {
                status = IPMStatus::CrossoverReady;
                break;
            }

            if crossover
                && m >= 50_000
                && p_inf.max(u_inf).max(d_inf) <= tol * 10.
                && mu <= tol
                && gap <= obj_scale * tol * 10.
                && comp_sum <= obj_scale * tol * 10.
            {
                near += 1;
                if near >= 4 {
                    status = IPMStatus::CrossoverReady;
                    break;
                }
            } else {
                near = 0;
            }

            if protect
                && saved.is_none()
                && p_inf.max(u_inf) <= tol
                && d_inf <= tol
                && gap <= obj_scale * tol * 10.
                && comp_sum <= obj_scale * tol * 10.
            {
                let mut candidate = x.clone();
                if self.original_feasible(input, &form, &mut candidate, &primal_scale, tol * 10.)
                    && (dot(&c_eq, &candidate) - d_obj).abs() <= obj_scale * tol * 10.
                {
                    saved = Some((candidate, w.clone(), y.clone(), z.clone(), t.clone()));
                }
            }

            // Divergence is not a proof. Reuse the symbolic factor and
            // remaining budget to seek a certificate in the original LP.
            if quadratic.is_none()
                && iter >= 3
                && d_obj - p_obj > 0.5 * obj_scale
                && ((d_inf < tol * 100. && norm_inf(&y) * tol > norm_c)
                    || (p_inf.max(u_inf) < tol * 100. && norm_inf(&x) * tol > norm_b))
            {
                let mut settings = self.settings.clone();
                settings.max_iterations = settings.max_iterations.saturating_sub(iterations);
                // Recreate the full HSD layout only on this divergence path.
                let kinds: Vec<_> = (0..n).map(|j| upper.kind(j)).collect();
                let embedding = embedding(&kinds);
                let mut r = embedding.solve(&settings, &mut kkt, timer, interrupted);
                r.iterations += iterations;
                return r;
            }

            if iter > 10 && mu > 0.99 * prev_mu {
                stag_count += 1;
                if stag_count > 10 {
                    // Accept if practically optimal in original space
                    if p_inf <= tol * 50.0
                        && u_inf <= tol * 50.0
                        && d_inf <= tol * 50.0
                        && gap <= obj_scale * tol * 50.0
                    {
                        if protect
                            && !self.original_feasible(
                                input,
                                &form,
                                &mut x,
                                &primal_scale,
                                tol * 10.,
                            )
                        {
                            let Some(point) = saved.take() else {
                                status = IPMStatus::NumericalError;
                                break;
                            };
                            (x, w, y, z, t) = point;
                        }
                        status = IPMStatus::Optimal;
                    } else {
                        status = IPMStatus::NumericalError;
                    }
                    break;
                }
            } else if mu < 0.95 * prev_mu {
                stag_count = 0;
            }
            prev_mu = mu;

            if let Some(reason) = interrupted() {
                status = reason;
                iterations = iter;
                break;
            }

            // In an alternate crossover solve, a failed Newton step
            // can precede a large change in the active set. Try the
            // current primal/dual point before regularization masks it.
            let offer_seed = augmented_floor < 1e-10
                && p_inf.max(u_inf).max(d_inf) <= 1e-7
                && gap <= obj_scale * 1e-3
                && comp_sum <= obj_scale * 1e-3;

            // Build Theta^{-1}: NEVER cap the upper end of z/x or t/w!
            // Capping large z/x corrupts dz = (r_xz - z*dx)/x on variables near 0.
            // The iterative Schur product loses the small diagonal
            // directions when a free column is weighted near 1e10.
            // The rotated border keeps null directions explicit. Avoid
            // drowning the barrier diagonal in a fixed proximal term.
            let border = matches!(kkt, KktSolver::Border(_));
            // A tiny diagonal on nearly free columns amplifies errors in
            // the late augmented solves. Keep the regularization in the
            // Newton system only. Residuals use the original equations.
            let rho_p = if border {
                1e-14
            } else if (wide && mu <= 1. && augmented_floor >= 1e-10)
                || matches!(kkt, KktSolver::Iterative(_))
            {
                1e-6
            } else {
                augmented_floor
            };
            let floor = if border { 1e-20 } else { 1e-12 };
            for j in 0..n {
                let slot = upper.slot(j);
                theta_inv[j] = match upper.kind(j) {
                    VarKind::Free => rho_p,
                    VarKind::NonNeg => (z[j] / x[j]).max(floor) + rho_p,
                    VarKind::Boxed(_) => {
                        (z[j] / x[j]).max(floor) + (t[slot] / w[slot]).max(floor) + rho_p
                    }
                };
            }

            if let Some(d) = &q_eq {
                for j in 0..form.n_vars {
                    theta_inv[j] += d.diagonal[j];
                }
            }
            // Only a speculative crossover seed may omit iterative
            // refinement. Initialize accurately, and restore corrections
            // if the barrier stalls. A split system always needs the
            // corrective product for its dense columns.
            if crossover
                && self.settings.refinement_steps == 0
                && let KktSolver::Normal {
                    refine,
                    split: None,
                    ..
                } = &mut kkt
            {
                *refine = stag_count > 0;
            }
            let factor_start = adaptive.then(Instant::now);
            if let Err(e) = kkt.factorize(a_eq, &theta_inv) {
                warn!(iter, %e, "Boxed IPM factorization failed");
                if let Some(exit) = kkt.failed_step(offer_seed) {
                    status = exit;
                    break;
                }
                continue;
            }

            // ---------------------------------------------------------
            let factor_secs = factor_start.map(|t| t.elapsed().as_secs_f64());
            let solve_start = adaptive.then(Instant::now);
            // Recover the multiplier on the tighter side through stationarity
            // when complementarity would divide a cancellation by a tiny
            // distance to the bound. Only visit affected sparse columns.
            let stabilize =
                |j: usize, residual: f64, dx: &[f64], dy: &[f64], dz: &mut f64, dt: &mut f64| {
                    let slot = upper.slot(j);
                    let lower = x[j] < 1e-7 && z[j] >= x[j];
                    let tight_upper = matches!(upper.kind(j), VarKind::Boxed(_))
                        && w[slot] < 1e-7
                        && t[slot] >= w[slot];
                    if !(lower || tight_upper) || matches!(upper.kind(j), VarKind::Free) {
                        return;
                    }
                    let mut difference =
                        residual + q_eq.as_ref().map_or(0., |q| q.diagonal[j] * dx[j]);
                    if let Some(a) = &adjacency {
                        let (cols, values) = a.col_slice(j);
                        for (&k, &v) in cols.iter().zip(values) {
                            difference = v.mul_add(dx[k], difference);
                        }
                    }
                    for k in a_eq.col_ptrs[j]..a_eq.col_ptrs[j + 1] {
                        difference = (-a_eq.values[k]).mul_add(dy[a_eq.row_indices[k]], difference);
                    }
                    if lower && (!tight_upper || x[j] <= w[slot]) {
                        *dz = difference + *dt;
                    } else {
                        *dt = *dz - difference;
                    }
                };

            // 1. Mehrotra Affine Predictor: r_xz = -x*z, r_wt = -w*t
            // ---------------------------------------------------------
            for j in 0..n {
                let slot = upper.slot(j);
                rhs_x[j] = match upper.kind(j) {
                    VarKind::Free => r_c[j],
                    VarKind::NonNeg => r_c[j] + z[j],
                    VarKind::Boxed(_) => r_c[j] + z[j] - t[slot] - (t[slot] / w[slot]) * r_u[slot],
                };
            }
            if let Err(reason) = kkt.solve(a_eq, &rhs_x, &r_b, &mut dx_aff, &mut dy_aff) {
                status = reason;
                break;
            }

            if !dx_aff
                .iter()
                .chain(&dy_aff)
                .all(|v| v.is_finite() && v.abs() < 1e30)
            {
                if let Some(exit) = kkt.failed_step(offer_seed) {
                    status = exit;
                    break;
                }
                continue;
            }

            for j in 0..n {
                let slot = upper.slot(j);
                match upper.kind(j) {
                    VarKind::Free => {
                        dw_aff[slot] = 0.0;
                        dz_aff[j] = 0.0;
                        dt_aff[slot] = 0.0;
                    }
                    VarKind::NonNeg => {
                        dw_aff[slot] = 0.0;
                        dz_aff[j] = -z[j] - (z[j] / x[j]) * dx_aff[j];
                        dt_aff[slot] = 0.0;
                    }
                    VarKind::Boxed(_) => {
                        dw_aff[slot] = r_u[slot] - dx_aff[j];
                        dz_aff[j] = -z[j] - (z[j] / x[j]) * dx_aff[j];
                        dt_aff[slot] = -t[slot] - (t[slot] / w[slot]) * dw_aff[slot];
                    }
                }
                stabilize(
                    j,
                    r_c[j],
                    &dx_aff,
                    &dy_aff,
                    &mut dz_aff[j],
                    &mut dt_aff[slot],
                );
            }

            let (alpha_p_aff, alpha_d_aff) =
                max_step_lengths(&upper, &x, &w, &z, &t, &dx_aff, &dw_aff, &dz_aff, &dt_aff);

            let mu_aff = if n_comp > 0 {
                let mut s = 0.0;
                for j in 0..n {
                    let slot = upper.slot(j);
                    match upper.kind(j) {
                        VarKind::Free => {}
                        VarKind::NonNeg => {
                            s += (x[j] + alpha_p_aff * dx_aff[j]).max(0.0)
                                * (z[j] + alpha_d_aff * dz_aff[j]).max(0.0);
                        }
                        VarKind::Boxed(_) => {
                            s += (x[j] + alpha_p_aff * dx_aff[j]).max(0.0)
                                * (z[j] + alpha_d_aff * dz_aff[j]).max(0.0)
                                + (w[slot] + alpha_p_aff * dw_aff[slot]).max(0.0)
                                    * (t[slot] + alpha_d_aff * dt_aff[slot]).max(0.0);
                        }
                    }
                }
                s / n_comp as f64
            } else {
                0.0
            };

            let sigma = if mu > 1e-30 {
                (mu_aff / mu).powi(3).clamp(1e-12, 0.9)
            } else {
                0.1
            };
            let sigma_mu = sigma * mu;

            // ---------------------------------------------------------
            // 2. Mehrotra Centering-Corrector
            // ---------------------------------------------------------
            for j in 0..n {
                let slot = upper.slot(j);
                rhs_x[j] = match upper.kind(j) {
                    VarKind::Free => r_c[j],
                    VarKind::NonNeg => {
                        let r_xz = -x[j] * z[j] + sigma_mu - dx_aff[j] * dz_aff[j];
                        r_c[j] - r_xz / x[j]
                    }
                    VarKind::Boxed(_) => {
                        let r_xz = -x[j] * z[j] + sigma_mu - dx_aff[j] * dz_aff[j];
                        let r_wt = -w[slot] * t[slot] + sigma_mu - dw_aff[slot] * dt_aff[slot];
                        r_c[j] - r_xz / x[j] + (r_wt - t[slot] * r_u[slot]) / w[slot]
                    }
                };
            }
            if let Err(reason) = kkt.solve(a_eq, &rhs_x, &r_b, &mut dx, &mut dy) {
                status = reason;
                break;
            }

            if let Some((ws, diagonal)) = &mut krylov
                && (mu < 1e-4 || stag_count > 0)
            {
                for (j, d) in diagonal.iter_mut().enumerate() {
                    *d = match upper.kind(j) {
                        VarKind::Free => 0.,
                        VarKind::NonNeg => z[j] / x[j],
                        VarKind::Boxed(_) => {
                            let k = upper.slot(j);
                            z[j] / x[j] + t[k] / w[k]
                        }
                    };
                }
                if let Some(q) = &q_eq {
                    for j in 0..form.n_vars {
                        diagonal[j] += q.diagonal[j];
                    }
                }
                let rhs_scale = rhs_x
                    .iter()
                    .chain(r_b.iter())
                    .fold(1.0_f64, |acc, &v| acc.max(v.abs()));
                if let Err(reason) = ws.correct(
                    a_eq,
                    diagonal,
                    &mut kkt,
                    (&rhs_x, &r_b),
                    (&mut dx, &mut dy),
                    tol * 0.01 * rhs_scale,
                    interrupted,
                ) {
                    status = reason;
                    break;
                }
            }

            if !dx
                .iter()
                .chain(&dy)
                .all(|v| v.is_finite() && v.abs() < 1e30)
            {
                if let Some(exit) = kkt.failed_step(offer_seed) {
                    status = exit;
                    break;
                }
                continue;
            }

            for j in 0..n {
                let slot = upper.slot(j);
                match upper.kind(j) {
                    VarKind::Free => {
                        dw[slot] = 0.0;
                        dz[j] = 0.0;
                        dt[slot] = 0.0;
                    }
                    VarKind::NonNeg => {
                        let r_xz = -x[j] * z[j] + sigma_mu - dx_aff[j] * dz_aff[j];
                        dw[slot] = 0.0;
                        dz[j] = (r_xz - z[j] * dx[j]) / x[j];
                        dt[slot] = 0.0;
                    }
                    VarKind::Boxed(_) => {
                        let r_xz = -x[j] * z[j] + sigma_mu - dx_aff[j] * dz_aff[j];
                        let r_wt = -w[slot] * t[slot] + sigma_mu - dw_aff[slot] * dt_aff[slot];
                        dw[slot] = r_u[slot] - dx[j];
                        dz[j] = (r_xz - z[j] * dx[j]) / x[j];
                        dt[slot] = (r_wt - t[slot] * dw[slot]) / w[slot];
                    }
                }
                stabilize(j, r_c[j], &dx, &dy, &mut dz[j], &mut dt[slot]);
            }

            let (mut alpha_p, mut alpha_d) =
                max_step_lengths(&upper, &x, &w, &z, &t, &dx, &dw, &dz, &dt);

            // ---------------------------------------------------------
            // 3. Gondzio multiple centrality correctors. Estimate the cost
            // of one solve including RHS preparation and step calculations.
            let max_corrections = if let (Some(cost), Some(t)) = (factor_secs, solve_start) {
                let sample = 2. * cost / t.elapsed().as_secs_f64().max(1e-9);
                ratio = if ratio == 0. {
                    sample
                } else {
                    0.8 * ratio + 0.2 * sample
                };
                ((ratio / 4.).round() as usize).clamp(1, 6)
            } else {
                2
            };
            // ---------------------------------------------------------
            if n_comp > 0 && sigma_mu > 1e-25 && alpha_p.min(alpha_d) < 0.99 {
                let target_lo = 0.1 * sigma_mu;
                let target_hi = 10.0 * sigma_mu;
                let clamp_delta = 10.0 * sigma_mu;

                for _corr in 0..max_corrections {
                    if interrupted().is_some() {
                        break;
                    }
                    let cur_min = alpha_p.min(alpha_d);
                    if cur_min >= 0.99 {
                        break;
                    }
                    let ap_try = (alpha_p + 0.08).min(1.0);
                    let ad_try = (alpha_d + 0.08).min(1.0);

                    let mut any_push = false;
                    for j in 0..n {
                        let slot = upper.slot(j);
                        rhs_x[j] = match upper.kind(j) {
                            VarKind::Free => 0.0,
                            VarKind::NonNeg => {
                                let prod = (x[j] + ap_try * dx[j]) * (z[j] + ad_try * dz[j]);
                                let proj = prod.clamp(target_lo, target_hi);
                                let d_xz = (proj - prod).clamp(-clamp_delta, clamp_delta);
                                if d_xz != 0.0 {
                                    any_push = true;
                                }
                                -d_xz / x[j]
                            }
                            VarKind::Boxed(_) => {
                                let pxz = (x[j] + ap_try * dx[j]) * (z[j] + ad_try * dz[j]);
                                let d_xz = (pxz.clamp(target_lo, target_hi) - pxz)
                                    .clamp(-clamp_delta, clamp_delta);
                                let pwt =
                                    (w[slot] + ap_try * dw[slot]) * (t[slot] + ad_try * dt[slot]);
                                let d_wt = (pwt.clamp(target_lo, target_hi) - pwt)
                                    .clamp(-clamp_delta, clamp_delta);
                                if d_xz != 0.0 || d_wt != 0.0 {
                                    any_push = true;
                                }
                                -d_xz / x[j] + d_wt / w[slot]
                            }
                        };
                    }
                    if !any_push {
                        break;
                    }

                    zero_y.fill(0.0);
                    if kkt
                        .solve(a_eq, &rhs_x, &zero_y, &mut ddx, &mut ddy)
                        .is_err()
                    {
                        break;
                    }
                    if !ddx.iter().chain(&ddy).all(|v| v.is_finite()) {
                        break;
                    }

                    for j in 0..n {
                        let slot = upper.slot(j);
                        match upper.kind(j) {
                            VarKind::Free => {
                                ddw[slot] = 0.0;
                                ddz[j] = 0.0;
                                ddt[slot] = 0.0;
                            }
                            VarKind::NonNeg => {
                                let d_xz = -rhs_x[j] * x[j];
                                ddw[slot] = 0.0;
                                ddz[j] = (d_xz - z[j] * ddx[j]) / x[j];
                                ddt[slot] = 0.0;
                            }
                            VarKind::Boxed(_) => {
                                let pxz = (x[j] + ap_try * dx[j]) * (z[j] + ad_try * dz[j]);
                                let d_xz = (pxz.clamp(target_lo, target_hi) - pxz)
                                    .clamp(-clamp_delta, clamp_delta);
                                let pwt =
                                    (w[slot] + ap_try * dw[slot]) * (t[slot] + ad_try * dt[slot]);
                                let d_wt = (pwt.clamp(target_lo, target_hi) - pwt)
                                    .clamp(-clamp_delta, clamp_delta);
                                ddw[slot] = -ddx[j];
                                ddz[j] = (d_xz - z[j] * ddx[j]) / x[j];
                                ddt[slot] = (d_wt - t[slot] * ddw[slot]) / w[slot];
                            }
                        }
                        stabilize(j, 0., &ddx, &ddy, &mut ddz[j], &mut ddt[slot]);
                        dx_try[j] = dx[j] + ddx[j];
                        dw_try[slot] = dw[slot] + ddw[slot];
                        dz_try[j] = dz[j] + ddz[j];
                        dt_try[slot] = dt[slot] + ddt[slot];
                    }

                    let (ap_cand, ad_cand) = max_step_lengths(
                        &upper, &x, &w, &z, &t, &dx_try, &dw_try, &dz_try, &dt_try,
                    );
                    if ap_cand.min(ad_cand) >= (cur_min + 0.02).min(cur_min * 1.05 + 0.005) {
                        dx.copy_from_slice(&dx_try);
                        dw.copy_from_slice(&dw_try);
                        dz.copy_from_slice(&dz_try);
                        dt.copy_from_slice(&dt_try);
                        for i in 0..m {
                            dy[i] += ddy[i];
                        }
                        alpha_p = ap_cand;
                        alpha_d = ad_cand;
                    } else {
                        break;
                    }
                }
            }

            // ---------------------------------------------------------
            // 4. Step Update with fraction-to-boundary
            // ---------------------------------------------------------
            let tau = self.settings.step_fraction;
            if !(tau > 0. && tau <= 1.)
                || !alpha_p.is_finite()
                || !alpha_d.is_finite()
                || dx
                    .iter()
                    .chain(&dy)
                    .chain(&dz)
                    .chain(&dw)
                    .chain(&dt)
                    .any(|v| !v.is_finite())
            {
                status = IPMStatus::NumericalError;
                break;
            }
            let step_p = (tau * alpha_p).min(1.0);
            let step_d = (tau * alpha_d).min(1.0);

            for j in 0..n {
                let slot = upper.slot(j);
                match upper.kind(j) {
                    VarKind::Free => {
                        x[j] += step_p * dx[j];
                    }
                    VarKind::NonNeg => {
                        x[j] = (x[j] + step_p * dx[j]).max(1e-16);
                        z[j] = (z[j] + step_d * dz[j]).max(price_floor(x[j], wide));
                    }
                    VarKind::Boxed(u) => {
                        x[j] = (x[j] + step_p * dx[j]).clamp(1e-16, (u - 1e-16).max(1e-16));
                        w[slot] =
                            (w[slot] + step_p * dw[slot]).clamp(1e-16, (u - 1e-16).max(1e-16));
                        z[j] = (z[j] + step_d * dz[j]).max(price_floor(x[j], wide));
                        t[slot] = (t[slot] + step_d * dt[slot]).max(price_floor(u, wide));
                    }
                }
            }
            for i in 0..m {
                y[i] += step_d * dy[i];
            }

            if step_p > 0.1 && step_d > 0.1 {
                kkt.relax_regularization(self.settings.primal_regularization, augmented_floor);
            }
        }

        // Unscale back to boxed-form coordinates and original coordinates
        let x_unscaled: Vec<f64> = (0..n).map(|j| primal_scale[j] * x[j]).collect();
        let w_unscaled: Vec<f64> = (0..n).map(|j| primal_scale[j] * w[upper.slot(j)]).collect();
        let y_unscaled: Vec<f64> = (0..m).map(|i| row_scale[i] * y[i]).collect();
        let z_unscaled: Vec<f64> = (0..n).map(|j| z[j] / col_scale[j]).collect();
        let t_unscaled: Vec<f64> = (0..n).map(|j| t[upper.slot(j)] / col_scale[j]).collect();

        // Compute residuals in unscaled boxed form
        let mut rb_orig = vec![0.0; m];
        let mut rc_orig = vec![0.0; n];
        form.original_entries(input, |i, j, a| {
            rb_orig[i] += a * x_unscaled[j];
            rc_orig[j] += a * y_unscaled[i];
        });
        for i in 0..m {
            rb_orig[i] = form.b[i] - rb_orig[i];
        }

        let mut comp_final = 0.0;
        let mut dual_u_orig = 0.0;
        for j in 0..n {
            match form.kinds[j] {
                VarKind::Free => rc_orig[j] = form.c[j] - rc_orig[j],
                VarKind::NonNeg => {
                    rc_orig[j] = form.c[j] - rc_orig[j] - z_unscaled[j];
                    comp_final += x_unscaled[j] * z_unscaled[j];
                }
                VarKind::Boxed(u) => {
                    rc_orig[j] = form.c[j] - rc_orig[j] - z_unscaled[j] + t_unscaled[j];
                    comp_final += x_unscaled[j] * z_unscaled[j] + w_unscaled[j] * t_unscaled[j];
                    dual_u_orig += u * t_unscaled[j];
                }
            }
        }

        let quadratic_cost = hessian
            .as_ref()
            .map_or(0., |d| d.terms().accumulate(&x_unscaled, &mut rc_orig));
        let primal_obj = form.sign * (dot(&form.c, &x_unscaled) + form.obj_offset + quadratic_cost);
        let dual_obj = form.sign
            * (dot(&form.b, &y_unscaled) - dual_u_orig + form.obj_offset - quadratic_cost);
        let primal_inf = norm_inf(&rb_orig) / norm_inf(&form.b).max(1.0);
        let dual_inf = norm_inf(&rc_orig) / norm_inf(&form.c).max(1.0);
        let mu_final = if n_comp > 0 {
            comp_final / n_comp as f64
        } else {
            0.0
        };

        // Recover original variables x_orig
        let mut x_orig = vec![0.0; n_orig];
        for (j, map) in form.col_map.iter().enumerate() {
            x_orig[j] = match *map {
                ColMap::Fixed(v) => v,
                ColMap::Shifted { idx, shift } => shift + x_unscaled[idx],
                ColMap::Flipped { idx, upper } => upper - x_unscaled[idx],
                ColMap::Free { idx } => x_unscaled[idx],
            };
        }

        // Strict verification when Optimal is claimed
        let scale = primal_obj.abs().max(dual_obj.abs()).max(1.0);
        if status == IPMStatus::Optimal
            && !(x_orig.iter().all(|v| v.is_finite())
                && primal_obj.is_finite()
                && dual_obj.is_finite()
                && primal_inf <= tol * 100.0
                && dual_inf <= tol * 100.0
                && (primal_obj - dual_obj).abs() <= tol * 100.0 * scale)
        {
            status = IPMStatus::NumericalError;
        }

        let elapsed = timer.elapsed().as_secs_f64();
        if status == IPMStatus::Optimal {
            info!(
                iterations,
                primal_obj, dual_obj, elapsed, "Boxed IPM complete"
            );
        }

        let y: Vec<f64> = form
            .mapped_rows()
            .map(|r| r.map_or(0., |i| form.sign * y_unscaled[i]))
            .collect();
        // In original units this is the signed lower-minus-upper price.
        // Recompute for fixed columns as well as shifted and flipped ones.
        let mut reduced = vec![0.; n_orig];
        input.a.mul_transpose_vec(&y, &mut reduced);
        for j in 0..n_orig {
            reduced[j] = input.cost[j] - reduced[j];
        }
        if let Some(q) = quadratic {
            q.accumulate(&x_orig, &mut reduced);
        }
        IPMResult {
            bounds: matches!(status, IPMStatus::Optimal | IPMStatus::CrossoverReady)
                .then(|| form.multipliers(&reduced, z_unscaled, t_unscaled)),
            x: x_orig,
            y,
            s: reduced,
            status,
            iterations,
            primal_objective: primal_obj,
            dual_objective: dual_obj,
            primal_infeasibility: primal_inf,
            dual_infeasibility: dual_inf,
            complementarity_gap: mu_final,
            solve_time_secs: elapsed,
        }
    }

    // A large RHS can hide absolute errors even at tiny relative residuals.
    // Try one orthogonal projection onto an offending equality. Recheck the
    // full system before committing, otherwise keep the barrier iterate.
    fn original_feasible(
        &self,
        input: &View<'_>,
        form: &BoxedForm,
        x: &mut [f64],
        scale: &[f64],
        tol: f64,
    ) -> bool {
        let mut ax = vec![0.; form.a.num_rows];
        let mut point: Vec<_> = x.iter().zip(scale).map(|(v, s)| v * s).collect();
        ax.fill(0.);
        form.original_entries(input, |i, j, a| ax[i] += a * point[j]);
        if ax.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let Some(i) = (0..ax.len()).find(|&i| (ax[i] - form.b[i]).abs() > tol) else {
            return true;
        };
        let residual = form.b[i] - ax[i];
        if !residual.is_finite() || residual.abs() > 1e-4 || form.row_slack_col[i].is_some() {
            return false;
        }
        let mut row = Vec::new();
        let mut norm = 0.;
        form.original_entries(input, |row_idx, j, a| {
            if row_idx == i {
                row.push((j, a));
                norm += a * a;
            }
        });
        if norm <= 0. || !norm.is_finite() {
            return false;
        }
        let before = dot(&form.c, &point) + form.obj_offset;
        for &(j, a) in &row {
            point[j] += residual * a / norm;
            match form.kinds[j] {
                VarKind::Free => (),
                VarKind::NonNeg => point[j] = point[j].max(0.),
                VarKind::Boxed(_) => return false,
            }
        }
        let after = dot(&form.c, &point) + form.obj_offset;
        if !after.is_finite() || (after - before).abs() > tol * before.abs().max(1.) {
            return false;
        }
        ax.fill(0.);
        form.original_entries(input, |i, j, a| ax[i] += a * point[j]);
        if ax
            .iter()
            .zip(&form.b)
            .any(|(v, b)| !v.is_finite() || (v - b).abs() > tol)
        {
            return false;
        }
        for (j, _) in row {
            x[j] = point[j] / scale[j];
        }
        true
    }

    fn compute_initial_point(
        &self,
        a: &CscMatrix,
        b: &[f64],
        c: &[f64],
        kinds: &[VarKind],
        kkt: &mut KktSolver,
        initial_q: Option<&Curvature>,
        wide: bool,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let m = a.num_rows;
        let n = a.num_cols;

        // A unit diagonal alone can be indefinite with fixed cross terms.
        let mut ones = vec![1.0; n];
        if let Some(q) = initial_q {
            for (d, v) in ones.iter_mut().zip(&q.diagonal) {
                *d += v;
            }
        }
        let mut x0 = vec![0.0; n];
        let mut y0 = vec![0.0; m];
        let mut z0 = vec![0.0; n];
        let mut w0 = vec![0.0; n];
        let mut t0 = vec![0.0; n];

        let init_ok = if matches!(kkt, KktSolver::Normal { split: None, .. }) {
            // NormalEq KktSolver::new() already factorized with ones!
            true
        } else {
            kkt.factorize(a, &ones).is_ok()
        };
        if init_ok {
            // 1. Minimum-norm primal projection: -x0 + A^T lam = 0, A x0 = b
            let zero_n = vec![0.0; n];
            let mut lam = vec![0.0; m];
            if kkt.solve(a, &zero_n, b, &mut x0, &mut lam).is_err() {
                x0.fill(1.);
            }

            // On capacitated flow systems, a negative outlier in a
            // minimum-norm projection can shift every unrelated arc by
            // thousands of units. Clip independently, and cap the initial
            // complementarity contribution of a very wide upper bound.
            // Negative costs need an upper multiplier. On boxed arcs
            // z - t = c holds for either sign, even after shifting.
            if n >= m
                && norm_inf(b) >= 10_000.
                && norm_inf(c) >= 10_000.
                && kinds.iter().any(|k| matches!(k, VarKind::Boxed(_)))
                && c.iter().zip(kinds).all(|(&v, k)| match k {
                    VarKind::Boxed(_) => true,
                    VarKind::NonNeg => v >= 0.,
                    VarKind::Free => false,
                })
                && a.col_ptrs.windows(2).all(|p| p[1] - p[0] <= 4)
                && a.values.iter().all(|x| x.abs() == 1.)
                && x0.iter().all(|x| x.is_finite())
            {
                let floor = 1000_f64;
                for j in 0..n {
                    match kinds[j] {
                        VarKind::Free => (),
                        VarKind::NonNeg => {
                            x0[j] = x0[j].max(floor);
                            z0[j] = c[j].max(0.) + floor;
                        }
                        VarKind::Boxed(u) => {
                            let margin = (0.1 * u).min(floor);
                            x0[j] = x0[j].clamp(margin, u - margin);
                            w0[j] = u - x0[j];
                            let shift = floor.min(floor * floor / u);
                            z0[j] = c[j].max(0.) + shift;
                            t0[j] = (-c[j]).max(0.) + shift;
                        }
                    }
                }
                return (x0, w0, y0, z0, t0);
            }
            if separated_costs(c, kinds) && x0.iter().all(|v| v.is_finite()) {
                // Clip the projected primal componentwise. Keep the
                // dual residual on unboxed columns at most the floor.
                // Equal shifts on the two slacks preserve z - t = c.
                let floor = 0.001;
                for j in 0..n {
                    if let VarKind::Boxed(u) = kinds[j] {
                        let margin = (0.1 * u).min(0.1);
                        x0[j] = x0[j].clamp(margin, u - margin);
                        w0[j] = u - x0[j];
                        t0[j] = 10.;
                        z0[j] = c[j] + t0[j];
                    } else {
                        x0[j] = x0[j].max(floor);
                        z0[j] = c[j] + floor;
                    }
                }
                return (x0, w0, y0, z0, t0);
            }

            // Keep the primal projection, avoiding the global shift from
            // a single negative outlier. In this infeasible-start method
            // z - t need not equal c initially. For a distant upper bound,
            // t = 1/u keeps w*t below one for nonnegative costs.
            if wide && x0.iter().all(|x| x.is_finite()) {
                for (j, &kind) in kinds.iter().enumerate() {
                    match kind {
                        VarKind::Free => continue,
                        VarKind::NonNeg => x0[j] = x0[j].max(1.),
                        VarKind::Boxed(u) => {
                            let margin = (0.1 * u).min(1.);
                            x0[j] = x0[j].clamp(margin, u - margin);
                            w0[j] = u - x0[j];
                            t0[j] = (-c[j]).max(0.) + 1. / u.max(1.);
                        }
                    }
                    z0[j] = c[j].max(0.) + 1.;
                }
                return (x0, w0, y0, z0, t0);
            }

            // 2. Minimum-norm dual projection: -s0 + A^T y0 = c, A s0 = 0
            //    => y0 minimizes ||c - A^T y0||_2
            let zero_m = vec![0.0; m];
            let mut tmp_x = vec![0.0; n];
            if kkt.solve(a, c, &zero_m, &mut tmp_x, &mut y0).is_err() {
                y0.fill(0.);
            }

            if !x0.iter().chain(&y0).all(|v| v.is_finite()) {
                x0.fill(1.0);
                y0.fill(0.0);
            }
        } else {
            x0.fill(1.0);
        }

        // Compute initial dual slack s_raw = c - A^T y0
        let mut at_y = vec![0.0; n];
        a.mul_transpose_vec(&y0, &mut at_y);
        let mut s_raw: Vec<f64> = (0..n).map(|j| c[j] - at_y[j]).collect();

        // Shift NonNeg variables using Mehrotra heuristic
        let mut min_x = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        for j in 0..n {
            if matches!(kinds[j], VarKind::NonNeg) {
                if x0[j] < min_x {
                    min_x = x0[j];
                }
                if s_raw[j] < min_z {
                    min_z = s_raw[j];
                }
            }
        }
        let dx_shift = if min_x < f64::INFINITY {
            (-1.5 * min_x).max(0.0)
        } else {
            0.0
        };
        let dz_shift = if min_z < f64::INFINITY {
            (-1.5 * min_z).max(0.0)
        } else {
            0.0
        };

        let mut x_sum = 0.0;
        let mut z_sum = 0.0;
        let mut xz_sum = 0.0;
        for j in 0..n {
            if matches!(kinds[j], VarKind::NonNeg) {
                let xv = (x0[j] + dx_shift).max(1e-2);
                let zv = (s_raw[j] + dz_shift).max(1e-2);
                x_sum += xv;
                z_sum += zv;
                xz_sum += xv * zv;
            }
        }
        let dx_hat = if z_sum > 1e-12 {
            (0.5 * xz_sum / z_sum).min(1e3)
        } else {
            0.0
        };
        let dz_hat = if x_sum > 1e-12 {
            (0.5 * xz_sum / x_sum).min(1e3)
        } else {
            0.0
        };
        let s_scale = norm_inf(&s_raw).max(norm_inf(c)).max(1e-2);
        let dual_floor = (s_scale * 0.1).clamp(1e-2, 10.0);

        for j in 0..n {
            match kinds[j] {
                VarKind::Free => {
                    // Keep projected x0[j], zero bound duals
                    w0[j] = 0.0;
                    z0[j] = 0.0;
                    t0[j] = 0.0;
                }
                VarKind::NonNeg => {
                    x0[j] = (x0[j] + dx_shift + dx_hat).max(1e-2);
                    z0[j] = (s_raw[j] + dz_shift + dz_hat).max(1e-2);
                    w0[j] = 0.0;
                    t0[j] = 0.0;
                }
                VarKind::Boxed(u) => {
                    // Place strictly inside (0, u) biased toward projection x0[j]
                    let margin = (0.1 * u).min(0.1);
                    let xj = if u > 2.0 * margin {
                        x0[j].clamp(margin, u - margin)
                    } else {
                        0.5 * u
                    };
                    x0[j] = xj;
                    w0[j] = (u - xj).max(1e-12);
                    // Split s_raw[j] = z[j] - t[j] with both strictly positive
                    let sr = s_raw[j];
                    if sr >= 0.0 {
                        z0[j] = sr + dual_floor;
                        t0[j] = dual_floor;
                    } else {
                        z0[j] = dual_floor;
                        t0[j] = -sr + dual_floor;
                    }
                    s_raw[j] = sr;
                }
            }
        }

        (x0, w0, y0, z0, t0)
    }
}

fn max_step_lengths(
    upper: &(impl upper::Layout + ?Sized),
    x: &[f64],
    w: &[f64],
    z: &[f64],
    t: &[f64],
    dx: &[f64],
    dw: &[f64],
    dz: &[f64],
    dt: &[f64],
) -> (f64, f64) {
    let mut ap = 1.0_f64;
    let mut ad = 1.0_f64;
    for j in 0..upper.len() {
        let slot = upper.slot(j);
        match upper.kind(j) {
            VarKind::Free => {}
            VarKind::NonNeg => {
                if dx[j] < 0.0 {
                    let r = -x[j] / dx[j];
                    if r < ap {
                        ap = r;
                    }
                }
                if dz[j] < 0.0 {
                    let r = -z[j] / dz[j];
                    if r < ad {
                        ad = r;
                    }
                }
            }
            VarKind::Boxed(_) => {
                if dx[j] < 0.0 {
                    let r = -x[j] / dx[j];
                    if r < ap {
                        ap = r;
                    }
                }
                if dw[slot] < 0.0 {
                    let r = -w[slot] / dw[slot];
                    if r < ap {
                        ap = r;
                    }
                }
                if dz[j] < 0.0 {
                    let r = -z[j] / dz[j];
                    if r < ad {
                        ad = r;
                    }
                }
                if dt[slot] < 0.0 {
                    let r = -t[slot] / dt[slot];
                    if r < ad {
                        ad = r;
                    }
                }
            }
        }
    }
    (ap.max(0.0), ad.max(0.0))
}

fn empty_result(n: usize, m: usize, status: IPMStatus, timer: Instant) -> IPMResult {
    IPMResult {
        bounds: None,
        x: vec![0.0; n],
        y: vec![0.0; m],
        s: vec![0.0; n],
        status,
        iterations: 0,
        primal_objective: 0.0,
        dual_objective: 0.0,
        primal_infeasibility: f64::INFINITY,
        dual_infeasibility: f64::INFINITY,
        complementarity_gap: f64::INFINITY,
        solve_time_secs: timer.elapsed().as_secs_f64(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_dual_limits_fill_and_size_of_retained_block() {
        let mut degrees = [2; 17];
        let mut slacks = [Some(0); 17];
        slacks[16] = None;
        degrees[16] = u64::MAX;
        let plan = |degrees: &[u64], cutoff| compact_mode(degrees, &slacks, 16, cutoff);
        assert_eq!(plan(&degrees, None), Some(KktMode::CompactDual));
        degrees[0] = u64::MAX;
        assert_eq!(plan(&degrees, None), None);
        assert_eq!(plan(&degrees, Some(8)), Some(KktMode::PartialDual(8)));
        assert_eq!(plan(&degrees, Some(0)), None);
        assert_eq!(plan(&degrees, Some(513)), None);
        degrees[1] = 9;
        degrees[2] = 9;
        assert_eq!(plan(&degrees, Some(8)), None);
        let mut dense = [512; 200];
        dense[0] = 1000;
        assert_eq!(compact_mode(&dense, &[Some(0); 200], 200, Some(512)), None);
    }

    #[test]
    fn portable_backends_honor_the_numeric_factor_budget() {
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 1, 2],
            row_indices: vec![0, 1],
            values: vec![1., 1.],
        };
        for mode in [
            KktMode::Normal,
            KktMode::Augmented,
            KktMode::CompactDual,
            KktMode::PartialDual(1),
        ] {
            let build = |budget| {
                KktSolver::with_couplings(&a, 1, &[None, Some(1)], mode, 1e-9, &[], budget)
            };
            assert!(matches!(build(1), Err(IPMStatus::MemoryLimit)), "{mode:?}");
            assert!(build(1 << 20).is_ok(), "{mode:?}");
        }
    }

    #[test]
    fn automatic_retention_requires_concentrated_fill() {
        let mut degrees = [32; 256];
        let plan = |degrees: &[u64], cutoff| compact_mode(degrees, &[Some(0); 256], 256, cutoff);
        degrees[0] = 128;
        assert_eq!(plan(&degrees, None), Some(KktMode::CompactDual));
        assert_eq!(plan(&degrees, Some(64)), Some(KktMode::PartialDual(64)));
        degrees[0] = 512;
        // Halving the pair count can still lose time in crossover.
        assert_eq!(plan(&degrees, None), Some(KktMode::CompactDual));
        degrees[1..].fill(16);
        assert_eq!(plan(&degrees, None), Some(KktMode::PartialDual(64)));
        assert_eq!(plan(&degrees, Some(0)), Some(KktMode::CompactDual));
        degrees[..33].fill(512);
        assert_eq!(plan(&degrees, None), Some(KktMode::CompactDual));
    }

    #[test]
    fn failed_newton_step_can_offer_a_seed_but_never_a_certificate() {
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 1,
            col_ptrs: vec![0, 1],
            row_indices: vec![0],
            values: vec![1.],
        };
        let mut kkt = KktSolver::new(&a, 1, &[None], KktMode::Augmented, 1e-9).unwrap();
        assert_eq!(kkt.failed_step(true), Some(IPMStatus::CrossoverReady));
        assert!(kkt.failed_step(false).is_none());
        assert_eq!(
            (0..12).find_map(|_| kkt.failed_step(false)),
            Some(IPMStatus::NumericalError)
        );
    }

    #[test]
    fn retained_inequalities_match_uneliminated_newton_equations() {
        // Two structural columns, one equality, one short inequality
        // and two wider inequalities with opposite slack signs.
        let a = CscMatrix {
            num_rows: 4,
            num_cols: 5,
            col_ptrs: vec![0, 4, 7, 8, 9, 10],
            row_indices: vec![0, 1, 2, 3, 0, 2, 3, 1, 2, 3],
            values: vec![1., 2., 3., 4., -2., -1., 5., -0.5, 2., -3.],
        };
        let map = [None, Some(2), Some(3), Some(4)];
        let mut kkt = KktSolver::new(&a, 2, &map, KktMode::PartialDual(1), 1e-9).unwrap();
        let KktSolver::CompactDual { solver, .. } = &kkt else {
            panic!("unexpected fallback")
        };
        assert_eq!(solver.eq_rows(), &[0, 2, 3]);
        assert_eq!(solver.ineq_rows(), &[1]);
        for diagonal in [[1., 2., 3., 4., 5.], [3., 0.25, 7., 1e-3, 1e3]] {
            kkt.factorize(&a, &diagonal).unwrap();
            for k in 0..9 {
                let mut rhs = [0.; 9];
                rhs[k] = 1.;
                let (rx, ry) = rhs.split_at(5);
                let mut dx = [0.; 5];
                let mut dy = [0.; 4];
                kkt.solve(&a, rx, ry, &mut dx, &mut dy).unwrap();
                for j in 0..5 {
                    let at_y = (a.col_ptrs[j]..a.col_ptrs[j + 1])
                        .map(|t| a.values[t] * dy[a.row_indices[t]])
                        .sum::<f64>();
                    assert!((at_y - diagonal[j] * dx[j] - rx[j]).abs() < 1e-9);
                }
                let mut ax = [0.; 4];
                for (j, &step) in dx.iter().enumerate() {
                    for t in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                        ax[a.row_indices[t]] += a.values[t] * step;
                    }
                }
                for i in 0..4 {
                    let reg = if i == 1 { 0. } else { 1e-9 };
                    assert!((ax[i] + reg * dy[i] - ry[i]).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn native_input_borrows_storage_and_compacts_rows_without_losing_prices() {
        let parsed = xepa_core::mps::parse_mps_str(
            "NAME native\nROWS\n N obj\n L fixed\n G lo\n E eq\n L hi\n L band\nCOLUMNS\n f fixed 1 lo 1\n x obj 1 lo 1\n x eq 1 band 1\n y obj -1 eq 1\n y hi 1\nRHS\n r fixed 2 lo 3\n r eq 5 hi 4\n r band 3\nRANGES\n r band 1\nBOUNDS\n FX b f 2\n MI b y\n UP b y 8\nENDATA\n",
        ).unwrap();
        let problem = xepa_core::LpProblem::from_owned_mps(parsed);
        let input = View::from(&problem);
        let source = &problem.a_matrix;
        assert!(std::ptr::eq(
            input.a.values.as_ptr(),
            source.values.as_ptr()
        ));
        assert!(std::ptr::eq(
            input.a.col_ptrs.as_ptr(),
            source.col_ptrs.as_ptr()
        ));
        assert!(std::ptr::eq(
            input.a.row_indices.as_ptr(),
            source.row_indices.as_ptr()
        ));
        let mut form = build_boxed_form(&input).unwrap();
        assert_eq!(
            form.mapped_rows().collect::<Vec<_>>(),
            vec![None, Some(0), Some(1), Some(2), Some(3)]
        );
        assert_eq!(form.row_slack_col, vec![Some(2), None, Some(3), Some(4)]);
        assert_eq!(form.kinds[4], VarKind::Boxed(1.));
        assert_eq!(&form.a.values[form.a.col_ptrs[2]..], &[-1., 1., -1.]);
        let original = form.a.values.clone();
        let ptr = form.a.values.as_ptr();
        form.equilibrate(&[0.7, 1.2, 3., 0.6], &[1.3, 1.1, 0.1, 0.4, 2.]);
        assert_eq!(ptr, form.a.values.as_ptr());
        assert_ne!(original, form.a.values);
        let mut entries = Vec::new();
        form.original_entries(&input, |i, j, a| {
            assert_eq!(form.a.row_indices[entries.len()], i);
            assert!((form.a.col_ptrs[j]..form.a.col_ptrs[j + 1]).contains(&entries.len()));
            entries.push(a);
        });
        assert_eq!(original, entries);
        let solver = BoxedIpmSolver::with_defaults();
        let result = solver.solve_problem(&problem, None);
        assert_eq!(result.status, IPMStatus::Optimal);
        for (got, expected) in result.x.iter().zip([2., 2., 3.]) {
            assert!((got - expected).abs() < 1e-6);
        }
        assert_eq!(result.y[0], 0.);
        assert!((result.y[3]).abs() < 1e-6);
        assert!((result.y[4] - 2.).abs() < 1e-6);
        let warm = solver.solve_problem_warm(&problem, &result.x, &result.y, None);
        assert_eq!(warm.status, IPMStatus::Optimal);
        assert!((warm.primal_objective + 1.).abs() < 1e-6);
    }

    #[test]
    fn split_matches_full_kkt_with_two_dense_columns_and_new_weights() {
        check_border(300, 2);
    }

    #[test]
    fn panel_split_matches_original_equations_across_partial_panels() {
        check_border(1057, 37);
    }

    fn check_border(m: usize, k: usize) {
        let mut a = CscMatrix {
            num_rows: m,
            num_cols: m + k,
            col_ptrs: (0..=m).collect(),
            row_indices: (0..m).collect(),
            values: vec![1.; m],
        };
        for j in 0..k {
            for i in 0..m {
                a.row_indices.push(i);
                a.values.push(if j == 0 {
                    0.1
                } else {
                    0.004 * ((i * 37 + j * 29 + i * j) % 31) as f64
                });
            }
            a.col_ptrs.push(a.values.len());
        }
        let n = a.num_cols;
        assert!(Schur::automatic(&a, usize::MAX));
        assert_eq!(Schur::candidates(&a, usize::MAX).unwrap().len(), k);
        a.values[0] = 0.;
        assert!(!Schur::automatic(&a, usize::MAX));
        a.values[0] = 1.;
        assert!(Schur::candidates(&a, 1024).is_none());
        let mut kkt = KktSolver::new(&a, n, &vec![None; m], KktMode::Split, 1e-10).unwrap();
        assert_eq!(kkt.tag(), "smw");
        if let KktSolver::Normal { builder, .. } = &kkt {
            assert_eq!(builder.normal.values.len(), m);
        }
        for scale in [1., 0.01, 100., 1e-12, 1e12] {
            let mut inv = vec![2.; n];
            inv[m] = scale;
            inv[m + 1] = 1. / scale;
            kkt.factorize(&a, &inv).unwrap();
            for r in [0.25, -0.1] {
                let rx = vec![r; n];
                let ry: Vec<_> = (0..m).map(|i| (i % 11) as f64 / 10.).collect();
                let mut x = vec![0.; n];
                let mut y = vec![0.; m];
                kkt.solve(&a, &rx, &ry, &mut x, &mut y).unwrap();
                let mut ax = vec![0.; m];
                let mut aty = vec![0.; n];
                a.mul_vec(&x, &mut ax);
                a.mul_transpose_vec(&y, &mut aty);
                for j in 0..n {
                    assert!((aty[j] - inv[j] * x[j] - rx[j]).abs() < 1e-8);
                }
                for i in 0..m {
                    assert!((ax[i] - ry[i]).abs() < 1e-8);
                }
            }
        }
    }

    #[test]
    fn copy_detection_rejects_mismatched_data_and_coupling() {
        let mut a = CscMatrix {
            num_cols: 4,
            num_rows: 2,
            col_ptrs: vec![0, 1, 2, 3, 4],
            row_indices: vec![0, 0, 1, 1],
            values: vec![1.; 4],
        };
        let check = |a: &CscMatrix, cost: &[f64], rows: &[f64], ub: &[f64]| {
            identical_copies(&View {
                a: a.into(),
                row_lower: rows,
                row_upper: rows,
                col_lower: &[0.; 4],
                col_upper: ub,
                cost,
                offset: 0.,
                minimize: true,
            })
        };
        assert_eq!(check(&a, &[1.; 4], &[1.; 2], &[2.; 4]), Some(2));
        assert_eq!(
            check(&a, &[1., 1., 1., 1f64.next_up()], &[1.; 2], &[2.; 4]),
            None
        );
        assert_eq!(check(&a, &[1.; 4], &[1., 2.], &[2.; 4]), None);
        assert_eq!(check(&a, &[1.; 4], &[1.; 2], &[2., 2., 1., 2.]), None);
        a.values[1] = 1f64.next_down();
        assert_eq!(check(&a, &[1.; 4], &[1.; 2], &[2.; 4]), None);
        a.values[1] = 1.;
        a.row_indices[2] = 0;
        assert_eq!(check(&a, &[1.; 4], &[1.; 2], &[2.; 4]), None);
    }
    #[test]
    fn repeated_equalities_lift_primal_dual_and_offset() {
        let m = 4096;
        let a = CscMatrix {
            num_rows: m,
            num_cols: 2 * m,
            col_ptrs: (0..=2 * m).collect(),
            row_indices: (0..2 * m).map(|j| j / 2).collect(),
            values: vec![1.; 2 * m],
        };
        for minimize in [true, false] {
            let b = vec![1.; m];
            let lower = vec![0.; 2 * m];
            let upper = vec![2.; 2 * m];
            let cost = [2., 5.].repeat(m);
            let result = BoxedIpmSolver::with_defaults().solve(
                &BoxedLpInput {
                    a: &a,
                    row_lower: &b,
                    row_upper: &b,
                    col_lower: &lower,
                    col_upper: &upper,
                    cost: &cost,
                    offset: -23.,
                    minimize,
                },
                None,
            );
            assert_eq!(result.status, IPMStatus::Optimal);
            assert_eq!(
                (result.x.len(), result.y.len(), result.s.len()),
                (2 * m, m, 2 * m)
            );
            let marginal = if minimize { 2. } else { 5. };
            let expected = marginal * m as f64 - 23.;
            assert!((result.primal_objective - expected).abs() < 0.001);
            assert!((result.dual_objective - expected).abs() < 0.001);
            for i in 0..m {
                assert!((result.x[2 * i] + result.x[2 * i + 1] - 1.).abs() < 1e-7);
                assert!((result.y[i] - marginal).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn wide_intervals_depend_on_rhs_and_count_and_keep_positive_prices() {
        let mut kinds = vec![VarKind::NonNeg; 8192];
        kinds[..511].fill(VarKind::Boxed(1e9));
        assert!(!wide_intervals(&kinds, 500.));
        kinds[511] = VarKind::Boxed(1e9);
        assert!(wide_intervals(&kinds, 500.));
        assert!(!wide_intervals(&kinds, 1e6));
        for u in [0.125, 1., 1e9, 1e20] {
            let floor = price_floor(u, true);
            assert!(floor > 0. && floor * u <= 1.00001e-16);
            if u < 1. {
                assert_eq!(price_floor(u, false), 1e-16);
            } else {
                assert!(price_floor(u, false) * u <= 1.00001e-16);
            }
        }
    }

    #[test]
    fn loose_bounds_do_not_impose_an_absolute_barrier_gap() {
        // Each pair must supply three units. The second supplier costs
        // one more. Reversing the sign of both costs leaves the same
        // allocation after reversing the optimization direction.
        let m = 4096;
        let n = 2 * m;
        let matrix = CscMatrix {
            num_rows: m,
            num_cols: n,
            col_ptrs: (0..=n).collect(),
            row_indices: (0..n).map(|j| j / 2).collect(),
            values: vec![1.; n],
        };
        let solver = BoxedIpmSolver::new(IPMSettings {
            tolerance: 1e-11,
            linear_system: LinearSystemType::AugmentedSystem,
            ..Default::default()
        });
        for (sign, repeated) in [(1., true), (-1., true), (1., false), (-1., false)] {
            let mut cost = [sign, 2. * sign].repeat(m);
            if !repeated {
                // Break the repeated block pattern without changing the optimum.
                cost[n - 1] = 3. * sign;
            }
            let input = BoxedLpInput {
                a: &matrix,
                row_lower: &vec![3.; m],
                row_upper: &vec![3.; m],
                col_lower: &vec![0.; n],
                col_upper: &vec![1e9; n],
                cost: &cost,
                offset: 0.,
                minimize: sign > 0.,
            };
            let r = solver.solve_for_crossover(&input, None);
            assert_eq!(r.status, IPMStatus::Optimal);
            assert!((r.primal_objective - sign * 3. * m as f64).abs() < 1e-6);
            assert!((r.primal_objective - r.dual_objective).abs() < 1e-6);
            for pair in r.x.chunks_exact(2) {
                assert!((pair[0] - 3.).abs() < 1e-8 && pair[1].abs() < 1e-8);
            }
        }
    }

    #[test]
    fn separated_start_requires_small_nonnegative_unboxed_costs() {
        let mut cost = vec![1.; 8192];
        let mut kinds = vec![VarKind::NonNeg; cost.len()];
        kinds[0] = VarKind::Boxed(1.);
        assert!(!separated_costs(&cost, &kinds));
        cost[0] = 1e5;
        assert!(separated_costs(&cost, &kinds));
        for v in [-0.01, 1.01, f64::NAN] {
            cost[1] = v;
            assert!(!separated_costs(&cost, &kinds));
        }
        cost[1] = 0.;
        kinds[1] = VarKind::Free;
        assert!(!separated_costs(&cost, &kinds));
        kinds[..100].fill(VarKind::Boxed(1.));
        assert!(!separated_costs(&cost, &kinds));
    }

    #[test]
    fn signed_capacitated_arcs_keep_upper_prices_in_original_units() {
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 3,
            col_ptrs: vec![0, 1, 2, 3],
            row_indices: vec![0; 3],
            values: vec![1.; 3],
        };
        // Saturate the negative-cost arc, then take the marginal one.
        let input = BoxedLpInput {
            a: &a,
            row_lower: &[20_000.],
            row_upper: &[20_000.],
            col_lower: &[0.; 3],
            col_upper: &[72., 420_000., f64::INFINITY],
            cost: &[-10_000., 2., 50.],
            offset: 0.,
            minimize: true,
        };
        let r = BoxedIpmSolver::with_defaults().solve(&input, None);
        assert_eq!(r.status, IPMStatus::Optimal);
        assert!((r.x[0] - 72.).abs() < 1e-6);
        assert!((r.x[1] - 19_928.).abs() < 1e-6);
        assert!((r.y[0] - 2.).abs() < 1e-6);
        assert!((r.bounds.unwrap().upper[0] - 10_002.).abs() < 1e-5);
    }

    #[test]
    fn sparse_expensive_boxes_preserve_primal_and_dual_optima() {
        // Minimize 10000 x + sum y under x + sum y = 2.
        let n = 8192;
        let a = CscMatrix {
            num_rows: 1,
            num_cols: n,
            col_ptrs: (0..=n).collect(),
            row_indices: vec![0; n],
            values: vec![1.; n],
        };
        let mut cost = vec![1.; n];
        cost[0] = 10000.;
        let mut upper = vec![f64::INFINITY; n];
        upper[0] = 1.;
        let input = BoxedLpInput {
            a: &a,
            row_lower: &[2.],
            row_upper: &[2.],
            col_lower: &vec![0.; n],
            col_upper: &upper,
            cost: &cost,
            offset: 3.,
            minimize: true,
        };
        let r = BoxedIpmSolver::with_defaults().solve(&input, None);
        assert_eq!(r.status, IPMStatus::Optimal);
        assert!(r.x[0].abs() < 1e-8);
        assert!((r.x.iter().sum::<f64>() - 2.).abs() < 1e-7);
        assert!((r.primal_objective - 5.).abs() < 1e-6);
        assert!((r.dual_objective - 5.).abs() < 1e-6);
        assert!((r.y[0] - 1.).abs() < 1e-6);
    }

    #[test]
    fn normalized_cone_restores_original_primal_and_prices() {
        // sum x = 1, free y = sum x. The objective including the offset
        // is 8 in either sense, regardless of the distribution of x.
        let n = 8192;
        let mut a = CscMatrix {
            num_rows: 2,
            num_cols: n + 1,
            col_ptrs: vec![0],
            row_indices: vec![],
            values: vec![],
        };
        for _ in 0..n {
            a.row_indices.extend([0, 1]);
            a.values.extend([1., -1.]);
            a.col_ptrs.push(a.values.len());
        }
        a.row_indices.push(1);
        a.values.push(1.);
        a.col_ptrs.push(a.values.len());
        let mut lower = vec![0.; n + 1];
        lower[n] = f64::NEG_INFINITY;
        let mut cost = vec![2.; n + 1];
        cost[n] = 1.;
        for minimize in [true, false] {
            let input = BoxedLpInput {
                a: &a,
                row_lower: &[1., 0.],
                row_upper: &[1., 0.],
                col_lower: &lower,
                col_upper: &vec![f64::INFINITY; n + 1],
                cost: &cost,
                offset: 5.,
                minimize,
            };
            let r = BoxedIpmSolver::with_defaults().solve(&input, None);
            assert_eq!(r.status, IPMStatus::Optimal);
            assert!((r.x[n] - 1.).abs() < 1e-7);
            assert!((r.x[..n].iter().sum::<f64>() - 1.).abs() < 1e-7);
            assert!((r.primal_objective - 8.).abs() < 1e-6);
            assert!((r.dual_objective - 8.).abs() < 1e-6);
            assert!((r.y[0] - 3.).abs() < 1e-6);
        }
    }

    #[test]
    fn dual_includes_dropped_rows_in_maximization() {
        let a = CscMatrix {
            num_rows: 3,
            num_cols: 1,
            col_ptrs: vec![0, 2],
            row_indices: vec![0, 1],
            values: vec![1., 1.],
        };
        let input = BoxedLpInput {
            a: &a,
            row_lower: &[f64::NEG_INFINITY; 3],
            row_upper: &[f64::INFINITY, 3., 2.],
            col_lower: &[0.],
            col_upper: &[f64::INFINITY],
            cost: &[2.],
            offset: 0.,
            minimize: false,
        };
        let r = BoxedIpmSolver::new(Default::default()).solve(&input, None);
        assert_eq!(r.status, IPMStatus::Optimal);
        assert_eq!(r.y.len(), 3);
        assert_eq!(r.y[0], 0.);
        assert_eq!(r.y[2], 0.);
        assert!((r.y[1] - 2.).abs() < 1e-6);
    }

    #[test]
    fn projection_rechecks_other_rows_and_preserves_rejected_point() {
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 2, 3],
            row_indices: vec![0, 1, 0],
            values: vec![1., 1., 1.],
        };
        let input = BoxedLpInput {
            a: &a,
            row_lower: &[1e7, 5e6],
            row_upper: &[1e7, 5e6],
            col_lower: &[0.; 2],
            col_upper: &[f64::INFINITY; 2],
            cost: &[0.; 2],
            offset: 0.,
            minimize: true,
        };
        let solver = BoxedIpmSolver::new(Default::default());
        let form = build_boxed_form(&input.view()).unwrap();
        let mut x = [5e6, 5e6 - 1e-5];
        let old = x;
        assert!(!solver.original_feasible(&input.view(), &form, &mut x, &[1.; 2], 1e-7));
        assert_eq!(old, x);
        x.fill(5e6 - 1e-5);
        assert!(solver.original_feasible(&input.view(), &form, &mut x, &[1.; 2], 1e-7));
        assert!((x[0] + x[1] - 1e7).abs() < 1e-7);
    }

    #[cfg(xepa_accelerate)]
    #[test]
    fn short_window_only_avoids_large_uninterruptible_native_analysis() {
        for mode in [KktMode::Native(true, 100), KktMode::NativeNormal(100)] {
            assert!(mode.exceeds_analysis_window(6_000_000, 20_000_000, 35.));
            assert!(!mode.exceeds_analysis_window(6_000_000, 20_000_000, 45.));
            assert!(!mode.exceeds_analysis_window(6_000_000, 90_000_000, 90.));
            assert!(!mode.exceeds_analysis_window(500_000, 20_000_000, 10.));
            assert!(!mode.exceeds_analysis_window(6_000_000, 8_000_000, 10.));
        }
        assert!(!KktMode::CompactDual.exceeds_analysis_window(6_000_000, 20_000_000, 35.));
    }

    #[cfg(xepa_accelerate)]
    #[test]
    fn explicit_storage_limit_cannot_fall_through_to_an_unbounded_factor() {
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 2, 3],
            row_indices: vec![0, 1, 1],
            values: vec![1., 2., -1.],
        };
        for metis in [true, false] {
            let result = KktSolver::new(&a, 2, &[None; 2], KktMode::Native(metis, 0), 1e-9);
            assert!(matches!(result, Err(IPMStatus::MemoryLimit)));
        }
        let result = KktSolver::new(&a, 2, &[None; 2], KktMode::NativeNormal(0), 1e-9);
        assert!(matches!(result, Err(IPMStatus::MemoryLimit)));
        let budget = 8 << 30;
        assert!(!prefer_native(500_001, 500_000, 1_000_000, budget));
        assert!(prefer_native(300_000, 200_000, 9_000_000, budget));
        assert!(prefer_native(10_000, 10_000, 50_000, 1 << 20));
        assert!(!prefer_native(10_000, 10_000, 50_000, budget));
    }

    #[test]
    fn original_prices_restore_eliminated_flipped_and_scaled_columns() {
        // The equality prices a free variable. The three other live
        // variables are each optimized at a different kind of bound.
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 6,
            col_ptrs: vec![0, 0, 1, 2, 2, 3, 4],
            row_indices: vec![0; 4],
            values: vec![128., 1., 0.25, 2.],
        };
        let lp = BoxedLpInput {
            a: &a,
            row_lower: &[20.],
            row_upper: &[20.],
            col_lower: &[2., -f64::INFINITY, 1., 3., -f64::INFINITY, -1.],
            col_upper: &[2., f64::INFINITY, f64::INFINITY, 3., 4., 2.],
            cost: &[-5., 128., -2., 7., 2.25, 6.],
            offset: 0.,
            minimize: false,
        };
        let solver = BoxedIpmSolver::with_defaults();
        for r in [solver.solve(&lp, None), solver.solve_homogeneous(&lp, None)] {
            assert_eq!(r.status, IPMStatus::Optimal);
            let b = r.bounds.unwrap();
            assert_eq!((b.lower.len(), b.upper.len()), (6, 6));
            for (j, expected) in [5., 0., 3., -7., -2., -4.].into_iter().enumerate() {
                assert!((b.lower[j] - b.upper[j] - expected).abs() < 1e-6, "{b:?}");
                assert!((r.s[j] + expected).abs() < 1e-6);
                assert!(b.lower[j] >= 0. && b.upper[j] >= 0.);
            }
            assert_eq!(b.upper[2], 0.);
            assert_eq!(b.lower[4], 0.);
            assert_eq!((b.lower[1], b.upper[1]), (0., 0.));
        }
    }

    #[test]
    fn exact_boxes_report_both_prices_without_exposing_slacks() {
        let a = CscMatrix {
            num_rows: 0,
            num_cols: 3,
            col_ptrs: vec![0; 4],
            row_indices: vec![],
            values: vec![],
        };
        let lp = BoxedLpInput {
            a: &a,
            row_lower: &[],
            row_upper: &[],
            col_lower: &[-f64::INFINITY, 4., 1.],
            col_upper: &[2., f64::INFINITY, 1.],
            cost: &[-3., 4., -2.],
            offset: 0.,
            minimize: true,
        };
        let solver = BoxedIpmSolver::with_defaults();
        let r = solver.solve(&lp, None);
        assert_eq!(r.status, IPMStatus::Optimal);
        let b = r.bounds.unwrap();
        assert_eq!(b.lower, [0., 4., 0.]);
        assert_eq!(b.upper, [3., 0., 2.]);
        let unbounded = BoxedLpInput {
            cost: &[3., 4., -2.],
            ..lp
        };
        assert!(solver.solve(&unbounded, None).bounds.is_none());
    }

    #[test]
    fn boxed_lp_normal_and_augmented_match() {
        // min -3x0 - 2x1 s.t. x0 + x1 <= 4, 0 <= x0 <= 2, 0 <= x1 <= 3
        // Optimal: x0 = 2, x1 = 2, obj = -10
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 2,
            col_ptrs: vec![0, 1, 2],
            row_indices: vec![0, 0],
            values: vec![1.0, 1.0],
        };
        let input = BoxedLpInput {
            a: &a,
            row_lower: &[f64::NEG_INFINITY],
            row_upper: &[4.0],
            col_lower: &[0.0, 0.0],
            col_upper: &[2.0, 3.0],
            cost: &[-3.0, -2.0],
            offset: 5.0,
            minimize: true,
        };
        for ls in [
            LinearSystemType::NormalEquations,
            LinearSystemType::AugmentedSystem,
        ] {
            let res = BoxedIpmSolver::new(IPMSettings {
                linear_system: ls,
                ..Default::default()
            })
            .solve(&input, None);
            assert_eq!(res.status, IPMStatus::Optimal, "failed for {ls:?}");
            assert!((res.primal_objective - (-5.0)).abs() < 1e-6);
            assert!((res.x[0] - 2.0).abs() < 1e-6);
            assert!((res.x[1] - 2.0).abs() < 1e-6);
        }
    }

    #[test]
    fn free_variable_and_ranged_row() {
        // min x0 + 2*x1 s.t. 1 <= x0 + x1 <= 5, x0 free, 0 <= x1 <= 2, x0 >= -3 via row
        // Row 0: 1 <= x0 + x1 <= 5
        // Row 1: -3 <= x0 <= 10
        // Optimal: x0 = 1, x1 = 0 => obj = 1? Wait: if x0 = -3, x1 = 4 impossible since x1 <= 2;
        // if x1 = 2, x0 = -1 gives x0+x1=1, obj = -1 + 4 = 3;
        // if x1 = 0, x0 = 1 gives x0+x1=1, obj = 1! Optimal: x0=1, x1=0, obj=1.
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 2, 3],
            row_indices: vec![0, 1, 0],
            values: vec![1.0, 1.0, 1.0],
        };
        let input = BoxedLpInput {
            a: &a,
            row_lower: &[1.0, -3.0],
            row_upper: &[5.0, 10.0],
            col_lower: &[f64::NEG_INFINITY, 0.0],
            col_upper: &[f64::INFINITY, 2.0],
            cost: &[1.0, 2.0],
            offset: 0.0,
            minimize: true,
        };
        let res = BoxedIpmSolver::with_defaults().solve(&input, None);
        assert_eq!(res.status, IPMStatus::Optimal);
        assert!(
            (res.primal_objective - 1.0).abs() < 1e-6,
            "obj={}",
            res.primal_objective
        );
        assert!((res.x[0] - 1.0).abs() < 1e-6);
        assert!(res.x[1].abs() < 1e-6);
    }

    #[test]
    fn maximize_with_fixed_and_shifted_bounds() {
        // max 2*x0 + 5*x1 + 3*x2 s.t. x0 + x1 + x2 <= 10, x0 = 2 (fixed), 1 <= x1 <= 4, x2 <= 5 (no lower? give -2 <= x2 <= 5)
        // x0 = 2, x1 = 4, x2 = 4 => obj = 4 + 20 + 12 = 36
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 3,
            col_ptrs: vec![0, 1, 2, 3],
            row_indices: vec![0, 0, 0],
            values: vec![1.0, 1.0, 1.0],
        };
        let input = BoxedLpInput {
            a: &a,
            row_lower: &[f64::NEG_INFINITY],
            row_upper: &[10.0],
            col_lower: &[2.0, 1.0, -2.0],
            col_upper: &[2.0, 4.0, 5.0],
            cost: &[2.0, 5.0, 3.0],
            offset: 10.0,
            minimize: false,
        };
        let res = BoxedIpmSolver::with_defaults().solve(&input, None);
        assert_eq!(res.status, IPMStatus::Optimal);
        assert!(
            (res.primal_objective - 46.0).abs() < 1e-5,
            "obj={}",
            res.primal_objective
        );
        assert!((res.x[0] - 2.0).abs() < 1e-6);
        assert!((res.x[1] - 4.0).abs() < 1e-6);
        assert!((res.x[2] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn compact_dual_tall_ineq_plus_eq_matches_augmented_and_normal() {
        // Tall LP: 6 rows (5 inequalities + 1 equality), 2 variables (x0, x1 in [0, 10])
        // min -3*x0 - 2*x1
        // s.t. x0 + x1 == 5        (eq)
        //      2*x0 + x1 <= 8      (ineq)
        //      x0 + 2*x1 <= 9      (ineq)
        //      x0 - x1 <= 2        (ineq)
        //      x0 >= 1             (ineq)
        //      x1 <= 4             (ineq)
        // Optimal: x0 = 3, x1 = 2 => obj = -13
        let a = CscMatrix {
            num_rows: 6,
            num_cols: 2,
            col_ptrs: vec![0, 5, 9],
            row_indices: vec![0, 1, 2, 3, 4, 0, 1, 2, 3],
            values: vec![1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, -1.0],
        };
        let input = BoxedLpInput {
            a: &a,
            row_lower: &[
                5.0,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                1.0,
                f64::NEG_INFINITY,
            ],
            row_upper: &[5.0, 8.0, 9.0, 2.0, f64::INFINITY, 4.0],
            col_lower: &[0.0, 0.0],
            col_upper: &[10.0, 10.0],
            cost: &[-3.0, -2.0],
            offset: 0.0,
            minimize: true,
        };
        for mode in [
            LinearSystemType::Auto,
            LinearSystemType::AugmentedSystem,
            LinearSystemType::NormalEquations,
        ] {
            let mut settings = IPMSettings::default();
            settings.linear_system = mode;
            let res = BoxedIpmSolver::new(settings).solve(&input, None);
            assert_eq!(res.status, IPMStatus::Optimal, "mode={mode:?}");
            assert!(
                (res.primal_objective - (-13.0)).abs() < 1e-6,
                "mode={mode:?} obj={}",
                res.primal_objective
            );
            assert!(
                (res.x[0] - 3.0).abs() < 1e-5,
                "mode={mode:?} x0={}",
                res.x[0]
            );
            assert!(
                (res.x[1] - 2.0).abs() < 1e-5,
                "mode={mode:?} x1={}",
                res.x[1]
            );
        }
    }
}
