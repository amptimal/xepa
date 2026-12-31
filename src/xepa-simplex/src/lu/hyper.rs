//! Hyper-sparse FTRAN/BTRAN.
//!
//! When the right-hand side vector is very sparse (< 8% nonzeros),
//! standard dense triangular solves waste work processing zero entries.
//! Hyper-sparse solves only process rows/columns that have nonzero contributions,
//! achieving O(nnz_result) instead of O(m).
//!
//! The solver automatically detects density and falls back to the dense
//! path when the result is expected to be > 8% dense.
//!
//! Ordered bitmaps drive scatter solves. A depth-first traversal restricts
//! substitution to the dependencies of selected steepest-edge cross terms.

use super::SparseLU;
use crate::constants::SINGULAR_TOL;

// Dense right-hand sides saturate the cyclic masks too quickly.
const FORWARD_LIMIT: usize = 32;

impl super::FtEta {
    #[inline(always)]
    pub(super) fn apply_indexed(
        &self,
        x: &mut [f64],
        ws: &mut HyperWorkspace,
        support: &mut Vec<usize>,
    ) {
        let pivot = self.pivot_pos;
        if x[pivot] == 0.0 || self.new_diag.abs() < SINGULAR_TOL {
            return;
        }
        let value = x[pivot] / self.new_diag;
        for (&row, &a) in self.row_indices.iter().zip(&self.values) {
            x[row] -= a * value;
            if !ws.mark1[row] {
                ws.mark1[row] = true;
                support.push(row);
            }
        }
        x[pivot] = value;
    }
}

/// Threshold for switching from hyper-sparse to dense solve.
const HYPER_SPARSE_DENSITY_THRESHOLD: f64 = 0.08;

/// Sparse vector: tracks nonzero positions alongside a dense backing array.
pub struct SparseVec {
    /// Dense backing storage (length m).
    pub dense: Vec<f64>,
    /// Indices of nonzero entries.
    pub nonzeros: Vec<usize>,
    /// Marker array to avoid duplicate entries in nonzeros.
    marker: Vec<bool>,
}

impl SparseVec {
    /// Create a new sparse vector of dimension m.
    pub fn new(m: usize) -> Self {
        Self {
            dense: vec![0.0; m],
            nonzeros: Vec::with_capacity(m / 4),
            marker: vec![false; m],
        }
    }

    /// Clear the vector to zero.
    pub fn clear(&mut self) {
        for &i in &self.nonzeros {
            self.dense[i] = 0.0;
            self.marker[i] = false;
        }
        self.nonzeros.clear();
    }

    /// Set entry i to value v. If v is nonzero, track it.
    #[inline]
    pub fn set(&mut self, i: usize, v: f64) {
        self.dense[i] = v;
        if v != 0.0 && !self.marker[i] {
            self.marker[i] = true;
            self.nonzeros.push(i);
        }
    }

    /// Add value to entry i.
    #[inline]
    pub fn add(&mut self, i: usize, v: f64) {
        self.dense[i] += v;
        if !self.marker[i] {
            self.marker[i] = true;
            self.nonzeros.push(i);
        }
    }

    /// Current density (fraction of nonzeros).
    pub fn density(&self, m: usize) -> f64 {
        self.nonzeros.len() as f64 / m as f64
    }
}

impl SparseLU {
    /// Hyper-sparse FTRAN: solve Bx = b where b is sparse.
    ///
    /// If the RHS has few nonzeros, only processes affected rows during
    /// forward/backward substitution. Falls back to dense solve if
    /// density exceeds threshold.
    pub fn ftran_hyper(&self, b_indices: &[usize], b_values: &[f64], x: &mut [f64]) {
        let mut ws = HyperWorkspace::new(self.m);
        self.ftran_hyper_ws(b_indices, b_values, x, &mut ws);
    }

    /// Solve B^T x = b using the same indexed path as the reusable API.
    pub fn btran_hyper(&self, b_indices: &[usize], b_values: &[f64], x: &mut [f64]) {
        let mut ws = HyperWorkspace::new(self.m);
        self.btran_hyper_ws(b_indices, b_values, x, &mut ws);
    }
}

// Ordered set for triangular scatter solves. Edges go strictly forward
// in elimination order, so draining a row finalizes its value. A column
// touched by multiple predecessors enters the frontier only once.
#[derive(Clone)]
pub(super) struct Frontier {
    words: Vec<u64>,
    groups: Vec<u64>,
    first: usize,
    end: usize,
}
impl Frontier {
    pub(super) fn ensure_size(&mut self, m: usize) {
        if self.words.len() < m.div_ceil(64) {
            self.words.resize(m.div_ceil(64), 0);
            self.groups.resize(m.div_ceil(4096), 0);
        }
    }
    pub(super) fn new(m: usize) -> Self {
        Self {
            words: vec![0; m.div_ceil(64)],
            groups: vec![0; m.div_ceil(4096)],
            first: usize::MAX,
            end: 0,
        }
    }
    /// Discard the unconsumed part of a triangular reach on a dense switch.
    fn reset(&mut self) {
        if self.first < self.end {
            let stop = (self.end * 64).min(self.words.len());
            self.words[self.first * 64..stop].fill(0);
            self.groups[self.first..self.end].fill(0);
        }
        self.first = usize::MAX;
        self.end = 0;
    }

    #[inline(always)]
    pub(super) fn add(&mut self, i: usize) {
        let w = i >> 6;
        if self.words[w] == 0 {
            let g = w >> 6;
            self.groups[g] |= 1u64 << (w & 63);
            self.first = self.first.min(g);
            self.end = self.end.max(g + 1);
        }
        self.words[w] |= 1u64 << (i & 63);
    }
    #[inline(always)]
    pub(super) fn pop(&mut self) -> Option<usize> {
        while self.first < self.end {
            let g = self.groups[self.first];
            if g != 0 {
                let w = (self.first << 6) + g.trailing_zeros() as usize;
                let bits = self.words[w];
                self.words[w] = bits & (bits - 1);
                if self.words[w] == 0 {
                    self.groups[self.first] = g & (g - 1);
                }
                return Some((w << 6) + bits.trailing_zeros() as usize);
            }
            self.first += 1;
        }
        self.first = usize::MAX;
        self.end = 0;
        None
    }
}

/// Pre-allocated workspace for hyper-sparse FTRAN/BTRAN operations.
///
/// Avoids per-call memory allocation, which is critical for large problems
/// where each allocation of O(m) vectors costs significant time.
pub struct HyperWorkspace {
    indexed: Option<Box<super::forrest::Indexed>>,
    pending: Frontier,
    /// Dense work arrays (length >= m).
    work1: Vec<f64>,
    work2: Vec<f64>,
    /// Reusable DFS frames (vertex, next outgoing edge).
    stack: Vec<(usize, usize)>,
    /// Visited bits shared between disjoint triangular solves.
    pub(super) mark1: Vec<bool>,
    /// Topological order and nonzero tracking.
    idx1: Vec<usize>,
    idx2: Vec<usize>,
}

/// Gilbert-Peierls depth-first reach. Record vertices on exit so the
/// result is a topological order in reverse. Clear the visited bits on
/// both completion and early dense cutover, including unfinished frames.
fn postorder(
    roots: impl Iterator<Item = usize>,
    ptr: &[usize],
    adj: &[usize],
    limit: usize,
    seen: &mut [bool],
    stack: &mut Vec<(usize, usize)>,
    order: &mut Vec<usize>,
) -> bool {
    debug_assert!(stack.is_empty());
    order.clear();
    'roots: for root in roots {
        if seen[root] {
            continue;
        }
        seen[root] = true;
        stack.push((root, ptr[root]));
        while let Some((v, edge)) = stack.last_mut() {
            if *edge == ptr[*v + 1] {
                order.push(*v);
                stack.pop();
            } else {
                let next = adj[*edge];
                *edge += 1;
                if !seen[next] {
                    seen[next] = true;
                    stack.push((next, ptr[next]));
                }
            }
            if order.len() + stack.len() > limit {
                break 'roots;
            }
        }
    }
    let complete = stack.is_empty() && order.len() <= limit;
    for (v, _) in stack.drain(..) {
        seen[v] = false;
    }
    for &v in order.iter() {
        seen[v] = false;
    }
    complete
}

impl HyperWorkspace {
    fn forrest(&mut self) -> &mut super::forrest::Indexed {
        self.indexed
            .get_or_insert_with(|| Box::new(super::forrest::Indexed::new(self.work1.len())))
    }

    /// Create a new workspace for dimension m.
    pub fn new(m: usize) -> Self {
        Self {
            indexed: None,
            pending: Frontier::new(m),
            stack: Vec::with_capacity(m.min(256)),
            work1: vec![0.0; m],
            work2: vec![0.0; m],
            mark1: vec![false; m],
            idx1: Vec::with_capacity(m / 4),
            idx2: Vec::with_capacity(m / 4),
        }
    }

    /// Ensure workspace is large enough for dimension m.
    pub fn ensure_size(&mut self, m: usize) {
        if self.work1.len() < m {
            self.indexed = None;
            self.pending = Frontier::new(m);
            self.work1.resize(m, 0.0);
            self.work2.resize(m, 0.0);
            self.mark1.resize(m, false);
        }
    }
}

impl SparseLU {
    fn forward_l(&self, indices: &[usize], values: &[f64], ws: &mut HyperWorkspace) -> bool {
        let pending = &mut ws.pending;
        let work = &mut ws.work1;
        ws.idx1.clear();
        for (&i, &v) in indices.iter().zip(values) {
            let k = self.p_row_inv[i];
            work[k] = v;
            pending.add(k);
        }
        let limit = self.m * 8 / 100;
        while let Some(k) = pending.pop() {
            if ws.idx1.len() >= limit {
                pending.reset();
                #[cfg(target_os = "macos")]
                let split = self.dense_tail.as_ref().map_or(self.m, |t| t.first);
                #[cfg(not(target_os = "macos"))]
                let split = self.m;
                let end_sparse = if k <= split { split } else { self.m };
                for j in k..end_sparse {
                    let v = work[j];
                    if v != 0. {
                        for t in self.l_col_ptr[j]..self.l_col_ptr[j + 1] {
                            work[self.l_row_idx[t]] -= self.l_values[t] * v;
                        }
                    }
                }
                #[cfg(target_os = "macos")]
                if k <= split
                    && let Some(tail) = &self.dense_tail
                {
                    tail.solve(b'L', b'N', b'U', &mut work[tail.first..self.m]);
                }
                return false;
            }
            let y = work[k];
            // Preserve structural reach on exact cancellation. The U
            // density threshold also controls the order of the eta updates.
            if y == 0. {
                ws.idx1.push(k);
                for t in self.l_col_ptr[k]..self.l_col_ptr[k + 1] {
                    pending.add(self.l_row_idx[t]);
                }
                continue;
            }
            ws.idx1.push(k);
            for t in self.l_col_ptr[k]..self.l_col_ptr[k + 1] {
                let r = self.l_row_idx[t];
                if work[r] == 0. {
                    pending.add(r);
                }
                work[r] -= self.l_values[t] * y;
            }
        }
        true
    }

    /// Hyper-sparse BTRAN with pre-allocated workspace.
    ///
    /// Solve B^T x = b where b is given in sparse form (indices + values).
    /// Processes reachable entries in triangular order with a bitmap.
    /// Automatically falls back to dense when density exceeds threshold.
    ///
    /// FT updates are applied with tracked nonzero positions (O(ft_entries)
    /// instead of O(m) scan), making this efficient even with many FT updates.
    pub fn btran_hyper_ws(
        &self,
        b_indices: &[usize],
        b_values: &[f64],
        x: &mut [f64],
        ws: &mut HyperWorkspace,
    ) {
        self.btran_impl(b_indices, b_values, x, ws, true);
    }

    /// Record exact nonzeros in original row order. Reuse the final
    /// reachability set unless the solve fell back to dense substitution.
    #[cfg(test)]
    pub(crate) fn btran_indexed(
        &self,
        indices: &[usize],
        values: &[f64],
        x: &mut [f64],
        ws: &mut HyperWorkspace,
        support: &mut Vec<usize>,
    ) {
        x.fill(0.);
        support.clear();
        self.btran_indexed_clean(indices, values, x, ws, support);
    }

    /// The caller guarantees `x` only has nonzeros at
    /// indices listed in `support` (O(nnz) zeroing instead of O(m)).
    pub(crate) fn btran_indexed_clean(
        &self,
        indices: &[usize],
        values: &[f64],
        x: &mut [f64],
        ws: &mut HyperWorkspace,
        support: &mut Vec<usize>,
    ) {
        if let Some(ft) = &self.forrest
            && self.m != 0
            && indices.len() <= self.m / 10
        {
            ft.indexed(
                self,
                indices.iter().copied().zip(values.iter().copied()),
                ws.forrest(),
                x,
                support,
                true,
            );
            return;
        }
        for &i in support.iter() {
            x[i] = 0.0;
        }
        let sparse = self.btran_impl(indices, values, x, ws, false);
        support.clear();
        if sparse && ws.idx2.len() < self.m / 16 {
            support.extend(
                ws.idx2
                    .iter()
                    .map(|&k| self.p_row[k])
                    .filter(|&i| x[i] != 0.),
            );
            support.sort_unstable();
        } else {
            support.extend((0..self.m).filter(|&i| x[i] != 0.));
        }
    }

    /// Hyper-sparse FTRAN that maintains the nonzero index list `support` of `x`.
    /// Caller guarantees `x` only has nonzeros at indices listed in `support`.
    pub(crate) fn ftran_indexed(
        &self,
        b_indices: &[usize],
        b_values: &[f64],
        x: &mut [f64],
        ws: &mut HyperWorkspace,
        support: &mut Vec<usize>,
    ) {
        if let Some(ft) = &self.forrest
            && self.m != 0
            && b_indices.len() <= self.m / 10
        {
            ft.indexed(
                self,
                b_indices.iter().copied().zip(b_values.iter().copied()),
                ws.forrest(),
                x,
                support,
                false,
            );
            return;
        }
        let m = self.m;
        if m == 0 {
            support.clear();
            return;
        }
        for &i in support.iter() {
            x[i] = 0.0;
        }
        support.clear();

        if let Some(border) = &self.border
            && b_indices.len() as f64 / m as f64 <= HYPER_SPARSE_DENSITY_THRESHOLD
        {
            self.bordered_ftran_indexed(border, b_indices, b_values, x, ws, support);
            return;
        }
        if self.border.is_some()
            || self.forrest.is_some()
            || b_indices.len() as f64 / m as f64 > HYPER_SPARSE_DENSITY_THRESHOLD
        {
            ws.work1[..m].fill(0.0);
            for (&i, &v) in b_indices.iter().zip(b_values.iter()) {
                ws.work1[i] = v;
            }
            self.ftran(&ws.work1[..m], x);
            ws.work1[..m].fill(0.0);
            for (k, &v) in x.iter().enumerate() {
                if v != 0.0 {
                    support.push(k);
                }
            }
            return;
        }

        let sparse_l = self.forward_l(b_indices, b_values, ws);

        let back = |k: usize, w: &mut [f64]| {
            let mut val = w[k];
            for idx in self.u_row_ptr[k]..self.u_row_ptr[k + 1] {
                val -= self.u_values[idx] * w[self.u_col_idx[idx]];
            }
            let diag = self.u_diag[k];
            w[k] = if diag.abs() > SINGULAR_TOL {
                val / diag
            } else {
                0.
            };
        };

        // Pop rows in descending triangular order. Each predecessor
        // is scheduled once, after all its dependencies have been priced.
        // Keep structural reach even on cancellation so the dense switch
        // and resulting pivot support order match the full traversal.
        let limit = m * 8 / 100;
        let mut remaining = m;
        ws.idx2.clear();
        if sparse_l && ws.idx1.len() <= limit {
            for &k in &ws.idx1 {
                ws.pending.add(m - 1 - k);
            }
            while let Some(offset) = ws.pending.pop() {
                let k = m - 1 - offset;
                back(k, &mut ws.work1);
                ws.idx2.push(k);
                if ws.idx2.len() > limit {
                    ws.pending.reset();
                    remaining = k;
                    break;
                }
                for &i in &self.u_row_idx[self.u_col_ptr[k]..self.u_col_ptr[k + 1]] {
                    debug_assert!(i < k);
                    ws.pending.add(m - 1 - i);
                }
            }
        }

        if sparse_l && ws.idx1.len() <= limit && ws.idx2.len() <= limit {
            // Scatter in ascending factor order, as in the dense solve.
            for &k in ws.idx2.iter().rev() {
                let v = ws.work1[k];
                ws.work1[k] = 0.0;
                if v != 0.0 {
                    let orig = self.q_col[k];
                    x[orig] = v;
                    if !ws.mark1[orig] {
                        ws.mark1[orig] = true;
                        support.push(orig);
                    }
                }
            }
            // Limit dependency tracking to long sparse solves. Resume
            // the original contiguous loop when the support expands.
            if self.ft_etas.len() >= 512
                && support.len() < FORWARD_LIMIT
                && !self.eta_readers.is_empty()
            {
                self.forward_updates(x, ws, support);
            } else {
                for eta in &self.ft_etas {
                    eta.apply_indexed(x, ws, support);
                }
            }
            // Clean mark1 and drop any exact zeros
            for &orig in support.iter() {
                ws.mark1[orig] = false;
            }
            support.retain(|&orig| x[orig] != 0.0);
        } else {
            #[cfg(target_os = "macos")]
            let split = self.dense_tail.as_ref().map_or(m, |t| t.first);
            #[cfg(not(target_os = "macos"))]
            let split = m;
            let back_end = if remaining == m && split < m {
                #[cfg(target_os = "macos")]
                if let Some(tail) = &self.dense_tail {
                    tail.solve(b'U', b'N', b'N', &mut ws.work1[tail.first..m]);
                }
                split
            } else {
                remaining
            };
            for k in (0..back_end).rev() {
                back(k, &mut ws.work1);
            }
            for k in 0..m {
                x[self.q_col[k]] = ws.work1[k];
                ws.work1[k] = 0.0;
            }
            self.apply_ft_ftran(x);
            for (k, &v) in x.iter().enumerate() {
                if v != 0.0 {
                    support.push(k);
                }
            }
        }
    }

    // The transpose index covers every update pivot. A nonzero pivot
    // can introduce new support. Visit potential pivots chronologically
    // and switch to a linear scan once the support is too large.
    #[inline(never)]
    fn forward_updates(&self, x: &mut [f64], ws: &mut HyperWorkspace, support: &mut Vec<usize>) {
        let mut deps = self.eta_dependencies(support);
        let mut next = 0;
        while let Some(k) = deps.forward(next) {
            next = k + 1;
            let old = support.len();
            self.ft_etas[k].apply_indexed(x, ws, support);
            if support.len() >= FORWARD_LIMIT {
                for eta in &self.ft_etas[next..] {
                    eta.apply_indexed(x, ws, support);
                }
                break;
            }
            for &i in &support[old..] {
                deps.include(i);
            }
        }
    }

    fn eta_dependencies(&self, rhs: &[usize]) -> Dependencies<'_> {
        let mut deps = Dependencies {
            masks: [0; super::READER_WORDS],
            remaining: self.ft_etas.len(),
            index: &self.eta_readers,
            m: self.m,
        };
        if !deps.index.is_empty() {
            for &i in rhs {
                deps.include(i);
            }
        }
        deps
    }

    // True only if idx2 still describes the complete L^T reach.
    fn btran_impl(
        &self,
        b_indices: &[usize],
        b_values: &[f64],
        x: &mut [f64],
        ws: &mut HyperWorkspace,
        clear_x: bool,
    ) -> bool {
        let m = self.m;
        if m == 0 {
            return false;
        }

        // Quick density check on input
        if self.border.is_some()
            || self.forrest.is_some()
            || b_indices.len() as f64 / m as f64 > HYPER_SPARSE_DENSITY_THRESHOLD
            || self.lt_row_ptr.len() <= 1
        {
            // Dense fallback — use standard btran (has its own workspace)
            ws.work1[..m].fill(0.0);
            for (&i, &v) in b_indices.iter().zip(b_values.iter()) {
                ws.work1[i] = v;
            }
            self.btran(&ws.work1[..m], x);
            ws.work1[..m].fill(0.0);
            return false;
        }

        // === Hyper-sparse BTRAN ===
        // B^{-T} b = P^T L^{-T} U^{-T} Q^T (FT-modified b)

        // Step 0: Load RHS and apply FT updates, tracking nonzero positions.
        // FT BTRAN only modifies eta.pivot_pos, so we track those positions.
        ws.idx1.clear();
        for (&i, &v) in b_indices.iter().zip(b_values.iter()) {
            ws.work1[i] = v;
            ws.mark1[i] = true;
            ws.idx1.push(i);
        }

        if !self.ft_etas.is_empty() {
            // Visit only the reachable updates. A changed pivot can activate
            // older updates, including ones in earlier 64-entry blocks.
            let mut pending = self.eta_dependencies(b_indices);
            while let Some(k) = pending.pop() {
                let eta = &self.ft_etas[k];
                let pivot = eta.pivot_pos;
                if eta.new_diag.abs() < SINGULAR_TOL {
                    continue;
                }
                let mut sum = ws.work1[pivot];
                for (&row, &val) in eta.row_indices.iter().zip(eta.values.iter()) {
                    sum -= val * ws.work1[row];
                }
                ws.work1[pivot] = sum / eta.new_diag;
                if ws.work1[pivot] != 0. {
                    pending.include(pivot);
                }
                if !ws.mark1[pivot] {
                    ws.mark1[pivot] = true;
                    ws.idx1.push(pivot);
                }
            }
        }

        // Clean mark1
        for &i in &ws.idx1 {
            ws.mark1[i] = false;
        }

        // Filter to actual nonzeros (some tracked positions may have cancelled)
        ws.idx2.clear();
        for &i in &ws.idx1 {
            if ws.work1[i] != 0.0 {
                ws.idx2.push(i);
            }
        }

        // Density check after FT
        if ws.idx2.len() as f64 / m as f64 > HYPER_SPARSE_DENSITY_THRESHOLD {
            self.btran_base(&ws.work1[..m], x);
            ws.work1[..m].fill(0.0);
            return false;
        }

        // U^T scatter. Its off-diagonal entries have j > k.
        ws.idx1.clear();
        for &i in &ws.idx2 {
            let k = self.q_col_inv[i];
            ws.work2[k] = ws.work1[i];
            ws.work1[i] = 0.;
            ws.pending.add(k);
        }
        let limit = m * 8 / 100;
        let mut touched = 0;
        let mut dense = false;
        while let Some(k) = ws.pending.pop() {
            touched += 1;
            if touched > limit {
                ws.pending.reset();
                dense = true;
                #[cfg(target_os = "macos")]
                let split = self.dense_tail.as_ref().map_or(m, |t| t.first);
                #[cfg(not(target_os = "macos"))]
                let split = m;
                let end_sparse = if k <= split { split } else { m };
                for i in k..end_sparse {
                    if ws.work2[i] == 0. {
                        continue;
                    }
                    let d = self.u_diag[i];
                    if d.abs() < SINGULAR_TOL {
                        ws.work2[i] = 0.;
                        continue;
                    }
                    let y = ws.work2[i] / d;
                    ws.work2[i] = y;
                    for t in self.u_row_ptr[i]..self.u_row_ptr[i + 1] {
                        ws.work2[self.u_col_idx[t]] -= self.u_values[t] * y;
                    }
                }
                #[cfg(target_os = "macos")]
                if k <= split
                    && let Some(tail) = &self.dense_tail
                {
                    tail.solve(b'U', b'T', b'N', &mut ws.work2[tail.first..m]);
                }
                break;
            }
            let d = self.u_diag[k];
            if d.abs() < SINGULAR_TOL {
                ws.work2[k] = 0.;
                continue;
            }
            let y = ws.work2[k] / d;
            if y == 0. {
                ws.work2[k] = 0.;
                continue;
            }
            ws.work2[k] = y;
            ws.idx1.push(k);
            for t in self.u_row_ptr[k]..self.u_row_ptr[k + 1] {
                let j = self.u_col_idx[t];
                if ws.work2[j] == 0. {
                    ws.pending.add(j);
                }
                ws.work2[j] -= self.u_values[t] * y;
            }
        }

        // L^T gather. The suffix already processed in sparse order is
        // final. Continue at the first unvisited row on a dense switch.
        let mut remaining = m;
        if !dense {
            ws.idx2.clear();
            for &k in &ws.idx1 {
                ws.pending.add(m - 1 - k);
            }
            touched = 0;
            while let Some(pos) = ws.pending.pop() {
                let k = m - 1 - pos;
                touched += 1;
                if touched > limit {
                    ws.pending.reset();
                    remaining = k + 1;
                    dense = true;
                    break;
                }
                let mut z = ws.work2[k];
                for t in self.l_col_ptr[k]..self.l_col_ptr[k + 1] {
                    z -= self.l_values[t] * ws.work2[self.l_row_idx[t]];
                }
                ws.work2[k] = z;
                if z != 0. {
                    ws.idx2.push(k);
                    for &j in &self.lt_col_idx[self.lt_row_ptr[k]..self.lt_row_ptr[k + 1]] {
                        ws.pending.add(m - 1 - j);
                    }
                }
            }
        }
        if dense {
            #[cfg(target_os = "macos")]
            let split = self.dense_tail.as_ref().map_or(m, |t| t.first);
            #[cfg(not(target_os = "macos"))]
            let split = m;
            let lt_end = if remaining == m && split < m {
                #[cfg(target_os = "macos")]
                if let Some(tail) = &self.dense_tail {
                    tail.solve(b'L', b'T', b'U', &mut ws.work2[tail.first..m]);
                }
                split
            } else {
                remaining
            };
            for k in (0..lt_end).rev() {
                let mut z = ws.work2[k];
                for t in self.l_col_ptr[k]..self.l_col_ptr[k + 1] {
                    z -= self.l_values[t] * ws.work2[self.l_row_idx[t]];
                }
                ws.work2[k] = z;
            }
            for (k, &i) in self.p_row.iter().enumerate() {
                x[i] = std::mem::take(&mut ws.work2[k]);
            }
            false
        } else {
            // Step 6: P^T permutation (sparse — only iterate reachable set)
            if clear_x {
                x.fill(0.0);
            }
            for &k in &ws.idx2 {
                if ws.work2[k] != 0.0 {
                    x[self.p_row[k]] = ws.work2[k];
                }
                ws.work2[k] = 0.0;
            }
            // Also clean U^T positions not in L^T reachable
            for &k in &ws.idx1 {
                ws.work2[k] = 0.0;
            }
            true
        }
    }

    /// Hyper-sparse FTRAN with pre-allocated workspace.
    ///
    /// Solve Bx = b where b is given in sparse form (indices + values).
    /// Use forward and reverse reachability for L and U, switching
    /// to dense iteration when the reachable set becomes large.
    pub fn ftran_hyper_ws(
        &self,
        b_indices: &[usize],
        b_values: &[f64],
        x: &mut [f64],
        ws: &mut HyperWorkspace,
    ) {
        self.ftran_selected(b_indices, b_values, x, ws, &[]);
    }

    /// Empty selection requests the entire solution. Otherwise only the
    /// requested original-space positions of x may be read by the caller.
    pub(crate) fn ftran_selected(
        &self,
        b_indices: &[usize],
        b_values: &[f64],
        x: &mut [f64],
        ws: &mut HyperWorkspace,
        selected: &[usize],
    ) {
        let m = self.m;
        if m == 0 {
            return;
        }

        if let Some(ft) = &self.forrest
            && b_indices.len() <= m / 10
        {
            // The caller consumes only selected entries, but a sparse FT
            // solve can also produce the other reachable entries cheaply.
            let mut support = std::mem::take(&mut ws.idx2);
            support.clear();
            x.fill(0.);
            ft.indexed(
                self,
                b_indices.iter().copied().zip(b_values.iter().copied()),
                ws.forrest(),
                x,
                &mut support,
                false,
            );
            support.clear();
            ws.idx2 = support;
            return;
        }
        if self.border.is_some()
            || self.forrest.is_some()
            || b_indices.len() as f64 / m as f64 > HYPER_SPARSE_DENSITY_THRESHOLD
        {
            // Dense fallback
            ws.work1[..m].fill(0.0);
            for (&i, &v) in b_indices.iter().zip(b_values.iter()) {
                ws.work1[i] = v;
            }
            self.ftran(&ws.work1[..m], x);
            ws.work1[..m].fill(0.0);
            return;
        }

        let sparse_l = self.forward_l(b_indices, b_values, ws);

        // Reverse reachability gives exactly the U rows that may become
        // nonzero. Keep CSR arithmetic order and switch to dense on fill.
        let limit = m * 8 / 100;
        let selective = m >= 1024 && !selected.is_empty() && selected.len() <= 32;
        let reach_limit = if selective { 64 } else { limit };
        let mut sparse = sparse_l
            && ws.idx1.len() <= reach_limit
            && postorder(
                ws.idx1.iter().copied(),
                &self.u_col_ptr,
                &self.u_row_idx,
                reach_limit,
                &mut ws.mark1,
                &mut ws.stack,
                &mut ws.idx2,
            );
        let back = |k: usize, w: &mut [f64]| {
            let mut val = w[k];
            for idx in self.u_row_ptr[k]..self.u_row_ptr[k + 1] {
                val -= self.u_values[idx] * w[self.u_col_idx[idx]];
            }
            let diag = self.u_diag[k];
            w[k] = if diag.abs() > SINGULAR_TOL {
                val / diag
            } else {
                0.
            };
        };
        if sparse_l && selective && !sparse {
            // One high-degree column can make a sparse RHS reach almost
            // every row of U. Walk the opposite direction from the desired
            // outputs. Each eta reads its pivot and updates other entries
            // independently, so including every eta pivot is sufficient.
            let outputs = selected
                .iter()
                .copied()
                .chain(self.ft_etas.iter().map(|eta| eta.pivot_pos))
                .map(|j| self.q_col_inv[j]);
            sparse = postorder(
                outputs,
                &self.u_row_ptr,
                &self.u_col_idx,
                limit,
                &mut ws.mark1,
                &mut ws.stack,
                &mut ws.idx2,
            );
            // The row graph reverses every dependency of the column graph.
            if sparse {
                ws.idx2.reverse();
            }
        }
        if sparse {
            for &k in ws.idx2.iter().rev() {
                back(k, &mut ws.work1)
            }
            if selective {
                // Every update reads its pivot, even when the sparse
                // triangular solve produced a structural zero there.
                for &i in selected {
                    x[i] = 0.;
                }
                for eta in &self.ft_etas {
                    x[eta.pivot_pos] = 0.;
                }
            } else {
                x.fill(0.);
            }
            for &k in &ws.idx2 {
                x[self.q_col[k]] = ws.work1[k];
                ws.work1[k] = 0.;
            }
            if selective {
                // L may have written entries outside the U dependency set.
                for &k in &ws.idx1 {
                    ws.work1[k] = 0.;
                }
            }
        } else {
            for k in (0..m).rev() {
                back(k, &mut ws.work1)
            }
            for k in 0..m {
                x[self.q_col[k]] = ws.work1[k];
            }
            ws.work1[..m].fill(0.);
        }

        // Step 6: Apply FT updates (in original space)
        self.apply_ft_ftran(x);
    }
}

/// Reverse walk over a chain of product-form updates. A column update
/// changes its pivot and its stored rows, all as a function of the pivot.
/// Earlier updates become reachable only when they read a nonzero pivot.
struct Dependencies<'a> {
    masks: [u64; super::READER_WORDS],
    remaining: usize,
    index: &'a [u64],
    m: usize,
}

impl Dependencies<'_> {
    #[inline]
    fn include(&mut self, row: usize) {
        if self.index.is_empty() {
            return;
        }
        for (mask, block) in self.masks.iter_mut().zip(self.index.chunks_exact(self.m)) {
            *mask |= block[row];
        }
    }

    /// First possible reader at or after start. Unlike pop(), keep all
    /// masks intact: the same bit can stand for a later update as well.
    #[inline]
    fn forward(&self, start: usize) -> Option<usize> {
        let mut block = start / 64;
        let mut word = self.masks[block % super::READER_WORDS] & (u64::MAX << (start % 64));
        // One full period after the partial first word covers all aliases.
        for _ in 0..=super::READER_WORDS {
            if word != 0 {
                let k = block * 64 + word.trailing_zeros() as usize;
                return (k < self.remaining).then_some(k);
            }
            block += 1;
            if block * 64 >= self.remaining {
                return None;
            }
            word = self.masks[block % super::READER_WORDS];
        }
        None
    }

    #[inline]
    fn pop(&mut self) -> Option<usize> {
        if self.index.is_empty() {
            self.remaining = self.remaining.checked_sub(1)?;
            return Some(self.remaining);
        }
        while self.remaining != 0 {
            let k = self.remaining - 1;
            let word = self.masks[(k / 64) % super::READER_WORDS] & (u64::MAX >> (63 - k % 64));
            self.remaining = k / 64 * 64;
            if word != 0 {
                self.remaining += 63 - word.leading_zeros() as usize;
                return Some(self.remaining);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::markowitz;

    #[test]
    fn frontier_reuses_words_across_groups() {
        let mut rows = super::Frontier::new(8194);
        for round in 0..5 {
            for k in [8193, 4096, 63, 64, 63, round, 8192, 4095, 0] {
                rows.add(k);
            }
            let mut expected = vec![0, round, 63, 64, 4095, 4096, 8192, 8193];
            expected.dedup();
            assert_eq!(
                std::iter::from_fn(|| rows.pop()).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn scattered_updates_match_full_solves_across_word_boundaries() {
        let m = 4177;
        let (mut ptr, mut rows, mut vals) = (vec![0], vec![], vec![]);
        for j in 0..m {
            rows.push(j);
            vals.push(4.);
            if j % 9 != 0 {
                rows.push(j - 1);
                vals.push(1.);
            }
            if j % 9 != 8 && j + 1 < m {
                rows.push(j + 1);
                vals.push(-1.);
            }
            ptr.push(rows.len());
        }
        let mut lu = markowitz::factorize(m, &ptr, &rows, &vals, 0.1).unwrap();
        let mut ws = super::HyperWorkspace::new(5);
        ws.ensure_size(m);
        let mut x = vec![0.; m];
        let mut support = vec![];
        let mut dense = vec![0.; m];
        let mut rng = 427123_u64;
        for rep in 0..70 {
            let mut draw = || {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                (rng >> 32) as usize % m
            };
            let mut eta = vec![0.; m];
            let pivot = draw();
            eta[draw()] = -0.25;
            eta[draw()] = 1.;
            eta[pivot] = 1.5;
            assert!(lu.update(&eta, pivot));
            let idx: Vec<_> = (0..[0, 1, 3, 200, 650][rep % 5])
                .map(|k| (pivot + k * 31) % m)
                .collect();
            let val: Vec<_> = idx.iter().map(|&j| (j % 7) as f64 - 3.).collect();
            let mut b = vec![0.; m];
            for (&i, &v) in idx.iter().zip(&val) {
                b[i] = v;
            }
            lu.ftran(&b, &mut dense);
            lu.ftran_indexed(&idx, &val, &mut x, &mut ws, &mut support);
            assert!(x.iter().zip(&dense).all(|(v, w)| (v - w).abs() < 1e-11));
            lu.btran(&b, &mut dense);
            lu.btran_indexed_clean(&idx, &val, &mut x, &mut ws, &mut support);
            assert!(x.iter().zip(&dense).all(|(v, w)| (v - w).abs() < 1e-11));
        }
    }

    #[test]
    fn selected_cross_terms_match_full_solve_with_eta_updates() {
        // The last column reaches all U rows, while only a few outputs
        // and the intermediate eta pivots are actually needed.
        let m = 1024;
        let mut ptr: Vec<_> = (0..m).collect();
        let mut rows: Vec<_> = (0..m - 1).collect();
        let mut values = vec![1.; m - 1];
        rows.extend(0..m);
        values.extend((0..m).map(|k| (k % 7 + 1) as f64));
        ptr.push(rows.len());
        let mut lu = markowitz::factorize(m, &ptr, &rows, &values, 0.1).unwrap();
        let mut ws = super::HyperWorkspace::new(m);
        let mut expected = vec![0.; m];
        let mut actual = vec![f64::NAN; m];
        for iter in 0..150 {
            let mut eta = vec![0.; m];
            eta[iter] = 2.;
            eta[iter + 1] = 0.25;
            eta[m - 2] = -0.125;
            assert!(lu.update(&eta, iter));
            let selected = [iter + 1, m - 2];
            for indices in [vec![m - 1, 401], vec![327], vec![], (0..128).collect()] {
                let vals = vec![1.; indices.len()];
                lu.ftran_hyper_ws(&indices, &vals, &mut expected, &mut ws);
                lu.ftran_selected(&indices, &vals, &mut actual, &mut ws, &selected);
                for i in selected {
                    assert_eq!(actual[i], expected[i]);
                }
                assert!(ws.work1.iter().all(|&x| x == 0.));
                assert!(ws.mark1.iter().all(|&v| !v));
            }
        }
    }

    #[test]
    fn test_hyper_ftran_matches_dense() {
        // Use a sparse matrix and verify hyper-sparse gives same result as dense
        let m = 5;
        // 5x5 diagonal-dominant sparse matrix
        let col_ptrs = vec![0, 2, 4, 6, 8, 10];
        let row_indices = vec![0, 1, 0, 1, 2, 3, 2, 3, 3, 4];
        let values = vec![5.0, 1.0, 1.0, 5.0, 5.0, 1.0, 1.0, 5.0, 1.0, 5.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1).expect("factorize");

        // Sparse RHS: only entry at row 2
        let b_dense = vec![0.0, 0.0, 7.0, 0.0, 0.0];
        let b_indices = vec![2];
        let b_values = vec![7.0];

        let mut x_dense = vec![0.0; m];
        lu.ftran(&b_dense, &mut x_dense);

        let mut x_hyper = vec![0.0; m];
        lu.ftran_hyper(&b_indices, &b_values, &mut x_hyper);

        for i in 0..m {
            assert!(
                (x_dense[i] - x_hyper[i]).abs() < 1e-10,
                "Mismatch at {i}: dense={}, hyper={}",
                x_dense[i],
                x_hyper[i]
            );
        }
    }

    #[test]
    fn test_hyper_btran_matches_dense() {
        // Verify hyper-sparse BTRAN gives same result as dense BTRAN
        let m = 5;
        let col_ptrs = vec![0, 2, 4, 6, 8, 10];
        let row_indices = vec![0, 1, 0, 1, 2, 3, 2, 3, 3, 4];
        let values = vec![5.0, 1.0, 1.0, 5.0, 5.0, 1.0, 1.0, 5.0, 1.0, 5.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1).expect("factorize");

        // Sparse RHS: only entry at row 3
        let b_dense = vec![0.0, 0.0, 0.0, 4.0, 0.0];
        let b_indices = vec![3];
        let b_values = vec![4.0];

        let mut x_dense = vec![0.0; m];
        lu.btran(&b_dense, &mut x_dense);

        let mut x_hyper = vec![0.0; m];
        lu.btran_hyper(&b_indices, &b_values, &mut x_hyper);

        for i in 0..m {
            assert!(
                (x_dense[i] - x_hyper[i]).abs() < 1e-10,
                "BTRAN mismatch at {i}: dense={}, hyper={}",
                x_dense[i],
                x_hyper[i]
            );
        }
    }

    #[test]
    fn test_hyper_btran_nonsymmetric() {
        // Non-symmetric matrix: BTRAN should differ from FTRAN
        let m = 3;
        let col_ptrs = vec![0, 2, 5, 7];
        let row_indices = vec![0, 1, 0, 1, 2, 1, 2];
        let values = vec![2.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1).expect("factorize");

        let b_dense = vec![1.0, 0.0, 0.0];
        let b_indices = vec![0];
        let b_values = vec![1.0];

        let mut x_dense = vec![0.0; m];
        lu.btran(&b_dense, &mut x_dense);

        let mut x_hyper = vec![0.0; m];
        lu.btran_hyper(&b_indices, &b_values, &mut x_hyper);

        for i in 0..m {
            assert!(
                (x_dense[i] - x_hyper[i]).abs() < 1e-10,
                "BTRAN nonsym mismatch at {i}: dense={}, hyper={}",
                x_dense[i],
                x_hyper[i]
            );
        }
    }

    #[test]
    fn test_ftran_hyper_ws_matches_dense() {
        use super::HyperWorkspace;
        let m = 5;
        let col_ptrs = vec![0, 2, 4, 6, 8, 10];
        let row_indices = vec![0, 1, 0, 1, 2, 3, 2, 3, 3, 4];
        let values = vec![5.0, 1.0, 1.0, 5.0, 5.0, 1.0, 1.0, 5.0, 1.0, 5.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1).expect("factorize");
        let mut ws = HyperWorkspace::new(m);

        let b_dense = vec![0.0, 0.0, 7.0, 0.0, 0.0];
        let b_indices = vec![2];
        let b_values = vec![7.0];

        let mut x_dense = vec![0.0; m];
        lu.ftran(&b_dense, &mut x_dense);

        let mut x_hyper = vec![0.0; m];
        lu.ftran_hyper_ws(&b_indices, &b_values, &mut x_hyper, &mut ws);

        for i in 0..m {
            assert!(
                (x_dense[i] - x_hyper[i]).abs() < 1e-10,
                "FTRAN WS mismatch at {i}: dense={}, hyper={}",
                x_dense[i],
                x_hyper[i]
            );
        }

        // Verify workspace is clean (call again with different RHS)
        let b_indices2 = vec![0, 4];
        let b_values2 = vec![3.0, -2.0];
        let b_dense2 = vec![3.0, 0.0, 0.0, 0.0, -2.0];

        let mut x_dense2 = vec![0.0; m];
        lu.ftran(&b_dense2, &mut x_dense2);

        let mut x_hyper2 = vec![0.0; m];
        lu.ftran_hyper_ws(&b_indices2, &b_values2, &mut x_hyper2, &mut ws);

        for i in 0..m {
            assert!(
                (x_dense2[i] - x_hyper2[i]).abs() < 1e-10,
                "FTRAN WS reuse mismatch at {i}: dense={}, hyper={}",
                x_dense2[i],
                x_hyper2[i]
            );
        }
    }

    #[test]
    fn test_btran_hyper_ws_matches_dense() {
        use super::HyperWorkspace;
        let m = 5;
        let col_ptrs = vec![0, 2, 4, 6, 8, 10];
        let row_indices = vec![0, 1, 0, 1, 2, 3, 2, 3, 3, 4];
        let values = vec![5.0, 1.0, 1.0, 5.0, 5.0, 1.0, 1.0, 5.0, 1.0, 5.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1).expect("factorize");
        let mut ws = HyperWorkspace::new(m);

        // Test with unit vector (matches simplex pivot row computation)
        let b_dense = vec![0.0, 0.0, 0.0, 1.0, 0.0];
        let b_indices = vec![3];
        let b_values = vec![1.0];

        let mut x_dense = vec![0.0; m];
        lu.btran(&b_dense, &mut x_dense);

        let mut x_hyper = vec![0.0; m];
        lu.btran_hyper_ws(&b_indices, &b_values, &mut x_hyper, &mut ws);

        for i in 0..m {
            assert!(
                (x_dense[i] - x_hyper[i]).abs() < 1e-10,
                "BTRAN WS mismatch at {i}: dense={}, hyper={}",
                x_dense[i],
                x_hyper[i]
            );
        }

        // Verify workspace is clean (call again)
        let b_indices2 = vec![0];
        let b_values2 = vec![5.0];
        let b_dense2 = vec![5.0, 0.0, 0.0, 0.0, 0.0];

        let mut x_dense2 = vec![0.0; m];
        lu.btran(&b_dense2, &mut x_dense2);

        let mut x_hyper2 = vec![0.0; m];
        lu.btran_hyper_ws(&b_indices2, &b_values2, &mut x_hyper2, &mut ws);

        for i in 0..m {
            assert!(
                (x_dense2[i] - x_hyper2[i]).abs() < 1e-10,
                "BTRAN WS reuse mismatch at {i}: dense={}, hyper={}",
                x_dense2[i],
                x_hyper2[i]
            );
        }
    }

    #[test]
    fn test_btran_hyper_ws_nonsymmetric() {
        use super::HyperWorkspace;
        let m = 3;
        let col_ptrs = vec![0, 2, 5, 7];
        let row_indices = vec![0, 1, 0, 1, 2, 1, 2];
        let values = vec![2.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1).expect("factorize");
        let mut ws = HyperWorkspace::new(m);

        let b_dense = vec![1.0, 0.0, 0.0];
        let b_indices = vec![0];
        let b_values = vec![1.0];

        let mut x_dense = vec![0.0; m];
        lu.btran(&b_dense, &mut x_dense);

        let mut x_hyper = vec![0.0; m];
        lu.btran_hyper_ws(&b_indices, &b_values, &mut x_hyper, &mut ws);

        for i in 0..m {
            assert!(
                (x_dense[i] - x_hyper[i]).abs() < 1e-10,
                "BTRAN WS nonsym mismatch at {i}: dense={}, hyper={}",
                x_dense[i],
                x_hyper[i]
            );
        }
    }

    #[test]
    fn partially_solved_upper_chain_switches_once_and_clears_the_frontier() {
        let m = 8195;
        let mut lu = markowitz::factorize(
            m,
            &(0..=m).collect::<Vec<_>>(),
            &(0..m).collect::<Vec<_>>(),
            &vec![1.; m],
            0.1,
        )
        .unwrap();
        // In factor order the last entry reaches every prior row,
        // and off-diagonal terms survive even across group boundaries.
        let base = std::sync::Arc::get_mut(&mut lu.base).unwrap();
        base.u_row_ptr = (0..=m).map(|i| i.min(m - 1)).collect();
        base.u_col_idx = (1..m).collect();
        base.u_values = vec![-1.; m - 1];
        base.u_col_ptr = (0..=m).map(|j| j.saturating_sub(1)).collect();
        base.u_row_idx = (0..m - 1).collect();
        base.u_diag.fill(1.);
        let mut ws = super::HyperWorkspace::new(m);
        let mut support = Vec::new();
        let mut x = vec![0.; m];
        for k in [m - 1, 63, m / 8 - 1, m / 8, 4096, 0, m - 2, 64] {
            let i = lu.p_row[k];
            lu.ftran_indexed(&[i], &[2.], &mut x, &mut ws, &mut support);
            assert_eq!(support.len(), k + 1);
            for (j, &q) in lu.q_col.iter().enumerate() {
                assert_eq!(x[q], if j <= k { 2. } else { 0. });
            }
            assert!(ws.pending.pop().is_none());
            assert!(ws.work1.iter().all(|&v| v == 0.));
        }
    }

    #[test]
    fn sparse_reach_and_dense_fallback_share_workspace() {
        let m = 256;
        let (mut ptr, mut rows, mut values) = (vec![0], vec![], vec![]);
        for j in 0..m {
            for i in (j / 8 * 8)..(j / 8 * 8 + 8) {
                rows.push(i);
                values.push(if i == j {
                    16.
                } else {
                    ((i + 3 * j) % 5) as f64 - 1.5
                });
            }
            ptr.push(rows.len());
        }
        let lu = markowitz::factorize(m, &ptr, &rows, &values, 0.1).unwrap();
        let mut ws = super::HyperWorkspace::new(m);
        let mut result = vec![f64::NAN; m];
        for seed in 0..m {
            for n in [1, 4, 32, 0, 2] {
                let idx: Vec<_> = (0..n).map(|k| (seed + k * 17) % m).collect();
                let vals: Vec<_> = (0..n).map(|k| k as f64 - 2.5).collect();
                let mut b = vec![0.; m];
                for (&i, &v) in idx.iter().zip(&vals) {
                    b[i] = v;
                }
                let mut expected = vec![0.; m];
                let mut support = vec![usize::MAX];
                lu.btran(&b, &mut expected);
                lu.btran_indexed(&idx, &vals, &mut result, &mut ws, &mut support);
                assert_eq!(
                    support,
                    (0..m).filter(|&i| result[i] != 0.).collect::<Vec<_>>()
                );
                for (&x, &y) in result.iter().zip(&expected) {
                    assert!((x - y).abs() < 1e-12);
                }
                lu.ftran(&b, &mut expected);
                lu.ftran_hyper_ws(&idx, &vals, &mut result, &mut ws);
                for (&x, &y) in result.iter().zip(&expected) {
                    assert!((x - y).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn forward_support_crosses_mask_periods_and_dense_switches() {
        let m = 4096;
        let mut lu = markowitz::factorize(
            m,
            &(0..=m).collect::<Vec<_>>(),
            &(0..m).collect::<Vec<_>>(),
            &vec![1.; m],
            0.1,
        )
        .unwrap();
        let mut ws = super::HyperWorkspace::new(m);
        let mut actual = vec![0.; m];
        let mut expected = actual.clone();
        let mut eta = actual.clone();
        let mut support = vec![];
        for k in 0..8192 {
            let pivot = (k * 13) % m;
            let dest = ((k + 1) * 13) % m;
            eta[pivot] = 1.;
            eta[dest] = if k % 43 == 0 { 0. } else { -0.5 };
            assert!(lu.update_positions(&eta, pivot, [dest].into_iter()));
            eta[pivot] = 0.;
            eta[dest] = 0.;
            if [127, 191, 255, 256, 511, 512, 1024, 4096, 8191].contains(&k) {
                for i in [0, 13 * 39, 13 * 40, 13 * 41, 13 * 42, pivot, dest, 3999] {
                    eta[i] = 1.;
                    lu.ftran(&eta, &mut expected);
                    lu.ftran_indexed(&[i], &[1.], &mut actual, &mut ws, &mut support);
                    assert_eq!(actual, expected, "update {k} origin {i}");
                    eta[i] = 0.;
                }
            }
        }
    }

    #[test]
    fn transpose_support_mask_tracks_chains_collisions_and_reset() {
        let m = 1280;
        let mut lu = markowitz::factorize(
            m,
            &(0..=m).collect::<Vec<_>>(),
            &(0..m).collect::<Vec<_>>(),
            &vec![1.; m],
            0.1,
        )
        .unwrap();
        let mut ws = super::HyperWorkspace::new(m);
        let mut actual = vec![0.; m];
        let mut expected = actual.clone();
        let mut support = vec![];
        for k in 0..1088 {
            let mut eta = vec![0.; m];
            eta[k] = 1.25;
            eta[k + 1] = 0.75;
            for j in 0..15 {
                eta[300 + (j * 41 + k) % 900] = 0.0125;
            }
            assert!(lu.update(&eta, k));
            if k % 11 == 0
                || matches!(
                    k,
                    63 | 64
                        | 127
                        | 128
                        | 191
                        | 192
                        | 255
                        | 256
                        | 271
                        | 511
                        | 512
                        | 1023
                        | 1024
                        | 1087
                )
            {
                for row in [k + 1, k, 777, 1209] {
                    let mut rhs = vec![0.; m];
                    rhs[row] = 1.;
                    lu.btran(&rhs, &mut expected);
                    lu.btran_indexed_clean(&[row], &[1.], &mut actual, &mut ws, &mut support);
                    assert_eq!(actual, expected);
                }
            }
        }
        assert_eq!(lu.eta_readers.len(), super::super::READER_WORDS * m);
        assert!(!lu.eta_dependencies(&[1209]).index.is_empty());
        assert_eq!(lu.eta_dependencies(&[1209]).pop(), None);
        lu.reset_updates();
        assert!(lu.eta_readers.is_empty());
        lu.btran_indexed_clean(&[82], &[1.], &mut actual, &mut ws, &mut support);
        assert_eq!(support, [82]);
        assert_eq!(actual[82], 1.);
    }
}

#[test]
fn interrupted_depth_first_reach_reuses_every_frame_and_marker() {
    let n = 30_000;
    let mut ptr: Vec<_> = (0..n).collect();
    ptr.push(n - 1);
    let adj: Vec<_> = (1..n).collect();
    let mut seen = vec![false; n];
    let mut stack = Vec::new();
    let mut order = Vec::new();
    for cap in [0, 8, n - 1, n] {
        assert_eq!(
            postorder(
                [0, 1, 0].into_iter(),
                &ptr,
                &adj,
                cap,
                &mut seen,
                &mut stack,
                &mut order
            ),
            cap == n
        );
        assert!(stack.is_empty());
        assert!(!seen.iter().any(|&x| x));
    }
    assert!(order.into_iter().eq((0..n).rev()));
}

#[test]
fn partial_triangular_sweeps_cross_density_limit_and_reuse_workspace() {
    use super::markowitz::factorize;
    let m = 4097;
    let mut lu = factorize(
        m,
        &(0..=m).collect::<Vec<_>>(),
        &(0..m).collect::<Vec<_>>(),
        &vec![1.; m],
        0.1,
    )
    .unwrap();
    let base = std::sync::Arc::get_mut(&mut lu.base).unwrap();
    base.l_col_ptr = (0..=m).map(|i| i.min(m - 1)).collect();
    base.l_row_idx = (1..m).collect();
    base.l_values = vec![-1.; m - 1];
    base.lt_row_ptr = (0..=m).map(|i| i.saturating_sub(1)).collect();
    base.lt_col_idx = (0..m - 1).collect();
    let mut ws = HyperWorkspace::new(m);
    let mut x = vec![0.; m];
    let mut rhs = vec![0.; m];
    let mut expected = vec![0.; m];
    let mut support = vec![];
    let cap = m * 8 / 100;
    for pass in 0..2 {
        if pass == 1 {
            let base = std::sync::Arc::get_mut(&mut lu.base).unwrap();
            base.u_row_ptr = base.l_col_ptr.clone();
            base.u_col_idx = base.l_row_idx.clone();
            base.u_values = vec![0.5; m - 1];
            base.u_col_ptr = base.lt_row_ptr.clone();
            base.u_row_idx = base.lt_col_idx.clone();
        }
        for k in [cap - 1, cap, cap + 1, 0, m - 1, m - cap, m - cap - 1, 17] {
            let i = lu.p_row[k];
            rhs[i] = 2.;
            lu.ftran(&rhs, &mut expected);
            lu.ftran_indexed(&[i], &[2.], &mut x, &mut ws, &mut support);
            assert_eq!(x, expected);
            rhs[i] = 0.;
            let i = lu.q_col[k];
            rhs[i] = 2.;
            lu.btran(&rhs, &mut expected);
            lu.btran_indexed_clean(&[i], &[2.], &mut x, &mut ws, &mut support);
            assert_eq!(x, expected);
            rhs[i] = 0.;
            assert_eq!(ws.pending.pop(), None);
        }
    }
    assert!(lu.lt_values.get().is_none());
    assert_eq!(lu.transpose_values(), vec![-1.; m - 1]);
}
