//! Markowitz sparse LU factorization with threshold pivoting.
//!
//! Implements PAQ = LU where P and Q are chosen to minimize fill-in
//! using the Markowitz criterion: choose pivot (i,j) that minimizes
//! (r_i - 1) * (c_j - 1), subject to |a_ij| >= threshold * max_in_column.
//!
//! Performance-critical data structures:
//! - Count-link lists: O(1) access to columns/rows by nonzero count
//! - Row-position marker: O(1) fill-in detection during elimination
//! - Row links: O(row_count) pivot row extraction
//! - History-driven refactorization: replay pivot sequence to skip Markowitz search

use super::{
    SparseLU,
    arena::{Arena, Factor},
};
use crate::constants::SINGULAR_TOL;

use std::time::Instant;

// A pivot loop may run for longer than the entire remaining LP budget.
// All synchronous repair, refactor and retry paths share the same cutoff.
thread_local! {
    static DEADLINE: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn with_deadline<T>(end: Option<Instant>, solve: impl FnOnce() -> T) -> T {
    struct Restore(Option<Instant>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DEADLINE.set(self.0);
        }
    }
    let previous = DEADLINE.get();
    let _guard = Restore(previous);
    DEADLINE.set(previous.into_iter().chain(end).min());
    solve()
}

fn interrupted() -> bool {
    xepa_core::execution::cancelled() || DEADLINE.get().is_some_and(|end| Instant::now() >= end)
}

#[test]
fn expired_factorization_stops_and_restores_outer_clock() {
    let factor = || factorize_or_repair(2, &[0, 1, 2], &[0, 1], &[1., 1.], 0.1);
    with_deadline(Some(Instant::now()), || {
        assert!(factor().is_none());
        assert!(with_deadline(None, factor).is_none());
    });
    assert!(factor().is_some());
}

/// Maximum number of candidate columns to examine during pivot search.
/// After this many, accept the best pivot found so far.
const MAX_SEARCH_COLS: usize = 8;

// ---------------------------------------------------------------------------
// MarkowitzKernel: shared working state for all factorize variants
// ---------------------------------------------------------------------------

/// Internal working state for Markowitz factorization.
///
/// Holds the active submatrix, count-link lists, and marker arrays.
/// Both `factorize()` and `factorize_or_repair()` create a kernel,
/// run the elimination loop, and call `build_lu()` to produce the result.
struct MarkowitzKernel {
    m: usize,
    threshold: f64,

    // Working columns: work_cols[j] = (row, value) entries for column j
    work_cols: Arena<(usize, f64)>,
    // Row-to-column links: row_links[i] = (col_j, pos_in_work_cols_j)
    // Positions allow O(1) value lookup during pivot row extraction.
    row_links: Arena<(u32, u32)>,

    // --- Count-link lists for columns (doubly-linked by nonzero count) ---
    // col_link_first[count] = first column with this count (-1 if empty)
    // col_link_next[col] = next column with same count (-1 if end)
    // col_link_prev[col] = prev column, or -(count+2) if head of list
    col_count: Vec<usize>,
    col_link_first: Vec<i32>,
    col_link_next: Vec<i32>,
    col_link_prev: Vec<i32>,
    /// When false, count-link lists are not maintained (replay mode).
    use_counts: bool,

    // --- Count-link lists for rows ---
    row_count: Vec<usize>,
    row_link_first: Vec<i32>,
    row_link_next: Vec<i32>,
    row_link_prev: Vec<i32>,
    // A singleton that missed the column threshold cannot become
    // eligible until that column changes. Share row_link_next between
    // the count list and this per-column wait list.
    blocked_rows: Vec<i32>,

    // --- Marker array for O(1) fill-in detection ---
    // (column stamp, position) allows constant-time reset per column.
    col_entry_pos: Vec<(u32, u32)>,
    stamp: u32,

    // Active flags
    active_row: Vec<bool>,
    active_col: Vec<bool>,

    // Output accumulators
    p_row: Vec<usize>,
    q_col: Vec<usize>,
    l_columns: Factor,
    u_rows: Factor,
    u_diags: Vec<f64>,
    dense_tail: Option<super::DenseTail>,

    // Reusable buffers (avoid per-step allocation)
    pivot_row_buf: Vec<(usize, f64)>,
    l_col_buf: Vec<(usize, f64)>,
    fill_buf: Vec<(usize, usize)>,
}

impl MarkowitzKernel {
    fn new(
        m: usize,
        col_ptrs: &[usize],
        row_indices: &[usize],
        values: &[f64],
        threshold: f64,
        use_counts: bool,
    ) -> Self {
        // Square factorization and rectangular crossover share the sparse
        // elimination kernel. Link arrays index their own axis. Degree
        // buckets index the opposite axis, including the zero bucket.
        let n = col_ptrs.len() - 1;
        let rank = m.min(n);
        // Pack both orientations before the first pivot. Row links point
        // to positions within a column, independent of arena relocation.
        let col_count: Vec<_> = col_ptrs.windows(2).map(|w| w[1] - w[0]).collect();
        let mut row_count = vec![0usize; m];
        for &r in row_indices {
            row_count[r] += 1;
        }
        let work_cols = Arena::packed(
            &col_count,
            row_indices
                .iter()
                .copied()
                .zip(values.iter().copied())
                .collect(),
        );
        assert!(
            m.max(n) <= (i32::MAX - 2) as usize,
            "Markowitz count links require signed 32-bit indices"
        );
        let mut row_links = Arena::packed(&row_count, vec![(0, 0); row_indices.len()]);
        row_count.fill(0);
        for j in 0..n {
            for (pos, &(r, _)) in work_cols[j].iter().enumerate() {
                row_links[r][row_count[r]] = (j as u32, pos as u32);
                row_count[r] += 1;
            }
        }

        // Build count-link lists (doubly-linked by count)
        let mut col_link_first = vec![-1i32; m + 1];
        let mut col_link_next = vec![-1i32; n];
        let mut col_link_prev = vec![-1i32; n];
        let mut row_link_first = vec![-1i32; n + 1];
        let mut row_link_next = vec![-1i32; m];
        let mut row_link_prev = vec![-1i32; m];

        if use_counts {
            // Insert all columns into their count lists
            for j in 0..n {
                let count = col_count[j];
                let old_first = col_link_first[count];
                col_link_first[count] = j as i32;
                col_link_next[j] = old_first;
                col_link_prev[j] = -(count as i32 + 2);
                if old_first >= 0 {
                    col_link_prev[old_first as usize] = j as i32;
                }
            }
            // Insert all rows into their count lists
            for i in 0..m {
                let count = row_count[i];
                let old_first = row_link_first[count];
                row_link_first[count] = i as i32;
                row_link_next[i] = old_first;
                row_link_prev[i] = -(count as i32 + 2);
                if old_first >= 0 {
                    row_link_prev[old_first as usize] = i as i32;
                }
            }
        }

        Self {
            m,
            threshold,
            work_cols,
            row_links,
            col_count,
            col_link_first,
            col_link_next,
            col_link_prev,
            use_counts,
            row_count,
            row_link_first,
            row_link_next,
            row_link_prev,
            blocked_rows: Vec::new(),
            col_entry_pos: vec![(0, 0); m],
            stamp: 0,
            active_row: vec![true; m],
            active_col: vec![true; n],
            p_row: vec![0; rank],
            q_col: vec![0; rank],
            l_columns: Factor::new(rank),
            u_rows: Factor::new(rank),
            u_diags: Vec::with_capacity(rank),
            dense_tail: None,
            pivot_row_buf: Vec::new(),
            l_col_buf: Vec::new(),
            fill_buf: Vec::new(),
        }
    }

    // -----------------------------------------------------------------------
    // Count-link list operations: O(1) insert, delete, move
    // -----------------------------------------------------------------------

    /// Insert column into count-link list for given count.
    #[inline]
    fn clink_add(&mut self, col: usize, count: usize) {
        let old_first = self.col_link_first[count];
        self.col_link_first[count] = col as i32;
        self.col_link_next[col] = old_first;
        self.col_link_prev[col] = -(count as i32 + 2);
        if old_first >= 0 {
            self.col_link_prev[old_first as usize] = col as i32;
        }
    }

    /// Remove column from its current count-link list.
    #[inline]
    fn clink_del(&mut self, col: usize) {
        let prev = self.col_link_prev[col];
        if prev == -1 {
            return; // already detached after failing the absolute threshold
        }
        let next = self.col_link_next[col];
        if prev < -1 {
            // Head of list: extract count from encoding -(count+2)
            let count = (-(prev + 2)) as usize;
            self.col_link_first[count] = next;
            if next >= 0 {
                self.col_link_prev[next as usize] = -(count as i32 + 2);
            }
        } else {
            // Non-head node
            self.col_link_next[prev as usize] = next;
            if next >= 0 {
                self.col_link_prev[next as usize] = prev;
            }
        }
    }

    // A column below the absolute threshold cannot supply a pivot until
    // its active values change. Every column changed by elimination loses
    // the pivot row and is reinserted by clink_add, including fill-in.
    fn defer_column(&mut self, j: usize) {
        self.clink_del(j);
        self.col_link_prev[j] = -1;
        self.col_link_next[j] = -1;
    }

    fn block_singleton(&mut self, row: usize, col: usize) {
        debug_assert_eq!(self.row_count[row], 1);
        if self.blocked_rows.is_empty() {
            self.blocked_rows.resize(self.active_col.len(), -1);
        }
        self.rlink_del(row);
        self.row_link_prev[row] = -1;
        self.row_link_next[row] = self.blocked_rows[col];
        self.blocked_rows[col] = row as i32;
    }

    fn wake_singletons(&mut self, col: usize) {
        if self.blocked_rows.is_empty() {
            return;
        }
        let mut link = std::mem::replace(&mut self.blocked_rows[col], -1);
        while link >= 0 {
            let i = link as usize;
            link = self.row_link_next[i];
            debug_assert_eq!(self.row_count[i], 1);
            self.rlink_add(i, 1);
        }
    }

    /// Insert row into count-link list for given count.
    #[inline]
    fn rlink_add(&mut self, row: usize, count: usize) {
        let old_first = self.row_link_first[count];
        self.row_link_first[count] = row as i32;
        self.row_link_next[row] = old_first;
        self.row_link_prev[row] = -(count as i32 + 2);
        if old_first >= 0 {
            self.row_link_prev[old_first as usize] = row as i32;
        }
    }

    /// Remove row from its current count-link list.
    #[inline]
    fn rlink_del(&mut self, row: usize) {
        let prev = self.row_link_prev[row];
        if prev == -1 {
            // The only column of a blocked singleton was eliminated.
            return;
        }
        let next = self.row_link_next[row];
        if prev < -1 {
            let count = (-(prev + 2)) as usize;
            self.row_link_first[count] = next;
            if next >= 0 {
                self.row_link_prev[next as usize] = -(count as i32 + 2);
            }
        } else {
            self.row_link_next[prev as usize] = next;
            if next >= 0 {
                self.row_link_prev[next as usize] = prev;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Pivot search using count-link lists
    // -----------------------------------------------------------------------

    /// Find the best Markowitz pivot in the active submatrix.
    ///
    /// Strategy:
    /// 1. Singleton columns (count == 1) via col_link_first[1] → O(1)
    /// 2. Singleton rows (count == 1) via row_link_first[1] → O(1)
    /// 3. General bounded search walking count-link lists from shortest count
    fn find_pivot(&mut self) -> Option<(usize, usize, f64)> {
        self.select_pivot(SINGULAR_TOL, false)
    }
    fn select_pivot(&mut self, minimum: f64, rank_only: bool) -> Option<(usize, usize, f64)> {
        // Phase 1: Singleton columns (count == 1) → Markowitz score 0
        let mut col = self.col_link_first[1];
        while col >= 0 {
            let j = col as usize;
            for &(r, v) in &self.work_cols[j] {
                if self.active_row[r] && v.abs() >= minimum {
                    return Some((r, j, v));
                }
            }
            col = self.col_link_next[j];
            self.defer_column(j);
        }

        // Phase 2: Singleton rows (count == 1) → Markowitz score 0
        // Do not rescan a long list of unacceptable singleton rows
        // every pivot. The general column scan below remains exhaustive
        // until it has at least one numerically acceptable candidate.
        let mut row = self.row_link_first[1];
        let mut remaining = if rank_only {
            MAX_SEARCH_COLS
        } else {
            usize::MAX
        };
        while row >= 0 && remaining != 0 {
            remaining -= 1;
            let i = row as usize;
            let mut blocked = None;
            for &(col_j, pos) in &self.row_links[i] {
                let (col_j, pos) = (col_j as usize, pos as usize);
                if !self.active_col[col_j] {
                    continue;
                }
                let v = self.work_cols[col_j][pos].1;
                // A singleton *row* may still have a tiny pivot relative
                // to other entries of the column. Do not amplify them.
                if v.abs() >= minimum
                    && self.work_cols[col_j]
                        .iter()
                        .all(|&(r, a)| !self.active_row[r] || v.abs() >= self.threshold * a.abs())
                {
                    return Some((i, col_j, v));
                }
                blocked = Some(col_j);
                break;
            }
            row = self.row_link_next[i];
            if let Some(j) = blocked {
                self.block_singleton(i, j);
            }
        }

        // Phase 3: General bounded search, walking count-link lists from shortest
        let mut best_score = usize::MAX;
        let mut best_pivot: Option<(usize, usize, f64)> = None;
        let mut cols_searched = 0usize;
        let mut rows_searched = 0usize;

        for count in 2..=self.m {
            // If minimum possible score from this count exceeds best, stop
            if count.saturating_sub(1) > best_score {
                break;
            }

            // Probe short rows as well as short columns. A sparse row
            // may touch only long columns beyond the column search budget.
            // Inspect the opposite vector only for an improving score.
            if !rank_only && rows_searched < MAX_SEARCH_COLS {
                let mut row = self.row_link_first[count];
                while row >= 0 && rows_searched < MAX_SEARCH_COLS {
                    let i = row as usize;
                    row = self.row_link_next[i];
                    rows_searched += 1;
                    for &(j, pos) in &self.row_links[i] {
                        let j = j as usize;
                        if !self.active_col[j] {
                            continue;
                        }
                        let score = (count - 1) * self.col_count[j].saturating_sub(1);
                        let v = self.work_cols[j][pos as usize].1;
                        if score > best_score
                            || v.abs() < minimum
                            || (score == best_score
                                && best_pivot.is_some_and(|p| p.2.abs() >= v.abs()))
                        {
                            continue;
                        }
                        if self.work_cols[j].iter().all(|&(r, a)| {
                            !self.active_row[r] || v.abs() >= self.threshold * a.abs()
                        }) {
                            best_score = score;
                            best_pivot = Some((i, j, v));
                        }
                    }
                }
            }

            let mut col_node = self.col_link_first[count];
            while col_node >= 0 {
                let j = col_node as usize;
                col_node = self.col_link_next[j];

                let cc = self.col_count[j];
                if cc.saturating_sub(1) > best_score {
                    continue;
                }

                // Find max absolute value in active entries of this column
                let work_col = &self.work_cols[j];
                let mut col_max = 0.0_f64;
                for &(r, v) in work_col {
                    if self.active_row[r] && v.abs() > col_max {
                        col_max = v.abs();
                    }
                }
                if col_max < minimum {
                    self.defer_column(j);
                    continue;
                }
                let thresh_val = (self.threshold * col_max).max(minimum);

                // Check each entry as a potential pivot
                for &(r, v) in work_col {
                    if !self.active_row[r] || v.abs() < thresh_val {
                        continue;
                    }

                    let rc = self.row_count[r].saturating_sub(1);
                    let score = rc * cc.saturating_sub(1);

                    if score < best_score
                        || (score == best_score && v.abs() > best_pivot.map_or(0.0, |p| p.2.abs()))
                    {
                        best_score = score;
                        best_pivot = Some((r, j, v));
                    }

                    if score == 0 {
                        return best_pivot;
                    }
                }

                cols_searched += 1;
                if cols_searched >= MAX_SEARCH_COLS && best_pivot.is_some() {
                    return best_pivot;
                }
            }

            if cols_searched >= MAX_SEARCH_COLS && best_pivot.is_some() {
                break;
            }
        }

        best_pivot
    }

    /// Alternate column and row maxima until neither can strictly
    /// improve. Keeping the incumbent on ties makes the walk finite.
    /// Use only after threshold pivoting exhibited excessive U growth.
    fn rook_pivot(&mut self) -> Option<(usize, usize, f64)> {
        let (mut i, mut j, mut v) = self.find_pivot()?;
        loop {
            for &(r, a) in &self.work_cols[j] {
                if self.active_row[r] && a.abs() > v.abs() {
                    i = r;
                    v = a;
                }
            }
            let before = j;
            for &(c, pos) in &self.row_links[i] {
                let c = c as usize;
                if self.active_col[c] {
                    let a = self.work_cols[c][pos as usize].1;
                    if a.abs() > v.abs() {
                        j = c;
                        v = a;
                    }
                }
            }
            if j == before {
                return v.is_finite().then_some((i, j, v));
            }
        }
    }

    /// Validate that a recorded pivot meets numerical stability requirements.
    /// Used by refactorize() when replaying a pivot history.
    /// Returns the pivot value if acceptable, None otherwise.
    fn validate_pivot(&self, pivot_row: usize, pivot_col: usize) -> Option<f64> {
        if pivot_row >= self.m
            || pivot_col >= self.m
            || !self.active_row[pivot_row]
            || !self.active_col[pivot_col]
        {
            return None;
        }
        for &(r, v) in &self.work_cols[pivot_col] {
            if r == pivot_row {
                if v.abs() < SINGULAR_TOL {
                    return None;
                }
                let mut col_max = 0.0_f64;
                for &(r2, v2) in &self.work_cols[pivot_col] {
                    if self.active_row[r2] && v2.abs() > col_max {
                        col_max = v2.abs();
                    }
                }
                if v.abs() < self.threshold * col_max {
                    return None;
                }
                return Some(v);
            }
        }
        None
    }

    // -----------------------------------------------------------------------
    // Elimination step with marker-based O(1) fill-in detection
    // -----------------------------------------------------------------------

    /// Execute one elimination step: pivot at (pivot_row, pivot_col, pivot_val).
    ///
    /// Updates work_cols, row_links, counts, and count-link lists.
    /// Appends L column and U row to output accumulators.
    fn eliminate_step<const STORE_FACTORS: bool>(
        &mut self,
        step: usize,
        pivot_row: usize,
        pivot_col: usize,
        pivot_val: f64,
    ) {
        // A rank-only pass returns the pivot pairs to the caller, which
        // separately factors the final square basis for certification.
        if STORE_FACTORS {
            self.p_row[step] = pivot_row;
            self.q_col[step] = pivot_col;
        }

        // Compute multipliers before mutating any active column.
        self.l_col_buf.clear();
        for &(r, v) in &self.work_cols[pivot_col] {
            if self.active_row[r] && r != pivot_row {
                self.l_col_buf.push((r, v / pivot_val));
            }
        }

        // Extract pivot row entries from active columns using row_links.
        // O(1) per column: row_links stores (col_j, pos) for direct lookup.
        self.pivot_row_buf.clear();
        for &(col_j, pos) in &self.row_links[pivot_row] {
            let (col_j, pos) = (col_j as usize, pos as usize);
            if !self.active_col[col_j] || col_j == pivot_col {
                continue;
            }
            let v = self.work_cols[col_j][pos].1;
            self.pivot_row_buf.push((col_j, v));
        }

        if STORE_FACTORS {
            self.u_diags.push(pivot_val);
            self.u_rows.push(self.pivot_row_buf.iter().copied());
            self.l_columns.push(self.l_col_buf.iter().copied());
        }

        // Mark pivot row/col as inactive
        self.active_row[pivot_row] = false;
        self.active_col[pivot_col] = false;
        self.row_links.retire(pivot_row);
        self.work_cols.retire(pivot_col);

        // Remove pivot from count-link lists
        if self.use_counts {
            self.clink_del(pivot_col);
            self.rlink_del(pivot_row);
        }

        // Elimination with marker-based O(1) fill-in detection
        // NOTE: index-based loops throughout to satisfy borrow checker —
        // we mutate work_cols/row_links/markers while reading pivot_row_buf/l_col_buf.
        self.fill_buf.clear();

        // A singleton pivot column has no multipliers. The U row and
        // count changes still matter, but marking every neighboring column
        // would scan a long column once per incident slack (quadratic work).
        let pivot_row_len = if self.l_col_buf.is_empty() {
            0
        } else {
            self.pivot_row_buf.len()
        };
        for pri in 0..pivot_row_len {
            let (col_j, u_val) = self.pivot_row_buf[pri];

            // A long column can touch many short pivot rows in sequence.
            // Re-marking its entire history on each such pivot is quadratic.
            // The reverse links already store exact positions, including
            // after a column grows. Use them when the total scan is cheaper.
            let len = self.work_cols[col_j].len();
            if len >= 32
                && self.l_col_buf.len() <= 8
                && self
                    .l_col_buf
                    .iter()
                    .map(|&(r, _)| self.row_links[r].len())
                    .sum::<usize>()
                    <= len / 2
            {
                for &(row_i, l_val) in &self.l_col_buf {
                    let hit = self.row_links[row_i]
                        .iter()
                        .find(|&&(j, _)| j as usize == col_j);
                    if let Some(&(_, pos)) = hit {
                        self.work_cols[col_j][pos as usize].1 -= l_val * u_val;
                    } else {
                        let pos = self.work_cols[col_j].len() as u32;
                        self.work_cols.push(col_j, (row_i, -l_val * u_val));
                        self.row_links.push(row_i, (col_j as u32, pos));
                        self.fill_buf.push((row_i, col_j));
                    }
                }
                continue;
            }

            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp == 0 {
                self.col_entry_pos.fill((0, 0));
                self.stamp = 1;
            }
            // Only active rows can occur in L. Marking inactive entries
            // too removes an extra random access from the scan.
            for (idx, &(r, _)) in self.work_cols[col_j].iter().enumerate() {
                self.col_entry_pos[r] = (self.stamp, idx as u32);
            }
            for &(row_i, l_val) in &self.l_col_buf {
                let (stamp, pos) = self.col_entry_pos[row_i];
                if stamp == self.stamp {
                    self.work_cols[col_j][pos as usize].1 -= l_val * u_val;
                } else {
                    let pos = self.work_cols[col_j].len() as u32;
                    self.work_cols.push(col_j, (row_i, -l_val * u_val));
                    self.row_links.push(row_i, (col_j as u32, pos));
                    self.fill_buf.push((row_i, col_j));
                    self.col_entry_pos[row_i] = (self.stamp, pos);
                }
            }
        }

        // Update counts and count-link lists (index-based for borrow checker)
        if self.use_counts {
            // Rows in pivot column lose one active column (the pivot column)
            for i in 0..self.l_col_buf.len() {
                let (r, _) = self.l_col_buf[i];
                self.rlink_del(r);
                self.row_count[r] -= 1;
                self.rlink_add(r, self.row_count[r]);
            }

            // Columns in pivot row lose one active row (the pivot row)
            let prb_len = self.pivot_row_buf.len();
            for i in 0..prb_len {
                let (col_j, _) = self.pivot_row_buf[i];
                self.clink_del(col_j);
                self.col_count[col_j] -= 1;
                self.clink_add(col_j, self.col_count[col_j]);
                self.wake_singletons(col_j);
            }

            // Fill-in: increment counts
            let fb_len = self.fill_buf.len();
            for i in 0..fb_len {
                let (row_i, col_j) = self.fill_buf[i];
                self.rlink_del(row_i);
                self.row_count[row_i] += 1;
                self.rlink_add(row_i, self.row_count[row_i]);
                self.clink_del(col_j);
                self.col_count[col_j] += 1;
                self.clink_add(col_j, self.col_count[col_j]);
            }
        } else {
            // Without count-link lists, just update raw counts
            for &(r, _) in &self.l_col_buf {
                self.row_count[r] -= 1;
            }
            let prb_len = self.pivot_row_buf.len();
            for i in 0..prb_len {
                let (col_j, _) = self.pivot_row_buf[i];
                self.col_count[col_j] = self.col_count[col_j].saturating_sub(1);
            }
            let fb_len = self.fill_buf.len();
            for i in 0..fb_len {
                let (row_i, col_j) = self.fill_buf[i];
                self.row_count[row_i] += 1;
                self.col_count[col_j] += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Build final SparseLU from elimination results
    // -----------------------------------------------------------------------

    /// The leading sparse eliminations have already been committed.
    /// LAPACK applies each pivot to all columns of the remaining square,
    /// including completed L columns. Translate their row ids only after
    /// replaying the full sequence of swaps on the active-row map.
    #[cfg(target_os = "macos")]
    fn lapack_tail(&mut self, first: usize, mut rows: Vec<usize>, cols: &[usize]) -> Option<()> {
        #[link(name = "Accelerate", kind = "framework")]
        unsafe extern "C" {
            fn dgetrf_(
                m: *const i32,
                n: *const i32,
                a: *mut f64,
                lda: *const i32,
                ipiv: *mut i32,
                info: *mut i32,
            );
        }
        let n = cols.len();
        let dim = i32::try_from(n).ok()?;
        let cells = n.checked_mul(n)?;
        let mut a = Vec::new();
        a.try_reserve_exact(cells).ok()?;
        a.resize(cells, 0.);
        for (j, &c) in cols.iter().enumerate() {
            for &(r, v) in &self.work_cols[c] {
                if self.active_row[r] {
                    a[j * n + self.col_entry_pos[r].1 as usize] = v;
                }
            }
        }
        if interrupted() {
            return None;
        }
        let mut pivots = vec![0i32; n];
        let mut info = 0;
        // SAFETY: Accelerate's LP64 dgetrf takes an n by n column-major
        // buffer with leading dimension n and writes exactly n pivot slots.
        unsafe {
            dgetrf_(
                &dim,
                &dim,
                a.as_mut_ptr(),
                &dim,
                pivots.as_mut_ptr(),
                &mut info,
            );
        }
        if info != 0 || interrupted() || a.iter().any(|x| !x.is_finite()) {
            return None;
        }
        for (k, &pivot) in pivots.iter().enumerate() {
            if pivot <= k as i32 || pivot > dim || a[k * n + k].abs() < SINGULAR_TOL {
                return None;
            }
            rows.swap(k, pivot as usize - 1);
        }
        self.p_row[first..].copy_from_slice(&rows);
        self.q_col[first..].copy_from_slice(cols);
        for k in 0..n {
            self.u_diags.push(a[k * n + k]);
            self.l_columns.push((k + 1..n).filter_map(|i| {
                let v = a[k * n + i];
                (v != 0.).then_some((rows[i], v))
            }));
            self.u_rows.push((k + 1..n).filter_map(|j| {
                let v = a[j * n + k];
                (v != 0.).then_some((cols[j], v))
            }));
        }
        self.dense_tail = Some(super::DenseTail { first, n, lu: a });
        Some(())
    }

    /// Finish an already dense Schur complement in contiguous row storage.
    /// Row ids stay in model order until build_lu permutes both factors.
    /// No entries are dropped by magnitude.
    fn dense_tail(&mut self, first: usize) -> Option<()> {
        let n = self.m - first;
        let mut rows: Vec<_> = (0..self.m).filter(|&i| self.active_row[i]).collect();
        let cols: Vec<_> = (0..self.m).filter(|&j| self.active_col[j]).collect();
        for (i, &r) in rows.iter().enumerate() {
            self.col_entry_pos[r].1 = i as u32;
        }
        #[cfg(target_os = "macos")]
        if n >= 64 && std::env::var("XEPA_DENSE_LAPACK").as_deref() != Ok("0") {
            return self.lapack_tail(first, rows, &cols);
        }
        let mut a = vec![0.; n * n];
        for (j, &c) in cols.iter().enumerate() {
            for &(r, v) in &self.work_cols[c] {
                if self.active_row[r] {
                    a[(self.col_entry_pos[r].1 as usize) * n + j] = v;
                }
            }
        }
        for k in 0..n {
            if k % 16 == 0 && interrupted() {
                return None;
            }
            let mut p = k;
            for i in k + 1..n {
                if a[i * n + k].abs() > a[p * n + k].abs() {
                    p = i;
                }
            }
            let pivot = a[p * n + k];
            if !pivot.is_finite() || pivot.abs() < SINGULAR_TOL {
                return None;
            }
            if p != k {
                rows.swap(k, p);
                for j in k..n {
                    a.swap(k * n + j, p * n + j);
                }
            }
            self.p_row[first + k] = rows[k];
            self.q_col[first + k] = cols[k];
            self.u_diags.push(pivot);
            let (head, tail) = a.split_at_mut((k + 1) * n);
            let u = &head[k * n + k + 1..];
            self.u_rows.push(
                cols[k + 1..]
                    .iter()
                    .copied()
                    .zip(u.iter().copied())
                    .filter(|&(_, v)| v != 0.),
            );
            self.l_col_buf.clear();
            for (&r, row) in rows[k + 1..].iter().zip(tail.chunks_exact_mut(n)) {
                if row[k] == 0. {
                    continue;
                }
                let mult = row[k] / pivot;
                self.l_col_buf.push((r, mult));
                // Independent unit-stride updates enable LLVM vectorization.
                for (v, &w) in row[k + 1..].iter_mut().zip(u) {
                    *v -= mult * w;
                }
            }
            self.l_columns.push(self.l_col_buf.iter().copied());
        }
        Some(())
    }

    fn build_lu(self) -> SparseLU {
        let m = self.m;

        // Build inverse permutations
        let mut p_row_inv = self.row_count;
        let mut q_col_inv = self.col_count;
        for k in 0..m {
            p_row_inv[self.p_row[k]] = k;
            q_col_inv[self.q_col[k]] = k;
        }

        let (l_col_ptr, l_row_idx, l_vals) = self.l_columns.finish(&p_row_inv);
        let (u_row_ptr, u_col_idx, u_vals) = self.u_rows.finish(&q_col_inv);
        drop(self.work_cols);
        drop(self.row_links);

        // Build L transpose (row-wise) for hyper-sparse BTRAN
        let l_nnz = l_row_idx.len();
        let mut lt_row_ptr = vec![0usize; m + 1];
        for &r in &l_row_idx {
            lt_row_ptr[r + 1] += 1;
        }
        for r in 0..m {
            lt_row_ptr[r + 1] += lt_row_ptr[r];
        }
        let mut lt_col_idx = vec![0usize; l_nnz];
        let mut cursor = lt_row_ptr[..m].to_vec();
        for col in 0..m {
            for idx in l_col_ptr[col]..l_col_ptr[col + 1] {
                let row = l_row_idx[idx];
                let pos = cursor[row];
                lt_col_idx[pos] = col;
                cursor[row] += 1;
            }
        }

        let mut u_col_ptr = vec![0usize; m + 1];
        for &j in &u_col_idx {
            u_col_ptr[j + 1] += 1;
        }
        for j in 0..m {
            u_col_ptr[j + 1] += u_col_ptr[j];
        }
        let mut u_row_idx = vec![0; u_col_idx.len()];
        cursor.copy_from_slice(&u_col_ptr[..m]);
        for i in 0..m {
            for &j in &u_col_idx[u_row_ptr[i]..u_row_ptr[i + 1]] {
                u_row_idx[cursor[j]] = i;
                cursor[j] += 1;
            }
        }

        drop(cursor);

        // Record pivot history for future refactorization
        let pivot_history: Vec<(usize, usize)> = self
            .p_row
            .iter()
            .zip(self.q_col.iter())
            .map(|(&r, &c)| (r, c))
            .collect();

        let initial_nnz = l_row_idx.len() + u_col_idx.len();

        SparseLU {
            dse: Vec::new(),
            border: None,
            base: std::sync::Arc::new(super::Triangular {
                l_col_ptr,
                l_row_idx,
                l_values: l_vals,
                u_row_ptr,
                u_col_ptr,
                u_row_idx,
                u_col_idx,
                u_values: u_vals,
                u_diag: self.u_diags,
                p_row: self.p_row,
                q_col: self.q_col,
                p_row_inv,
                q_col_inv,
                lt_row_ptr,
                lt_col_idx,
                lt_values: Default::default(),
                dense_tail: self.dense_tail,
            }),
            m,
            ft_update_count: 0,
            forrest: None,
            ft_etas: vec![],
            eta_readers: Vec::new(),
            spare_etas: Default::default(),
            initial_nnz,
            ft_fill: 0,
            pivot_history,
        }
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Factorize an m x m sparse matrix given in CSC format.
///
/// Returns None if the matrix is singular (zero pivot encountered).
///
/// # Arguments
/// * `m` - Matrix dimension
/// * `col_ptrs` - CSC column pointers (length m+1)
/// * `row_indices` - CSC row indices
/// * `values` - CSC values
/// * `threshold` - Markowitz threshold (typically 0.1). Pivot must satisfy
///   |a_ij| >= threshold * max_in_column for numerical stability.
pub fn factorize(
    m: usize,
    col_ptrs: &[usize],
    row_indices: &[usize],
    values: &[f64],
    threshold: f64,
) -> Option<SparseLU> {
    factorize_with_prefix(m, col_ptrs, row_indices, values, threshold, &[])
}

/// Reuse the prefix only while each proposed pivot passes the full
/// numerical threshold and has low fill. Resume normal pivot search in
/// the same kernel as soon as the updated basis breaks the pattern.
pub(crate) fn factorize_with_prefix(
    m: usize,
    col_ptrs: &[usize],
    row_indices: &[usize],
    values: &[f64],
    threshold: f64,
    history: &[(usize, usize)],
) -> Option<SparseLU> {
    if m == 0 {
        return Some(empty_lu());
    }

    let input_max = values.iter().fold(0_f64, |a, b| a.max(b.abs()));
    if !input_max.is_finite() || input_max < SINGULAR_TOL {
        return None;
    }
    let mut level = threshold;
    let mut rook = false;
    let mut prefix = history;
    loop {
        let kernel = MarkowitzKernel::new(m, col_ptrs, row_indices, values, level, true);
        let lu = factor_attempt(kernel, values.len(), prefix, rook)?;
        if stable_growth(&lu, input_max) {
            return Some(lu);
        }
        // A fresh order is essential. Replaying the same sequence can
        // reproduce the growth even when every pivot passes the new test.
        prefix = &[];
        if level < 0.25 {
            level = 0.25;
        } else if level < 0.5 {
            level = 0.5;
        } else if !rook {
            rook = true;
        } else {
            return None;
        }
    }
}

fn stable_growth(lu: &SparseLU, input_max: f64) -> bool {
    let limit = (input_max * 1e8).min(f64::MAX);
    lu.u_diag
        .iter()
        .chain(&lu.u_values)
        .all(|v| v.abs() <= limit)
        && lu.l_values.iter().all(|v| v.is_finite())
}

fn factor_attempt(
    mut kernel: MarkowitzKernel,
    entries: usize,
    history: &[(usize, usize)],
    rook: bool,
) -> Option<SparseLU> {
    let m = kernel.m;
    let mut live = entries;
    let mut replay = history.len() == m;
    for step in 0..m {
        if step % 64 == 0 && interrupted() {
            return None;
        }
        let n = m - step;
        // LAPACK uses row pivoting, so retain sparse pivot selection
        // throughout an emergency rook pass, even for a dense tail.
        let dense = !rook && n >= 64 && live.saturating_mul(5) >= n.saturating_mul(n);
        if dense && (cfg!(target_os = "macos") || n <= 768) {
            kernel.dense_tail(step)?;
            break;
        }
        let saved = if replay {
            let (i, j) = history[step];
            if i < m && j < m && kernel.row_count[i].saturating_mul(kernel.col_count[j]) <= 64 {
                kernel.validate_pivot(i, j).map(|v| (i, j, v))
            } else {
                None
            }
        } else {
            None
        };
        replay = saved.is_some();
        let (pr, pc, pv) = if rook {
            kernel.rook_pivot()?
        } else {
            saved.or_else(|| kernel.find_pivot())?
        };
        live -= kernel.row_count[pr] + kernel.col_count[pc] - 1;
        kernel.eliminate_step::<true>(step, pr, pc, pv);
        live += kernel.fill_buf.len();
    }
    Some(kernel.build_lu())
}

/// Factorize with singularity repair.
///
/// Like [`factorize`], but instead of returning `None` on a zero pivot,
/// inserts a unit vector (identity column) at the singular position.
/// Returns the LU factorization plus a vector of `(basis_col_index, pivot_row)`
/// pairs for columns that were found singular and replaced with identity.
///
/// The caller should fix the basis by replacing those columns with the
/// appropriate slack variables (slack for `pivot_row`).
pub fn factorize_or_repair(
    m: usize,
    col_ptrs: &[usize],
    row_indices: &[usize],
    values: &[f64],
    threshold: f64,
) -> Option<(SparseLU, Vec<(usize, usize)>)> {
    if m == 0 {
        return Some((empty_lu(), vec![]));
    }

    let mut kernel = MarkowitzKernel::new(m, col_ptrs, row_indices, values, threshold, true);

    // Match factor_attempt: removing a pivot deletes its active row
    // and column (pivot counted once), then adds only the new fill.
    // Recounting every column every 32 steps is quadratic on sparse bases.
    let mut live = values.len();
    for step in 0..m {
        if step % 64 == 0 && interrupted() {
            return None;
        }
        let n = m - step;
        if (m >= 1024 || values.len().saturating_mul(3) >= m.saturating_mul(m))
            && n >= 64
            && (cfg!(target_os = "macos") || n <= 768)
            && step % 32 == 0
            && live.saturating_mul(5) >= n.saturating_mul(n)
            && kernel.dense_tail(step).is_some()
        {
            break;
        }
        let pivot_result = kernel.find_pivot();

        let (pr, pc, pv) = match pivot_result {
            Some(result) => result,
            None => {
                // No admissible pivot remains. Pair all remaining columns
                // with unused unit vectors, then factor the *actual* matrix.
                // Replacing just the active tail preserves stale U entries
                // above the pivot and stale links into the discarded column.
                let cols = (0..m).filter(|&j| kernel.active_col[j]);
                let rows = (0..m).filter(|&i| kernel.active_row[i]);
                let repairs: Vec<_> = cols.zip(rows).collect();
                let mut ptr = vec![0];
                let mut idx = Vec::with_capacity(row_indices.len());
                let mut val = Vec::with_capacity(values.len());
                let mut next = repairs.iter().peekable();
                for j in 0..m {
                    if let Some(&&(_, i)) = next.peek().filter(|&&(k, _)| *k == j) {
                        idx.push(i);
                        val.push(1.);
                        next.next();
                    } else {
                        let range = col_ptrs[j]..col_ptrs[j + 1];
                        idx.extend_from_slice(&row_indices[range.clone()]);
                        val.extend_from_slice(&values[range]);
                    }
                    ptr.push(idx.len());
                }
                drop(kernel);
                return Some((factorize(m, &ptr, &idx, &val, threshold)?, repairs));
            }
        };

        live -= kernel.row_count[pr] + kernel.col_count[pc] - 1;
        kernel.eliminate_step::<true>(step, pr, pc, pv);
        live += kernel.fill_buf.len();
    }

    let lu = kernel.build_lu();
    let input_max = values.iter().fold(0_f64, |a, b| a.max(b.abs()));
    if stable_growth(&lu, input_max) {
        Some((lu, Vec::new()))
    } else {
        drop(lu);
        Some((
            factorize(m, col_ptrs, row_indices, values, threshold)?,
            Vec::new(),
        ))
    }
}

/// Refactorize using a recorded pivot sequence.
///
/// Instead of performing Markowitz pivot search, replays the pivot order from
/// a previous factorization. The matrix values may differ (after FT updates),
/// but the sparsity pattern is expected to be similar.
///
/// Each recorded pivot is validated against a relaxed threshold. If any pivot
/// fails validation, returns None (caller should fall back to fresh factorize).
///
/// This is significantly faster than full factorize because it skips the
/// pivot search entirely and does not maintain count-link lists.
pub fn refactorize(
    m: usize,
    col_ptrs: &[usize],
    row_indices: &[usize],
    values: &[f64],
    threshold: f64,
    pivot_history: &[(usize, usize)],
) -> Option<SparseLU> {
    if m == 0 {
        return Some(empty_lu());
    }

    if pivot_history.len() != m {
        return None;
    }

    // use_counts=false: skip count-link lists since we don't search for pivots
    let mut kernel = MarkowitzKernel::new(m, col_ptrs, row_indices, values, threshold, false);

    for step in 0..m {
        if step % 64 == 0 && interrupted() {
            return None;
        }
        let (pivot_row, pivot_col) = pivot_history[step];
        let pv = kernel.validate_pivot(pivot_row, pivot_col);
        if pv.is_none() {
            return None;
        }
        kernel.eliminate_step::<true>(step, pivot_row, pivot_col, pv.unwrap());
    }

    let lu = kernel.build_lu();
    let input_max = values.iter().fold(0_f64, |a, b| a.max(b.abs()));
    stable_growth(&lu, input_max).then_some(lu)
}

/// Create an empty 0x0 SparseLU.
fn empty_lu() -> SparseLU {
    SparseLU {
        dse: Vec::new(),
        border: None,
        base: std::sync::Arc::new(super::Triangular {
            l_col_ptr: vec![0],
            l_row_idx: vec![],
            l_values: vec![],
            u_row_ptr: vec![0],
            u_col_ptr: vec![0],
            u_row_idx: vec![],
            u_col_idx: vec![],
            u_values: vec![],
            u_diag: vec![],
            p_row: vec![],
            q_col: vec![],
            p_row_inv: vec![],
            q_col_inv: vec![],
            lt_row_ptr: vec![0],
            lt_col_idx: vec![],
            lt_values: Default::default(),
            dense_tail: None,
        }),
        m: 0,
        ft_update_count: 0,
        forrest: None,
        ft_etas: vec![],
        eta_readers: Vec::new(),
        spare_etas: Default::default(),
        initial_nnz: 0,
        ft_fill: 0,
        pivot_history: vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_column_reverse_links_survive_fill_and_replay() {
        // Each pivot updates one existing entry and inserts one fill.
        // The next pivot reads that fill through the reverse links.
        let mut rows = vec![0, 1, 2, 2, 3, 4];
        rows.extend((0..64).filter(|&i| i != 2 && i != 4));
        let mut values = vec![2., 1., -1., 1., 2., 3.];
        values.resize(rows.len(), 4.);
        for counts in [true, false] {
            let mut k =
                MarkowitzKernel::new(64, &[0, 3, 6, rows.len()], &rows, &values, 0.1, counts);
            k.eliminate_step::<true>(0, 0, 0, 2.);
            assert_eq!(k.work_cols[2][1], (1, 2.));
            assert_eq!(k.work_cols[2][62], (2, 2.));
            assert_eq!(k.row_links[2].last(), Some(&(2, 62)));
            k.eliminate_step::<true>(1, 2, 1, 1.);
            assert_eq!(k.work_cols[2][2], (3, 0.));
            assert_eq!(k.work_cols[2][63], (4, -6.));
            assert_eq!(k.col_count[2], 62);
            assert_eq!(k.stamp, 0);
        }
    }

    #[test]
    fn stamp_wrap_does_not_match_stale_fill_positions() {
        let mut k = MarkowitzKernel::new(
            3,
            &[0, 2, 4, 6],
            &[0, 1, 0, 2, 1, 2],
            &[3., 6., 2., 4., 5., 7.],
            0.1,
            true,
        );
        k.stamp = u32::MAX;
        k.col_entry_pos.fill((1, 100));
        k.eliminate_step::<true>(0, 0, 0, 3.);
        assert_eq!(k.stamp, 1);
        assert_eq!(&k.work_cols[1], &[(0, 2.), (2, 4.), (1, -4.)]);
        assert_eq!(k.row_links[1].last(), Some(&(1, 2)));
        assert_eq!(k.col_count[1], 2);
    }

    #[test]
    fn test_factorize_2x2() {
        // A = [4 1; 2 3]
        let lu = factorize(2, &[0, 2, 4], &[0, 1, 0, 1], &[4.0, 2.0, 1.0, 3.0], 0.1)
            .expect("Should factorize");

        assert_eq!(lu.m, 2);

        // Verify PAQ = LU by solving
        let b = vec![5.0, 8.0];
        let mut x = vec![0.0; 2];
        lu.ftran(&b, &mut x);

        // A*x should = b
        let ax0 = 4.0 * x[0] + 1.0 * x[1];
        let ax1 = 2.0 * x[0] + 3.0 * x[1];
        assert!((ax0 - 5.0).abs() < 1e-10, "Ax[0]={ax0}");
        assert!((ax1 - 8.0).abs() < 1e-10, "Ax[1]={ax1}");
    }

    #[test]
    fn test_factorize_permutation_needed() {
        // A = [0 1; 1 0] — requires row/col permutation
        let lu = factorize(2, &[0, 1, 2], &[1, 0], &[1.0, 1.0], 0.1).expect("Should factorize");

        let b = vec![3.0, 7.0];
        let mut x = vec![0.0; 2];
        lu.ftran(&b, &mut x);

        // A = [0,1;1,0], so Ax = [x1, x0] = [3,7] => x0=7, x1=3
        assert!((x[0] - 7.0).abs() < 1e-10, "x[0]={}", x[0]);
        assert!((x[1] - 3.0).abs() < 1e-10, "x[1]={}", x[1]);
    }

    #[test]
    fn test_factorize_with_fill() {
        // A = [1 1 0; 1 0 1; 0 1 1] — has fill-in during elimination
        let col_ptrs = vec![0, 2, 4, 6];
        let row_indices = vec![0, 1, 0, 2, 1, 2];
        let values = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

        let lu = factorize(3, &col_ptrs, &row_indices, &values, 0.1).expect("Should factorize");

        let b = vec![1.0, 2.0, 3.0];
        let mut x = vec![0.0; 3];
        lu.ftran(&b, &mut x);

        // Verify
        let ax0 = x[0] + x[1];
        let ax1 = x[0] + x[2];
        let ax2 = x[1] + x[2];
        assert!((ax0 - 1.0).abs() < 1e-10, "Ax[0]={ax0}");
        assert!((ax1 - 2.0).abs() < 1e-10, "Ax[1]={ax1}");
        assert!((ax2 - 3.0).abs() < 1e-10, "Ax[2]={ax2}");
    }

    #[test]
    fn test_refactorize_matches_factorize() {
        // Factorize, then refactorize with same matrix — should give identical results
        let col_ptrs = vec![0, 2, 5, 7];
        let row_indices = vec![0, 1, 0, 1, 2, 1, 2];
        let values = vec![2.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0];

        let lu1 = factorize(3, &col_ptrs, &row_indices, &values, 0.1).expect("factorize");

        let lu2 = refactorize(3, &col_ptrs, &row_indices, &values, 0.1, &lu1.pivot_history)
            .expect("refactorize");

        // Both should solve the same system identically
        let b = vec![5.0, -1.0, 3.0];
        let mut x1 = vec![0.0; 3];
        let mut x2 = vec![0.0; 3];
        lu1.ftran(&b, &mut x1);
        lu2.ftran(&b, &mut x2);

        for i in 0..3 {
            assert!(
                (x1[i] - x2[i]).abs() < 1e-10,
                "Mismatch at {i}: x1={}, x2={}",
                x1[i],
                x2[i]
            );
        }
    }

    #[test]
    fn test_refactorize_different_values() {
        // Factorize matrix A, then refactorize matrix B with same pivot history
        let col_ptrs = vec![0, 2, 4];
        let row_indices = vec![0, 1, 0, 1];
        let values_a = vec![4.0, 2.0, 1.0, 3.0];
        let values_b = vec![5.0, 1.0, 2.0, 4.0];

        let lu_a = factorize(2, &col_ptrs, &row_indices, &values_a, 0.1).expect("factorize A");

        let lu_b = refactorize(
            2,
            &col_ptrs,
            &row_indices,
            &values_b,
            0.1,
            &lu_a.pivot_history,
        )
        .expect("refactorize B");

        // Verify lu_b solves B*x = b correctly
        let b = vec![1.0, 1.0];
        let mut x = vec![0.0; 2];
        lu_b.ftran(&b, &mut x);

        let bx0 = 5.0 * x[0] + 2.0 * x[1];
        let bx1 = 1.0 * x[0] + 4.0 * x[1];
        assert!((bx0 - 1.0).abs() < 1e-10, "Bx[0]={bx0}");
        assert!((bx1 - 1.0).abs() < 1e-10, "Bx[1]={bx1}");
    }

    #[test]
    fn test_pivot_history_recorded() {
        let lu =
            factorize(2, &[0, 2, 4], &[0, 1, 0, 1], &[4.0, 2.0, 1.0, 3.0], 0.1).expect("factorize");

        assert_eq!(lu.pivot_history.len(), 2);
    }
}

#[cfg(test)]
mod numerical_regressions {
    use super::*;

    #[test]
    fn deferred_columns_rejoin_search_after_row_elimination() {
        // The second column starts entirely below threshold. Subtracting
        // the first row from the second produces an acceptable singleton.
        let mut k = MarkowitzKernel::new(
            2,
            &[0, 2, 4],
            &[0, 1, 0, 1],
            &[1., 1., -0.75, 0.75],
            0.1,
            true,
        );
        let (i, j, v) = k.select_pivot(1., true).unwrap();
        assert_eq!(j, 0);
        assert_eq!(k.col_link_prev[1], -1);
        k.eliminate_step::<true>(0, i, j, v);
        let (r, c, a) = k.select_pivot(1., true).unwrap();
        assert_ne!(r, i);
        assert_eq!(c, 1);
        assert_eq!(a.abs(), 1.5);
    }

    #[test]
    fn repeated_zero_singletons_are_detached_once() {
        let mut k = MarkowitzKernel::new(3, &[0, 1, 2, 3], &[0, 1, 2], &[1., 0., 1e-14], 0.1, true);
        assert_eq!(k.select_pivot(1e-8, true).unwrap().1, 0);
        assert_eq!(k.col_link_first[1], 0);
        assert_eq!(k.col_link_next[0], -1);
    }

    #[test]
    fn threshold_rejections_sleep_only_until_the_column_changes() {
        let mut k = MarkowitzKernel::new(
            5,
            &[0, 4, 6, 9, 12, 15],
            &[0, 1, 2, 3, 1, 3, 1, 3, 4, 1, 3, 4, 1, 3, 4],
            &[
                1e-4, 1., 5e-5, 1., 1., 1., 1., -1., 1., 1., 2., 1., 1., 1., 2.,
            ],
            0.1,
            true,
        );
        // The first and third rows are singletons, but neither can
        // pivot against the two unit entries of their column.
        for _ in 0..3 {
            let (r, _, _) = k.find_pivot().unwrap();
            assert!(r == 1 || r >= 3);
            assert_eq!(k.row_link_first[1], -1);
        }
        // Elimination cancels the other unit. Both waiting rows now
        // qualify and the largest surviving coefficient is only 1e-4.
        k.eliminate_step::<true>(0, 1, 1, 1.);
        assert_eq!(k.blocked_rows[0], -1);
        let (r, c, v) = k.find_pivot().unwrap();
        assert_eq!(c, 0);
        assert!(r == 0 || r == 2);
        assert!(v >= 5e-5);
    }

    #[test]
    fn blocked_row_can_gain_fill_when_its_column_is_eliminated() {
        let mut k = MarkowitzKernel::new(
            3,
            &[0, 2, 4, 6],
            &[0, 1, 1, 2, 1, 2],
            &[1e-5, 1., 1., 1., 1., -1.],
            0.1,
            true,
        );
        k.find_pivot().unwrap();
        assert_eq!(k.blocked_rows[0], 0);
        k.eliminate_step::<true>(0, 1, 0, 1.);
        assert_eq!(k.row_count[0], 2);
        let (r, c, v) = k.find_pivot().unwrap();
        assert_eq!(r, 2);
        k.eliminate_step::<true>(1, r, c, v);
        let (r, _, v) = k.find_pivot().unwrap();
        assert_eq!(r, 0);
        assert!((v.abs() - 2e-5).abs() < 1e-15);
    }

    #[test]
    fn singleton_row_must_pass_column_threshold() {
        let mut k = MarkowitzKernel::new(
            3,
            &[0, 2, 4, 6],
            &[0, 1, 1, 2, 1, 2],
            &[1e-10, 1., 1., 1., 1., -1.],
            0.1,
            true,
        );
        assert_ne!(k.find_pivot().unwrap().0, 0);
    }

    #[test]
    fn dependent_column_has_no_stale_upper_entries_after_repair() {
        let (lu, edits) =
            factorize_or_repair(2, &[0, 2, 4], &[0, 1, 0, 1], &[1., 2., 1., 2.], 0.1).unwrap();
        assert_eq!(edits.len(), 1);
        let (j, r) = edits[0];
        let mut x = [0.; 2];
        let mut rhs = [0.; 2];
        rhs[r] = 1.;
        lu.ftran(&rhs, &mut x);
        assert_eq!(x[j], 1.);
        assert_eq!(x[1 - j], 0.);
    }
}

/// Select a numerically independent set from a rectangular active submatrix.
/// Return original (row,column) positions. Unclaimed rows keep their slacks.
/// The selection is only a proposal. The square basis is factored separately.
pub(crate) fn independent_columns(
    m: usize,
    ptr: &[usize],
    rows: &[usize],
    values: &[f64],
    end: std::time::Instant,
) -> Option<Vec<(usize, usize)>> {
    let n = ptr.len() - 1;
    if n == 0 || m == 0 {
        return Some(vec![]);
    }
    if m.max(n) > (i32::MAX - 2) as usize {
        return None;
    }
    let mut k = MarkowitzKernel::new(m, ptr, rows, values, 0.1, true);
    let mut pivots = Vec::with_capacity(m.min(n));
    let mut fill_left = values.len().saturating_mul(64).clamp(100000, 8000000);
    for step in 0..m.min(n) {
        if (step % 64 == 0 && (interrupted() || std::time::Instant::now() >= end)) || fill_left == 0
        {
            return None;
        }
        let Some((i, j, v)) = k.select_pivot(1e-8, true) else {
            break;
        };
        if k.row_count[i].saturating_mul(k.col_count[j]) > 4_000_000 {
            return None;
        }
        k.eliminate_step::<false>(step, i, j, v);
        fill_left = fill_left.saturating_sub(k.fill_buf.len());
        pivots.push((i, j));
    }
    Some(pivots)
}

#[cfg(test)]
mod dense_regressions {
    use super::*;

    #[test]
    fn rectangular_rank_uses_real_axis_lengths_even_after_fill() {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(4);
        for (m, n) in [(5, 8192), (8192, 5), (7, 17), (17, 7)] {
            let mut ptr = vec![0];
            let mut rows = vec![];
            let mut values = vec![];
            for j in 0..n {
                for i in 0..m {
                    if i == j || (j + i) % 3 == 0 {
                        rows.push(i);
                        values.push(if i == j { 10. } else { 1. });
                    }
                }
                ptr.push(rows.len());
            }
            let k = MarkowitzKernel::new(m, &ptr, &rows, &values, 0.1, true);
            assert_eq!((k.active_row.len(), k.active_col.len()), (m, n));
            assert_eq!(
                (k.col_link_first.len(), k.row_link_first.len()),
                (m + 1, n + 1)
            );
            let pairs = independent_columns(m, &ptr, &rows, &values, end).unwrap();
            assert_eq!(pairs.len(), m.min(n));
            assert!(pairs.iter().all(|&(i, j)| i < m && j < n));
        }
    }

    #[test]
    fn rook_walk_checks_both_axes_and_preserves_ties() {
        let mut k = MarkowitzKernel::new(
            3,
            &[0, 2, 4, 5],
            &[0, 1, 1, 2, 0],
            &[3., -4., 5., -5., 1.],
            0.1,
            true,
        );
        let (r, c, v) = k.rook_pivot().unwrap();
        assert_eq!((r, c, v), (1, 1, 5.));
        k.eliminate_step::<true>(0, r, c, v);
        let (r, c, v) = k.rook_pivot().unwrap();
        assert!(k.active_col[c] && k.active_row[r]);
        assert_eq!(v.abs(), 4.);
    }

    #[test]
    fn unstable_replay_is_discarded_and_factored_in_a_new_order() {
        // Wilkinson's growth matrix doubles the last column on every
        // natural-order pivot. All pivots still pass the column threshold.
        let n = 36;
        let mut ptr = vec![0];
        let mut rows = Vec::new();
        let mut a = Vec::new();
        let mut rhs = vec![0.; n];
        let mut trhs = vec![0.; n];
        for j in 0..n {
            for i in 0..n {
                let v = if j == n - 1 || i == j {
                    1.
                } else if i > j {
                    -1.
                } else {
                    continue;
                };
                rhs[i] += v;
                trhs[j] += v;
                rows.push(i);
                a.push(v);
            }
            ptr.push(a.len());
        }
        let history: Vec<_> = (0..n).map(|i| (i, i)).collect();
        assert!(refactorize(n, &ptr, &rows, &a, 0.1, &history).is_none());
        let lu = factorize_with_prefix(n, &ptr, &rows, &a, 0.1, &history).unwrap();
        assert!(stable_growth(&lu, 1.));
        let mut x = vec![0.; n];
        lu.ftran(&rhs, &mut x);
        assert!(x.iter().all(|v| (v - 1.).abs() < 1e-10));
        lu.btran(&trhs, &mut x);
        assert!(x.iter().all(|v| (v - 1.).abs() < 1e-10));
    }

    #[test]
    fn dense_tail_after_singletons_solves_both_orientations() {
        for n in [80, 192] {
            check_tail(n);
        }
    }

    fn check_tail(n: usize) {
        let mut ptr = vec![0];
        let mut rows = vec![];
        let mut values = vec![];
        let mut rhs = vec![0.; n];
        let mut trhs = rhs.clone();
        let x: Vec<_> = (0..n).map(|i| (i % 9) as f64 - 4.).collect();
        for j in 0..n {
            for i in 0..n {
                let a = if j < 8 {
                    if i != j {
                        continue;
                    }
                    2.
                } else if i == n + 7 - j {
                    80.
                } else {
                    ((17 * i + 11 * j) % 13) as f64 / 13.
                };
                rows.push(i);
                values.push(a);
                rhs[i] += a * x[j];
                trhs[j] += a * x[i];
            }
            ptr.push(rows.len());
        }
        let lu = factorize(n, &ptr, &rows, &values, 0.1).unwrap();
        let mut out = vec![0.; n];
        lu.ftran(&rhs, &mut out);
        assert!(out.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-10));
        lu.btran(&trhs, &mut out);
        assert!(out.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-10));
        assert!(factorize(n, &ptr, &rows, &vec![0.; values.len()], 0.1).is_none());
    }

    #[test]
    fn changed_basis_resumes_search_after_replay_prefix() {
        let lu = factorize_with_prefix(
            3,
            &[0, 1, 2, 3],
            &[0, 2, 1],
            &[1., 3., 5.],
            0.1,
            &[(0, 0), (1, 1), (2, 2)],
        )
        .unwrap();
        let mut x = [0.; 3];
        lu.ftran(&[1., 10., 9.], &mut x);
        assert_eq!(x, [1., 3., 2.]);
    }
}
