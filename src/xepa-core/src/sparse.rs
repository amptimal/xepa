//! Sparse matrix types for the Xepa solver.
//!
//! Provides Compressed Sparse Column (CSC) and Compressed Sparse Row (CSR) matrix
//! representations with efficient construction from coordinate (COO) format via
//! counting sort, and core operations needed by LP/MIP solvers:
//! matrix-vector products, transposition, format conversion, and row/column scaling.

use std::fmt;

// ---------------------------------------------------------------------------
// Compressed Sparse Column (CSC)
// ---------------------------------------------------------------------------

/// Compressed Sparse Column matrix.
///
/// Stores the matrix column-by-column. For column `j`, the row indices and values
/// are stored in `row_indices[col_ptrs[j]..col_ptrs[j+1]]` and
/// `values[col_ptrs[j]..col_ptrs[j+1]]` respectively.
#[derive(Debug, Clone)]
pub struct CscMatrix {
    /// Column pointers of length `ncols + 1`. `col_ptrs[j]..col_ptrs[j+1]` gives
    /// the index range into `row_indices` and `values` for column `j`.
    pub col_ptrs: Vec<usize>,
    /// Row indices for each non-zero, length `nnz`.
    pub row_indices: Vec<usize>,
    /// Non-zero values, length `nnz`.
    pub values: Vec<f64>,
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
}

impl CscMatrix {
    /// Requires structurally valid CSC offsets and coordinates. Unsorted
    /// indices are legal, but two values at one coordinate are ambiguous.
    pub fn has_duplicate_indices(&self) -> bool {
        let mut last = vec![usize::MAX; self.nrows];
        for j in 0..self.ncols {
            for &i in self.col_slice(j).0 {
                if std::mem::replace(&mut last[i], j) == j {
                    return true;
                }
            }
        }
        false
    }

    /// Create a CSC matrix from coordinate (COO) triplets using counting sort.
    ///
    /// Duplicate entries at the same `(row, col)` are **summed** (standard
    /// finite-element assembly convention). Entries are sorted by column, then by
    /// row within each column.
    ///
    /// # Panics
    ///
    /// Panics if `row_indices`, `col_indices`, and `values` have different lengths,
    /// or if any index is out of bounds.
    pub fn from_coo(
        row_indices: &[usize],
        col_indices: &[usize],
        values: &[f64],
        nrows: usize,
        ncols: usize,
    ) -> Self {
        let nnz_input = values.len();
        assert_eq!(row_indices.len(), nnz_input, "row_indices length mismatch");
        assert_eq!(col_indices.len(), nnz_input, "col_indices length mismatch");

        // --- Phase 1: count entries per column ---
        let mut col_counts = vec![0usize; ncols + 1];
        for &c in col_indices {
            assert!(c < ncols, "column index {c} out of bounds (ncols={ncols})");
            col_counts[c + 1] += 1;
        }
        // prefix sum to get col_ptrs
        for j in 1..=ncols {
            col_counts[j] += col_counts[j - 1];
        }

        // --- Phase 2: scatter COO entries into CSC arrays via counting sort ---
        let mut out_row = vec![0usize; nnz_input];
        let mut out_val = vec![0.0f64; nnz_input];
        // `write_pos` tracks next write position for each column (starts as copy of col_ptrs)
        let mut write_pos = col_counts[..ncols].to_vec();

        for i in 0..nnz_input {
            let c = col_indices[i];
            let pos = write_pos[c];
            out_row[pos] = row_indices[i];
            out_val[pos] = values[i];
            write_pos[c] += 1;
        }

        Self::compact_columns(col_counts, out_row, out_val, nrows)
    }

    /// MPS typically visits each column only once. In that case the input
    /// arrays are already grouped and can become CSC storage directly.
    pub(crate) fn from_owned_coo(
        rows: Vec<usize>,
        cols: Vec<usize>,
        values: Vec<f64>,
        nrows: usize,
        ncols: usize,
    ) -> Self {
        assert_eq!(cols.len(), rows.len());
        assert_eq!(cols.len(), values.len());
        if !cols.is_sorted() {
            return Self::from_coo(&rows, &cols, &values, nrows, ncols);
        }
        let mut ptr = Vec::with_capacity(ncols + 1);
        for (i, &col) in cols.iter().enumerate() {
            assert!(col < ncols);
            if col >= ptr.len() {
                ptr.resize(col + 1, i);
            }
        }
        ptr.resize(ncols + 1, rows.len());
        drop(cols);
        Self::compact_columns(ptr, rows, values, nrows)
    }

    // Compact leftward. Writing a finished column cannot overwrite input
    // belonging to a later column. Keep the original duplicate summation
    // order, including cancellation to zero, on unsorted columns.
    /// Canonicalize owned CSC storage, sorting and merging duplicates.
    /// Requires monotone column offsets spanning both input arrays.
    pub fn compact_columns(
        mut ptr: Vec<usize>,
        mut rows: Vec<usize>,
        mut values: Vec<f64>,
        nrows: usize,
    ) -> Self {
        let ncols = ptr.len() - 1;
        let mut pairs = Vec::new();
        let mut write = 0;
        for j in 0..ncols {
            let (start, end) = (ptr[j], ptr[j + 1]);
            ptr[j] = write;
            if start == end {
                continue;
            }
            let mut ordered = true;
            for k in start..end {
                assert!(rows[k] < nrows);
                ordered &= values[k] != 0. && (k == start || rows[k - 1] < rows[k]);
            }
            if ordered {
                if write != start {
                    rows.copy_within(start..end, write);
                    values.copy_within(start..end, write);
                }
                write += end - start;
                continue;
            }
            pairs.clear();
            pairs.extend((start..end).map(|k| (rows[k], values[k])));
            pairs.sort_by_key(|&(r, _)| r);
            let mut it = pairs.iter().copied().peekable();
            while let Some((row, mut value)) = it.next() {
                while let Some((_, v)) = it.next_if(|&(r, _)| r == row) {
                    value += v;
                }
                if value != 0. {
                    rows[write] = row;
                    values[write] = value;
                    write += 1;
                }
            }
        }
        ptr[ncols] = write;
        rows.truncate(write);
        values.truncate(write);
        Self {
            col_ptrs: ptr,
            row_indices: rows,
            values,
            nrows,
            ncols,
        }
    }

    /// Create a CSC matrix from pre-validated CSC arrays.
    ///
    /// The caller must guarantee that:
    /// - `col_ptrs.len() == ncols + 1`
    /// - `row_indices.len() == values.len() == col_ptrs[ncols]`
    /// - Row indices within each column are sorted and in `0..nrows`
    pub fn from_raw(
        col_ptrs: Vec<usize>,
        row_indices: Vec<usize>,
        values: Vec<f64>,
        nrows: usize,
        ncols: usize,
    ) -> Self {
        debug_assert_eq!(col_ptrs.len(), ncols + 1);
        debug_assert_eq!(row_indices.len(), values.len());
        debug_assert_eq!(row_indices.len(), col_ptrs[ncols]);
        Self {
            col_ptrs,
            row_indices,
            values,
            nrows,
            ncols,
        }
    }

    /// Create an empty CSC matrix with the given dimensions.
    pub fn empty(nrows: usize, ncols: usize) -> Self {
        Self {
            col_ptrs: vec![0; ncols + 1],
            row_indices: Vec::new(),
            values: Vec::new(),
            nrows,
            ncols,
        }
    }

    /// Number of structural non-zeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns the row indices and values for column `j`.
    ///
    /// # Panics
    ///
    /// Panics if `j >= ncols`.
    #[inline]
    pub fn col_slice(&self, j: usize) -> (&[usize], &[f64]) {
        assert!(j < self.ncols, "column index {j} out of bounds");
        let start = self.col_ptrs[j];
        let end = self.col_ptrs[j + 1];
        (&self.row_indices[start..end], &self.values[start..end])
    }

    /// Compute `y = A * x`.
    ///
    /// `x` must have length `ncols`, `y` must have length `nrows`.
    /// `y` is zeroed before accumulation.
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.ncols, "x length must equal ncols");
        assert_eq!(y.len(), self.nrows, "y length must equal nrows");

        y.fill(0.0);
        for j in 0..self.ncols {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            let start = self.col_ptrs[j];
            let end = self.col_ptrs[j + 1];
            for k in start..end {
                y[self.row_indices[k]] += self.values[k] * xj;
            }
        }
    }

    /// Compute `y = A^T * x`.
    ///
    /// `x` must have length `nrows`, `y` must have length `ncols`.
    /// `y` is zeroed before accumulation.
    pub fn matvec_transpose(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.nrows, "x length must equal nrows");
        assert_eq!(y.len(), self.ncols, "y length must equal ncols");

        y.fill(0.0);
        for j in 0..self.ncols {
            let start = self.col_ptrs[j];
            let end = self.col_ptrs[j + 1];
            let mut sum = 0.0;
            for k in start..end {
                sum += self.values[k] * x[self.row_indices[k]];
            }
            y[j] = sum;
        }
    }

    /// Transpose this matrix, producing a new CSC matrix representing `A^T`.
    ///
    /// Uses counting sort (equivalent to CSC -> CSR -> interpret-as-CSC).
    pub fn transpose(&self) -> CscMatrix {
        let nnz = self.nnz();
        // The transpose of an (nrows x ncols) CSC is an (ncols x nrows) CSC.
        // That is the same as converting this CSC to CSR and reinterpreting.
        let t_nrows = self.ncols;
        let t_ncols = self.nrows;

        if nnz == 0 {
            return CscMatrix::empty(t_nrows, t_ncols);
        }

        // Count entries per row of the original matrix (= per column of transpose)
        let mut counts = vec![0usize; t_ncols + 1];
        for &r in &self.row_indices {
            counts[r + 1] += 1;
        }
        for i in 1..=t_ncols {
            counts[i] += counts[i - 1];
        }

        let mut t_row_indices = vec![0usize; nnz];
        let mut t_values = vec![0.0f64; nnz];
        let mut write_pos = counts[..t_ncols].to_vec();

        for j in 0..self.ncols {
            let start = self.col_ptrs[j];
            let end = self.col_ptrs[j + 1];
            for k in start..end {
                let r = self.row_indices[k];
                let pos = write_pos[r];
                t_row_indices[pos] = j; // original column becomes row in transpose
                t_values[pos] = self.values[k];
                write_pos[r] += 1;
            }
        }

        CscMatrix {
            col_ptrs: counts,
            row_indices: t_row_indices,
            values: t_values,
            nrows: t_nrows,
            ncols: t_ncols,
        }
    }

    /// Convert this CSC matrix to CSR format.
    pub fn to_csr(&self) -> CsrMatrix {
        let nnz = self.nnz();

        if nnz == 0 {
            return CsrMatrix::empty(self.nrows, self.ncols);
        }

        // Count entries per row
        let mut row_counts = vec![0usize; self.nrows + 1];
        for &r in &self.row_indices {
            row_counts[r + 1] += 1;
        }
        for i in 1..=self.nrows {
            row_counts[i] += row_counts[i - 1];
        }

        let mut csr_col = vec![0usize; nnz];
        let mut csr_val = vec![0.0f64; nnz];
        let mut write_pos = row_counts[..self.nrows].to_vec();

        for j in 0..self.ncols {
            let start = self.col_ptrs[j];
            let end = self.col_ptrs[j + 1];
            for k in start..end {
                let r = self.row_indices[k];
                let pos = write_pos[r];
                csr_col[pos] = j;
                csr_val[pos] = self.values[k];
                write_pos[r] += 1;
            }
        }

        CsrMatrix {
            row_ptrs: row_counts,
            col_indices: csr_col,
            values: csr_val,
            nrows: self.nrows,
            ncols: self.ncols,
        }
    }

    /// Scale each row `i` by `scale[i]`.
    ///
    /// This is equivalent to left-multiplying by `diag(scale)`.
    pub fn scale_rows(&mut self, scale: &[f64]) {
        assert_eq!(scale.len(), self.nrows, "scale length must equal nrows");
        for v_idx in 0..self.nnz() {
            let r = self.row_indices[v_idx];
            self.values[v_idx] *= scale[r];
        }
    }

    /// Scale each column `j` by `scale[j]`.
    ///
    /// This is equivalent to right-multiplying by `diag(scale)`.
    pub fn scale_cols(&mut self, scale: &[f64]) {
        assert_eq!(scale.len(), self.ncols, "scale length must equal ncols");
        for j in 0..self.ncols {
            let s = scale[j];
            let start = self.col_ptrs[j];
            let end = self.col_ptrs[j + 1];
            for k in start..end {
                self.values[k] *= s;
            }
        }
    }
}

impl fmt::Display for CscMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CscMatrix({}x{}, nnz={})",
            self.nrows,
            self.ncols,
            self.nnz()
        )
    }
}

// ---------------------------------------------------------------------------
// Compressed Sparse Row (CSR)
// ---------------------------------------------------------------------------

/// Compressed Sparse Row matrix.
///
/// Stores the matrix row-by-row. For row `i`, the column indices and values are
/// stored in `col_indices[row_ptrs[i]..row_ptrs[i+1]]` and
/// `values[row_ptrs[i]..row_ptrs[i+1]]` respectively.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    /// Row pointers of length `nrows + 1`.
    pub row_ptrs: Vec<usize>,
    /// Column indices for each non-zero, length `nnz`.
    pub col_indices: Vec<usize>,
    /// Non-zero values, length `nnz`.
    pub values: Vec<f64>,
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
}

impl CsrMatrix {
    /// Create a CSR matrix from coordinate (COO) triplets using counting sort.
    ///
    /// Duplicate entries at the same `(row, col)` are summed.
    pub fn from_coo(
        row_indices: &[usize],
        col_indices: &[usize],
        values: &[f64],
        nrows: usize,
        ncols: usize,
    ) -> Self {
        let nnz_input = values.len();
        assert_eq!(row_indices.len(), nnz_input, "row_indices length mismatch");
        assert_eq!(col_indices.len(), nnz_input, "col_indices length mismatch");

        // Count entries per row
        let mut row_counts = vec![0usize; nrows + 1];
        for &r in row_indices {
            assert!(r < nrows, "row index {r} out of bounds (nrows={nrows})");
            row_counts[r + 1] += 1;
        }
        for i in 1..=nrows {
            row_counts[i] += row_counts[i - 1];
        }

        // Scatter into position
        let mut out_col = vec![0usize; nnz_input];
        let mut out_val = vec![0.0f64; nnz_input];
        let mut write_pos = row_counts[..nrows].to_vec();

        for i in 0..nnz_input {
            let r = row_indices[i];
            let pos = write_pos[r];
            out_col[pos] = col_indices[i];
            out_val[pos] = values[i];
            write_pos[r] += 1;
        }

        let row_ptrs = row_counts;

        // Sort columns within each row and merge duplicates
        let mut final_col: Vec<usize> = Vec::with_capacity(nnz_input);
        let mut final_val: Vec<f64> = Vec::with_capacity(nnz_input);
        let mut new_row_ptrs: Vec<usize> = Vec::with_capacity(nrows + 1);
        new_row_ptrs.push(0);

        for i in 0..nrows {
            let start = row_ptrs[i];
            let end = row_ptrs[i + 1];
            let len = end - start;

            if len == 0 {
                new_row_ptrs.push(final_col.len());
                continue;
            }

            let mut pairs: Vec<(usize, f64)> =
                (start..end).map(|k| (out_col[k], out_val[k])).collect();
            pairs.sort_by_key(|&(c, _)| c);

            let mut prev_col = pairs[0].0;
            assert!(
                prev_col < ncols,
                "column index {} out of bounds (ncols={ncols})",
                prev_col
            );
            let mut acc = pairs[0].1;

            for &(c, v) in &pairs[1..] {
                assert!(c < ncols, "column index {c} out of bounds (ncols={ncols})");
                if c == prev_col {
                    acc += v;
                } else {
                    if acc != 0.0 {
                        final_col.push(prev_col);
                        final_val.push(acc);
                    }
                    prev_col = c;
                    acc = v;
                }
            }
            if acc != 0.0 {
                final_col.push(prev_col);
                final_val.push(acc);
            }

            new_row_ptrs.push(final_col.len());
        }

        Self {
            row_ptrs: new_row_ptrs,
            col_indices: final_col,
            values: final_val,
            nrows,
            ncols,
        }
    }

    /// Create a CSR matrix from pre-validated CSR arrays.
    pub fn from_raw(
        row_ptrs: Vec<usize>,
        col_indices: Vec<usize>,
        values: Vec<f64>,
        nrows: usize,
        ncols: usize,
    ) -> Self {
        debug_assert_eq!(row_ptrs.len(), nrows + 1);
        debug_assert_eq!(col_indices.len(), values.len());
        debug_assert_eq!(col_indices.len(), row_ptrs[nrows]);
        Self {
            row_ptrs,
            col_indices,
            values,
            nrows,
            ncols,
        }
    }

    /// Create an empty CSR matrix with the given dimensions.
    pub fn empty(nrows: usize, ncols: usize) -> Self {
        Self {
            row_ptrs: vec![0; nrows + 1],
            col_indices: Vec::new(),
            values: Vec::new(),
            nrows,
            ncols,
        }
    }

    /// Number of structural non-zeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns the column indices and values for row `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= nrows`.
    #[inline]
    pub fn row_slice(&self, i: usize) -> (&[usize], &[f64]) {
        assert!(i < self.nrows, "row index {i} out of bounds");
        let start = self.row_ptrs[i];
        let end = self.row_ptrs[i + 1];
        (&self.col_indices[start..end], &self.values[start..end])
    }

    /// Compute `y = A * x`.
    ///
    /// `x` must have length `ncols`, `y` must have length `nrows`.
    /// `y` is zeroed before accumulation.
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.ncols, "x length must equal ncols");
        assert_eq!(y.len(), self.nrows, "y length must equal nrows");

        for i in 0..self.nrows {
            let start = self.row_ptrs[i];
            let end = self.row_ptrs[i + 1];
            let mut sum = 0.0;
            for k in start..end {
                sum += self.values[k] * x[self.col_indices[k]];
            }
            y[i] = sum;
        }
    }

    /// Compute `y = A^T * x`.
    ///
    /// `x` must have length `nrows`, `y` must have length `ncols`.
    /// `y` is zeroed before accumulation.
    pub fn matvec_transpose(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.nrows, "x length must equal nrows");
        assert_eq!(y.len(), self.ncols, "y length must equal ncols");

        y.fill(0.0);
        for i in 0..self.nrows {
            let xi = x[i];
            if xi == 0.0 {
                continue;
            }
            let start = self.row_ptrs[i];
            let end = self.row_ptrs[i + 1];
            for k in start..end {
                y[self.col_indices[k]] += self.values[k] * xi;
            }
        }
    }

    /// Transpose this matrix, producing a new CSR matrix representing `A^T`.
    pub fn transpose(&self) -> CsrMatrix {
        let nnz = self.nnz();
        let t_nrows = self.ncols;
        let t_ncols = self.nrows;

        if nnz == 0 {
            return CsrMatrix::empty(t_nrows, t_ncols);
        }

        // Count entries per column of original (= per row of transpose)
        let mut counts = vec![0usize; t_nrows + 1];
        for &c in &self.col_indices {
            counts[c + 1] += 1;
        }
        for i in 1..=t_nrows {
            counts[i] += counts[i - 1];
        }

        let mut t_col_indices = vec![0usize; nnz];
        let mut t_values = vec![0.0f64; nnz];
        let mut write_pos = counts[..t_nrows].to_vec();

        for i in 0..self.nrows {
            let start = self.row_ptrs[i];
            let end = self.row_ptrs[i + 1];
            for k in start..end {
                let c = self.col_indices[k];
                let pos = write_pos[c];
                t_col_indices[pos] = i;
                t_values[pos] = self.values[k];
                write_pos[c] += 1;
            }
        }

        CsrMatrix {
            row_ptrs: counts,
            col_indices: t_col_indices,
            values: t_values,
            nrows: t_nrows,
            ncols: t_ncols,
        }
    }

    /// Convert this CSR matrix to CSC format.
    pub fn to_csc(&self) -> CscMatrix {
        let nnz = self.nnz();

        if nnz == 0 {
            return CscMatrix::empty(self.nrows, self.ncols);
        }

        // Count entries per column
        let mut col_counts = vec![0usize; self.ncols + 1];
        for &c in &self.col_indices {
            col_counts[c + 1] += 1;
        }
        for j in 1..=self.ncols {
            col_counts[j] += col_counts[j - 1];
        }

        let mut csc_row = vec![0usize; nnz];
        let mut csc_val = vec![0.0f64; nnz];
        let mut write_pos = col_counts[..self.ncols].to_vec();

        for i in 0..self.nrows {
            let start = self.row_ptrs[i];
            let end = self.row_ptrs[i + 1];
            for k in start..end {
                let c = self.col_indices[k];
                let pos = write_pos[c];
                csc_row[pos] = i;
                csc_val[pos] = self.values[k];
                write_pos[c] += 1;
            }
        }

        CscMatrix {
            col_ptrs: col_counts,
            row_indices: csc_row,
            values: csc_val,
            nrows: self.nrows,
            ncols: self.ncols,
        }
    }

    /// Scale each row `i` by `scale[i]`.
    pub fn scale_rows(&mut self, scale: &[f64]) {
        assert_eq!(scale.len(), self.nrows, "scale length must equal nrows");
        for i in 0..self.nrows {
            let s = scale[i];
            let start = self.row_ptrs[i];
            let end = self.row_ptrs[i + 1];
            for k in start..end {
                self.values[k] *= s;
            }
        }
    }

    /// Scale each column `j` by `scale[j]`.
    pub fn scale_cols(&mut self, scale: &[f64]) {
        assert_eq!(scale.len(), self.ncols, "scale length must equal ncols");
        for v_idx in 0..self.nnz() {
            let c = self.col_indices[v_idx];
            self.values[v_idx] *= scale[c];
        }
    }
}

impl fmt::Display for CsrMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CsrMatrix({}x{}, nnz={})",
            self.nrows,
            self.ncols,
            self.nnz()
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: build a small 3x3 test matrix:
    ///   [ 1  0  2 ]
    ///   [ 0  3  0 ]
    ///   [ 4  0  5 ]
    fn sample_coo() -> (Vec<usize>, Vec<usize>, Vec<f64>, usize, usize) {
        let rows = vec![0, 0, 1, 2, 2];
        let cols = vec![0, 2, 1, 0, 2];
        let vals = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        (rows, cols, vals, 3, 3)
    }

    #[test]
    fn duplicate_sums_preserve_input_order_in_both_orientations() {
        let mut indices = Vec::new();
        let mut values = Vec::new();
        for v in [1e20, -1e20, 1.] {
            for i in (0..128).rev() {
                indices.push(i);
                values.push(v);
            }
        }
        let zeros = vec![0; indices.len()];
        let a = CscMatrix::from_coo(&indices, &zeros, &values, 128, 1);
        let b = CsrMatrix::from_coo(&zeros, &indices, &values, 1, 128);
        assert_eq!(a.values, vec![1.; 128]);
        assert_eq!(a.values, b.values);
    }

    #[test]
    fn csc_from_coo_basic() {
        let (rows, cols, vals, nr, nc) = sample_coo();
        let csc = CscMatrix::from_coo(&rows, &cols, &vals, nr, nc);

        assert_eq!(csc.nrows, 3);
        assert_eq!(csc.ncols, 3);
        assert_eq!(csc.nnz(), 5);

        // column 0: rows [0,2] vals [1,4]
        let (ri, rv) = csc.col_slice(0);
        assert_eq!(ri, &[0, 2]);
        assert_eq!(rv, &[1.0, 4.0]);

        // column 1: rows [1] vals [3]
        let (ri, rv) = csc.col_slice(1);
        assert_eq!(ri, &[1]);
        assert_eq!(rv, &[3.0]);

        // column 2: rows [0,2] vals [2,5]
        let (ri, rv) = csc.col_slice(2);
        assert_eq!(ri, &[0, 2]);
        assert_eq!(rv, &[2.0, 5.0]);
    }

    #[test]
    fn csc_from_coo_duplicates_summed() {
        let rows = vec![0, 0, 1];
        let cols = vec![0, 0, 1];
        let vals = vec![1.0, 2.0, 3.0];
        let csc = CscMatrix::from_coo(&rows, &cols, &vals, 2, 2);

        // (0,0) should be 1+2=3
        let (ri, rv) = csc.col_slice(0);
        assert_eq!(ri, &[0]);
        assert_eq!(rv, &[3.0]);
    }

    #[test]
    fn csc_matvec() {
        let (rows, cols, vals, nr, nc) = sample_coo();
        let csc = CscMatrix::from_coo(&rows, &cols, &vals, nr, nc);
        let x = vec![1.0, 2.0, 3.0];
        let mut y = vec![0.0; 3];
        csc.matvec(&x, &mut y);
        // y = [1*1+0*2+2*3, 0*1+3*2+0*3, 4*1+0*2+5*3] = [7, 6, 19]
        assert_eq!(y, vec![7.0, 6.0, 19.0]);
    }

    #[test]
    fn csc_matvec_transpose() {
        let (rows, cols, vals, nr, nc) = sample_coo();
        let csc = CscMatrix::from_coo(&rows, &cols, &vals, nr, nc);
        let x = vec![1.0, 2.0, 3.0];
        let mut y = vec![0.0; 3];
        csc.matvec_transpose(&x, &mut y);
        // y = A^T * x
        // A^T = [[1,0,4],[0,3,0],[2,0,5]]
        // y = [1*1+0*2+4*3, 0*1+3*2+0*3, 2*1+0*2+5*3] = [13, 6, 17]
        assert_eq!(y, vec![13.0, 6.0, 17.0]);
    }

    #[test]
    fn csc_transpose() {
        let (rows, cols, vals, nr, nc) = sample_coo();
        let csc = CscMatrix::from_coo(&rows, &cols, &vals, nr, nc);
        let at = csc.transpose();

        assert_eq!(at.nrows, 3);
        assert_eq!(at.ncols, 3);
        assert_eq!(at.nnz(), 5);

        // A^T column 0 = A row 0 = [(0,1), (2,2)]
        let (ri, rv) = at.col_slice(0);
        assert_eq!(ri, &[0, 2]);
        assert_eq!(rv, &[1.0, 2.0]);

        // A^T column 1 = A row 1 = [(1,3)]
        let (ri, rv) = at.col_slice(1);
        assert_eq!(ri, &[1]);
        assert_eq!(rv, &[3.0]);

        // A^T column 2 = A row 2 = [(0,4), (2,5)]
        let (ri, rv) = at.col_slice(2);
        assert_eq!(ri, &[0, 2]);
        assert_eq!(rv, &[4.0, 5.0]);
    }

    #[test]
    fn csc_to_csr_roundtrip() {
        let (rows, cols, vals, nr, nc) = sample_coo();
        let csc = CscMatrix::from_coo(&rows, &cols, &vals, nr, nc);
        let csr = csc.to_csr();

        assert_eq!(csr.nrows, 3);
        assert_eq!(csr.ncols, 3);
        assert_eq!(csr.nnz(), 5);

        // row 0: cols [0,2] vals [1,2]
        let (ci, cv) = csr.row_slice(0);
        assert_eq!(ci, &[0, 2]);
        assert_eq!(cv, &[1.0, 2.0]);

        // row 1: cols [1] vals [3]
        let (ci, cv) = csr.row_slice(1);
        assert_eq!(ci, &[1]);
        assert_eq!(cv, &[3.0]);

        // row 2: cols [0,2] vals [4,5]
        let (ci, cv) = csr.row_slice(2);
        assert_eq!(ci, &[0, 2]);
        assert_eq!(cv, &[4.0, 5.0]);

        // Convert back to CSC and verify
        let csc2 = csr.to_csc();
        assert_eq!(csc2.col_ptrs, csc.col_ptrs);
        assert_eq!(csc2.row_indices, csc.row_indices);
        assert_eq!(csc2.values, csc.values);
    }

    #[test]
    fn csr_matvec() {
        let (rows, cols, vals, nr, nc) = sample_coo();
        let csr = CsrMatrix::from_coo(&rows, &cols, &vals, nr, nc);
        let x = vec![1.0, 2.0, 3.0];
        let mut y = vec![0.0; 3];
        csr.matvec(&x, &mut y);
        assert_eq!(y, vec![7.0, 6.0, 19.0]);
    }

    #[test]
    fn csr_matvec_transpose() {
        let (rows, cols, vals, nr, nc) = sample_coo();
        let csr = CsrMatrix::from_coo(&rows, &cols, &vals, nr, nc);
        let x = vec![1.0, 2.0, 3.0];
        let mut y = vec![0.0; 3];
        csr.matvec_transpose(&x, &mut y);
        assert_eq!(y, vec![13.0, 6.0, 17.0]);
    }

    #[test]
    fn empty_matrix_operations() {
        let csc = CscMatrix::empty(5, 3);
        assert_eq!(csc.nnz(), 0);
        assert_eq!(csc.nrows, 5);
        assert_eq!(csc.ncols, 3);

        let mut y = vec![0.0; 5];
        csc.matvec(&[1.0, 2.0, 3.0], &mut y);
        assert_eq!(y, vec![0.0; 5]);

        let t = csc.transpose();
        assert_eq!(t.nrows, 3);
        assert_eq!(t.ncols, 5);
        assert_eq!(t.nnz(), 0);
    }

    #[test]
    fn scale_rows_cols_csc() {
        let (rows, cols, vals, nr, nc) = sample_coo();
        let mut csc = CscMatrix::from_coo(&rows, &cols, &vals, nr, nc);

        csc.scale_rows(&[2.0, 1.0, 0.5]);
        // col 0: row 0 -> 1*2=2, row 2 -> 4*0.5=2
        let (_, rv) = csc.col_slice(0);
        assert_eq!(rv, &[2.0, 2.0]);

        // col 1: row 1 -> 3*1=3
        let (_, rv) = csc.col_slice(1);
        assert_eq!(rv, &[3.0]);

        // col 2: row 0 -> 2*2=4, row 2 -> 5*0.5=2.5
        let (_, rv) = csc.col_slice(2);
        assert_eq!(rv, &[4.0, 2.5]);
    }

    #[test]
    fn scale_cols_csc() {
        let (rows, cols, vals, nr, nc) = sample_coo();
        let mut csc = CscMatrix::from_coo(&rows, &cols, &vals, nr, nc);

        csc.scale_cols(&[10.0, 1.0, 0.1]);
        let (_, rv) = csc.col_slice(0);
        assert_eq!(rv, &[10.0, 40.0]);

        let (_, rv) = csc.col_slice(1);
        assert_eq!(rv, &[3.0]);

        let (_, rv) = csc.col_slice(2);
        let expected = vec![0.2, 0.5];
        for (a, b) in rv.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn display_formatting() {
        let csc = CscMatrix::empty(10, 20);
        assert_eq!(format!("{csc}"), "CscMatrix(10x20, nnz=0)");

        let csr = CsrMatrix::empty(5, 8);
        assert_eq!(format!("{csr}"), "CsrMatrix(5x8, nnz=0)");
    }

    #[test]
    fn grouped_triplets_compact_across_empty_columns_and_cancellations() {
        let mut seed = 431u64;
        for n in 1..64 {
            let mut triples = Vec::new();
            let mut dense = vec![vec![0.; 17]; n];
            for _ in 0..(n * 20) {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let j = (seed as usize >> 13) % n;
                if j % 5 == 0 {
                    continue;
                }
                let i = (seed as usize >> 7) % 17;
                let v = (seed % 9) as f64 - 4.;
                dense[j][i] += v;
                triples.push((j, i, v));
            }
            for grouped in [false, true] {
                if grouped {
                    triples.sort_by_key(|v| v.0);
                }
                let a = CscMatrix::from_owned_coo(
                    triples.iter().map(|t| t.1).collect(),
                    triples.iter().map(|t| t.0).collect(),
                    triples.iter().map(|t| t.2).collect(),
                    17,
                    n,
                );
                for (j, col) in dense.iter().enumerate() {
                    let (rows, values) = a.col_slice(j);
                    let want: Vec<_> = col
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(_, v)| v != 0.)
                        .collect();
                    assert_eq!(
                        rows.iter()
                            .copied()
                            .zip(values.iter().copied())
                            .collect::<Vec<_>>(),
                        want
                    );
                }
            }
        }
    }
}
