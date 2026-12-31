//! Mutable sparse storage for model editing. Both orientations keep 32-bit
//! coordinates and 64-bit offsets. Growing one vector never moves its peers.
use crate::CscMatrix;

#[derive(Clone, Copy, Default)]
struct Span {
    start: u64,
    len: u32,
    capacity: u32,
}

impl Span {
    fn range(self) -> std::ops::Range<usize> {
        let begin = self.start as usize;
        begin..begin + self.len as usize
    }
}

#[derive(Clone, Default)]
struct View {
    spans: Vec<Span>,
    ids: Vec<u32>,
    values: Vec<f64>,
    abandoned: usize,
}

impl View {
    fn packed(counts: impl Iterator<Item = usize>) -> Self {
        let mut view = Self::default();
        view.extend_empty(counts);
        view
    }

    fn extend_empty(&mut self, counts: impl Iterator<Item = usize>) {
        let mut total = self.ids.len();
        self.spans.extend(counts.map(|count| {
            let start = total;
            total += count;
            Span {
                start: start as u64,
                len: 0,
                capacity: count as u32,
            }
        }));
        self.ids.resize(total, 0);
        self.values.resize(total, 0.);
    }

    #[inline]
    fn entries(&self, i: usize) -> impl ExactSizeIterator<Item = (usize, f64)> + Clone + '_ {
        let r = self.spans[i].range();
        self.ids[r.clone()]
            .iter()
            .zip(&self.values[r])
            .map(|(&j, &v)| (j as usize, v))
    }

    fn reserve_entries(&mut self, i: usize, extra: u32) {
        // Unique coordinates bound the new length by the opposite axis.

        let span = &mut self.spans[i];
        if span.len + extra > span.capacity {
            let old = span.range();
            span.start = self.ids.len() as u64;
            self.abandoned += span.capacity as usize;
            span.capacity = span.capacity.saturating_mul(2).max(2).max(span.len + extra);
            self.ids.extend_from_within(old.clone());
            self.values.extend_from_within(old);
            let end = span.start as usize + span.capacity as usize;
            self.ids.resize(end, 0);
            self.values.resize(end, 0.);
        }
    }

    fn append(&mut self, i: usize, j: usize, v: f64) {
        self.reserve_entries(i, 1);
        let span = &mut self.spans[i];
        let k = span.range().end;
        self.ids[k] = j as u32;
        self.values[k] = v;
        span.len += 1;
    }

    fn set(&mut self, i: usize, j: usize, v: f64) {
        let range = self.spans[i].range();
        if let Some(k) = range.clone().find(|&k| self.ids[k] == j as u32) {
            if v == 0. {
                let last = range.end - 1;
                self.ids[k] = self.ids[last];
                self.values[k] = self.values[last];
                self.spans[i].len -= 1;
            } else {
                self.values[k] = v;
            }
        } else if v != 0. {
            self.append(i, j, v);
        }
    }

    fn compact(&mut self) {
        let mut packed = Self::packed(self.spans.iter().map(|s| s.len as usize));
        for i in 0..self.spans.len() {
            for (j, v) in self.entries(i) {
                packed.append(i, j, v);
            }
        }
        *self = packed;
    }

    fn reclaim(&mut self) {
        // Count discarded spans separately from reserved growth space.
        if self.abandoned > self.ids.len() / 10 * 3 && self.abandoned > 256 {
            self.compact();
        }
    }
}

#[derive(Clone)]
pub struct DynamicSparseMatrix {
    rows: View,
    cols: View,
    nnz: usize,
    epoch: u64,
}

impl DynamicSparseMatrix {
    fn checked_row_lengths(a: &CscMatrix) -> Result<Vec<usize>, String> {
        let (m, n) = (a.nrows, a.ncols);
        if m.max(n) > u32::MAX as usize
            || a.col_ptrs.len() != n + 1
            || a.col_ptrs.first() != Some(&0)
            || a.col_ptrs.last() != Some(&a.values.len())
            || !a.col_ptrs.is_sorted()
            || a.row_indices.len() != a.values.len()
        {
            return Err("invalid CSC dimensions".into());
        }
        let mut counts = vec![0usize; m];
        let mut seen = vec![usize::MAX; m];
        for j in 0..n {
            let (ids, values) = a.col_slice(j);
            for (&i, &v) in ids.iter().zip(values) {
                if i >= m || seen[i] == j || !v.is_finite() {
                    return Err("invalid or duplicate coefficient".into());
                }
                seen[i] = j;
                counts[i] += usize::from(v != 0.);
            }
        }
        Ok(counts)
    }

    pub fn from_csc(a: &CscMatrix) -> Result<Self, String> {
        let counts = Self::checked_row_lengths(a)?;
        let n = a.ncols;
        let mut rows = View::packed(counts.into_iter());
        let mut cols =
            View::packed((0..n).map(|j| a.col_slice(j).1.iter().filter(|&&v| v != 0.).count()));
        for j in 0..n {
            let (ids, values) = a.col_slice(j);
            for (&i, &v) in ids.iter().zip(values) {
                if v != 0. {
                    rows.append(i, j, v);
                    cols.append(j, i, v);
                }
            }
        }
        Ok(Self {
            nnz: cols.ids.len(),
            epoch: 0,
            rows,
            cols,
        })
    }

    /// Generation of logical edits in this matrix. A compaction only
    /// changes physical storage and keeps the generation unchanged.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows.spans.len(), self.cols.spans.len())
    }
    pub fn nnz(&self) -> usize {
        self.nnz
    }
    #[inline]
    pub fn row(&self, i: usize) -> impl ExactSizeIterator<Item = (usize, f64)> + Clone + '_ {
        self.rows.entries(i)
    }
    #[inline]
    pub fn column(&self, j: usize) -> impl ExactSizeIterator<Item = (usize, f64)> + Clone + '_ {
        self.cols.entries(j)
    }

    /// Apply identical diagonal scalings in both orientations without
    /// changing the sparsity pattern or touching unused growth space.
    pub fn scale(&mut self, rows: &[f64], cols: &[f64]) {
        assert_eq!(self.shape(), (rows.len(), cols.len()));
        self.epoch = self.epoch.wrapping_add(1);
        for (view, outer, inner) in [(&mut self.rows, rows, cols), (&mut self.cols, cols, rows)] {
            for (span, &factor) in view.spans.iter().zip(outer) {
                for k in span.range() {
                    view.values[k] *= factor * inner[view.ids[k] as usize];
                }
            }
        }
    }

    pub fn change_coeff(&mut self, i: usize, j: usize, v: f64) -> Result<(), String> {
        let (m, n) = self.shape();
        if i >= m || j >= n || !v.is_finite() {
            return Err("invalid coefficient edit".into());
        }
        self.epoch = self.epoch.wrapping_add(1);
        let before = self.rows.spans[i].len;
        self.rows.set(i, j, v);
        self.cols.set(j, i, v);
        self.nnz = self.nnz - before as usize + self.rows.spans[i].len as usize;
        self.rows.reclaim();
        self.cols.reclaim();
        Ok(())
    }

    fn add(
        primary: &mut View,
        secondary: &mut View,
        entries: &[(usize, f64)],
    ) -> Result<(usize, usize), String> {
        let id = primary.spans.len();
        if id >= u32::MAX as usize
            || entries
                .iter()
                .any(|&(j, v)| j >= secondary.spans.len() || !v.is_finite())
            || entries.windows(2).any(|e| e[0].0 >= e[1].0)
        {
            return Err("expected sorted, unique, finite sparse entries".into());
        }
        let start = primary.ids.len();
        for &(j, v) in entries {
            if v == 0. {
                continue;
            }
            primary.ids.push(j as u32);
            primary.values.push(v);
            secondary.append(j, id, v);
        }
        let len = (primary.ids.len() - start) as u32;
        primary.spans.push(Span {
            start: start as u64,
            len,
            capacity: len,
        });
        secondary.reclaim();
        Ok((id, len as usize))
    }

    /// Append a CSC block without building a temporary dual-view matrix.
    /// Validate every coordinate first. Pack the new row spans together
    /// and grow each incident column at most once for the entire batch.
    pub fn append_rows(&mut self, block: &CscMatrix) -> Result<(), String> {
        let (first, n) = self.shape();
        if n != block.ncols || block.nrows > u32::MAX as usize - first {
            return Err("incompatible row block".into());
        }
        let lengths = Self::checked_row_lengths(block)?;
        if block.nrows == 0 {
            return Ok(());
        }
        let old_len = self.rows.ids.len();
        self.rows.extend_empty(lengths.into_iter());
        for j in 0..n {
            let (ids, values) = block.col_slice(j);
            if ids.is_empty() {
                continue;
            }
            let extra = values.iter().filter(|&&v| v != 0.).count();
            self.cols.reserve_entries(j, extra as u32);
            for (&i, &v) in ids.iter().zip(values) {
                if v != 0. {
                    self.rows.append(first + i, j, v);
                    self.cols.append(j, first + i, v);
                }
            }
        }
        self.nnz += self.rows.ids.len() - old_len;
        self.epoch = self.epoch.wrapping_add(block.nrows as u64);
        self.cols.reclaim();
        Ok(())
    }

    /// Entries must be sorted by strictly increasing column number.
    pub fn add_row(&mut self, entries: &[(usize, f64)]) -> Result<usize, String> {
        let (i, n) = Self::add(&mut self.rows, &mut self.cols, entries)?;
        self.epoch = self.epoch.wrapping_add(1);
        self.nnz += n;
        Ok(i)
    }

    /// Entries must be sorted by strictly increasing row number.
    pub fn add_column(&mut self, entries: &[(usize, f64)]) -> Result<usize, String> {
        let (j, n) = Self::add(&mut self.cols, &mut self.rows, entries)?;
        self.epoch = self.epoch.wrapping_add(1);
        self.nnz += n;
        Ok(j)
    }

    /// Remove strictly increasing row IDs. Survivors retain their order.
    pub fn remove_rows(&mut self, rows: &[usize]) -> Result<(), String> {
        self.remove(rows, true)
    }

    /// Remove strictly increasing column IDs. Survivors retain their order.
    pub fn remove_columns(&mut self, cols: &[usize]) -> Result<(), String> {
        self.remove(cols, false)
    }

    // Move span descriptors in the primary orientation. In the reverse
    // orientation only vectors incident to the renumbered suffix can
    // change. A coefficient deletion can leave a span out of order.
    fn remove(&mut self, ids: &[usize], rows: bool) -> Result<(), String> {
        let Some(&first) = ids.first() else {
            return Ok(());
        };
        let (primary, reverse) = if rows {
            (&mut self.rows, &mut self.cols)
        } else {
            (&mut self.cols, &mut self.rows)
        };
        let n = primary.spans.len();
        if ids[ids.len() - 1] >= n || ids.windows(2).any(|w| w[0] >= w[1]) {
            return Err("expected strictly increasing in-range indices".into());
        }
        let mut map = vec![u32::MAX; n - first];
        let mut touched = vec![false; reverse.spans.len()];
        let mut removed = 0;
        for i in first..n {
            let span = primary.spans[i];
            for &j in &primary.ids[span.range()] {
                touched[j as usize] = true;
            }
            if ids.get(removed) == Some(&i) {
                self.nnz -= span.len as usize;
                primary.abandoned += span.capacity as usize;
                removed += 1;
            } else {
                map[i - first] = (i - removed) as u32;
                primary.spans[i - removed] = span;
            }
        }
        primary.spans.truncate(n - removed);
        for (span, changed) in reverse.spans.iter_mut().zip(touched) {
            if !changed {
                continue;
            }
            let mut dst = span.start as usize;
            for src in span.range() {
                let old = reverse.ids[src] as usize;
                let new = if old < first {
                    old as u32
                } else {
                    map[old - first]
                };
                if new != u32::MAX {
                    reverse.ids[dst] = new;
                    reverse.values[dst] = reverse.values[src];
                    dst += 1;
                }
            }
            span.len = (dst - span.start as usize) as u32;
        }
        primary.reclaim();
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }

    /// Clear a row while keeping all external row numbers stable.
    pub fn clear_row(&mut self, i: usize) {
        for (j, _) in self.rows.entries(i) {
            self.cols.set(j, i, 0.);
        }
        self.epoch = self.epoch.wrapping_add(1);
        self.nnz -= self.rows.spans[i].len as usize;
        self.rows.spans[i].len = 0;
    }

    pub fn clear_column(&mut self, j: usize) {
        for (i, _) in self.cols.entries(j) {
            self.rows.set(i, j, 0.);
        }
        self.epoch = self.epoch.wrapping_add(1);
        self.nnz -= self.cols.spans[j].len as usize;
        self.cols.spans[j].len = 0;
    }

    pub fn compact(&mut self) {
        self.cols.compact();
        self.rows.compact();
    }

    /// Freeze in canonical order for the existing solver kernels.
    pub fn to_csc(&self) -> CscMatrix {
        let (m, n) = self.shape();
        let mut ptr = Vec::with_capacity(n + 1);
        let mut ids = Vec::with_capacity(self.nnz);
        let mut values = Vec::with_capacity(self.nnz);
        let mut col = Vec::new();
        ptr.push(0);
        for j in 0..n {
            col.clear();
            col.extend(self.column(j));
            if !col.is_sorted_by_key(|v| v.0) {
                col.sort_unstable_by_key(|v| v.0);
            }
            for &(i, v) in &col {
                ids.push(i);
                values.push(v);
            }
            ptr.push(ids.len());
        }
        CscMatrix::from_raw(ptr, ids, values, m, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_insert_handles_unsorted_columns_empty_rows_and_prior_edits() {
        let mut matrix = DynamicSparseMatrix::from_csc(&CscMatrix::empty(1, 4)).unwrap();
        matrix.change_coeff(0, 1, 3.).unwrap();
        matrix.change_coeff(0, 2, 7.).unwrap();
        matrix.change_coeff(0, 1, 0.).unwrap();
        let mut reference = matrix.clone();
        let block = CscMatrix::from_raw(
            vec![0, 3, 3, 5, 6],
            vec![3, 0, 2, 0, 3, 1],
            vec![-4., 2., 0., 3., 8., -0.],
            4,
            4,
        );
        for _ in 0..25 {
            matrix.append_rows(&block).unwrap();
            reference.add_row(&[(0, 2.), (2, 3.)]).unwrap();
            reference.add_row(&[]).unwrap();
            reference.add_row(&[]).unwrap();
            reference.add_row(&[(0, -4.), (2, 8.)]).unwrap();
        }
        assert_eq!(matrix.nnz(), reference.nnz());
        assert_eq!(matrix.epoch(), reference.epoch());
        assert_eq!(matrix.shape(), reference.shape());
        for i in 0..matrix.shape().0 {
            assert!(matrix.row(i).eq(reference.row(i)));
        }
        let actual = matrix.to_csc();
        let expected = reference.to_csc();
        assert_eq!(actual.col_ptrs, expected.col_ptrs);
        assert_eq!(actual.row_indices, expected.row_indices);
        assert_eq!(actual.values, expected.values);
    }

    #[test]
    fn malformed_last_column_cannot_partially_install_a_block() {
        let mut matrix = DynamicSparseMatrix::from_csc(&CscMatrix::empty(2, 2)).unwrap();
        matrix.add_row(&[(0, 3.), (1, 4.)]).unwrap();
        let epoch = matrix.epoch();
        matrix.append_rows(&CscMatrix::empty(0, 2)).unwrap();
        assert!(matrix.append_rows(&CscMatrix::empty(2, 1)).is_err());
        let mut block = CscMatrix::from_raw(vec![0, 1, 3], vec![0, 0, 1], vec![2.; 3], 2, 2);
        block.row_indices[2] = 0;
        assert!(matrix.append_rows(&block).is_err());
        block.row_indices[2] = 1;
        block.values[2] = f64::NAN;
        assert!(matrix.append_rows(&block).is_err());
        assert_eq!(matrix.epoch(), epoch);
        assert_eq!(matrix.shape(), (3, 2));
        assert_eq!(matrix.nnz(), 2);
        assert!(matrix.column(0).eq([(2, 3.)]));
        assert!(matrix.column(1).eq([(2, 4.)]));
    }

    #[test]
    fn remove_both_axes_after_unordered_edits() {
        let mut a = DynamicSparseMatrix::from_csc(&CscMatrix::empty(0, 0)).unwrap();
        for _ in 0..34 {
            a.add_column(&[]).unwrap();
        }
        for i in 0..40 {
            let row: Vec<_> = (0..34).map(|j| (j, (100 * i + j + 1) as f64)).collect();
            a.add_row(&row).unwrap();
        }
        // Unsorted spans on both axes after a swap with the last entry.
        a.change_coeff(2, 1, 0.).unwrap();
        let e = a.epoch();
        for ids in [&[1, 1], &[1, 40], &[3, 1]] {
            assert!(a.remove_rows(ids).is_err());
            assert!(a.remove_columns(ids).is_err());
        }
        a.remove_rows(&[]).unwrap();
        assert_eq!(a.epoch(), e);
        a.remove_rows(&(0..40).filter(|i| i % 2 == 1).collect::<Vec<_>>())
            .unwrap();
        a.remove_columns(&[0, 3, 7, 32]).unwrap();
        a.compact();
        assert_eq!(a.epoch(), e + 2);
        assert_eq!(a.shape(), (20, 30));
        assert_eq!(a.nnz(), 599);
        for (j, col) in (0..34).filter(|v| ![0, 3, 7, 32].contains(v)).enumerate() {
            for i in 0..20 {
                let value = (i != 1 || col != 1).then_some((200 * i + col + 1) as f64);
                assert_eq!(a.row(i).find(|t| t.0 == j).map(|t| t.1), value);
                assert_eq!(a.column(j).find(|t| t.0 == i).map(|t| t.1), value);
            }
        }
        a.remove_columns(&(0..30).collect::<Vec<_>>()).unwrap();
        a.remove_rows(&(0..20).collect::<Vec<_>>()).unwrap();
        assert_eq!((a.shape(), a.nnz()), ((0, 0), 0));
        a.add_column(&[]).unwrap();
        a.add_row(&[(0, 3.)]).unwrap();
        assert_eq!(a.to_csc().values, vec![3.]);
    }

    #[test]
    fn synchronize_edits_relocation_and_compaction() {
        let mut a = DynamicSparseMatrix::from_csc(&CscMatrix::empty(0, 0)).unwrap();
        for _ in 0..53 {
            a.add_column(&[]).unwrap();
        }
        for i in 0..73 {
            a.add_row(&[(i % 53, 1.)]).unwrap();
        }
        let mut reference = vec![[0.; 53]; 73];
        for i in 0..73 {
            reference[i][i % 53] = 1.;
        }
        let mut seed = 117u64;
        for k in 0..20000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let i = (seed >> 32) as usize % 73;
            let j = seed as usize % 53;
            let v = ((seed >> 16) % 7) as f64 - 3.;
            a.change_coeff(i, j, v).unwrap();
            reference[i][j] = v;
            if k % 101 == 0 {
                a.clear_row(i);
                reference[i].fill(0.);
            }
            if k % 227 == 0 {
                a.clear_column(j);
                for r in &mut reference {
                    r[j] = 0.;
                }
            }
            if k % 997 == 0 {
                a.compact();
            }
        }
        assert!(a.add_row(&[(1, 2.), (1, 3.)]).is_err());
        assert_eq!(a.shape(), (73, 53));
        let expected = reference.iter().flatten().filter(|&&v| v != 0.).count();
        assert_eq!(a.nnz(), expected);
        for (i, row) in reference.iter().enumerate() {
            for (j, v) in a.row(i) {
                assert_eq!(row[j], v);
            }
        }
        let frozen = a.to_csc();
        assert_eq!(frozen.nnz(), expected);
        for j in 0..53 {
            let (ids, vals) = frozen.col_slice(j);
            assert!(ids.windows(2).all(|w| w[0] < w[1]));
            for (&i, &v) in ids.iter().zip(vals) {
                assert_eq!(reference[i][j], v);
            }
        }
    }
}
