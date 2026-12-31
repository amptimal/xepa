//! Forrest–Tomlin basis maintenance for long runs of sparse pivots.
//!
//! Factor coordinates are stable. After replacing column k of U by
//! the spike s, move row and column k to the end of the triangular
//! order. The row operation v^T = Ukk e_k^T U^-1 has v[k]=1 and
//! annihilates the rest of that row. The new diagonal is v^T s.
//! Store that row operation between L and U, and actually replace the
//! column of U. Unit BTRAN already computes v / Ukk for dual pushes.

use super::SparseLU;
use super::hyper::Frontier;

#[derive(Clone)]
struct Vector {
    values: Vec<f64>,
    support: Vec<usize>,
}

impl Vector {
    fn new(n: usize) -> Self {
        Self {
            values: vec![0.; n],
            support: Vec::new(),
        }
    }

    fn clear(&mut self) {
        for i in self.support.drain(..) {
            self.values[i] = 0.;
        }
    }
}

#[derive(Clone)]
struct Scratch {
    pending: Frontier,
    marked: Vec<bool>,
    work: Vec<f64>,
}

impl Scratch {
    fn new(n: usize) -> Self {
        Self {
            pending: Frontier::new(n),
            marked: vec![false; n],
            work: vec![0.; n],
        }
    }
}

/// Scratch for an immutable factor. Each simplex pricing worker owns its
/// own vectors. Crossover can instead retain the last spike and pivot row.
pub(super) struct Indexed {
    pass: Scratch,
    intermediate: Vector,
}

impl Indexed {
    pub(super) fn new(n: usize) -> Self {
        Self {
            pass: Scratch::new(n),
            intermediate: Vector::new(n),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Entry {
    index: u32,
    generation: u32,
    value: f64,
}

/// Contiguous row or column runs. Initial capacities come directly from
/// the factor, including the space vacated by the diagonal. A spike grows
/// only its affected runs. Retired ranges are reclaimed at refactorization.
#[derive(Clone, Copy)]
struct Run {
    offset: usize,
    len: u32,
    capacity: u32,
}

#[derive(Clone)]
struct Adjacency {
    runs: Vec<Run>,
    entries: Vec<Entry>,
}

impl Adjacency {
    fn new(ptr: &[usize]) -> Self {
        let runs = ptr
            .windows(2)
            .map(|w| Run {
                offset: w[0],
                len: 0,
                capacity: u32::try_from(w[1] - w[0]).expect("factor run too large"),
            })
            .collect();
        Self {
            runs,
            entries: vec![Entry::default(); ptr.last().copied().unwrap_or(0)],
        }
    }

    fn clear(&mut self, i: usize) {
        self.runs[i].len = 0;
    }

    #[inline]
    fn push(&mut self, i: usize, entry: Entry) {
        let run = &mut self.runs[i];
        if run.len == run.capacity {
            let offset = self.entries.len();
            let capacity = run.capacity.saturating_mul(2).max(2);
            assert!(capacity > run.len);
            self.entries
                .resize(offset + capacity as usize, Entry::default());
            self.entries
                .copy_within(run.offset..run.offset + run.len as usize, offset);
            run.offset = offset;
            run.capacity = capacity;
        }
        self.entries[run.offset + run.len as usize] = entry;
        run.len += 1;
    }
}

impl std::ops::Index<usize> for Adjacency {
    type Output = [Entry];

    #[inline]
    fn index(&self, i: usize) -> &[Entry] {
        let run = self.runs[i];
        &self.entries[run.offset..run.offset + run.len as usize]
    }
}

#[derive(Clone)]
struct Transform {
    pivot: usize,
    terms: Vec<(usize, f64)>,
}

/// Inverted index of the coordinates read by each row operation.
/// Each list runs from newest to oldest, so scheduling can stop at the
/// transform that produced a coordinate. No allocations per list.
#[derive(Clone, Default)]
struct Dependencies {
    head: Vec<u32>,
    links: Vec<(u32, u32)>,
}

impl Dependencies {
    fn append(&mut self, n: usize, step: usize, terms: &[(usize, f64)]) {
        // Both counts are bounded by the refactor policy. Index zero
        // is the empty list, with a one-based link for every term.
        if terms.is_empty() {
            return;
        }
        if self.head.is_empty() {
            self.head.resize(n, 0);
        }
        for &(j, _) in terms {
            self.links.push((step as u32, self.head[j]));
            self.head[j] = self.links.len() as u32;
        }
    }

    #[inline]
    fn schedule(&self, j: usize, first: usize, pending: &mut Frontier) {
        let mut link = self.head[j];
        while link != 0 {
            let (step, previous) = self.links[link as usize - 1];
            if (step as usize) < first {
                break;
            }
            pending.add(step as usize);
            link = previous;
        }
    }
}

#[derive(Clone)]
struct Factors {
    // A cleared row or column invalidates entries in the opposite
    // adjacency via their generation. Stale ranks are skipped similarly.
    rows: Adjacency,
    cols: Adjacency,
    version: Vec<u32>,
    order: Vec<usize>,
    rank: Vec<usize>,
    diag: Vec<f64>,
    transforms: Vec<Transform>,
    reads: Dependencies,
}

#[derive(Clone)]
pub(crate) struct ForrestTomlin {
    factors: Factors,
    pass: Scratch,
    spike: Vector,
    row: Vector,
    indices: Vec<usize>,
    values: Vec<f64>,
    cached: Option<usize>,
    fill: usize,
}

impl ForrestTomlin {
    pub(crate) fn new(lu: &SparseLU) -> Self {
        assert!(lu.ft_etas.is_empty() && lu.m <= u32::MAX as usize);
        let n = lu.m;
        let mut rows = Adjacency::new(&lu.u_row_ptr);
        let mut cols = Adjacency::new(&lu.u_col_ptr);
        for i in 0..n {
            for t in lu.u_row_ptr[i]..lu.u_row_ptr[i + 1] {
                let j = lu.u_col_idx[t];
                if j == i {
                    continue;
                }
                let value = lu.u_values[t];
                rows.push(
                    i,
                    Entry {
                        index: j as u32,
                        generation: 0,
                        value,
                    },
                );
                cols.push(
                    j,
                    Entry {
                        index: i as u32,
                        generation: 0,
                        value,
                    },
                );
            }
        }
        Self {
            factors: Factors {
                rows,
                cols,
                version: vec![0; n],
                order: (0..n).collect(),
                rank: (0..n).collect(),
                diag: lu.u_diag.clone(),
                transforms: vec![],
                reads: Dependencies::default(),
            },
            pass: Scratch::new(n),
            spike: Vector::new(n),
            row: Vector::new(n),
            indices: vec![],
            values: vec![],
            cached: None,
            fill: 0,
        }
    }

    fn upper_transpose(&mut self, k: usize) {
        if self.cached != Some(k) {
            self.factors.ut([(k, 1.)], &mut self.pass, &mut self.row);
            self.cached = Some(k);
        }
    }

    pub(crate) fn btran_unit(
        &mut self,
        lu: &SparseLU,
        pos: usize,
        out: &mut [f64],
        support: &mut Vec<usize>,
    ) {
        self.upper_transpose(lu.q_col_inv[pos]);
        self.factors.lt(lu, &self.row, &mut self.pass, out, support);
    }

    pub(crate) fn form_spike(&mut self, lu: &SparseLU, idx: &[usize], values: &[f64]) {
        self.factors.l(
            lu,
            idx.iter().copied().zip(values.iter().copied()),
            &mut self.pass,
            &mut self.spike,
        );
    }

    pub(crate) fn ftran_spike(&mut self, lu: &SparseLU, out: &mut [f64], support: &mut Vec<usize>) {
        self.factors
            .u(lu, &self.spike, &mut self.pass, out, support);
    }

    pub(super) fn indexed(
        &self,
        lu: &SparseLU,
        rhs: impl Iterator<Item = (usize, f64)>,
        ws: &mut Indexed,
        out: &mut [f64],
        support: &mut Vec<usize>,
        transpose: bool,
    ) {
        let Indexed { pass, intermediate } = ws;
        let n = self.factors.order.len();
        // A workspace can be reused across refactorizations and dimensions.
        pass.pending.ensure_size(n);
        if transpose {
            self.factors
                .ut(rhs.map(|(i, v)| (lu.q_col_inv[i], v)), pass, intermediate);
            if intermediate.support.len() * 12 > n && n >= 64 {
                let w = &mut pass.work;
                for &i in &intermediate.support {
                    w[i] = intermediate.values[i];
                }
                for i in support.drain(..) {
                    out[i] = 0.;
                }
                self.factors.solve_lt(lu, w, out, |pos| support.push(pos));
                w[..lu.m].fill(0.);
                support.sort_unstable();
            } else {
                self.factors.lt(lu, intermediate, pass, out, support);
            }
        } else {
            self.factors.l(lu, rhs, pass, intermediate);
            if intermediate.support.len() * 12 > n && n >= 64 {
                let w = &mut pass.work;
                for &i in &intermediate.support {
                    w[i] = intermediate.values[i];
                }
                for i in support.drain(..) {
                    out[i] = 0.;
                }
                self.factors.solve_u(lu, w, out, |pos| support.push(pos));
                w[..lu.m].fill(0.);
                support.sort_unstable();
            } else {
                self.factors.u(lu, intermediate, pass, out, support);
            }
        }
    }

    /// Reject before mutating U if the independently priced pivot and
    /// spike disagree, or if the row operation would cause large growth.
    pub(crate) fn replace(&mut self, lu: &SparseLU, pos: usize, expected: f64) -> bool {
        let k = lu.q_col_inv[pos];
        self.upper_transpose(k);
        let scale = self.factors.diag[k];
        let mut diag = self.spike.values[k];
        let mut terms = vec![];
        if self
            .spike
            .support
            .iter()
            .any(|&i| !self.spike.values[i].is_finite())
        {
            return false;
        }
        for &i in &self.row.support {
            if i == k || self.row.values[i] == 0. {
                continue;
            }
            let v = self.row.values[i] * scale;
            if !v.is_finite() || v.abs() > 1e7 {
                return false;
            }
            diag += v * self.spike.values[i];
            terms.push((i, v));
        }
        if !diag.is_finite()
            || diag.abs() < 1e-11
            || !expected.is_finite()
            || expected.abs() < 1e-9
            || (diag / scale - expected).abs() > 1e-7 * expected.abs().max(1e-4)
        {
            return false;
        }
        let Some(version) = self.factors.version[k].checked_add(1) else {
            return false;
        };
        // Keep the one-based dependency links representable even
        // with a caller-supplied update limit.
        if self.factors.transforms.len() >= u32::MAX as usize
            || self.factors.reads.links.len().saturating_add(terms.len()) > u32::MAX as usize
        {
            return false;
        }
        self.cached = None;
        self.factors.version[k] = version;
        self.factors.diag[k] = diag;
        self.factors.rows.clear(k);
        self.factors.cols.clear(k);
        self.factors.rank[k] = self.factors.order.len();
        self.factors.order.push(k);
        self.pass.pending.ensure_size(self.factors.order.len());
        for &i in &self.spike.support {
            let value = self.spike.values[i];
            if i != k && value != 0. {
                self.factors.rows.push(
                    i,
                    Entry {
                        index: k as u32,
                        generation: version,
                        value,
                    },
                );
                self.factors.cols.push(
                    k,
                    Entry {
                        index: i as u32,
                        generation: self.factors.version[i],
                        value,
                    },
                );
            }
        }
        self.fill += terms.len() + self.factors.cols[k].len();
        self.factors
            .reads
            .append(lu.m, self.factors.transforms.len(), &terms);
        self.factors.transforms.push(Transform { pivot: k, terms });
        true
    }

    pub(crate) fn sparse_basis(rows: usize, entries: usize) -> bool {
        (8192..=1_000_000).contains(&rows) && entries <= 2 * rows
    }

    pub(crate) fn refactor(&self, base: usize) -> bool {
        // In a mostly logical basis rebuilding the factor touches all
        // rows, even when a spike reaches only a few entries. The fill
        // guard remains active throughout the extended interval.
        let m = self.factors.diag.len();
        let limit = if Self::sparse_basis(m, base) {
            4096
        } else {
            1024
        };
        self.factors.transforms.len() >= limit || self.fill > (6 * base).clamp(500_000, 4_000_000)
    }
}

impl Factors {
    // Always pop in factor order. Every predecessor has scattered its
    // contribution by the time a coordinate is removed. Reversing a
    // rank lets the same bit set handle backward substitution.
    fn ut(
        &self,
        rhs: impl IntoIterator<Item = (usize, f64)>,
        pass: &mut Scratch,
        row: &mut Vector,
    ) {
        row.clear();
        for (i, v) in rhs {
            row.values[i] += v;
            pass.pending.add(self.rank[i]);
        }
        while let Some(key) = pass.pending.pop() {
            let i = self.order[key];
            if row.values[i] == 0. {
                continue;
            }
            let v = row.values[i] / self.diag[i];
            row.values[i] = v;
            row.support.push(i);
            for e in &self.rows[i] {
                let j = e.index as usize;
                if e.generation == self.version[j] {
                    row.values[j] -= v * e.value;
                    pass.pending.add(self.rank[j]);
                }
            }
        }
    }

    fn lt(
        &self,
        lu: &SparseLU,
        row: &Vector,
        pass: &mut Scratch,
        out: &mut [f64],
        support: &mut Vec<usize>,
    ) {
        let lt_values = lu.transpose_values();
        for i in support.drain(..) {
            out[i] = 0.;
        }
        let w = &mut pass.work;
        for &i in &row.support {
            w[i] = row.values[i];
            pass.pending.add(lu.m - 1 - i);
        }
        for t in self.transforms.iter().rev() {
            let v = w[t.pivot];
            if v != 0. {
                for &(i, a) in &t.terms {
                    w[i] += v * a;
                    pass.pending.add(lu.m - 1 - i);
                }
            }
        }
        while let Some(key) = pass.pending.pop() {
            let i = lu.m - 1 - key;
            let v = std::mem::take(&mut w[i]);
            if v == 0. {
                continue;
            }
            let r = lu.p_row[i];
            out[r] = v;
            support.push(r);
            for t in lu.lt_row_ptr[i]..lu.lt_row_ptr[i + 1] {
                let j = lu.lt_col_idx[t];
                w[j] -= v * lt_values[t];
                pass.pending.add(lu.m - 1 - j);
            }
        }
        support.sort_unstable();
    }

    fn l(
        &self,
        lu: &SparseLU,
        rhs: impl Iterator<Item = (usize, f64)>,
        pass: &mut Scratch,
        spike: &mut Vector,
    ) {
        spike.clear();
        let s = &mut spike.values;
        for (r, v) in rhs {
            let i = lu.p_row_inv[r];
            s[i] += v;
            pass.pending.add(i);
        }
        // Keep marks until all row transformations have been applied.
        // A transform can revisit or cancel an earlier pivot.
        while let Some(i) = pass.pending.pop() {
            pass.marked[i] = true;
            spike.support.push(i);
            let v = s[i];
            if v == 0. {
                continue;
            }
            for t in lu.l_col_ptr[i]..lu.l_col_ptr[i + 1] {
                let j = lu.l_row_idx[t];
                s[j] -= v * lu.l_values[t];
                pass.pending.add(j);
            }
        }
        // After L the frontier is empty. Reuse it in chronological
        // transform order. Marked coordinates include cancellations:
        // their consumers are already queued if the value changes again.
        let indexed = self.reads.links.len() >= 64
            && spike.support.len() <= 16
            && spike.support.len() * 8 < self.reads.links.len();
        if indexed {
            for &j in &spike.support {
                self.reads.schedule(j, 0, &mut pass.pending);
            }
        }
        let mut dense = 0..self.transforms.len();
        while let Some(step) = if indexed {
            pass.pending.pop()
        } else {
            dense.next()
        } {
            let t = &self.transforms[step];
            let mut v = s[t.pivot];
            for &(j, a) in &t.terms {
                v += s[j] * a;
            }
            s[t.pivot] = v;
            if v != 0. && !pass.marked[t.pivot] {
                pass.marked[t.pivot] = true;
                spike.support.push(t.pivot);
                if indexed {
                    self.reads.schedule(t.pivot, step + 1, &mut pass.pending);
                }
            }
        }
        for &i in &spike.support {
            pass.marked[i] = false;
        }
        spike.support.retain(|&i| s[i] != 0.);
        spike.support.sort_unstable();
    }

    fn u(
        &self,
        lu: &SparseLU,
        spike: &Vector,
        pass: &mut Scratch,
        out: &mut [f64],
        support: &mut Vec<usize>,
    ) {
        let last = self.order.len() - 1;
        for i in support.drain(..) {
            out[i] = 0.;
        }
        let w = &mut pass.work;
        for &i in &spike.support {
            w[i] = spike.values[i];
            pass.pending.add(last - self.rank[i]);
        }
        while let Some(key) = pass.pending.pop() {
            let j = self.order[last - key];
            let v = std::mem::take(&mut w[j]) / self.diag[j];
            if v == 0. {
                continue;
            }
            let pos = lu.q_col[j];
            out[pos] = v;
            support.push(pos);
            for e in &self.cols[j] {
                let i = e.index as usize;
                if e.generation == self.version[i] {
                    w[i] -= v * e.value;
                    pass.pending.add(last - self.rank[i]);
                }
            }
        }
        support.sort_unstable();
    }

    fn solve_ut(&self, row: &mut [f64]) {
        for (rank, &i) in self.order.iter().enumerate() {
            if self.rank[i] != rank || row[i] == 0. {
                continue;
            }
            let t = row[i] / self.diag[i];
            row[i] = t;
            for e in &self.rows[i] {
                let j = e.index as usize;
                if e.generation == self.version[j] {
                    row[j] -= t * e.value;
                }
            }
        }
    }

    fn solve_lt(&self, lu: &SparseLU, w: &mut [f64], out: &mut [f64], mut hit: impl FnMut(usize)) {
        let lt_values = lu.transpose_values();
        for t in self.transforms.iter().rev() {
            let v = w[t.pivot];
            if v != 0. {
                for &(i, a) in &t.terms {
                    w[i] += v * a;
                }
            }
        }
        for i in (0..lu.m).rev() {
            let v = w[i];
            let r = lu.p_row[i];
            out[r] = v;
            if v == 0. {
                continue;
            }
            hit(r);
            for t in lu.lt_row_ptr[i]..lu.lt_row_ptr[i + 1] {
                w[lu.lt_col_idx[t]] -= v * lt_values[t];
            }
        }
    }

    fn solve_l(&self, lu: &SparseLU, s: &mut [f64]) {
        for i in 0..lu.m {
            let v = s[i];
            if v == 0. {
                continue;
            }
            for t in lu.l_col_ptr[i]..lu.l_col_ptr[i + 1] {
                s[lu.l_row_idx[t]] -= v * lu.l_values[t];
            }
        }
        for t in &self.transforms {
            let mut v = s[t.pivot];
            for &(j, a) in &t.terms {
                v += s[j] * a;
            }
            s[t.pivot] = v;
        }
    }

    fn solve_u(&self, lu: &SparseLU, w: &mut [f64], out: &mut [f64], mut hit: impl FnMut(usize)) {
        for (rank, &j) in self.order.iter().enumerate().rev() {
            if self.rank[j] != rank {
                continue;
            }
            let v = w[j] / self.diag[j];
            let pos = lu.q_col[j];
            out[pos] = v;
            if v == 0. {
                continue;
            }
            hit(pos);
            for e in &self.cols[j] {
                let i = e.index as usize;
                if e.generation == self.version[i] {
                    w[i] -= v * e.value;
                }
            }
        }
    }
}

impl SparseLU {
    pub(crate) fn enable_forrest(&mut self) {
        if self.border.is_none()
            && self.ft_etas.is_empty()
            && self.forrest.is_none()
            && self.m <= 200_000
            && self.initial_nnz <= 5_000_000
        {
            self.forrest = Some(Box::new(ForrestTomlin::new(self)));
        }
    }

    /// Use the original entering column. Reconstructing a spike as
    /// U times the solved pivot column loses accuracy through cancellation.
    /// Retain the L solve for the entering column. Other transformations
    /// between the ratio test and exchange use independent workspaces.
    pub(crate) fn prepare_spike(
        &mut self,
        indices: &[usize],
        values: &[f64],
        out: &mut [f64],
        support: &mut Vec<usize>,
    ) -> bool {
        let Some(mut ft) = self.forrest.take() else {
            return false;
        };
        ft.form_spike(self, indices, values);
        ft.ftran_spike(self, out, support);
        self.forrest = Some(ft);
        true
    }

    pub(crate) fn update_entering(
        &mut self,
        data: &crate::data::SimplexData,
        enter: usize,
        pos: usize,
        solved: &[f64],
        support: &[usize],
    ) -> bool {
        let Some(mut ft) = self.forrest.take() else {
            return self.update_positions(solved, pos, support.iter().copied());
        };
        let mut idx = std::mem::take(&mut ft.indices);
        let mut val = std::mem::take(&mut ft.values);
        data.column_sparse(enter, &mut idx, &mut val);
        ft.form_spike(self, &idx, &val);
        ft.indices = idx;
        ft.values = val;
        self.finish_spike(ft, pos, solved[pos])
    }

    pub(crate) fn commit_spike(&mut self, pos: usize, pivot: f64) -> bool {
        let Some(ft) = self.forrest.take() else {
            return false;
        };
        self.finish_spike(ft, pos, pivot)
    }

    fn finish_spike(&mut self, mut ft: Box<ForrestTomlin>, pos: usize, pivot: f64) -> bool {
        let ok = ft.replace(self, pos, pivot);
        if ok {
            self.ft_fill = ft.fill;
            self.ft_update_count += 1;
        }
        self.forrest = Some(ft);
        ok
    }
}

impl ForrestTomlin {
    pub(super) fn solve(&self, lu: &SparseLU, b: &[f64], out: &mut [f64], transpose: bool) {
        super::BTRAN_FT_WORK.with(|buf| {
            let mut w = buf.borrow_mut();
            w.resize(lu.m, 0.);
            if transpose {
                for (i, &j) in lu.q_col.iter().enumerate() {
                    w[i] = b[j];
                }
                self.factors.solve_ut(&mut w);
                self.factors.solve_lt(lu, &mut w, out, |_| {});
            } else {
                for (i, &j) in lu.p_row.iter().enumerate() {
                    w[i] = b[j];
                }
                self.factors.solve_l(lu, &mut w);
                self.factors.solve_u(lu, &mut w, out, |_| {});
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lu::markowitz::factorize;

    fn fresh(cols: &[Vec<f64>]) -> SparseLU {
        let mut ptr = vec![0];
        let mut rows = vec![];
        let mut vals = vec![];
        for col in cols {
            for (i, &v) in col.iter().enumerate() {
                if v != 0. {
                    rows.push(i);
                    vals.push(v);
                }
            }
            ptr.push(rows.len());
        }
        factorize(cols.len(), &ptr, &rows, &vals, 0.1).unwrap()
    }

    #[test]
    fn transform_reach_preserves_chronology_on_cancellation_and_reactivation() {
        let n = 257;
        let lu = factorize(
            n,
            &(0..=n).collect::<Vec<_>>(),
            &(0..n).collect::<Vec<_>>(),
            &vec![1.; n],
            0.1,
        )
        .unwrap();
        let mut ft = ForrestTomlin::new(&lu);
        // A read before its producer must not be scheduled retroactively.
        // The same pivot cancels and becomes reachable again. Cross
        // multiple frontier words and reuse the scratch after each solve.
        for step in 0..512 {
            let (pivot, source, scale) = match step {
                0 => (4, 1, 100.),
                1 => (1, 0, 1.),
                63 => (2, 1, 1.),
                64 => (1, 0, -1.),
                65 => (3, 1, 1.),
                127 => (1, 2, 2.),
                128 => (3, 1, 3.),
                511 => (5, 3, 0.5),
                _ => (6 + (step % 250), 256, 0.25),
            };
            let terms = vec![(source, scale)];
            ft.factors.reads.append(n, step, &terms);
            ft.factors.transforms.push(Transform { pivot, terms });
        }
        ft.pass.pending.ensure_size(512);
        for j in [0, 256, 1, 2, 4, 0] {
            let mut expected = vec![0.; n];
            expected[j] = 1.;
            ft.factors.solve_l(&lu, &mut expected);
            ft.form_spike(&lu, &[lu.p_row[j]], &[1.]);
            assert_eq!(ft.spike.values, expected);
            if j == 0 {
                assert_eq!(&expected[..6], &[1., 2., 1., 6., 0., 3.]);
            }
            assert!(ft.pass.marked.iter().all(|b| !*b));
        }
    }

    #[test]
    fn growing_and_clearing_runs_preserves_neighbors() {
        let mut a = Adjacency::new(&[0, 0, 2, 3]);
        for j in 0..300 {
            for i in 0..3 {
                a.push(
                    i,
                    Entry {
                        index: j,
                        generation: i as u32,
                        value: j as f64,
                    },
                );
            }
            if j % 7 == 0 {
                a.clear(1);
            }
        }
        for i in 0..3 {
            let start = if i == 1 { 295 } else { 0 };
            assert_eq!(a[i].len(), 300 - start);
            for (entry, j) in a[i].iter().zip(start..300) {
                assert_eq!(entry.generation, i as u32);
                assert_eq!(entry.index, j as u32);
                assert_eq!(entry.value, j as f64);
            }
        }
    }

    #[test]
    fn repeated_spikes_match_fresh_factors_in_both_directions() {
        let n = 31;
        let indices: Vec<_> = (0..n).collect();
        let column = |j: usize, t: usize| {
            let mut col = vec![0.; n];
            for i in 0..5 {
                col[(j * 11 + t + i * i) % n] = (i as f64 - 2.4) / 4.;
            }
            col[(j * 7 + 9) % n] = 5. + (t % 11) as f64;
            col
        };
        let mut cols: Vec<_> = (0..n).map(|j| column(j, 0)).collect();
        let lu = fresh(&cols);
        let mut ft = ForrestTomlin::new(&lu);
        let mut work = vec![0.; n];
        let mut expected = vec![0.; n];
        let mut support = vec![];
        for t in 1..=360 {
            let j = (t / 3 * 17) % n;
            let next = column(j, t);
            let current = fresh(&cols);
            current.ftran(&next, &mut expected);
            ft.form_spike(&lu, &indices, &next);
            ft.ftran_spike(&lu, &mut work, &mut support);
            for i in 0..n {
                assert!((work[i] - expected[i]).abs() < 1e-10);
            }
            assert_eq!(
                support,
                indices
                    .iter()
                    .copied()
                    .filter(|&i| work[i] != 0.)
                    .collect::<Vec<_>>()
            );
            let pivot = expected[j];
            let mut rhs = vec![0.; n];
            rhs[j] = 1.;
            current.btran(&rhs, &mut expected);
            ft.btran_unit(&lu, j, &mut work, &mut support);
            for i in 0..n {
                assert!((work[i] - expected[i]).abs() < 1e-10);
            }
            assert!(!ft.replace(&lu, j, pivot * 1.2));
            assert!(ft.replace(&lu, j, pivot));
            cols[j] = next;
            ft.form_spike(&lu, &[], &[]);
            assert!(!ft.replace(&lu, j, 1.));
        }
    }
}

#[cfg(test)]
#[test]
fn ordinary_pivots_route_dense_sparse_and_selected_solves() {
    use super::{hyper::HyperWorkspace, markowitz::factorize};
    let n = 64;
    let mut ptr = vec![0];
    let mut rows = vec![];
    let mut vals = vec![];
    for j in 0..n {
        rows.extend([j, (j + 1) % n]);
        vals.extend([2., 0.25]);
        ptr.push(vals.len());
    }
    let data = crate::data::SimplexData::from_raw(
        n,
        n,
        &ptr,
        &rows,
        &vals,
        &vec![0.; n],
        &vec![0.; n],
        &vec![1.; n],
        &vec![0.; n],
        &vec![1.; n],
    );
    let mut lu = factorize(
        n,
        &(0..=n).collect::<Vec<_>>(),
        &(0..n).collect::<Vec<_>>(),
        &vec![1.; n],
        0.1,
    )
    .unwrap();
    lu.enable_forrest();
    let mut col = vec![0.; n];
    let mut support = vec![];
    let mut ws = HyperWorkspace::new(n);
    for j in 0..n {
        lu.ftran_indexed(
            &[j, (j + 1) % n],
            &[2., 0.25],
            &mut col,
            &mut ws,
            &mut support,
        );
        assert!(lu.update_entering(&data, j, j, &col, &support));
    }
    let fresh = factorize(n, &ptr, &rows, &vals, 0.1).unwrap();
    let mut expected = vec![0.; n];
    for j in 0..n {
        let mut rhs = vec![0.; n];
        rhs[j] = 1.;
        fresh.btran(&rhs, &mut expected);
        lu.btran_indexed_clean(&[j], &[1.], &mut col, &mut ws, &mut support);
        for i in 0..n {
            assert!((col[i] - expected[i]).abs() < 1e-12);
        }
        fresh.ftran(&rhs, &mut expected);
        lu.ftran_selected(&[j], &[1.], &mut col, &mut ws, &[j]);
        assert!((col[j] - expected[j]).abs() < 1e-12);
    }
    lu.reset_updates();
    lu.ftran_hyper(&[3], &[5.], &mut col);
    assert_eq!(col[3], 5.);
}

#[cfg(test)]
#[test]
fn indexed_pivots_reuse_support_across_word_boundaries_and_refactors() {
    use super::{hyper::HyperWorkspace, markowitz::factorize};
    let mut ws = HyperWorkspace::new(0);
    for n in [63, 64, 65, 4095, 4096, 4097, 127] {
        ws.ensure_size(n);
        let mut lu = factorize(
            n,
            &(0..=n).collect::<Vec<_>>(),
            &(0..n).collect::<Vec<_>>(),
            &vec![1.; n],
            0.1,
        )
        .unwrap();
        let mut ft = ForrestTomlin::new(&lu);
        let mut x = vec![0.; n];
        let mut expected = vec![0.; n];
        let mut rhs = vec![0.; n];
        let mut support = Vec::new();
        // Alternate the sign of the off-diagonals and revisit pivots.
        // Duplicate right hand side entries must cancel exactly.
        for step in 0..192 {
            let k = ((step / 2) * 37) % n;
            let a = (k + 1) % n;
            let b = (k + n - 1) % n;
            let sign = if step % 2 == 0 { 1. } else { -1. };
            let values = [2., 0.125 * sign, -0.25];
            ft.form_spike(&lu, &[k, a, b], &values);
            ft.ftran_spike(&lu, &mut x, &mut support);
            assert!(ft.replace(&lu, k, x[k]));
            lu.forrest = Some(Box::new(ft));
            for transpose in [true, false] {
                let indices = [a, k, b, a];
                let v = [0.5, 1., sign, -0.5];
                rhs.fill(0.);
                for (&j, &w) in indices.iter().zip(&v) {
                    rhs[j] += w;
                }
                if transpose {
                    lu.btran(&rhs, &mut expected);
                    lu.btran_indexed_clean(&indices, &v, &mut x, &mut ws, &mut support);
                } else {
                    lu.ftran(&rhs, &mut expected);
                    lu.ftran_indexed(&indices, &v, &mut x, &mut ws, &mut support);
                }
                assert_eq!(x, expected, "n={n}, pivot={step}, transpose={transpose}");
                assert_eq!(support, (0..n).filter(|&i| x[i] != 0.).collect::<Vec<_>>());
            }
            ft = *lu.forrest.take().unwrap();
        }
    }
}
