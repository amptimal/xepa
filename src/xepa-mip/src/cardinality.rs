//! Reversible cardinality propagation for a binary feasibility start.
//! All decisions are local. A failed dive is never a solver status.
use super::*;
use xepa_core::CsrMatrix;

#[derive(Clone, Copy)]
struct Row {
    // Smallest and largest possible activity at the current trail position.
    min: i32,
    max: i32,
    lo: i32,
    hi: i32,
}

struct Search<'a> {
    p: &'a LpProblem,
    rows: CsrMatrix,
    state: Vec<Row>,
    choices: Vec<usize>,
    value: Vec<i8>,
    trail: Vec<usize>,
    head: usize,
    end: Instant,
    remaining: usize,
}

impl Search<'_> {
    fn set(&mut self, j: usize, v: i8) {
        debug_assert_eq!(self.value[j], -1);
        self.value[j] = v;
        self.trail.push(j);
    }

    fn change(&mut self, j: usize, d: i32) {
        let (idx, values) = self.p.a_matrix.col_slice(j);
        for (&i, &a) in idx.iter().zip(values) {
            let row = &mut self.state[i];
            if (a > 0.) == (self.value[j] != 0) {
                row.min += d;
            } else {
                row.max -= d;
            }
        }
    }

    fn enforce(&mut self, i: usize) -> bool {
        let r = self.state[i];
        if r.min > r.hi || r.max < r.lo {
            return false;
        }
        if r.min == r.max || (r.min < r.hi && r.max > r.lo) {
            return true;
        }
        let high = r.max == r.lo;
        let (idx, values) = self.rows.row_slice(i);
        for (&j, &v) in idx.iter().zip(values) {
            if self.value[j] == -1 {
                self.value[j] = i8::from((v > 0.) == high);
                self.trail.push(j);
            }
        }
        true
    }

    fn propagate(&mut self) -> bool {
        while self.head < self.trail.len() {
            if self.head % 128 == 0
                && (Instant::now() >= self.end || xepa_core::execution::cancelled())
            {
                return false;
            }
            let j = self.trail[self.head];
            self.head += 1;
            self.change(j, 1);
            // Revisit a row only when this change newly consumes its
            // last unit of slack. A row that was already tight has all
            // remaining assignments queued, possibly beyond the head.
            let (idx, values) = self.p.a_matrix.col_slice(j);
            for (&i, &a) in idx.iter().zip(values) {
                let r = self.state[i];
                let increased = (a > 0.) == (self.value[j] != 0);
                let tight = if increased {
                    r.min >= r.hi
                } else {
                    r.max <= r.lo
                };
                if tight && !self.enforce(i) {
                    return false;
                }
            }
        }
        true
    }

    // A conflict can stop propagation with a partially consumed queue.
    // Only processed entries changed row extrema. Both parts of the
    // queue must release their assigned columns.
    fn undo(&mut self, mark: usize) {
        while self.head > mark {
            self.head -= 1;
            self.change(self.trail[self.head], -1);
        }
        for &j in &self.trail[mark..] {
            self.value[j] = -1;
        }
        self.trail.truncate(mark);
    }

    fn visit(&mut self, depth: usize) -> Option<Vec<f64>> {
        if depth >= 192
            || self.remaining == 0
            || Instant::now() >= self.end
            || xepa_core::execution::cancelled()
        {
            return None;
        }
        self.remaining -= 1;
        if !self.propagate() {
            return None;
        }
        let row = self
            .choices
            .iter()
            .copied()
            .filter(|&i| self.state[i].min < self.state[i].lo)
            .min_by_key(|&i| self.state[i].max - self.state[i].min);
        let Some(i) = row else {
            let x: Vec<_> = self.value.iter().map(|&v| v.max(0) as f64).collect();
            return heuristics::valid_incumbent(self.p, &x).then_some(x);
        };
        let (idx, values) = self.rows.row_slice(i);
        let k = idx.iter().position(|&j| self.value[j] == -1)?;
        let j = idx[k];
        let first = i8::from(values[k] > 0.);
        let mark = self.head;
        for v in [first, 1 - first] {
            self.set(j, v);
            if let Some(x) = self.visit(depth + 1) {
                return Some(x);
            }
            self.undo(mark);
        }
        None
    }
}

pub(super) fn start(p: &LpProblem, end: Instant) -> Option<(Vec<f64>, f64)> {
    if xepa_core::execution::cancelled()
        || p.num_cols > 200_000
        || p.num_rows > 300_000
        || p.a_matrix.nnz() > 2_000_000
        || Instant::now() >= end
        || !p.row_lower.iter().zip(&p.row_upper).any(|(&l, &u)| l == u)
        || (0..p.num_cols).any(|j| {
            p.integrality[j] == Integrality::Continuous
                || p.col_lower[j] < 0.
                || p.col_upper[j] > 1.
        })
        || p.a_matrix.values.iter().any(|&v| v.abs() != 1.)
    {
        return None;
    }
    let rows = p.a_matrix.to_csr();
    let mut state = Vec::with_capacity(p.num_rows);
    let mut choices = Vec::new();
    let mut degree = vec![0.; p.num_cols];
    for i in 0..p.num_rows {
        if i % 1024 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            return None;
        }
        let (idx, vals) = rows.row_slice(i);
        let neg = vals.iter().filter(|&&v| v < 0.).count() as i32;
        let r = Row {
            min: -neg,
            max: idx.len() as i32 - neg,
            lo: p.row_lower[i].ceil() as i32,
            hi: p.row_upper[i].floor() as i32,
        };
        if r.lo == r.hi {
            choices.push(i);
            for (&j, &v) in idx.iter().zip(vals) {
                degree[j] += v;
            }
        }
        state.push(r);
    }
    if choices.is_empty() || Instant::now() >= end {
        return None;
    }
    // The path cap bounds recursion independently of the model dimensions.
    // A partial search may propose a point but cannot rule one out.
    let mut search = Search {
        p,
        rows,
        state,
        choices,
        value: vec![-1; p.num_cols],
        trail: Vec::new(),
        head: 0,
        end,
        remaining: 2048,
    };
    for j in 0..p.num_cols {
        if p.col_lower[j] > 0. {
            search.set(j, 1);
        } else if p.col_upper[j] < 1. {
            search.set(j, 0);
        }
    }
    for i in 0..p.num_rows {
        if i % 1024 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            return None;
        }
        if !search.enforce(i) {
            return None;
        }
    }
    let x = search.visit(0)?;
    // Fit one price to the sum of the equality rows. This is only a
    // proposal for the original-system interval support computation.
    if Instant::now() >= end || xepa_core::execution::cancelled() {
        return None;
    }
    let norm: f64 = degree.iter().map(|v| v * v).sum();
    let price = if norm > 0. {
        degree.iter().zip(&p.cost).map(|(v, c)| v * c).sum::<f64>() / norm
    } else {
        0.
    };
    let mut y = vec![0.; p.num_rows];
    for &i in &search.choices {
        y[i] = price;
    }
    let bound = relaxation::enclosed_bound(p, &y, &p.col_lower, &p.col_upper)?;
    Some((x, bound))
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    fn model(
        n: usize,
        rows: &[(usize, usize, f64)],
        lower: Vec<f64>,
        upper: Vec<f64>,
    ) -> LpProblem {
        let m = lower.len();
        let i = rows.iter().map(|r| r.0).collect::<Vec<_>>();
        let j = rows.iter().map(|r| r.1).collect::<Vec<_>>();
        let v = rows.iter().map(|r| r.2).collect::<Vec<_>>();
        LpProblem {
            name: "signed rows".into(),
            num_rows: m,
            num_cols: n,
            a_matrix: CscMatrix::from_coo(&i, &j, &v, m, n),
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            row_lower: lower,
            row_upper: upper,
            integrality: vec![Integrality::Binary; n],
            sense: ObjSense::Minimize,
            cost: vec![1.; n],
            offset: -7.,
            row_names: vec![],
            col_names: vec![],
        }
    }

    fn end() -> Instant {
        Instant::now() + Duration::from_secs(1)
    }

    #[test]
    fn rollback_clears_pending_literals_after_a_conflict() {
        // Selecting 0 forces both alternatives from the second group on.
        let mut p = model(
            4,
            &[
                (0, 0, 1.),
                (0, 1, 1.),
                (1, 2, 1.),
                (1, 3, 1.),
                (2, 0, 1.),
                (2, 2, -1.),
                (3, 0, 1.),
                (3, 3, -1.),
            ],
            vec![1., 1., f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![1., 1., 0., 0.],
        );
        let (x, lower) = start(&p, end()).unwrap();
        assert_eq!(x[0], 0.);
        assert_eq!(x[1], 1.);
        assert!(heuristics::valid_incumbent(&p, &x));
        assert!(lower <= -5. && lower > -5.000000001);
        assert!(start(&p, Instant::now()).is_none());
        p.col_lower[0] = 1.;
        assert!(start(&p, end()).is_none());
        p.col_lower[0] = 0.;
        p.integrality[0] = Integrality::Continuous;
        assert!(start(&p, end()).is_none());
    }

    #[test]
    fn signed_uniform_price_is_a_lower_bound_on_all_feasible_assignments() {
        let mut state = 339u64;
        let mut draw = |n: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) % n
        };
        let mut checked = 0;
        for _ in 0..512 {
            let known = draw(128);
            let mut terms = Vec::new();
            let mut lower = Vec::new();
            let mut upper = Vec::new();
            for i in 0..6 {
                let mut rhs = 0.;
                for j in 0..7 {
                    let a = draw(3) as f64 - 1.;
                    if a != 0. {
                        terms.push((i, j, a));
                        rhs += a * ((known >> j) & 1) as f64;
                    }
                }
                lower.push(rhs - if i < 4 { 0. } else { 1. });
                upper.push(rhs);
            }
            let mut p = model(7, &terms, lower, upper);
            for cost in &mut p.cost {
                *cost = draw(17) as f64 - 8.;
            }
            if let Some((x, bound)) = start(&p, end()) {
                checked += 1;
                assert!(heuristics::valid_incumbent(&p, &x));
                for mask in 0..128usize {
                    let candidate: Vec<_> = (0..7).map(|j| ((mask >> j) & 1) as f64).collect();
                    if heuristics::valid_incumbent(&p, &candidate) {
                        assert!(bound <= compute_objective(&p, &candidate));
                    }
                }
            }
        }
        assert!(checked > 400, "{checked}");
    }
}
