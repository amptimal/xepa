//! Keep the reduced basis in model coordinates. Equitable classes can
//! contain either identical columns or distinct copies of a sparse block.
use crate::{SimplexResult, VarStatus, session::LpSession};
use std::time::Instant;
use xepa_core::{CsrMatrix, LpProblem, certificate::Interval, execution};

pub struct Vertex {
    pub x: Vec<f64>,
    pub prices: Vec<f64>,
    pub iterations: usize,
    pub columns: Vec<VarStatus>,
    pub rows: Vec<VarStatus>,
}

impl Vertex {
    pub fn from_session(lp: &LpSession, result: SimplexResult) -> Option<Self> {
        let (columns, rows) = lp.export_basis()?;
        Some(Self {
            x: result.x,
            prices: result.y,
            iterations: result.iterations,
            columns,
            rows,
        })
    }
}

/// One immutable partition for one solve. Discard the plan after any model
/// edit. The original matrix is always authoritative during basis recovery.
pub struct FoldPlan {
    pub(super) rows: Vec<usize>,
    pub(super) cols: Vec<usize>,
    pub(super) row_rep: Vec<usize>,
    pub(super) col_rep: Vec<usize>,
    pub(super) row_count: Vec<usize>,
    pub(super) col_count: Vec<usize>,
    pub(super) reduced: LpProblem,
}

fn stopped(end: Instant) -> bool {
    execution::cancelled() || Instant::now() >= end
}

// Work proportional to incidence, including classes whose entries cancel.
// An inexact equality drops the shortcut. It never invalidates a point
// that can be independently checked in original coordinates.
fn matches_sums(
    work: &mut [Interval],
    source: (&[usize], &[f64]),
    map: &[usize],
    target: (&[usize], &[f64]),
    copies: usize,
    counts: Option<&[usize]>,
) -> Option<()> {
    for (&j, &a) in source.0.iter().zip(source.1) {
        work[map[j]].add(a, copies as f64)?;
    }
    for (&g, &a) in target.0.iter().zip(target.1) {
        work[g].add(-a, counts.map_or(1, |v| v[g]) as f64)?;
    }
    for g in source
        .0
        .iter()
        .map(|&i| map[i])
        .chain(target.0.iter().copied())
    {
        if work[g].endpoints() != (0., 0.) {
            return None;
        }
    }
    Some(())
}

impl FoldPlan {
    pub fn shape(&self) -> (usize, usize) {
        (self.row_rep.len(), self.col_rep.len())
    }

    pub(super) fn verify(&self, p: &LpProblem, a: &CsrMatrix, end: Instant) -> Option<()> {
        let q = &self.reduced;
        let b = q.a_matrix.to_csr();
        let mut work = vec![Interval::default(); q.num_cols.max(q.num_rows)];
        for (i, &g) in self.rows.iter().enumerate() {
            if (i % 1024 == 0 && stopped(end))
                || p.row_lower[i] != q.row_lower[g]
                || p.row_upper[i] != q.row_upper[g]
            {
                return None;
            }
            matches_sums(
                &mut work,
                a.row_slice(i),
                &self.cols,
                b.row_slice(g),
                1,
                None,
            )?;
        }
        for (j, &g) in self.cols.iter().enumerate() {
            if (j % 1024 == 0 && stopped(end))
                || p.col_lower[j] != q.col_lower[g]
                || p.col_upper[j] != q.col_upper[g]
                || p.cost[j] != p.cost[self.col_rep[g]]
            {
                return None;
            }
            matches_sums(
                &mut work,
                p.a_matrix.col_slice(j),
                &self.rows,
                q.a_matrix.col_slice(g),
                self.col_count[g],
                Some(&self.row_count),
            )?;
        }
        Some(())
    }

    /// Replicate pivots across independent blocks. For literal twins,
    /// transfer mass to bounds along e_j - e_k until one pivot remains.
    /// Split repeated binding rows with basic logicals. The fresh original
    /// factorization detects dependencies invisible to the class counts.
    pub fn try_lift(
        &self,
        vertex: &Vertex,
        session: &mut LpSession,
        end: Instant,
        tolerance: f64,
        objective: f64,
    ) -> Option<(usize, SimplexResult)> {
        use VarStatus::*;
        let p = session.model();
        if stopped(end)
            || session.has_basis()
            || p.num_cols != self.cols.len()
            || p.num_rows != self.rows.len()
            || self.shape() != (vertex.rows.len(), vertex.columns.len())
            || vertex.x.len() != vertex.columns.len()
        {
            return None;
        }
        let mut columns: Vec<_> = self.cols.iter().map(|&g| vertex.columns[g]).collect();
        let mut rows: Vec<_> = self.rows.iter().map(|&g| vertex.rows[g]).collect();
        let mut twins = vec![true; vertex.columns.len()];
        for (j, &g) in self.cols.iter().enumerate() {
            if columns[j] == Basic && j != self.col_rep[g] && twins[g] {
                twins[g] = p.a_matrix.col_slice(j) == p.a_matrix.col_slice(self.col_rep[g]);
            }
        }
        let mut upper = vec![0usize; twins.len()];
        for (g, &j) in self.col_rep.iter().enumerate() {
            if !twins[g] || columns[j] != Basic || self.col_count[g] < 2 {
                continue;
            }
            let (lo, hi) = (p.col_lower[j], p.col_upper[j]);
            if !lo.is_finite() || hi <= lo {
                return None;
            }
            if hi.is_finite() {
                let units = (vertex.x[g] - lo) / (hi - lo) * self.col_count[g] as f64;
                upper[g] = (units.floor() as usize).min(self.col_count[g] - 1);
            }
        }
        for (j, &g) in self.cols.iter().enumerate() {
            if columns[j] == Basic && j != self.col_rep[g] && twins[g] {
                columns[j] = if upper[g] > 0 {
                    upper[g] -= 1;
                    AtUpper
                } else {
                    AtLower
                };
            }
        }
        let pivots = columns.iter().filter(|&&s| s == Basic).count();
        let binding = rows.iter().filter(|&&s| s != Basic).count();
        if pivots > binding || stopped(end) {
            return None;
        }
        if pivots < binding {
            let a = p.a_matrix.to_csr();
            for (i, &g) in self.rows.iter().enumerate() {
                let first = self.row_rep[g];
                if rows[i] != Basic && i != first && a.row_slice(i) == a.row_slice(first) {
                    rows[i] = Basic;
                }
            }
        }
        if pivots != rows.iter().filter(|&&s| s != Basic).count() || stopped(end) {
            return None;
        }
        let r = session.try_basis_candidate(&columns, &rows, tolerance, objective, end)?;
        Some((pivots, r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SimplexConfig, quotient::with_partition};
    use std::time::Duration;
    use xepa_core::{CscMatrix, Integrality, ObjSense};

    fn model(twins: bool) -> LpProblem {
        let n = 64;
        let mut i = vec![];
        let mut j = vec![];
        for k in 0..n {
            i.push(k);
            j.push(k);
            if twins {
                i.push(k);
                j.push(k ^ 1);
            }
        }
        LpProblem {
            name: String::new(),
            num_cols: n,
            num_rows: n,
            a_matrix: CscMatrix::from_coo(&i, &j, &vec![1.; i.len()], n, n),
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            row_lower: vec![if twins { 1.5 } else { 0.75 }; n],
            row_upper: vec![f64::INFINITY; n],
            cost: vec![2.; n],
            offset: -1.,
            sense: ObjSense::Minimize,
            integrality: vec![Integrality::Continuous; n],
            row_names: vec![],
            col_names: vec![],
        }
    }
    fn fold(p: &LpProblem, end: Instant) -> (FoldPlan, Vertex, f64) {
        let mut vertex = None;
        let (_, _, z, _, plan) = with_partition(p, end, true, |q, _| {
            let mut s = LpSession::new(q);
            let r = s.solve(SimplexConfig::default());
            let answer = (r.x.clone(), r.y.clone(), r.iterations);
            vertex = Vertex::from_session(&s, r);
            Some(answer)
        })
        .unwrap();
        (plan.unwrap(), vertex.unwrap(), z)
    }
    #[test]
    fn lift_replicas_and_reject_singular_expansion() {
        let end = Instant::now() + Duration::from_secs(5);
        let p = model(false);
        let (plan, vertex, z) = fold(&p, end);
        assert_eq!(plan.shape(), (1, 1));
        let mut session = LpSession::new(p);
        let (k, r) = plan.try_lift(&vertex, &mut session, end, 1e-8, z).unwrap();
        assert_eq!((k, r.iterations), (64, 0));
        assert_eq!(r.objective, 95.);
        let mut p = model(true);
        let (plan, vertex, z) = fold(&p, end);
        assert_eq!(plan.shape(), (1, 1));
        let mut session = LpSession::new(p.clone());
        assert!(plan.try_lift(&vertex, &mut session, end, 1e-8, z).is_none());
        assert!(!session.has_basis());
        p.a_matrix.values[0] = 1.5;
        assert!(plan.verify(&p, &p.a_matrix.to_csr(), end).is_none());
    }
    #[test]
    fn duplicates_transfer_mass_to_bounds_before_factorization() {
        let end = Instant::now() + Duration::from_secs(5);
        let mut p = model(false);
        p.num_rows = 32;
        p.row_lower = vec![1.5; 32];
        p.row_upper = vec![f64::INFINITY; 32];
        // Distinguish row classes by demand. Each pair of twins needs
        // one bound member and one structural basic variable.
        for i in 0..32 {
            p.row_lower[i] += i as f64 / 128.;
        }
        p.a_matrix = CscMatrix::from_raw(
            (0..=64).collect(),
            (0..64).map(|j| j / 2).collect(),
            vec![1.; 64],
            32,
            64,
        );
        let (plan, vertex, z) = fold(&p, end);
        let mut s = LpSession::new(p);
        let (k, r) = plan.try_lift(&vertex, &mut s, end, 1e-8, z).unwrap();
        assert_eq!(k, 32);
        assert_eq!(r.x.iter().filter(|&&v| v == 1.).count(), 32);
        assert_eq!(r.iterations, 0);
        assert_eq!(s.solve(SimplexConfig::default()).iterations, 0);
    }
}
