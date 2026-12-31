//! Original-coordinate read access for certificate and cutoff checks.
//! A session can have rows that exist only in its editable sparse matrix.
use super::{LpProblem, LpSession, ObjSense};
use xepa_core::Integrality;

/// A borrowed LP and its current bounds, including pending row additions.
/// Only [Self::model] requests a packed copy of an edited matrix.
#[derive(Clone, Copy)]
pub struct LpView<'a> {
    source: &'a LpProblem,
    live: Option<&'a LpSession>,
}

impl<'a> From<&'a LpProblem> for LpView<'a> {
    fn from(source: &'a LpProblem) -> Self {
        Self { source, live: None }
    }
}

impl LpSession {
    pub fn view(&self) -> LpView<'_> {
        let packed = self.problem.num_rows == self.problem.a_matrix.nrows;
        LpView {
            source: &self.problem,
            live: (!packed).then_some(self),
        }
    }
}

impl<'a> LpView<'a> {
    pub fn model(&self) -> &'a LpProblem {
        self.live.map_or(self.source, LpSession::model)
    }

    #[inline]
    pub fn num_cols(self) -> usize {
        self.source.num_cols
    }

    #[inline]
    pub fn num_rows(self) -> usize {
        self.source.num_rows
    }

    #[inline]
    pub fn offset(self) -> f64 {
        self.source.offset
    }

    #[inline]
    pub fn sense(self) -> ObjSense {
        self.source.sense
    }

    #[inline]
    pub fn integrality(self) -> &'a [Integrality] {
        &self.source.integrality
    }

    #[inline]
    pub fn cost(self) -> &'a [f64] {
        &self.source.cost
    }

    #[inline]
    pub fn col_lower(self) -> &'a [f64] {
        &self.source.col_lower
    }

    #[inline]
    pub fn col_upper(self) -> &'a [f64] {
        &self.source.col_upper
    }

    #[inline]
    pub fn row_lower(self) -> &'a [f64] {
        &self.source.row_lower
    }

    #[inline]
    pub fn row_upper(self) -> &'a [f64] {
        &self.source.row_upper
    }

    /// Choose the layout once per column, outside the nonzero loop.
    #[inline]
    pub fn visit_column(&self, j: usize, mut visit: impl FnMut(usize, f64)) {
        if let Some(session) = self.live {
            for (i, a) in session.data.column(j) {
                visit(i, a);
            }
        } else {
            let (rows, values) = self.source.a_matrix.col_slice(j);
            for (&i, &a) in rows.iter().zip(values) {
                visit(i, a);
            }
        }
    }

    /// Check the current rows without forcing a packed snapshot.
    pub fn checked_activity(&self, x: &[f64]) -> Vec<f64> {
        if let Some(session) = self.live {
            return (0..self.num_rows())
                .map(|i| -super::compensated_price(0., session.data.row(i), x))
                .collect();
        }
        self.source.a_matrix.checked_activity(x)
    }

    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        if self.live.is_none() {
            return self.source.a_matrix.matvec(x, y);
        }
        assert_eq!(x.len(), self.num_cols());
        assert_eq!(y.len(), self.num_rows());
        y.fill(0.);
        for (j, &xj) in x.iter().enumerate() {
            if xj != 0. {
                self.visit_column(j, |i, a| y[i] += a * xj);
            }
        }
    }
}
