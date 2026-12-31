//! Scratch owned by one separation call, never shared by tree workers.
use super::{Vlb, ZERO_TOL};

pub(super) enum ContSub {
    Lower { col: usize, lo: f64, coeff: f64 },
    Upper { col: usize, hi: f64, coeff: f64 },
    VlbSlack { col: usize, vlb: Vlb, coeff: f64 },
}

#[derive(Default)]
pub(super) struct MirWork {
    pub coeff_buf: Vec<f64>,
    pub touched: Vec<usize>,
    pub cont_neg: Vec<ContSub>,
    // Column, shifted coefficient, whether complemented, shift.
    pub int_terms: Vec<(usize, f64, bool, f64)>,
    pub deltas: Vec<f64>,
}

impl MirWork {
    pub fn new(n: usize) -> Self {
        Self {
            coeff_buf: vec![0.; n],
            ..Self::default()
        }
    }
}

/// A column can cancel and later reappear in a longer path. Keep its
/// membership separate from its value so it contributes exactly once.
pub(super) struct RowSum {
    values: Vec<f64>,
    present: Vec<bool>,
    columns: Vec<usize>,
}

impl RowSum {
    pub fn new(n: usize) -> Self {
        Self {
            values: vec![0.; n],
            present: vec![false; n],
            columns: Vec::new(),
        }
    }
    pub fn clear(&mut self) {
        for j in self.columns.drain(..) {
            self.values[j] = 0.;
            self.present[j] = false;
        }
    }
    pub fn add(&mut self, row: (&[usize], &[f64]), scale: f64) {
        for (&j, &v) in row.0.iter().zip(row.1) {
            if v == 0. {
                continue;
            }
            if !self.present[j] {
                self.present[j] = true;
                self.columns.push(j);
            }
            self.values[j] += scale * v;
        }
    }
    pub fn terms(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.columns
            .iter()
            .map(|&j| (j, self.values[j]))
            .filter(|&(_, v)| v.abs() > ZERO_TOL)
    }
}

#[test]
fn repeated_cancellation_keeps_one_coefficient_in_first_touch_order() {
    let mut sum = RowSum::new(128);
    for _ in 0..3 {
        sum.add((&[3, 65], &[2., 1.]), 1.);
        sum.add((&[3, 90], &[2., -7.]), -1.);
        assert_eq!(sum.terms().collect::<Vec<_>>(), [(65, 1.), (90, 7.)]);
        sum.add((&[3, 65], &[4., -2.]), 0.5);
        assert_eq!(sum.terms().collect::<Vec<_>>(), [(3, 2.), (90, 7.)]);
        sum.clear();
        assert!(sum.terms().next().is_none());
    }
}
