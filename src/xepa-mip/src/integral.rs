//! A sufficient certificate for an integral optimal value after fixing
//! integer decisions. Continuous feasible points can still be fractional.
//!
//! With integral sides, bounds, costs and integer-column coefficients,
//! it suffices for the continuous submatrix to be totally unimodular.
//! Test for a signed incidence matrix in either orientation. Flipping
//! signs, transposing, duplicating rows with reversed sign to represent
//! ranges, and adjoining unit bound rows all preserve total unimodularity.

use xepa_core::{Integrality, LpProblem, ObjSense};

/// A bound can be strengthened on insertion or when comparing it with
/// the incumbent. Keeping a fractional key avoids wide priority ties on
/// flow models. Both policies use exactly the same numerical margin.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Rounding {
    Off,
    Children,
    Pruning,
}

impl Rounding {
    pub(super) fn detect(p: &LpProblem) -> Self {
        if p.offset.fract() != 0. || p.sense != ObjSense::Minimize {
            Self::Off
        } else if integral_epigraph(p) {
            Self::Children
        } else {
            network_policy(p)
        }
    }

    pub(super) fn child_bound(self, bound: f64) -> f64 {
        if self == Self::Children {
            lift(bound)
        } else {
            bound
        }
    }

    pub(super) fn pruning_bound(self, bound: f64) -> f64 {
        if self == Self::Pruning {
            lift(bound)
        } else {
            bound
        }
    }
}

fn lift(bound: f64) -> f64 {
    if bound.is_finite() {
        bound.max((bound - 1e-6 * bound.abs().max(1.)).ceil())
    } else {
        bound
    }
}

// A positively priced continuous epigraph can move to the maximum
// of its integral lower bounds without disturbing other constraints.
fn integral_epigraph(p: &LpProblem) -> bool {
    let mut csr = None;
    for (j, &cost) in p.cost.iter().enumerate() {
        if cost == 0. {
            continue;
        }
        if p.integrality[j] != Integrality::Continuous {
            if cost.fract() != 0. {
                return false;
            }
            continue;
        }
        let (rows, values) = p.a_matrix.col_slice(j);
        if rows.is_empty() && cost > 0. && p.col_lower[j] == 0. {
            continue;
        }
        if cost < 0. || cost.fract() != 0. || p.col_lower[j].fract() != 0. {
            return false;
        }
        if rows.iter().zip(values).any(|(&i, &v)| {
            v != -1. || p.row_upper[i].fract() != 0. || p.row_lower[i] != f64::NEG_INFINITY
        }) {
            return false;
        }
        let a = csr.get_or_insert_with(|| p.a_matrix.to_csr());
        for &i in rows {
            let (js, vs) = a.row_slice(i);
            if js.iter().filter(|&&k| k == j).count() != 1
                || js.iter().zip(vs).any(|(&k, &a)| {
                    k != j && (p.integrality[k] == Integrality::Continuous || a.fract() != 0.)
                })
            {
                return false;
            }
        }
    }
    true
}

fn integral_interval(lo: f64, hi: f64) -> bool {
    (lo == f64::NEG_INFINITY || lo.fract() == 0.)
        && (hi == f64::INFINITY || hi.fract() == 0.)
        && lo <= hi
}

fn network_policy(p: &LpProblem) -> Rounding {
    if p.cost.iter().any(|v| v.fract() != 0.) {
        return Rounding::Off;
    }
    network_matrix(p)
}

/// For each fixed vector of discrete decisions, a nonempty continuous
/// fiber has an integral optimum whenever the objective is bounded below.
/// Costs need not be integral for this property. It does not say that
/// every point in the fiber is integral.
pub(super) fn integral_recourse(p: &LpProblem) -> bool {
    p.integrality.contains(&Integrality::Continuous) && network_matrix(p) != Rounding::Off
}

fn network_matrix(p: &LpProblem) -> Rounding {
    let mut column_pairs = true;
    for (j, &kind) in p.integrality.iter().enumerate() {
        let (rows, values) = p.a_matrix.col_slice(j);
        if kind == Integrality::Continuous {
            if !integral_interval(p.col_lower[j], p.col_upper[j])
                || values.iter().any(|v| v.abs() != 1.)
                || rows.windows(2).any(|w| w[0] >= w[1])
            {
                return Rounding::Off;
            }
            column_pairs &= rows.len() <= 2;
        } else if values.iter().any(|v| v.fract() != 0.) {
            return Rounding::Off;
        }
    }
    if (0..p.num_rows).any(|i| !integral_interval(p.row_lower[i], p.row_upper[i])) {
        return Rounding::Off;
    }

    // First try orienting the rows. Each two-entry column becomes an arc.
    if column_pairs {
        let mut signs = Signs::new(p.num_rows);
        let signed = p.integrality.iter().enumerate().all(|(j, &kind)| {
            let (rows, v) = p.a_matrix.col_slice(j);
            kind != Integrality::Continuous
                || rows.len() < 2
                || signs.link(rows[0], rows[1], v[0] == v[1])
        });
        return if signed {
            Rounding::Pruning
        } else {
            Rounding::Off
        };
    }

    // Otherwise orient columns, streaming the CSC once. Reject the
    // third continuous coefficient in any row without allocating CSR.
    let mut signs = Signs::new(p.num_cols);
    let mut first = vec![usize::MAX; p.num_rows];
    let mut positive = vec![false; p.num_rows];
    for (j, &kind) in p.integrality.iter().enumerate() {
        if kind != Integrality::Continuous {
            continue;
        }
        let (rows, values) = p.a_matrix.col_slice(j);
        for (&i, &a) in rows.iter().zip(values) {
            let k = first[i];
            if k == usize::MAX {
                first[i] = j;
                positive[i] = a > 0.;
            } else if k == p.num_cols || !signs.link(k, j, positive[i] == (a > 0.)) {
                return Rounding::Off;
            } else {
                first[i] = p.num_cols;
            }
        }
    }
    Rounding::Children
}

// Each node carries the parity of its sign relative to its parent.
struct Signs {
    parent: Vec<usize>,
    rank: Vec<u8>,
    flipped: Vec<bool>,
}

impl Signs {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
            flipped: vec![false; n],
        }
    }

    fn root(&mut self, i: usize) -> (usize, bool) {
        let parent = self.parent[i];
        if i != parent {
            let (root, flip) = self.root(parent);
            self.parent[i] = root;
            self.flipped[i] ^= flip;
        }
        (self.parent[i], self.flipped[i])
    }

    fn link(&mut self, a: usize, b: usize, opposite: bool) -> bool {
        let (mut i, x) = self.root(a);
        let (mut j, y) = self.root(b);
        let different = opposite ^ x ^ y;
        if i == j {
            return !different;
        }
        if self.rank[i] > self.rank[j] {
            std::mem::swap(&mut i, &mut j);
        }
        self.parent[i] = j;
        self.flipped[i] = different;
        self.rank[j] += u8::from(self.rank[i] == self.rank[j]);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    fn model(a: &[i32; 9]) -> LpProblem {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut values = Vec::new();
        for (k, &v) in a.iter().enumerate() {
            if v != 0 {
                rows.push(k / 3);
                cols.push(k % 3);
                values.push(f64::from(v));
            }
        }
        LpProblem {
            name: String::new(),
            num_rows: 3,
            num_cols: 3,
            a_matrix: CscMatrix::from_coo(&rows, &cols, &values, 3, 3),
            cost: vec![1., -2., 3.],
            col_lower: vec![0.; 3],
            col_upper: vec![f64::INFINITY; 3],
            row_lower: vec![f64::NEG_INFINITY; 3],
            row_upper: vec![1.; 3],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Continuous; 3],
        }
    }

    #[test]
    fn proof_rounding_does_not_coarsen_flow_priorities() {
        let policy = Rounding::Pruning;
        assert!(policy.child_bound(1.2) < policy.child_bound(1.7));
        assert_eq!(policy.pruning_bound(1.2), 2.);
        assert_eq!(policy.pruning_bound(-1.2), -1.);
        for v in [
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.,
            -0.2,
            1.00000001,
            -2.99999999,
        ] {
            assert_eq!(Rounding::Off.pruning_bound(v), v);
            assert_eq!(policy.child_bound(v), v);
            assert_eq!(policy.pruning_bound(v), Rounding::Children.child_bound(v));
        }
        assert_eq!(policy.pruning_bound(1.00000001), 1.00000001);
        assert_eq!(policy.pruning_bound(-2.99999999), -2.99999999);
    }

    #[test]
    fn every_certified_three_by_three_matrix_has_only_unit_or_zero_minors() {
        let mut certified = 0;
        let mut transpose = 0;
        for mut code in 0..3_i32.pow(9) {
            let a = std::array::from_fn(|_| {
                let v = code % 3 - 1;
                code /= 3;
                v
            });
            if network_policy(&model(&a)) == Rounding::Off {
                continue;
            }
            certified += 1;
            transpose += usize::from((0..3).any(|j| a[j] * a[j + 3] * a[j + 6] != 0));
            let mut det = 0;
            for i in 0..3 {
                let r = (i + 1) % 3;
                let t = (i + 2) % 3;
                for j in 0..3 {
                    let c = (j + 1) % 3;
                    let u = (j + 2) % 3;
                    let minor = a[3 * r + c] * a[3 * t + u] - a[3 * r + u] * a[3 * t + c];
                    assert!(minor.abs() <= 1, "{a:?}");
                    if i == 0 {
                        det += a[j] * minor;
                    }
                }
            }
            assert!(det.abs() <= 1, "{a:?}");
        }
        assert!(certified > 1000 && transpose > 100);
    }

    #[test]
    fn odd_sign_cycles_and_fractional_data_cannot_certify_bounds() {
        // x+y, y+z, x+z <= 1 has a half-integral vertex.
        let odd = model(&[1, 1, 0, 0, 1, 1, 1, 0, 1]);
        assert_eq!(network_policy(&odd), Rounding::Off);
        let mut p = model(&[1, 1, 0, 0, 1, 1, -1, 0, 1]);
        assert_eq!(network_policy(&p), Rounding::Pruning);
        p.col_lower[0] = -0.5;
        assert_eq!(network_policy(&p), Rounding::Off);
        p.col_lower[0] = 0.;
        p.row_lower[2] = 0.25;
        assert_eq!(network_policy(&p), Rounding::Off);
        p.row_lower[2] = f64::NEG_INFINITY;
        p.cost[0] = 0.25;
        assert_eq!(network_policy(&p), Rounding::Off);
        p.cost[0] = 1.;
        p.a_matrix.values[0] = 2.;
        assert_eq!(network_policy(&p), Rounding::Off);
        p.integrality[0] = Integrality::Integer;
        assert_eq!(network_policy(&p), Rounding::Pruning);
        p.a_matrix.values[0] = 2.000000000000001;
        assert_eq!(network_policy(&p), Rounding::Off);
        p.a_matrix.values[0] = f64::NAN;
        assert_eq!(network_policy(&p), Rounding::Off);
    }

    #[test]
    fn signed_rows_allow_fractional_feasible_points_but_integral_minima() {
        // z >= x, z >= y, x - y = 3 - 2 b. For each binary b the
        // minimum possible z is integral, even with continuous x and y.
        let mut p = model(&[1, -1, 0, 1, 0, -1, 0, 1, -1]);
        p.a_matrix = CscMatrix::from_coo(
            &[0, 1, 0, 2, 1, 2, 2],
            &[0, 0, 1, 1, 2, 2, 3],
            &[1., 1., -1., 1., -1., -1., 2.],
            3,
            4,
        );
        p.cost = vec![1., 0., 0., 0.];
        p.num_cols = 4;
        p.col_lower.push(0.);
        p.col_upper.push(1.);
        p.integrality.push(Integrality::Binary);
        p.row_lower = vec![0., 0., 3.];
        p.row_upper = vec![f64::INFINITY, f64::INFINITY, 3.];
        assert!(!integral_epigraph(&p));
        // Either orientation works here. Prefer retaining LP queue order.
        assert_eq!(Rounding::detect(&p), Rounding::Pruning);
        p.offset = 0.25;
        assert_eq!(Rounding::detect(&p), Rounding::Off);
        p.offset = 0.;
        p.a_matrix.values[0] = 2.;
        assert_eq!(Rounding::detect(&p), Rounding::Off);
    }

    #[test]
    fn difference_constraints_with_a_shared_column_can_lift_child_bounds() {
        let mut p = model(&[1, -1, 0, 1, 0, -1, 1, 0, 0]);
        assert_eq!(Rounding::detect(&p), Rounding::Children);
        // A three-term row in addition to a three-term column rules out
        // both supported certificates even if other TU tests may apply.
        p.a_matrix = model(&[1, -1, 1, 1, 0, -1, 1, 0, 0]).a_matrix;
        assert_eq!(Rounding::detect(&p), Rounding::Off);
    }

    #[test]
    fn duplicate_entries_cannot_disguise_a_nonunit_coefficient() {
        let mut p = model(&[1, 1, 0, 0, 1, 1, -1, 0, 1]);
        p.a_matrix.row_indices[1] = 0;
        p.a_matrix.values[1] = 1.;
        assert_eq!(network_policy(&p), Rounding::Off);
    }
}
