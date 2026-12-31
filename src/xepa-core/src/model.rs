//! Validated quadratic data, separate from the compact linear model.
use crate::CscMatrix;
mod domains;
mod psd;
pub use domains::{
    CommitmentHint, CommitmentRole, CompiledModel, Domain, Indicator, Model, SosKind,
    SpecialOrderedSet, StructureHints,
};

/// Symmetric positive semidefinite Q in offset + c'x + x'Qx/2.
/// Entries outside the diagonal are stored once. Convexity is certified
/// by diagonal dominance, sparse interval elimination or exact arithmetic.
#[derive(Clone, Debug)]
pub struct SparseHessian {
    diagonal: Vec<f64>,
    edges: Vec<(usize, usize, f64)>,
}

// TwoSum gives the exact error of a finite sum. Round up only when
// necessary, so a row that sums exactly to its diagonal remains admissible.
fn add_up(a: f64, b: f64) -> f64 {
    let s = a + b;
    let z = s - a;
    if (a - (s - z)) + (b - z) > 0. {
        s.next_up()
    } else {
        s
    }
}

impl SparseHessian {
    /// Validate upper triangular CSC with no repeated coordinates.
    pub fn from_upper(a: &CscMatrix) -> Result<Self, String> {
        let n = a.ncols;
        if a.nrows != n
            || n > u32::MAX as usize
            || a.col_ptrs.len() != n + 1
            || a.col_ptrs.first() != Some(&0)
            || a.col_ptrs.last() != Some(&a.values.len())
            || !a.col_ptrs.is_sorted()
            || a.row_indices.len() != a.values.len()
            || a.row_indices.iter().any(|&i| i >= n)
            || a.has_duplicate_indices()
        {
            return Err("invalid Hessian CSC structure".into());
        }
        let mut diagonal = vec![0.; n];
        let mut radius = vec![0.; n];
        let mut edges = Vec::new();
        for j in 0..n {
            let (rows, values) = a.col_slice(j);
            for (&i, &v) in rows.iter().zip(values) {
                if i > j || !v.is_finite() {
                    return Err("expected a finite upper triangular Hessian".into());
                }
                if i == j {
                    diagonal[i] = v;
                } else if v != 0. {
                    radius[i] = add_up(radius[i], v.abs());
                    radius[j] = add_up(radius[j], v.abs());
                    edges.push((i, j, v));
                }
            }
        }
        if radius.iter().zip(&diagonal).any(|(r, d)| r > d)
            && !psd::certify(&diagonal, &edges, &radius)
        {
            return Err("cannot certify positive semidefiniteness of Hessian".into());
        }
        Ok(Self { diagonal, edges })
    }

    pub fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }

    /// Downward enclosure of d[i] - sum_j |q[i,j]| over off-diagonal
    /// entries. The returned singleton squares and the signed pair
    /// squares give a convex underestimator for outer approximation.
    /// Returns None when the pair-square decomposition would be invalid.
    pub fn diagonal_remainder(&self) -> Option<Vec<f64>> {
        let mut radius = vec![0.; self.diagonal.len()];
        for &(i, j, v) in &self.edges {
            radius[i] = add_up(radius[i], v.abs());
            radius[j] = add_up(radius[j], v.abs());
        }
        self.diagonal
            .iter()
            .zip(radius)
            .map(|(&d, r)| {
                // Negating an upward enclosure reverses the rounding direction.
                (r <= d).then(|| -add_up(-d, r))
            })
            .collect()
    }

    /// Strict upper triangle as (row, column, value).
    pub fn couplings(&self) -> &[(usize, usize, f64)] {
        &self.edges
    }

    pub fn product(&self, x: &[f64], out: &mut [f64]) {
        assert_eq!(x.len(), self.diagonal.len());
        assert_eq!(out.len(), x.len());
        for ((r, &d), &v) in out.iter_mut().zip(&self.diagonal).zip(x) {
            *r = d * v;
        }
        for &(i, j, v) in &self.edges {
            out[i] = v.mul_add(x[j], out[i]);
            out[j] = v.mul_add(x[i], out[j]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pair_decomposition_never_rounds_the_remainder_up() {
        let a = CscMatrix::from_raw(
            vec![0, 1, 3, 5],
            vec![0, 0, 1, 0, 2],
            vec![2., -1., 1., f64::EPSILON / 4., 1.],
            3,
            3,
        );
        let q = SparseHessian::from_upper(&a).unwrap();
        let rest = q.diagonal_remainder().unwrap();
        assert!(0. < rest[0] && rest[0] < 1.);
        assert_eq!(rest[1], 0.);
        assert_eq!(rest[2], 1_f64.next_down());
    }

    #[test]
    fn validates_triangle_and_positive_semidefinite_certificate() {
        let make = |v| CscMatrix::from_raw(vec![0, 1, 3], vec![0, 0, 1], vec![1., v, 1.], 2, 2);
        let q = SparseHessian::from_upper(&make(-1.)).unwrap();
        let mut y = [0.; 2];
        q.product(&[3., 1.], &mut y);
        assert_eq!(y, [2., -2.]);
        for v in [f64::NAN, f64::INFINITY, 1f64.next_up()] {
            assert!(SparseHessian::from_upper(&make(v)).is_err());
        }
        let mut a = make(0.);
        a.row_indices[0] = 1;
        assert!(SparseHessian::from_upper(&a).is_err());
        a.row_indices[0] = 0;
        a.row_indices[1] = 1;
        assert!(SparseHessian::from_upper(&a).is_err());
        assert_eq!(add_up(1., 1e-30), 1f64.next_up());
    }
}
