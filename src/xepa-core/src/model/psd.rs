//! Sufficient PSD certificates for Hessians outside the diagonally dominant
//! cone. Every pivot must be proved nonnegative without regularization.
//! Work and fill limits mean "uncertified", never "indefinite".
use num_bigint::{BigInt, Sign};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

#[derive(Clone, Copy, Default)]
struct Interval(f64, f64);

impl Interval {
    // Enclose self - a*b/pivot, where pivot is strictly positive.
    fn schur(self, a: Self, b: Self, pivot: Self) -> Option<Self> {
        let products = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
        let l = products
            .into_iter()
            .fold(f64::INFINITY, f64::min)
            .next_down();
        let h = products
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max)
            .next_up();
        let lower = (l / if l < 0. { pivot.0 } else { pivot.1 }).next_down();
        let upper = (h / if h > 0. { pivot.0 } else { pivot.1 }).next_up();
        let lo = (self.0 - upper).next_down();
        let hi = (self.1 - lower).next_up();
        (lo.is_finite() && hi.is_finite()).then_some(Self(lo, hi))
    }
}

type Row = BTreeMap<usize, Interval>;

fn eliminate(
    block: &[usize],
    rows: &mut [Row],
    diagonal: &mut [Interval],
    work: &mut usize,
    fill: &mut usize,
) -> Option<()> {
    // Degree first, model order for ties. Stale heap entries cannot select
    // a retired vertex twice.
    let mut queue: BinaryHeap<_> = block.iter().map(|&i| Reverse((rows[i].len(), i))).collect();
    while let Some(Reverse((degree, i))) = queue.pop() {
        if degree != rows[i].len() || diagonal[i].0.is_nan() {
            continue;
        }
        let d = diagonal[i];
        if d.0 < 0. || (d.0 == 0. && degree > 0) {
            return None;
        }
        diagonal[i].0 = f64::NAN;
        *work = work.checked_sub(degree.saturating_mul(degree + 1) / 2)?;
        if crate::execution::cancelled() {
            return None;
        }
        let front: Vec<_> = std::mem::take(&mut rows[i]).into_iter().collect();
        for (pos, &(j, a)) in front.iter().enumerate() {
            rows[j].remove(&i);
            diagonal[j] = diagonal[j].schur(a, a, d)?;
            for &(k, b) in &front[..pos] {
                let old = rows[j].get(&k).copied();
                if old.is_none() {
                    *fill = fill.checked_sub(1)?;
                }
                let v = old.unwrap_or_default().schur(a, b, d)?;
                rows[j].insert(k, v);
                rows[k].insert(j, v);
            }
        }
        for &(j, _) in &front {
            queue.push(Reverse((rows[j].len(), j)));
        }
    }
    Some(())
}

// Finite binary64 numbers are dyadic. Scaling an entire component by the
// same power of two preserves inertia, including exact zero eigenvalues.
fn dyadic(v: f64) -> (i64, i32) {
    let bits = v.to_bits();
    let e = ((bits >> 52) & 2047) as i32;
    let mut m = (bits & ((1 << 52) - 1)) as i64;
    if e != 0 {
        m |= 1 << 52;
    }
    let shift = m.trailing_zeros().min(52);
    m >>= shift;
    (if v < 0. { -m } else { m }, e.max(1) - 1075 + shift as i32)
}

// Fraction-free Schur complements for singular or ill-conditioned blocks.
// An exact zero pivot is legal only with an identically zero remaining row.
fn exact(block: &[usize], diag: &[f64], graph: &[Vec<(usize, f64)>], budget: &mut usize) -> bool {
    let n = block.len();
    if n > 256 || n * n * n > *budget || crate::execution::cancelled() {
        return false;
    }
    *budget -= n * n * n;
    let scale = block
        .iter()
        .flat_map(|&i| std::iter::once(diag[i]).chain(graph[i].iter().map(|e| e.1)))
        .filter(|&v| v != 0.)
        .map(|v| dyadic(v).1)
        .min()
        .unwrap_or(0);
    let integer = |v: f64| {
        let (m, e) = dyadic(v);
        BigInt::from(m) << (e - scale).max(0) as usize
    };
    let mut a = vec![BigInt::default(); n * n];
    for (j, &i) in block.iter().enumerate() {
        a[j * n + j] = integer(diag[i]);
        for &(k, v) in &graph[i] {
            if k > i {
                let Ok(col) = block.binary_search(&k) else {
                    return false;
                };
                a[j * n + col] = integer(v);
            }
        }
    }
    let mut prev = BigInt::from(1);
    for k in 0..n {
        let pivot = a[k * n + k].clone();
        match pivot.sign() {
            Sign::Minus => return false,
            Sign::NoSign => {
                if a[k * n + k + 1..(k + 1) * n]
                    .iter()
                    .any(|x| x.sign() != Sign::NoSign)
                {
                    return false;
                }
                continue;
            }
            Sign::Plus => {}
        }
        if pivot.bits() > 16384 || crate::execution::cancelled() {
            return false;
        }
        for i in k + 1..n {
            for j in i..n {
                a[i * n + j] = (&pivot * &a[i * n + j] - &a[k * n + i] * &a[k * n + j]) / &prev;
            }
        }
        prev = pivot;
    }
    true
}

pub(super) fn certify(diag: &[f64], edges: &[(usize, usize, f64)], radius: &[f64]) -> bool {
    let n = diag.len();
    if diag.iter().any(|&v| v < 0.)
        || edges
            .iter()
            .any(|&(i, j, _)| diag[i] == 0. || diag[j] == 0.)
    {
        return false;
    }
    let mut graph = vec![Vec::new(); n];
    for &(i, j, v) in edges {
        graph[i].push((j, v));
        graph[j].push((i, v));
    }
    let mut visited = vec![false; n];
    let mut rows = vec![Row::new(); n];
    let mut d: Vec<_> = diag.iter().map(|&x| Interval(x, x)).collect();
    let mut work = 128_000_000;
    let mut fill = 8_000_000;
    let mut budget = 32_000_000;
    for root in 0..n {
        if visited[root] || diag[root] >= radius[root] {
            continue;
        }
        let mut block = vec![root];
        visited[root] = true;
        let mut pos = 0;
        while pos < block.len() {
            let i = block[pos];
            pos += 1;
            for &(j, v) in &graph[i] {
                if !std::mem::replace(&mut visited[j], true) {
                    block.push(j);
                }
                rows[i].insert(j, Interval(v, v));
            }
        }
        if eliminate(&block, &mut rows, &mut d, &mut work, &mut fill).is_none() {
            block.sort_unstable();
            if !exact(&block, diag, &graph, &mut budget) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CscMatrix, model::SparseHessian};

    fn two(a: f64, b: f64, c: f64) -> Result<SparseHessian, String> {
        SparseHessian::from_upper(&CscMatrix::from_raw(
            vec![0, 1, 3],
            vec![0, 0, 1],
            vec![a, b, c],
            2,
            2,
        ))
    }

    #[test]
    fn rank_deficient_blocks_and_adjacent_indefinite_inputs() {
        for exponent in [-1074, -1000, -500, 0, 500, 1000] {
            let unit = if exponent == -1074 {
                f64::from_bits(1)
            } else {
                2f64.powi(exponent)
            };
            for sign in [-1., 1.] {
                let b = sign * 3. * unit;
                let c = 9. * unit;
                let q = two(unit, b, c).unwrap();
                assert_eq!(q.diagonal_remainder(), None);
                assert!(two(unit, b, c.next_down()).is_err());
                assert!(two(unit, b, c.next_up()).is_ok());
            }
        }
        assert!(two(0., 1e-100, 1e20).is_err());
        assert!(two(-1., 0., 10.).is_err());
    }

    #[test]
    fn signed_gram_with_dependent_interior_pivot() {
        // Gram of (1,0),(2,0),(3,1),(1,3). Both the second and
        // last pivots vanish. Altering the last diagonal by one ulp
        // or leaving a nonzero in the null row destroys PSD.
        let mut a = CscMatrix::from_raw(
            vec![0, 1, 3, 6, 10],
            vec![0, 0, 1, 0, 1, 2, 0, 1, 2, 3],
            vec![1., 2., 4., 3., 6., 10., 1., 2., 6., 10.],
            4,
            4,
        );
        assert!(SparseHessian::from_upper(&a).is_ok());
        for j in [4, 9] {
            let v = a.values[j];
            a.values[j] = v.next_down();
            assert!(SparseHessian::from_upper(&a).is_err());
            a.values[j] = v;
        }
    }

    #[test]
    fn scaled_sparse_chain_needs_no_dense_fallback() {
        let n = 8192;
        let d = |i: usize| if i % 2 == 0 { 1. } else { 32. };
        let diag: Vec<_> = (0..n).map(|i| 3. * d(i) * d(i)).collect();
        let edges: Vec<_> = (1..n).map(|i| (i - 1, i, -32.)).collect();
        let radius = vec![64.; n];
        assert!(certify(&diag, &edges, &radius));
        let mut bad = diag;
        bad[n - 1] = 1e-6;
        assert!(!certify(&bad, &edges, &radius));
    }

    #[test]
    fn large_non_dominant_gram_block_over_96_certifies_psd() {
        // 128x128 non-diagonally-dominant rank-deficient Gram block G = B^T B
        // (n = 128 > previous 96 limit) with exact zero eigenvalues.
        let n = 128usize;
        let mut diag = vec![0.0; n];
        let mut edges = Vec::new();
        let mut radius = vec![0.0; n];
        // Build B with 2 rows: B[0, j] = 1.0, B[1, j] = (j % 4) as f64
        for i in 0..n {
            let bi = (i % 4) as f64;
            diag[i] = 1.0 + bi * bi;
            for j in (i + 1)..n {
                let bj = (j % 4) as f64;
                let v = 1.0 + bi * bj;
                edges.push((i, j, v));
                radius[i] += v.abs();
                radius[j] += v.abs();
            }
        }
        assert!(certify(&diag, &edges, &radius));
        // Breaking PSD by 1 ulp on the last diagonal must fail certification!
        diag[n - 1] = diag[n - 1].next_down();
        assert!(!certify(&diag, &edges, &radius));
    }
}
