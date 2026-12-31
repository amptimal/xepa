//! Recover prices as hints across row and penalty-column insertions.
use super::relaxation::enclosed_bound;
use xepa_core::{LpProblem, ObjSense};

// Fingerprints only suggest a correspondence. Coefficient changes on
// balance equalities and inserted singleton penalties are common. Even a
// collision can only weaken the freshly computed lower bound.
fn keys(p: &LpProblem) -> Vec<(u64, usize)> {
    let mut hash = vec![0_u64; p.num_rows];
    let mut label = 0_u64;
    for j in 0..p.num_cols {
        let (rows, values) = p.a_matrix.col_slice(j);
        if rows.len() <= 1 {
            continue;
        }
        label += 1;
        for (&i, &v) in rows.iter().zip(values) {
            let bits = if p.row_lower[i] == p.row_upper[i] {
                0
            } else {
                v.to_bits().rotate_left(21)
            };
            hash[i] = (hash[i] ^ label ^ bits)
                .wrapping_mul(0x9e3779b97f4a7c15)
                .rotate_left(11);
        }
    }
    let mut k: Vec<_> = hash.into_iter().enumerate().map(|(i, h)| (h, i)).collect();
    k.sort_unstable();
    k
}
pub fn transfer(p: &LpProblem, old: &LpProblem, prices: &[f64]) -> Option<f64> {
    if p.sense != ObjSense::Minimize || prices.len() < old.num_rows {
        return None;
    }
    reprice(p, &hints(old, prices))
}

// Keep only the row keys and multipliers. The guide need not retain
// another matrix snapshot across security rounds.
pub fn hints(old: &LpProblem, prices: &[f64]) -> Vec<(u64, f64)> {
    keys(old).into_iter().map(|(k, j)| (k, prices[j])).collect()
}

pub fn reprice(p: &LpProblem, prices: &[(u64, f64)]) -> Option<f64> {
    if p.sense != ObjSense::Minimize || prices.is_empty() {
        return None;
    }
    let mut y = vec![0.; p.num_rows];
    let mut prev = prices.iter().copied().peekable();
    for (h, i) in keys(p) {
        while prev.next_if(|&(k, _)| k < h).is_some() {}
        if let Some((_, v)) = prev.next_if(|&(k, _)| k == h)
            && v.is_finite()
            && (v <= 0. || p.row_lower[i].is_finite())
            && (v >= 0. || p.row_upper[i].is_finite())
        {
            y[i] = v;
        }
    }
    // Leave headroom for unbounded penalty columns at a tight dual price.
    // A reduced cost with the wrong sign on an open side still fails the
    // outward-rounded check. Never clip individual reduced costs.
    for v in &mut y {
        *v *= 1. - 1e-8;
    }
    if let Some(b) = enclosed_bound(p, &y, &p.col_lower, &p.col_upper) {
        return Some(b);
    }
    let rows = short_rows(p)?;
    let (lo, hi) =
        super::relaxation::propagate_rows(p, &rows, p.col_lower.clone(), p.col_upper.clone());
    enclosed_bound(p, &y, &lo, &hi)
}

// Only whole rows can imply finite bounds. Skip long security rows here
// to avoid transposing the whole matrix. Support still visits every entry.
fn short_rows(p: &LpProblem) -> Option<xepa_core::CsrMatrix> {
    let mut lengths = vec![0usize; p.num_rows];
    for &i in &p.a_matrix.row_indices {
        lengths[i] += 1;
    }
    let mut ptr = Vec::with_capacity(p.num_rows + 1);
    ptr.push(0);
    for &n in &lengths {
        ptr.push(ptr.last()? + if n <= 64 { n } else { 0 });
    }
    let nnz = *ptr.last()?;
    if nnz == 0 || nnz > 3_000_000 || xepa_core::execution::cancelled() {
        return None;
    }
    let mut pos = ptr.clone();
    let mut idx = vec![0; nnz];
    let mut val = vec![0.; nnz];
    for j in 0..p.num_cols {
        let (r, a) = p.a_matrix.col_slice(j);
        for (&i, &v) in r.iter().zip(a) {
            if lengths[i] <= 64 {
                idx[pos[i]] = j;
                val[pos[i]] = v;
                pos[i] += 1;
            }
        }
    }
    Some(xepa_core::CsrMatrix::from_raw(
        ptr, idx, val, p.num_rows, p.num_cols,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::{CscMatrix, Integrality};

    fn base() -> LpProblem {
        LpProblem {
            name: String::new(),
            num_rows: 2,
            num_cols: 1,
            a_matrix: CscMatrix::from_raw(vec![0, 2], vec![0, 1], vec![1., 2.], 2, 1),
            cost: vec![1.],
            col_lower: vec![0.],
            col_upper: vec![10.],
            row_lower: vec![2., f64::NEG_INFINITY],
            row_upper: vec![f64::INFINITY, 10.],
            integrality: vec![Integrality::Continuous],
            col_names: vec![],
            row_names: vec![],
            offset: 0.,
            sense: ObjSense::Minimize,
        }
    }

    #[test]
    fn rematches_after_insertions_and_prices_the_new_rhs_and_objective() {
        let old = base();
        // min 7 + 9s + x, x >= 3, 2x <= 10, 3x - s <= 12.
        let mut p = LpProblem {
            num_rows: 3,
            num_cols: 2,
            a_matrix: CscMatrix::from_raw(
                vec![0, 1, 4],
                vec![0, 0, 1, 2],
                vec![-1., 3., 1., 2.],
                3,
                2,
            ),
            cost: vec![9., 1.],
            col_lower: vec![0.; 2],
            col_upper: vec![f64::INFINITY, 10.],
            row_lower: vec![f64::NEG_INFINITY, 3., f64::NEG_INFINITY],
            row_upper: vec![12., f64::INFINITY, 10.],
            offset: 7.,
            integrality: vec![Integrality::Continuous; 2],
            ..base()
        };
        let b = transfer(&p, &old, &[1., 0.]).unwrap();
        assert!(b > 9.999 && b <= 10.);
        p.cost[1] = 0.;
        for y in [[1., 0.], [100., -10.], [f64::NAN, 1.]] {
            assert!(transfer(&p, &old, &y).unwrap() <= 7.);
        }
        assert!(transfer(&p, &old, &[]).is_none());
        p.sense = ObjSense::Maximize;
        assert!(transfer(&p, &old, &[1., 0.]).is_none());
    }

    #[test]
    fn supports_implied_bounds_but_rejects_an_open_profitable_ray() {
        let mut p = base();
        p.col_upper[0] = f64::INFINITY;
        p.cost[0] = -1.;
        let b = transfer(&p, &base(), &[0.; 2]).unwrap();
        assert!(b <= -5. && b > -5.001);
        p.row_upper[1] = f64::INFINITY;
        assert!(transfer(&p, &base(), &[0.; 2]).is_none());
    }

    #[test]
    fn propagation_never_uses_partial_rows() {
        let mut p = base();
        p.num_cols = 65;
        let mut idx = vec![0; 65];
        idx.push(1);
        let mut ptr: Vec<_> = (0..65).collect();
        ptr.push(66);
        p.a_matrix = CscMatrix::from_raw(ptr, idx, vec![1.; 66], 2, 65);
        let a = short_rows(&p).unwrap();
        assert!(a.row_slice(0).0.is_empty());
        assert_eq!(a.row_slice(1).0, &[64]);
    }
}
