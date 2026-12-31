//! Pooled balance estimates for large dispatches. General unit-sum factoring
//! lives in `xepa_presolve::factor_sums`.
#[cfg(test)]
use super::Integrality;
use super::{CsrMatrix, LpProblem};
#[cfg(test)]
pub(super) use xepa_presolve::factor_sums::factor_sums;
pub(super) use xepa_presolve::factor_sums::{reserve_model, shared_balances};

// A pair of aggregate shortage and surplus equations identifies a group of
// nodal balances. Sum them into one energy equation for the guide only.
// The prices are hints. Even when tiny angle residuals are dropped here,
// the certificate and final dispatch use the original coefficients.
pub(super) struct Pool {
    positive: usize,
    negative: usize,
    balances: Vec<usize>,
    energy: Vec<(usize, f64)>,
}

// A mismatch total is a sum of unit slacks minus one aggregate variable.
// Each slack occurs in exactly one other equation. Its sign there identifies
// shortage or surplus. Pair totals by the set of balances, never by position.
fn balance_set(
    p: &LpProblem,
    a: &CsrMatrix,
    row: usize,
    min_buses: usize,
) -> Option<(Vec<usize>, usize)> {
    let (cols, values) = a.row_slice(row);
    if cols.len() <= min_buses || p.row_lower[row] != 0. || p.row_upper[row] != 0. {
        return None;
    }
    let mut balances = Vec::with_capacity(cols.len() - 1);
    let mut polarity = None;
    let mut aggregate = false;
    for (&j, &value) in cols.iter().zip(values) {
        if value == -1. && !aggregate {
            aggregate = true;
            continue;
        }
        if value != 1. {
            return None;
        }
        let (rows, v) = p.a_matrix.col_slice(j);
        if rows.len() != 2 {
            return None;
        }
        let other = usize::from(rows[0] == row);
        let i = rows[other];
        if i == row || p.row_lower[i] != p.row_upper[i] || !p.row_lower[i].is_finite() {
            return None;
        }
        let side = match v[other] {
            -1. => 0,
            1. => 1,
            _ => return None,
        };
        if polarity.replace(side).is_some_and(|old| old != side) {
            return None;
        }
        balances.push(i);
    }
    if !aggregate {
        return None;
    }
    balances.sort_unstable();
    if balances.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    Some((balances, polarity?))
}

pub(super) fn pooled_guide(p: &mut LpProblem, a: &CsrMatrix, min_buses: usize) -> Vec<Pool> {
    let mut pools = Vec::new();
    let mut group = vec![usize::MAX; p.num_rows];
    let mut angle = vec![false; p.num_cols];
    let mut totals = vec![0.; p.num_cols];
    let mut seen = vec![false; p.num_cols];
    let mut touched = Vec::new();
    let mut pairs = std::collections::BTreeMap::new();
    for row in 0..p.num_rows {
        if let Some((balances, side)) = balance_set(p, a, row, min_buses) {
            let entry = pairs.entry(balances).or_insert([None; 2]);
            // Multiple totals of one polarity leave the pairing ambiguous.
            entry[side] = Some(if entry[side].is_none() {
                row
            } else {
                usize::MAX
            });
        }
    }
    for (balances, pair) in pairs {
        let [Some(row), Some(negative)] = pair else {
            continue;
        };
        if row == usize::MAX
            || negative == usize::MAX
            || balances
                .iter()
                .chain([&row, &negative])
                .any(|&i| group[i] != usize::MAX)
        {
            continue;
        }
        let mut rhs = 0.;
        for (&i, sign) in balances
            .iter()
            .map(|i| (i, 1.))
            .chain([(&row, 1.), (&negative, -1.)])
        {
            let (js, vs) = a.row_slice(i);
            rhs += p.row_lower[i] * sign;
            group[i] = pools.len();
            for (&j, &v) in js.iter().zip(vs) {
                if !seen[j] {
                    seen[j] = true;
                    touched.push(j);
                }
                totals[j] += sign * v;
            }
        }
        p.row_lower[row] = rhs;
        p.row_upper[row] = rhs;
        let mut energy = Vec::new();
        touched.sort_unstable();
        for j in touched.drain(..) {
            let v: f64 = std::mem::take(&mut totals[j]);
            seen[j] = false;
            if v.abs() > 1e-7 {
                energy.push((j, v));
            } else if p.col_lower[j] < 0. && p.col_upper[j].is_finite() && p.cost[j] == 0. {
                angle[j] = true;
            }
        }
        pools.push(Pool {
            positive: row,
            negative,
            balances,
            energy,
        });
    }
    if pools.is_empty() {
        return pools;
    }
    let mut b = CsrMatrix {
        nrows: p.num_rows,
        ncols: p.num_cols,
        row_ptrs: vec![0],
        col_indices: vec![],
        values: vec![],
    };
    for (i, &id) in group.iter().enumerate() {
        let (js, vs) = a.row_slice(i);
        if id != usize::MAX && pools[id].positive == i {
            for &(j, v) in &pools[id].energy {
                b.col_indices.push(j);
                b.values.push(v);
            }
        } else if id != usize::MAX
            || js.iter().any(|&j| angle[j])
            || (p.row_lower[i] == f64::NEG_INFINITY && p.row_upper[i] == f64::INFINITY)
        {
            p.row_lower[i] = f64::NEG_INFINITY;
            p.row_upper[i] = f64::INFINITY;
        } else {
            b.col_indices.extend_from_slice(js);
            b.values.extend_from_slice(vs);
        }
        b.row_ptrs.push(b.values.len());
    }
    p.a_matrix = b.to_csc();
    pools
}

impl Pool {
    pub(super) fn lift(&self, prices: &mut [f64]) {
        let value = prices[self.positive];
        for &i in &self.balances {
            prices[i] = value;
        }
        prices[self.negative] = -value;
    }
}
// The pooled balance already carries a common energy price. Retain
// only deviations from the median, and the prices on omitted rows.
// This changes the guide objective only. After lifting prices, restore
// these terms and evaluate support against the entire original model.
pub(super) fn congestion(
    p: &LpProblem,
    relaxed: &mut LpProblem,
    a: &CsrMatrix,
    pools: &[Pool],
    input: &[f64],
) -> Option<Vec<f64>> {
    if pools.is_empty() || input.is_empty() {
        return None;
    }
    let mut signal = vec![0.; p.num_rows];
    for (i, &price) in input.iter().take(p.num_rows).enumerate() {
        if !relaxed.row_lower[i].is_finite()
            && !relaxed.row_upper[i].is_finite()
            && price.is_finite()
        {
            signal[i] = price;
        }
    }
    for pool in pools {
        let mut vs: Vec<_> = pool.balances.iter().map(|&i| signal[i]).collect();
        let mid = vs.len() / 2;
        let v = *vs.select_nth_unstable_by(mid, f64::total_cmp).1;
        for &i in &pool.balances {
            signal[i] -= v;
        }
        signal[pool.positive] = input.get(pool.positive)? - v;
        signal[pool.negative] = input.get(pool.negative)? + v;
    }
    let mut cost = p.cost.clone();
    for (i, &y) in signal.iter().enumerate() {
        if y == 0. {
            continue;
        }
        let (js, vs) = a.row_slice(i);
        for (&j, &v) in js.iter().zip(vs) {
            cost[j] -= v * y;
        }
    }
    for (j, c) in cost.iter_mut().enumerate() {
        if !c.is_finite() {
            return None;
        }
        // Avoid introducing new unbounded directions on isolated columns.
        if p.cost[j] >= 0. && !p.col_upper[j].is_finite() && *c < 0.
            || p.cost[j] <= 0. && !p.col_lower[j].is_finite() && *c > 0.
        {
            *c = 0.;
        }
    }
    relaxed.cost = cost;
    Some(signal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::{CscMatrix, ObjSense};

    fn network() -> LpProblem {
        // Two balances and a line limit, then totals for positive and
        // negative mismatch. The generator has unit cost at the first bus.
        LpProblem {
            name: "two buses".into(),
            num_rows: 5,
            num_cols: 9,
            a_matrix: CscMatrix::from_coo(
                &[0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4],
                &[0, 1, 0, 1, 2, 3, 5, 0, 1, 4, 6, 3, 4, 7, 5, 6, 8],
                &[
                    1., -1., 2., -2., 1., -1., 1., -2., 2., -1., 1., 1., 1., -1., 1., 1., -1.,
                ],
                5,
                9,
            ),
            row_lower: vec![-5., 2., 4., 0., 0.],
            row_upper: vec![5., 2., 4., 0., 0.],
            col_lower: vec![-3., -3., 0., 0., 0., 0., 0., 0., 0.],
            col_upper: vec![10.; 9],
            cost: vec![0., 0., 1., 0., 0., 0., 0., 10., 10.],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Continuous; 9],
        }
    }

    #[test]
    fn pooled_prices_restore_the_reference_signal() {
        let p = network();
        let a = p.a_matrix.to_csr();
        let mut q = p.clone();
        let pools = pooled_guide(&mut q, &a, 2);
        let prices = [-0.2, 2., 3., 5., -4.];
        assert!(congestion(&p, &mut q, &a, &pools, &[]).is_none());
        let delta = congestion(&p, &mut q, &a, &pools, &prices).unwrap();
        let mut lifted = vec![0.; 5];
        lifted[3] = 3.;
        pools[0].lift(&mut lifted);
        for i in 0..5 {
            assert!((lifted[i] + delta[i] - prices[i]).abs() < 1e-10);
        }
        for j in 0..9 {
            let (rows, vals) = p.a_matrix.col_slice(j);
            let diff = rows
                .iter()
                .zip(vals)
                .map(|(&i, &w)| delta[i] * w)
                .sum::<f64>();
            assert!((p.cost[j] - q.cost[j] - diff).abs() < 1e-10);
        }
    }

    #[test]
    fn pooled_prices_are_rechecked_on_the_full_network() {
        let p = network();
        let mut q = p.clone();
        let pools = pooled_guide(&mut q, &p.a_matrix.to_csr(), 2);
        assert_eq!(pools.len(), 1);
        let a = q.a_matrix.to_csr();
        assert_eq!(a.row_slice(3), (&[2, 7, 8][..], &[1., -1., 1.][..]));
        assert_eq!(q.row_lower[3], 6.);
        assert_eq!(q.a_matrix.nnz(), 3);
        // Meeting total demand alone can violate the bus balances.
        let mut x = [0., 0., 6., 0., 0., 0., 0., 0., 0.];
        assert!(xepa_mip::heuristics::is_integer_feasible(&q, &x));
        assert!(!xepa_mip::heuristics::is_integer_feasible(&p, &x));
        x[1] = 2.;
        assert!(xepa_mip::heuristics::is_integer_feasible(&p, &x));
        for price in [-100., 0., 1., 5., 100.] {
            let mut y = [0., 0., 0., price, 0.];
            pools[0].lift(&mut y);
            assert_eq!(y, [0., price, price, price, -price]);
            let v =
                xepa_mip::relaxation::enclosed_bound(&p, &y, &p.col_lower, &p.col_upper).unwrap();
            assert!(v <= 6.);
            if price == 1. {
                assert!(v > 5.999999);
            }
        }
    }

    #[test]
    fn interleaved_totals_and_reversed_slack_columns_restore_the_same_prices() {
        let mut q = network();
        // Map old to new positions. Totals now straddle the bus equations,
        // aggregate columns precede their slacks and slack orders differ.
        let rows = [2, 4, 1, 3, 0];
        let cols = [5, 6, 7, 3, 4, 8, 2, 0, 1];
        let mut r = vec![];
        let mut c = vec![];
        let mut v = vec![];
        for (old, new) in cols.into_iter().enumerate() {
            let (indices, values) = q.a_matrix.col_slice(old);
            for (&i, &value) in indices.iter().zip(values) {
                r.push(rows[i]);
                c.push(new);
                v.push(value);
            }
        }
        q.a_matrix = CscMatrix::from_coo(&r, &c, &v, 5, 9);
        for side in [&mut q.row_lower, &mut q.row_upper] {
            let old = side.clone();
            for (i, new) in rows.into_iter().enumerate() {
                side[new] = old[i];
            }
        }
        for side in [&mut q.col_lower, &mut q.col_upper, &mut q.cost] {
            let old = side.clone();
            for (i, new) in cols.into_iter().enumerate() {
                side[new] = old[i];
            }
        }
        let a = q.a_matrix.to_csr();
        let pools = pooled_guide(&mut q, &a, 2);
        assert_eq!(pools.len(), 1);
        let mut y = vec![0.; 5];
        y[rows[3]] = 7.;
        pools[0].lift(&mut y);
        assert_eq!(rows.map(|i| y[i]), [0., 7., 7., 7., -7.]);
        assert_eq!(q.row_lower[rows[3]], 6.);
    }

    #[test]
    fn mismatched_slack_polarity_keeps_the_network() {
        let mut q = network();
        let k = q.a_matrix.col_ptrs[3];
        q.a_matrix.values[k] = 1.;
        let a = q.a_matrix.to_csr();
        assert!(pooled_guide(&mut q, &a, 2).is_empty());
        assert_eq!(q.a_matrix.nnz(), 17);
    }
}
