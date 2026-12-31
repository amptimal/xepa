//! Dantzig-Wolfe pricing over embedded binary knapsacks.
//!
//! Separate x from conv(patterns) in the original columns. The restricted
//! dual maximizes a'x - b subject to a'P <= b for each known pattern P.
//! Nonnegative a <= 1 suffices for a down-monotone hull. Price a new
//! column by exact integer DP. Even if the LP or generation budget runs
//! out, the final DP value is a valid support bound for its integer prices.
//! Rows outside the block may couple any of its columns to the rest of the MIP.
use super::{
    Cut, Integrality, LpProblem,
    cuts::{CutSense, CutType},
    decomposition::Rows,
};
use std::{collections::BTreeMap, time::Instant};
use xepa_core::{CscMatrix, CsrMatrix, execution};
use xepa_simplex::{SimplexConfig, SimplexStatus, session::LpSession};

#[derive(Clone, Ord, PartialOrd, Eq, PartialEq, Debug)]
struct Shape {
    capacity: usize,
    weights: Vec<usize>,
}

impl Shape {
    fn price(&self, profit: &[u32]) -> (u32, u64) {
        let mut best = vec![(0u32, 0u64); self.capacity + 1];
        for (i, (&w, &p)) in self.weights.iter().zip(profit).enumerate() {
            if p == 0 {
                continue;
            }
            for c in (w..=self.capacity).rev() {
                let (v, mask) = best[c - w];
                if v + p > best[c].0 {
                    best[c] = (v + p, mask | (1u64 << i));
                }
            }
        }
        best[self.capacity]
    }
}

struct Block {
    // Ordered by weight so column permutations preserve the pricing LP.
    literals: Vec<(usize, bool)>,
    point: Vec<f64>,
}

fn extract(
    p: &LpProblem,
    js: &[usize],
    vs: &[f64],
    sign: f64,
    bound: f64,
    x: &[f64],
) -> Option<(Shape, Block)> {
    if !(3..=64).contains(&js.len()) || !bound.is_finite() || bound.abs() > 1e12 {
        return None;
    }
    let mut cap = (sign * bound).floor() as i64;
    let mut items = Vec::with_capacity(js.len());
    for (&j, &v) in js.iter().zip(vs) {
        if p.integrality[j] == Integrality::Continuous
            || p.col_lower[j] < 0.
            || p.col_upper[j] > 1.
            || v.fract() != 0.
            || v.abs() > 1e12
            || v == 0.
        {
            return None;
        }
        let flipped = sign * v < 0.;
        let w = v.abs() as i64;
        if flipped {
            cap += w;
        }
        items.push((w, j, flipped));
    }
    if cap < 1 {
        return None;
    }
    items.sort_unstable();
    // Rounding all weights and the capacity down by the same divisor
    // relaxes the packing row. This bounds DP space independently of M.
    let scale = (cap + 4095) / 4096;
    let capacity = (cap / scale) as usize;
    let mut weights = Vec::new();
    let mut literals = Vec::new();
    let mut point = Vec::new();
    for (w, j, flip) in items {
        let weight = (w / scale) as usize;
        if weight == 0 {
            continue;
        }
        let value = if flip { 1. - x[j] } else { x[j] };
        if value <= 1e-9 {
            continue;
        }
        weights.push(weight);
        point.push(value);
        literals.push((j, flip));
    }
    if weights.len() < 2
        || weights.iter().sum::<usize>() <= capacity
        || !point.iter().any(|v| (1e-7..1. - 1e-7).contains(v))
    {
        return None;
    }
    Some((Shape { capacity, weights }, Block { literals, point }))
}

struct Restricted {
    lp: LpSession,
    patterns: Vec<u64>,
}

impl Restricted {
    fn new(n: usize) -> Self {
        let mut cost = vec![0.; n + 1];
        cost[n] = 1.;
        let mut hi = vec![1.; n + 1];
        hi[n] = n as f64;
        let lp = LpSession::new(Rows::default().model(cost, vec![0.; n + 1], hi));
        Self {
            lp,
            patterns: Vec::new(),
        }
    }

    fn insert(&mut self, n: usize, pattern: u64) {
        let mut jj: Vec<_> = (0..n).filter(|&i| pattern >> i & 1 == 1).collect();
        let mut values = vec![1.; jj.len()];
        jj.push(n);
        values.push(-1.);
        let row = CscMatrix::from_coo(&vec![0; jj.len()], &jj, &values, 1, n + 1);
        self.lp.append_rows(&row, &[f64::NEG_INFINITY], &[0.]);
        self.patterns.push(pattern);
    }

    fn separate(&mut self, shape: &Shape, block: &Block, x: &[f64], end: Instant) -> Option<Cut> {
        let n = block.point.len();
        for (j, &v) in block.point.iter().enumerate() {
            self.lp.set_cost(j, -v);
        }
        let mut best = None;
        let mut score = 1e-6;
        for _ in 0..48 {
            if execution::cancelled() || Instant::now() >= end {
                break;
            }
            let r = self.lp.solve(SimplexConfig {
                time_limit: end.saturating_duration_since(Instant::now()).as_secs_f64(),
                ..Default::default()
            });
            if r.status != SimplexStatus::Optimal || r.objective >= -1e-7 {
                break;
            }
            const SCALE: f64 = 65536.;
            let profit: Vec<_> = r.x[..n]
                .iter()
                .map(|a| (a.clamp(0., 1.) * SCALE).round() as u32)
                .collect();
            let (value, mask) = shape.price(&profit);
            let mut cut = Cut {
                indices: vec![],
                coefficients: vec![],
                rhs: value as f64 / SCALE,
                sense: CutSense::Le,
                efficacy: 0.,
                cut_type: CutType::Cover,
                age: 0,
            };
            for (&(j, flip), u) in block.literals.iter().zip(profit) {
                if u == 0 {
                    continue;
                }
                let a = u as f64 / SCALE;
                if flip {
                    cut.rhs -= a;
                }
                cut.indices.push(j);
                cut.coefficients.push(if flip { -a } else { a });
            }
            cut.efficacy = cut.normalized_efficacy(x);
            if cut.efficacy > score {
                score = cut.efficacy;
                best = Some(cut);
            }
            if value as f64 / SCALE <= r.x[n] + 1e-8 || self.patterns.contains(&mask) {
                break;
            }
            self.insert(n, mask);
        }
        best
    }
}

pub(super) fn separate(p: &LpProblem, a: &CsrMatrix, x: &[f64], end: Instant) -> Vec<Cut> {
    let mut cache = BTreeMap::new();
    let mut cuts = vec![];
    for i in 0..p.num_rows {
        if Instant::now() >= end || execution::cancelled() || cuts.len() >= 24 {
            break;
        }
        let (js, vs) = a.row_slice(i);
        for (sign, b) in [(1., p.row_upper[i]), (-1., p.row_lower[i])] {
            let Some((shape, block)) = extract(p, js, vs, sign, b, x) else {
                continue;
            };
            let n = shape.weights.len();
            let lp = cache
                .entry(shape.clone())
                .or_insert_with(|| Restricted::new(n));
            if let Some(cut) = lp.separate(&shape, &block, x, end) {
                cuts.push(cut);
            }
        }
    }
    cuts
}

/// Ryan–Foster branching pair selector for Dantzig–Wolfe set-partitioning masters.
/// Given fractional master column weights `(lambda_p, covered_rows_p)`, returns
/// the row pair `(r1, r2)` whose combined co-occurrence weight is closest to 0.5
/// (`0.05 < sum_{p: r1,r2 in p} lambda_p < 0.95`), enabling balanced same/different
/// branching inside branch-and-price.
#[allow(dead_code)]
pub(crate) fn ryan_foster_pair(patterns: &[(f64, Vec<usize>)]) -> Option<(usize, usize)> {
    let mut pair_weight: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for (w, rows) in patterns {
        if *w <= 1e-6 || !w.is_finite() {
            continue;
        }
        for a in 0..rows.len() {
            for b in (a + 1)..rows.len() {
                let pair = (rows[a].min(rows[b]), rows[a].max(rows[b]));
                *pair_weight.entry(pair).or_insert(0.0) += *w;
            }
        }
    }
    pair_weight
        .into_iter()
        .filter(|&(_, w)| w > 0.05 && w < 0.95)
        .min_by(|a, b| {
            (a.1 - 0.5)
                .abs()
                .total_cmp(&(b.1 - 0.5).abs())
                .then(a.0.cmp(&b.0))
        })
        .map(|(pair, _)| pair)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn matches_enumerated_pricing() {
        for cap in 0..25 {
            let shape = Shape {
                capacity: cap,
                weights: vec![1, 3, 4, 2, 9, 7, 3, 10],
            };
            let profit = [5, 1, 7, 3, 13, 8, 0, 11];
            let value = |m: u64| {
                let mut w = 0;
                let mut v = 0;
                for (i, &p) in profit.iter().enumerate() {
                    if m >> i & 1 == 1 {
                        w += shape.weights[i];
                        v += p;
                    }
                }
                if w <= cap { Some(v) } else { None }
            };
            let (v, mask) = shape.price(&profit);
            assert_eq!(value(mask), Some(v));
            assert_eq!((0..256).filter_map(value).max(), Some(v));
        }
    }

    #[test]
    fn signed_permuted_blocks_and_side_rows() {
        let mut rows = Rows::default();
        rows.add([(0, 2.), (3, 2.), (1, 3.)], f64::NEG_INFINITY, 4.);
        rows.add([(2, 3.), (4, -2.), (5, -2.)], -1., f64::INFINITY);
        rows.add([(0, 1.), (5, 1.)], 1., 2.);
        let mut p = rows.model(vec![0.; 6], vec![0.; 6], vec![1.; 6]);
        p.integrality.fill(Integrality::Binary);
        let point = [0.5, 0.65, 0.35, 0.5, 0.5, 0.5];
        let cuts = separate(
            &p,
            &p.a_matrix.to_csr(),
            &point,
            Instant::now() + Duration::from_secs(2),
        );
        assert_eq!(cuts.len(), 2, "{cuts:?}");
        for c in cuts {
            assert!(c.violation(&point) > 1e-6);
            for m in 0u64..64 {
                let x: Vec<_> = (0..6).map(|i| ((m >> i) & 1) as f64).collect();
                if 2. * x[0] + 2. * x[3] + 3. * x[1] <= 4.
                    && 3. * x[2] - 2. * x[4] - 2. * x[5] >= -1.
                {
                    assert_eq!(c.violation(&x), 0.);
                }
            }
        }
    }

    #[test]
    fn ryan_foster_selects_most_fractional_cooccurrence_pair() {
        let patterns = vec![(0.5, vec![0, 1]), (0.5, vec![1, 2]), (0.5, vec![0, 2])];
        assert_eq!(ryan_foster_pair(&patterns), Some((0, 1)));
        // Integral patterns yield no fractional pair.
        assert_eq!(
            ryan_foster_pair(&[(1.0, vec![0, 1]), (1.0, vec![2, 3])]),
            None
        );
    }
}
