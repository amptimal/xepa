//! Orbital fixing for a rectangular permutation action. Identical
//! external columns certify *all* row permutations, not just one swap.
//! When each option is a packing clique, the selected ranks are strictly
//! increasing in the canonical representative. No objective perturbation.
use super::*;
type Column = (u64, Vec<(usize, u64)>);
/// The first and last feasible rank for each row are sufficient for
/// domain consistency. The greedy prefix uses the smallest available
/// ranks, and the suffix uses the largest. Any allowed rank between
/// those extremes can join the prefix and suffix without collision.
#[derive(Default, Clone)]
pub(super) struct Order {
    blocks: Vec<Vec<Vec<usize>>>,
    pub(super) members: Vec<bool>,
}

impl Order {
    pub(super) fn propagate(&self, bounds: &mut Vec<(usize, f64, f64)>) -> bool {
        if self.blocks.is_empty() {
            return true;
        }
        let mut state = vec![0i8; self.members.len()];
        for &(j, l, u) in bounds.iter() {
            if !self.members.get(j).copied().unwrap_or(false) {
                continue;
            }
            let one = l > 0. || state[j] > 0;
            let zero = u < 1. || state[j] < 0;
            if one && zero {
                return false;
            }
            state[j] = i8::from(one) - i8::from(zero);
        }
        let mut limits = Vec::new();
        for block in &self.blocks {
            limits.clear();
            let mut first = 0;
            for row in block {
                let mut fixed = None;
                for (r, &j) in row.iter().enumerate() {
                    if state[j] == 1 && fixed.replace(r).is_some() {
                        return false;
                    }
                }
                if let Some(rank) = fixed {
                    if rank < first {
                        return false;
                    }
                    first = rank;
                } else {
                    while first < row.len() && state[row[first]] < 0 {
                        first += 1;
                    }
                    if first == row.len() {
                        return false;
                    }
                }
                limits.push((first, fixed));
                first += 1;
            }
            let mut end = block[0].len();
            for (row, &(lo, fixed)) in block.iter().zip(&limits).rev() {
                if let Some(rank) = fixed {
                    if rank >= end {
                        return false;
                    }
                    end = rank + 1;
                } else {
                    while end > lo && state[row[end - 1]] < 0 {
                        end -= 1;
                    }
                }
                if end <= lo {
                    return false;
                }
                for &j in row[..lo].iter().chain(&row[end..]) {
                    if state[j] == 0 {
                        bounds.push((j, 0., 0.));
                    }
                }
                if end == lo + 1 && fixed.is_none() {
                    bounds.push((row[lo], 1., 1.));
                }
                end -= 1;
            }
        }
        true
    }
}

pub(super) fn fix(p: &LpProblem, a: &CsrMatrix, end: Instant) -> (Vec<usize>, usize, Order) {
    let mut classes = BTreeMap::<Vec<Column>, Vec<Vec<usize>>>::new();
    let mut work = 0;
    for i in 0..p.num_rows {
        if i % 128 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            break;
        }
        let (js, cs) = a.row_slice(i);
        if js.len() < 2
            || p.row_lower[i] != 1.
            || p.row_upper[i] != 1.
            || cs.iter().any(|&c| c != 1.)
            || js.windows(2).any(|v| v[0] >= v[1])
            || !js.iter().all(|&j| binary(p, j))
        {
            continue;
        }
        let mut cols = Vec::with_capacity(js.len());
        for &j in js {
            let (rs, vs) = p.a_matrix.col_slice(j);
            work += rs.len();
            if work > 2_000_000 {
                return (vec![], 0, Order::default());
            }
            let mut outside: Vec<_> = rs
                .iter()
                .zip(vs)
                .filter(|(r, _)| **r != i)
                .map(|(&r, &v)| (r, v.to_bits()))
                .collect();
            outside.sort_unstable();
            cols.push(((p.cost[j].to_bits(), outside), j));
        }
        cols.sort_unstable();
        let (key, ids) = cols.into_iter().unzip();
        classes.entry(key).or_default().push(ids);
    }
    let mut order = Order {
        blocks: vec![],
        members: Vec::new(),
    };
    let dynamic = std::env::var("XEPA_DYNAMIC_ORBITOPE").as_deref() == Ok("1");
    let mut used = vec![false; p.num_cols];
    let mut zeros = Vec::new();
    let mut generators = 0;
    for (signature, rows) in classes {
        let n = signature.len();
        let k = rows.len();
        if k < 2 || k > n || rows.iter().flatten().any(|&j| used[j]) {
            continue;
        }
        if Instant::now() >= end || xepa_core::execution::cancelled() {
            break;
        }
        // Identical external columns appear together in every other row.
        // A shared unit packing constraint forbids concurrent selection.
        if !signature.iter().all(|(_, col)| {
            col.iter().any(|&(i, v)| {
                if v != 1f64.to_bits() || p.row_upper[i] != 1. {
                    return false;
                }
                let (js, cs) = a.row_slice(i);
                js.iter()
                    .zip(cs)
                    .all(|(&j, &c)| p.col_lower[j] >= 0. && c >= 0.)
            })
        }) {
            continue;
        }
        generators += k - 1;
        for (i, row) in rows.iter().enumerate() {
            zeros.extend_from_slice(&row[..i]);
            zeros.extend_from_slice(&row[n - k + 1 + i..]);
            for &j in row {
                used[j] = true;
            }
        }
        if dynamic {
            order.blocks.push(rows);
        }
    }
    if !order.blocks.is_empty() {
        order.members = used;
    }
    zeros.sort_unstable();
    (zeros, generators, order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_sweeps_match_enumeration_with_holes_and_fixed_ranks() {
        // Enumerate every set of excluded slots for three rows, plus
        // single fixed ranks and incompatible simultaneous selections.
        let order = Order {
            members: vec![true; 12],
            blocks: vec![vec![(0..4).collect(), (4..8).collect(), (8..12).collect()]],
        };
        for mask in 0..4096 {
            let mut bounds = Vec::new();
            for j in 0..12 {
                if mask & (1 << j) != 0 {
                    bounds.push((j, 0., 0.));
                }
            }
            if mask % 5 == 0 {
                bounds.push((mask % 12, 1., 1.));
            }
            if mask % 19 == 0 {
                bounds.push(((mask + 1) % 12, 1., 1.));
            }
            let mut support = [0; 12];
            let mut count = 0;
            for skip in 0..4 {
                let mut chosen = [0.; 12];
                for i in 0..3 {
                    chosen[4 * i + i + usize::from(i >= skip)] = 1.;
                }
                if bounds
                    .iter()
                    .all(|&(j, lo, hi)| chosen[j] >= lo && chosen[j] <= hi)
                {
                    count += 1;
                    for j in 0..12 {
                        support[j] += chosen[j] as usize;
                    }
                }
            }
            assert_eq!(order.propagate(&mut bounds), count > 0);
            if count > 0 {
                for (j, &n) in support.iter().enumerate() {
                    assert_eq!(bounds.contains(&(j, 0., 0.)), n == 0);
                    assert_eq!(bounds.contains(&(j, 1., 1.)), n == count);
                }
            }
        }
    }
}
