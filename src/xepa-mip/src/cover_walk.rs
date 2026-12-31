//! Local search for wide set covers. Work on a small neighborhood of
//! inexpensive columns from the root relaxation. No columns are removed
//! from the solver and only feasible incumbents leave this routine.
use super::*;

pub(super) fn improve(
    p: &LpProblem,
    lp: &[f64],
    seed: &[f64],
    end: Instant,
    hint: impl FnOnce() -> Option<Vec<f64>>,
) -> Option<Vec<f64>> {
    let (m, n) = (p.num_rows, p.num_cols);
    if !(32..=2048).contains(&m)
        || n < 8 * m
        || n > 200000
        || p.sense != ObjSense::Minimize
        || lp.len() != n
        || seed.len() != n
        || p.a_matrix.values.len() > 2000000
        || p.a_matrix.values.iter().any(|&v| v != 1.)
        || Instant::now() >= end
    {
        return None;
    }
    let mut needs = vec![];
    for i in 0..m {
        if p.row_lower[i] > 0. {
            if p.row_lower[i] != 1. || p.row_upper[i] != f64::INFINITY {
                return None;
            }
            needs.push(i);
        }
    }
    if needs.len() < m / 2 {
        return None;
    }
    let mut best = vec![];
    let mut fixed = vec![];
    let mut unit = f64::INFINITY;
    for j in 0..n {
        if !(p.col_lower[j] == 0. || p.col_lower[j] == 1.)
            || !(p.cost[j] > 0.)
            || !(seed[j] == 0. || seed[j] == 1.)
        {
            return None;
        }
        if p.a_matrix.col_slice(j).0.is_empty() && seed[j] != 0. {
            return None;
        }
        if p.col_upper[j] == 0. || p.a_matrix.col_slice(j).0.is_empty() {
            continue;
        }
        // A pooled integer count may allow several copies. The walk
        // proposes only zero or one and the caller checks every row.
        if p.integrality[j] == Integrality::Continuous || p.col_upper[j] < 1. {
            return None;
        }
        unit = unit.min(p.cost[j]);
        if p.col_lower[j] == 1. {
            fixed.push(j);
        } else if seed[j] == 1. {
            best.push(j);
        }
    }
    if best.is_empty() || best.len() > m {
        return None;
    }
    let rc = hint()?;
    if rc.len() != n || rc.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut rows = vec![vec![]; n];
    let mut choices = vec![vec![]; m];
    for j in 0..n {
        if p.col_upper[j] == 0. || (rc[j] > 0.125 * unit && lp[j] < 1e-8 && seed[j] == 0.) {
            continue;
        }
        for &i in p.a_matrix.col_slice(j).0 {
            if p.row_lower[i] > 0. {
                rows[j].push(i);
                choices[i].push(j);
            }
        }
    }
    if needs
        .iter()
        .any(|&i| choices[i].is_empty() || choices[i].len() > 4096)
    {
        return None;
    }
    let mut state = 19373u64;
    let mut random = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as usize
    };
    let mut best_cost = compute_objective(p, seed);
    let mut result = None;
    let mut cover = Coverage::new(m, n, &needs);
    let mut last = vec![0usize; n];
    let mut weight = vec![1.; m];
    let mut missing = Vec::with_capacity(m);
    let mut selected = best.clone();
    let mut cost = best_cost;
    for &j in selected.iter().chain(&fixed) {
        cover.add(j, &rows[j]);
    }
    for step in 1..=12000000 {
        if step % 256 == 1 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            break;
        }
        if step % 50000 == 0 {
            selected.clone_from(&best);
            cost = best_cost;
            cover = Coverage::new(m, n, &needs);
            for &j in selected.iter().chain(&fixed) {
                cover.add(j, &rows[j]);
            }
            for _ in 0..(selected.len() / 10).max(1) {
                let j = selected.swap_remove(random() % selected.len());
                cost -= p.cost[j];
                cover.remove(j, &rows[j]);
            }
        }
        cover.missing(&mut missing);
        if missing.is_empty() && cost < best_cost - 1e-8 {
            let mut x = vec![0.; n];
            for &j in selected.iter().chain(&fixed) {
                x[j] = 1.;
            }
            let v = compute_objective(p, &x);
            if v < best_cost && is_integer_feasible(p, &x) {
                best_cost = v;
                best.clone_from(&selected);
                result = Some(x);
                if best.is_empty() {
                    return result;
                }
            }
        }
        if missing.is_empty() && selected.is_empty() {
            return result;
        }
        if (cost >= best_cost - 1e-8 || missing.is_empty()) && !selected.is_empty() {
            // Eject a cheap-to-repair column. Avoid immediate reversals.
            let mut low = f64::INFINITY;
            let mut pos = 0;
            for (h, &j) in selected.iter().enumerate() {
                let loss = cover.loss(j, &rows[j], &weight);
                let score = loss / p.cost[j]
                    * (1.
                        + (random() % 1000) as f64 * 0.00008
                        + if step - last[j] < 5 { 0.5 } else { 0. });
                if score < low {
                    low = score;
                    pos = h;
                }
            }
            if random() % 100 < 3 {
                pos = random() % selected.len();
            }
            let j = selected.swap_remove(pos);
            last[j] = step;
            cost -= p.cost[j];
            cover.remove(j, &rows[j]);
        } else {
            // Increase the weight of requirements that repeatedly resist repair.
            let i = missing[random() % missing.len()];
            let mut high = 0.;
            let mut pick = None;
            for &j in &choices[i] {
                let gain = rows[j]
                    .iter()
                    .filter(|&&i| cover.count[i] == 0)
                    .map(|&i| weight[i])
                    .sum::<f64>();
                let score = gain / p.cost[j]
                    * (1. + (random() % 1000) as f64 * 0.0001)
                    * (1. + 0.12 * lp[j])
                    * if step - last[j] < 6 { 0.5 } else { 1. };
                if score > high {
                    high = score;
                    pick = Some(j);
                }
            }
            let j = pick?;
            last[j] = step;
            cost += p.cost[j];
            selected.push(j);
            cover.add(j, &rows[j]);
            for &i in &missing {
                if cover.count[i] == 0 {
                    weight[i] += 0.1;
                }
            }
            if step % 50 == 0 {
                // Only uncovered rows gained weight above. Decay also
                // changes covered rows, invalidating every selected loss.
                for &k in &selected {
                    cover.loss[k] = f64::NAN;
                }
                for w in &mut weight {
                    *w = 0.98 * *w + 0.02;
                }
            }
        }
    }
    result
}

/// Track the columns whose ejection would uncover requirements. The XOR
/// of the selected column IDs identifies the sole owner at multiplicity
/// one. It has no interpretation at other multiplicities.
struct Coverage {
    count: Vec<usize>,
    owners: Vec<usize>,
    uncovered: Vec<u64>,
    loss: Vec<f64>,
}

impl Coverage {
    fn new(m: usize, n: usize, needs: &[usize]) -> Self {
        let mut state = Self {
            count: vec![0; m],
            owners: vec![0; m],
            uncovered: vec![0; m.div_ceil(64)],
            loss: vec![f64::NAN; n],
        };
        for &i in needs {
            state.uncovered[i / 64] |= 1 << (i % 64);
        }
        state
    }

    fn add(&mut self, j: usize, rows: &[usize]) {
        self.loss[j] = f64::NAN;
        for &i in rows {
            match self.count[i] {
                0 => self.uncovered[i / 64] &= !(1 << (i % 64)),
                1 => self.loss[self.owners[i]] = f64::NAN,
                _ => (),
            }
            self.count[i] += 1;
            self.owners[i] ^= j;
        }
    }

    fn remove(&mut self, j: usize, rows: &[usize]) {
        for &i in rows {
            self.count[i] -= 1;
            self.owners[i] ^= j;
            match self.count[i] {
                0 => self.uncovered[i / 64] |= 1 << (i % 64),
                1 => self.loss[self.owners[i]] = f64::NAN,
                _ => (),
            }
        }
    }

    fn missing(&self, out: &mut Vec<usize>) {
        out.clear();
        for (k, &word) in self.uncovered.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                out.push(k * 64 + bits.trailing_zeros() as usize);
                bits &= bits - 1;
            }
        }
    }

    fn loss(&mut self, j: usize, rows: &[usize], weight: &[f64]) -> f64 {
        if self.loss[j].is_nan() {
            self.loss[j] = rows
                .iter()
                .filter(|&&i| self.count[i] == 1)
                .map(|&i| weight[i])
                .sum();
        }
        self.loss[j]
    }
}

#[cfg(test)]
mod tests {
    use super::Coverage;

    #[test]
    fn cached_losses_match_rescanning_through_swaps_and_decay() {
        let (m, n) = (193, 61);
        let needs: Vec<_> = (0..m).filter(|&i| i % 11 != 4).collect();
        let mut state = 17_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) as usize
        };
        let rows: Vec<Vec<_>> = (0..n)
            .map(|_| needs.iter().copied().filter(|_| next() % 10 == 0).collect())
            .collect();
        let mut weights = vec![1.; m];
        let mut selected = vec![false; n];
        let mut coverage = Coverage::new(m, n, &needs);
        let mut missing = Vec::new();
        for step in 0..4000 {
            let j = next() % n;
            if selected[j] {
                coverage.remove(j, &rows[j]);
            } else {
                coverage.add(j, &rows[j]);
            }
            selected[j] = !selected[j];
            let mut expected = vec![0; m];
            for (k, set) in rows.iter().enumerate() {
                if selected[k] {
                    for &i in set {
                        expected[i] += 1;
                    }
                }
            }
            coverage.missing(&mut missing);
            assert!(
                missing
                    .iter()
                    .copied()
                    .eq(needs.iter().copied().filter(|&i| expected[i] == 0))
            );
            assert_eq!(coverage.count, expected);
            for &i in &missing {
                weights[i] += 0.1;
            }
            if step % 50 == 0 {
                for w in &mut weights {
                    *w = 0.98 * *w + 0.02;
                }
                for k in 0..n {
                    if selected[k] {
                        coverage.loss[k] = f64::NAN;
                    }
                }
            }
            for (k, set) in rows.iter().enumerate() {
                if selected[k] {
                    let loss = set
                        .iter()
                        .filter(|&&i| expected[i] == 1)
                        .map(|&i| weights[i])
                        .sum::<f64>();
                    assert_eq!(coverage.loss(k, set, &weights), loss);
                }
            }
        }
    }
}
