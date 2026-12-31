//! Dual decomposition on a relaxation of linked choice groups.
//! At a shared column, all groups must agree on its value. Redistribute
//! their conditional minima without changing the cost of any consistent
//! assignment. Dropping consistency gives a lower bound after every sweep.
use super::*;
use encoding::Group;

const SCALE: i64 = 4096;
const ABSENT: i64 = i64::MAX;
const MAX_PRICE: i64 = 1 << 48;

struct Occurrence {
    group: usize,
    labels: Vec<usize>,
    minima: Vec<i64>,
}

struct Shared {
    column: usize,
    origin: i64,
    uses: Vec<Occurrence>,
    sums: Vec<i64>,
}

impl Shared {
    fn refresh(&mut self, tables: &[Vec<i64>]) -> Option<usize> {
        self.sums.fill(0);
        for item in &mut self.uses {
            item.minima.fill(ABSENT);
            for (&key, &v) in item.labels.iter().zip(&tables[item.group]) {
                item.minima[key] = item.minima[key].min(v);
            }
            for (sum, &v) in self.sums.iter_mut().zip(&item.minima) {
                if v == ABSENT {
                    *sum = ABSENT;
                } else if *sum != ABSENT {
                    *sum += v;
                }
            }
        }
        (0..self.sums.len())
            .filter(|&k| self.sums[k] != ABSENT)
            .min_by_key(|&k| self.sums[k])
    }

    fn balance(&mut self, tables: &mut [Vec<i64>]) -> Option<()> {
        self.refresh(tables)?;
        let n = self.uses.len() as i64;
        for (index, item) in self.uses.iter().enumerate() {
            for (&key, v) in item.labels.iter().zip(&mut tables[item.group]) {
                let sum = self.sums[key];
                if *v == ABSENT {
                    continue;
                }
                if sum == ABSENT {
                    *v = ABSENT;
                    continue;
                }
                // With <=1024 occurrences of magnitude <=2^48, sums and
                // signed updates fit i64. Preserve the exact remainder.
                let target = sum.div_euclid(n) + i64::from((index as i64) < sum.rem_euclid(n));
                *v += target - item.minima[key];
                if v.abs() > MAX_PRICE {
                    return None;
                }
            }
        }
        Some(())
    }
}

fn stopped(end: Instant) -> bool {
    Instant::now() >= end || xepa_core::execution::cancelled()
}

pub(super) fn project(
    p: &LpProblem,
    rows: &CsrMatrix,
    groups: &[Group<'_>],
    price: &[(usize, i64)],
    bounds: &[Interval],
    incumbent: i64,
    end: Instant,
) -> Option<(f64, Option<Vec<f64>>)> {
    let mut uses = vec![vec![]; p.num_cols];
    let mut grouped = vec![false; p.num_cols];
    for (id, g) in groups.iter().enumerate() {
        for &j in g.choices {
            grouped[j] = true;
        }
        for (k, link) in g.links.iter().enumerate() {
            uses[link.column].push((id, k));
        }
    }
    let mut shared = Vec::new();
    let mut space = 1_000_000usize;
    for (j, entries) in uses.iter().enumerate() {
        if !(2..=1024).contains(&entries.len()) {
            continue;
        }
        let (lo, hi) = bounds[j];
        let width = usize::try_from(hi - lo + 1).ok()?;
        if width > 1024 || entries.windows(2).any(|w| w[0].0 == w[1].0) {
            continue;
        }
        space = space.checked_sub(width * entries.len())?;
        let mut items = Vec::with_capacity(entries.len());
        for &(group, k) in entries {
            let link = &groups[group].links[k];
            items.push(Occurrence {
                group,
                labels: link
                    .values
                    .iter()
                    .map(|v| (*v as i64 - lo).clamp(0, hi - lo) as usize)
                    .collect(),
                minima: vec![0; width],
            });
        }
        shared.push(Shared {
            column: j,
            origin: lo,
            uses: items,
            sums: vec![0; width],
        });
    }
    if shared.is_empty() || stopped(end) {
        return None;
    }
    // Project singleton cost columns through unit equalities. Otherwise
    // price each column once, using its first encoding or its own box.
    let mut base = p.offset as i128;
    let mut costs = vec![0_i64; p.num_cols];
    let mut recover = Vec::new();
    for &(j, c) in price {
        if !grouped[j]
            && uses[j].is_empty()
            && let ([i], [a]) = p.a_matrix.col_slice(j)
            && a.abs() == 1.
            && p.row_lower[*i].is_finite()
            && p.row_lower[*i] == p.row_upper[*i]
        {
            let factor = c * *a as i64;
            base += factor as i128 * p.row_lower[*i] as i128;
            let (js, vs) = rows.row_slice(*i);
            for (&k, &v) in js.iter().zip(vs) {
                if j != k {
                    costs[k] -= factor * v as i64;
                }
            }
            recover.push((j, *i, *a));
        } else {
            costs[j] += c;
        }
    }
    let mut x = vec![0.; p.num_cols];
    for (j, &c) in costs.iter().enumerate() {
        if !grouped[j] && uses[j].is_empty() {
            let v = if c >= 0 { bounds[j].0 } else { bounds[j].1 };
            x[j] = v as f64;
            base += v as i128 * c as i128;
        }
    }
    let mut tables = Vec::new();
    for (id, g) in groups.iter().enumerate() {
        if stopped(end) {
            return None;
        }
        let mut table = Vec::with_capacity(g.width());
        for k in 0..g.width() {
            let mut value = g.choices.get(k).map_or(0, |&j| costs[j] as i128);
            let mut valid = true;
            for (t, link) in g.links.iter().enumerate() {
                let y = link.column;
                let v = link.values[k] as i64;
                valid &= bounds[y].0 <= v && v <= bounds[y].1;
                if uses[y][0] == (id, t) {
                    value += costs[y] as i128 * v as i128;
                }
            }
            value *= SCALE as i128;
            if value.abs() > MAX_PRICE as i128 {
                return None;
            }
            table.push(if valid { value as i64 } else { ABSENT });
        }
        tables.push(table);
    }
    let now = Instant::now();
    let balance_until = now + end.saturating_duration_since(now) * 2 / 3;
    let mut lower = i128::MIN;
    let mut stalled = 0;
    for _ in 0..64 {
        for shared_col in &mut shared {
            if stopped(balance_until) {
                break;
            }
            shared_col.balance(&mut tables)?;
        }
        let mut sum = base * SCALE as i128;
        for table in &tables {
            let min = *table.iter().min()?;
            if min == ABSENT {
                return None;
            }
            sum += min as i128;
        }
        if sum <= lower {
            stalled += 1;
        } else {
            lower = sum;
            stalled = 0;
        }
        if stopped(balance_until) || stalled >= 4 {
            break;
        }
    }
    let mut witness = None;
    if shared.len() <= 48 && tables.len() <= 1024 && !stopped(end) {
        let cap = (incumbent as i128 - base) * SCALE as i128;
        let options: Vec<Vec<_>> = tables
            .iter()
            .map(|t| (0..t.len()).filter(|&k| t[k] != ABSENT).collect())
            .collect();
        let mut tree = Conditioning {
            prices: &tables,
            shared: &shared,
            live: options.iter().map(Vec::len).collect(),
            options,
            assigned: vec![false; shared.len()],
            cap,
            witness: None,
            remaining: 8192,
            end,
        };
        // Search narrow integer objective bands first. A failed band
        // raises the certified floor even if a later search times out.
        let scale = SCALE as i128;
        for width in [1, 2, 4, 8, 16, i64::MAX] {
            let floor = -(-lower).div_euclid(scale);
            tree.cap = cap.min((floor - base + width as i128) * scale);
            if tree.cap + base * scale <= lower {
                break;
            }
            let complete = tree.visit();
            if complete {
                lower = lower.max(tree.cap + base * scale);
            }
            if !complete || tree.witness.is_some() || tree.cap == cap {
                break;
            }
            tree.live = tree.options.iter().map(Vec::len).collect();
        }
        witness = tree.witness;
    }
    let rounded = -(-lower).div_euclid(SCALE as i128);
    if rounded.abs() > (1 << 50) {
        return None;
    }
    let bound = rounded as f64;
    let decode = || -> Option<Vec<f64>> {
        let mut assigned = vec![false; p.num_cols];
        for var in &mut shared {
            if witness.is_some() {
                break;
            }
            if stopped(end) {
                return None;
            }
            let label = var.refresh(&tables)?;
            assigned[var.column] = true;
            x[var.column] = (var.origin + label as i64) as f64;
        }
        for (id, (g, table)) in groups.iter().zip(&tables).enumerate() {
            let k = if let Some(keys) = &witness {
                keys[id]
            } else {
                (0..table.len())
                    .filter(|&k| {
                        table[k] != ABSENT
                            && g.links
                                .iter()
                                .all(|l| !assigned[l.column] || x[l.column] == l.values[k])
                    })
                    .min_by_key(|&k| table[k])?
            };
            if let Some(&j) = g.choices.get(k) {
                x[j] = 1.;
            }
            for l in &g.links {
                x[l.column] = l.values[k];
            }
        }
        for (j, i, a) in recover {
            let (js, vs) = rows.row_slice(i);
            x[j] = (p.row_lower[i]
                - js.iter()
                    .zip(vs)
                    .filter(|&(&k, _)| k != j)
                    .map(|(&k, v)| v * x[k])
                    .sum::<f64>())
                / a;
        }
        crate::heuristics::valid_incumbent(p, &x).then_some(x)
    };
    Some((bound, decode()))
}

// Resolve residual disagreement by conditioning on a shared label.
// Live prefixes are reversible by length. At a leaf all remaining
// choices agree on every shared value, so the independent minima attain
// the relaxed optimum. Other model rows are still checked on reconstruction.
struct Conditioning<'a> {
    prices: &'a [Vec<i64>],
    shared: &'a [Shared],
    options: Vec<Vec<usize>>,
    live: Vec<usize>,
    assigned: Vec<bool>,
    cap: i128,
    witness: Option<Vec<usize>>,
    remaining: usize,
    end: Instant,
}

impl Conditioning<'_> {
    fn visit(&mut self) -> bool {
        if stopped(self.end) || self.remaining == 0 {
            return false;
        }
        self.remaining -= 1;
        let mut floor = 0_i128;
        let mut best = Vec::with_capacity(self.prices.len());
        for (g, table) in self.prices.iter().enumerate() {
            let Some(&k) = self.options[g][..self.live[g]]
                .iter()
                .min_by_key(|&&t| table[t])
            else {
                return true;
            };
            best.push(k);
            floor += table[k] as i128;
        }
        if floor >= self.cap {
            return true;
        }
        // Exclude expensive tuples before conditioning. Only the live
        // prefix changes, and every sibling restores its original length.
        for (g, table) in self.prices.iter().enumerate() {
            let mut write = 0;
            for k in 0..self.live[g] {
                let v = table[self.options[g][k]] - table[best[g]];
                if floor + (v as i128) < self.cap {
                    self.options[g].swap(write, k);
                    write += 1;
                }
            }
            self.live[g] = write;
        }
        let mut branch = None;
        let mut penalty = -1;
        let mut choices = Vec::new();
        for (i, var) in self.shared.iter().enumerate() {
            let first = &var.uses[0];
            let label = first.labels[best[first.group]];
            if self.assigned[i] || var.uses.iter().all(|u| u.labels[best[u.group]] == label) {
                continue;
            }
            let mut sums = vec![0i64; var.sums.len()];
            let mut local = vec![ABSENT; sums.len()];
            for item in &var.uses {
                local.fill(ABSENT);
                let g = item.group;
                for &k in &self.options[g][..self.live[g]] {
                    let s = item.labels[k];
                    local[s] = local[s].min(self.prices[g][k]);
                }
                for (sum, &v) in sums.iter_mut().zip(&local) {
                    if v == ABSENT {
                        *sum = ABSENT
                    } else if *sum != ABSENT {
                        *sum += v - self.prices[g][best[g]];
                    }
                }
            }
            let possible = |v: i64| v != ABSENT && floor + (v as i128) < self.cap;
            let count = sums.iter().filter(|&&v| possible(v)).count();
            if count == 0 {
                return true;
            }
            let regret = *sums.iter().min().unwrap();
            if regret > penalty || (regret == penalty && count < choices.len()) {
                penalty = regret;
                choices = sums
                    .into_iter()
                    .enumerate()
                    .filter(|&(_, v)| possible(v))
                    .map(|(k, v)| (v, k))
                    .collect();
                branch = Some(i);
                if count == 1 {
                    break;
                }
            }
        }
        let Some(i) = branch else {
            self.cap = floor;
            self.witness = Some(best);
            return true;
        };
        self.assigned[i] = true;
        choices.sort_unstable();
        let old = self.live.clone();
        for (delta, key) in choices {
            if floor + delta as i128 >= self.cap {
                break;
            }
            for item in &self.shared[i].uses {
                let g = item.group;
                let mut write = 0;
                for k in 0..old[g] {
                    if item.labels[self.options[g][k]] == key {
                        self.options[g].swap(k, write);
                        write += 1;
                    }
                }
                self.live[g] = write;
            }
            if !self.visit() {
                return false;
            }
            self.live.copy_from_slice(&old);
        }
        self.assigned[i] = false;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xepa_core::CscMatrix;

    // Three ternary variables on a cycle. Each edge chooses one of nine
    // joint values. Row sides may be negated, zero coefficients omitted,
    // and the cost is linked by a signed singleton equality.
    fn cycle(values: &[[i32; 9]; 3], sign: f64, blocked: bool) -> LpProblem {
        let mut rows = vec![];
        let mut cols = vec![];
        let mut vals = vec![];
        let mut add = |i, j, v| {
            if v != 0. {
                rows.push(i);
                cols.push(j);
                vals.push(v)
            }
        };
        for (g, edge) in values.iter().enumerate() {
            let s = if g == 0 { -1. } else { 1. };
            for (k, &v) in edge.iter().enumerate() {
                let j = 9 * g + k;
                add(g, j, s);
                add(3 + g, j, (k / 3) as f64 - 1.);
                add(6 + g, j, -((k % 3) as f64 - 1.));
                add(9 + g, j, v as f64);
            }
            add(3 + g, 27 + g, -1.);
            add(6 + g, 27 + (g + 1) % 3, 1.);
            add(9 + g, 30 + g, -1.);
            add(12, 30 + g, -sign);
        }
        add(12, 33, sign);
        add(13, 27, 1.);
        let mut lo = vec![0.; 14];
        lo[0] = -1.;
        lo[1] = 1.;
        lo[2] = 1.;
        lo[12] = 2. * sign;
        let mut hi = lo.clone();
        lo[13] = f64::NEG_INFINITY;
        hi[13] = if blocked { -1. } else { 1. };
        let mut lower = vec![0.; 34];
        lower[27..30].fill(-1.);
        lower[30..].fill(-100.);
        let mut upper = vec![1.; 34];
        upper[30..].fill(100.);
        let mut cost = vec![0.; 34];
        cost[33] = sign;
        cost[27] = -2.;
        cost[12] = 1.;
        let mut integrality = vec![Integrality::Binary; 34];
        integrality[27..].fill(Integrality::Integer);
        LpProblem {
            name: String::new(),
            num_cols: 34,
            num_rows: 14,
            a_matrix: CscMatrix::from_coo(&rows, &cols, &vals, 14, 34),
            col_lower: lower,
            col_upper: upper,
            row_lower: lo,
            row_upper: hi,
            cost,
            offset: -3.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality,
        }
    }

    #[test]
    fn signed_reparameterization_and_conditioning_match_enumeration() {
        let mut seed = 164u64;
        let cases = if cfg!(debug_assertions) { 160 } else { 10000 };
        for trial in 0..cases {
            let v = std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 32) % 33) as i32 - 16
                })
            });
            let sign = if trial % 2 == 0 { 1. } else { -1. };
            let blocked = trial % 3 == 0;
            let mut p = cycle(&v, sign, blocked);
            let optional = trial % 4 >= 2;
            if optional {
                // Both signs of a packing row. Leaving every binary zero
                // represents the central pair (1,1) at zero edge cost.
                p.row_upper[0] = f64::INFINITY;
                p.row_lower[2] = f64::NEG_INFINITY;
            }
            let mut relaxed = f64::INFINITY;
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        for skip_first in [false, true] {
                            if skip_first && !(optional && a == 1 && b == 1) {
                                continue;
                            }
                            for skip_last in [false, true] {
                                if skip_last && !(optional && c == 1 && a == 1) {
                                    continue;
                                }
                                let first = if skip_first { 0 } else { v[0][3 * a + b] };
                                let last = if skip_last { 0 } else { v[2][3 * c + a] };
                                let z = 2 + first + v[1][3 * b + c] + last;
                                let cost = sign * z as f64 - 2. * (a as f64 - 1.)
                                    + f64::from(3 * b + c == 3)
                                    - 3.;
                                relaxed = relaxed.min(cost);
                            }
                        }
                    }
                }
            }
            let end = Instant::now() + Duration::from_secs(2);
            let rows = p.a_matrix.to_csr();
            let groups = encoding::groups(&p, &rows, end, true).unwrap();
            let price = vec![(12, 1), (27, -2), (33, sign as i64)];
            let bounds: Vec<_> = p
                .col_lower
                .iter()
                .zip(&p.col_upper)
                .map(|(&l, &u)| (l as i64, u as i64))
                .collect();
            let (bound, point) = project(&p, &rows, &groups, &price, &bounds, 90, end).unwrap();
            assert_eq!(bound, relaxed, "trial {trial}");
            if let Some(x) = point {
                assert!(crate::heuristics::valid_incumbent(&p, &x));
                assert_eq!(crate::compute_objective(&p, &x), relaxed);
            } else {
                assert!(blocked);
            }
            assert!(project(&p, &rows, &groups, &price, &bounds, 90, Instant::now()).is_none());
        }
    }

    #[test]
    fn loss_of_a_shared_label_masks_every_occurrence() {
        let mut shared = Shared {
            column: 0,
            origin: 0,
            uses: (0..3)
                .map(|group| Occurrence {
                    group,
                    labels: vec![0, 1],
                    minima: vec![0; 2],
                })
                .collect(),
            sums: vec![0; 2],
        };
        let mut t = vec![vec![-11, 22], vec![6, ABSENT], vec![-2, 18]];
        shared.balance(&mut t).unwrap();
        assert_eq!(t.iter().map(|v| v[0]).sum::<i64>(), -7);
        assert!(t.iter().all(|v| v[1] == ABSENT));
    }
}
