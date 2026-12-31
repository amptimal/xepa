//! A bounded proof search for pure integer models with a sparse objective.
//! Split the priced intervals first. Propagate both matrix rows and affine
//! images of exactly-one choices. Every unfinished box retains its independent
//! objective bound, including a sibling never visited before cancellation.
use super::{Instant, Integrality, LpProblem, ObjSense, encoding};
use xepa_core::CsrMatrix;

mod marginal;

type Interval = (i64, i64);
const LIMIT: usize = 1 << 20;

fn small(v: f64) -> bool {
    v.abs() <= LIMIT as f64 && v.fract() == 0.
}

struct Proof<'a> {
    p: &'a LpProblem,
    rows: &'a CsrMatrix,
    groups: Vec<encoding::Group<'a>>,
    price: Vec<(usize, i64)>,
    end: Instant,
    remaining: usize,
}

fn contribution(c: i64, (l, u): Interval) -> i64 {
    c * if c > 0 { l } else { u }
}

// Starting at the minimum-activity corner, each variable can spend
// at most 'slack' on its own, even if all the others stay at that corner.
fn restrict((l, u): &mut Interval, c: i64, slack: i64) -> bool {
    if c > 0 && c * (*u - *l) > slack {
        *u = *l + slack / c;
        true
    } else if c < 0 && -c * (*u - *l) > slack {
        *l = *u - slack / -c;
        true
    } else {
        false
    }
}

// A packing row can choose no column only when every affine image
// of that implicit choice still lies in the current integer box.
fn allows_empty(group: &encoding::Group<'_>, bounds: &[Interval]) -> bool {
    group.optional
        && group.choices.iter().all(|&j| bounds[j].0 == 0)
        && group.links.iter().all(|link| {
            let v = link.values[group.choices.len()] as i64;
            let (l, u) = bounds[link.column];
            l <= v && v <= u
        })
}

impl Proof<'_> {
    fn stopped(&self) -> bool {
        Instant::now() >= self.end || xepa_core::execution::cancelled()
    }

    fn floor(&self, bounds: &[Interval]) -> i64 {
        self.price
            .iter()
            .fold(self.p.offset as i64, |sum, &(j, c)| {
                sum + contribution(c, bounds[j])
            })
    }

    fn propagate(&self, bounds: &mut [Interval], cutoff: i64) -> bool {
        for _ in 0..32 {
            let slack = cutoff - 1 - self.floor(bounds);
            if slack < 0 {
                return false;
            }
            let mut changed = false;
            for &(j, c) in &self.price {
                changed |= restrict(&mut bounds[j], c, slack);
            }
            for i in 0..self.p.num_rows {
                if i % 128 == 0 && self.stopped() {
                    return true;
                }
                let (js, vs) = self.rows.row_slice(i);
                for (sign, rhs) in [(1, self.p.row_upper[i]), (-1, self.p.row_lower[i])] {
                    if !rhs.is_finite() {
                        continue;
                    }
                    let mut slack = sign * rhs as i64;
                    for (&j, &v) in js.iter().zip(vs) {
                        slack -= contribution(sign * v as i64, bounds[j]);
                    }
                    if slack < 0 {
                        return false;
                    }
                    for (&j, &v) in js.iter().zip(vs) {
                        changed |= restrict(&mut bounds[j], sign * v as i64, slack);
                    }
                }
            }
            for group in &self.groups {
                if self.stopped() {
                    return true;
                }
                let empty = allows_empty(group, bounds);
                for link in &group.links {
                    let y = link.column;
                    let (l, u) = bounds[y];
                    let mut range = if empty {
                        let v = link.values[group.choices.len()] as i64;
                        (v, v)
                    } else {
                        (i64::MAX, i64::MIN)
                    };
                    for (&j, &value) in group.choices.iter().zip(&link.values) {
                        if bounds[j].1 == 0 {
                            continue;
                        }
                        let v = value as i64;
                        if v < l || v > u {
                            if bounds[j].0 == 1 {
                                return false;
                            }
                            bounds[j].1 = 0;
                            changed = true;
                        } else {
                            range = (range.0.min(v), range.1.max(v));
                        }
                    }
                    if range.0 > range.1 {
                        return false;
                    }
                    if range != (l, u) {
                        bounds[y] = range;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        true
    }

    // Sum subsets of rows sharing a priced column. For disjoint exactly-one
    // groups, the minimum of a sum is stronger than summing the row minima.
    // Floating-point congestion only orders the rows. All checks use i64.
    fn overloaded(&self, bounds: &[Interval]) -> bool {
        if self.groups.is_empty() {
            return false;
        }
        let mut weight = vec![0_f64; bounds.len()];
        let mut free = Vec::with_capacity(self.groups.len());
        for group in &self.groups {
            let members: Vec<_> = group
                .choices
                .iter()
                .copied()
                .filter(|&j| bounds[j].1 > 0)
                .collect();
            let empty = allows_empty(group, bounds);
            if members.is_empty() {
                if empty {
                    continue;
                }
                return true;
            }
            for &j in &members {
                weight[j] = 1. / members.len() as f64;
            }
            free.push((members, empty));
        }
        let mut work = 4_000_000usize;
        let mut total = vec![0_i64; bounds.len()];
        for &(price, cost) in &self.price {
            let (rows, prices) = self.p.a_matrix.col_slice(price);
            if rows.len() < 2 {
                continue;
            }
            let mut order = Vec::new();
            for (&i, &a) in rows.iter().zip(prices) {
                let sign = if (a > 0.) == (cost > 0) { -1_i64 } else { 1 };
                let rhs = if sign > 0 {
                    self.p.row_upper[i]
                } else {
                    self.p.row_lower[i]
                };
                if !rhs.is_finite() {
                    continue;
                }
                let (js, vs) = self.rows.row_slice(i);
                let mut slack = sign * rhs as i64;
                let mut demand = 0.;
                for (&j, &v) in js.iter().zip(vs) {
                    let coef = sign * v as i64;
                    if weight[j] == 0. {
                        slack -= contribution(coef, bounds[j]);
                    } else {
                        demand += coef as f64 * weight[j];
                    }
                }
                order.push((demand - slack as f64, i, sign, slack));
            }
            order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            let mut capacity = 0;
            total.fill(0);
            for (_, i, sign, slack) in order {
                if self.stopped() {
                    return false;
                }
                let (js, vs) = self.rows.row_slice(i);
                for (&j, &v) in js.iter().zip(vs) {
                    total[j] += sign * v as i64;
                }
                capacity += slack;
                let mut required = 0;
                for (choices, empty) in &free {
                    if work < choices.len() {
                        return false;
                    }
                    work -= choices.len();
                    let min = choices.iter().map(|&j| total[j]).min().unwrap();
                    required += if *empty { min.min(0) } else { min };
                }
                if required > capacity {
                    return true;
                }
            }
        }
        false
    }

    // Return min(cutoff, lower bound). The propagator may discard points
    // costing at least cutoff, so all recursive returns must be capped.
    fn visit(&mut self, mut bounds: Vec<Interval>, cutoff: i64, depth: usize) -> i64 {
        let initial = self.floor(&bounds).min(cutoff);
        if initial == cutoff || depth == 24 || self.remaining == 0 || self.stopped() {
            return initial;
        }
        self.remaining -= 1;
        if !self.propagate(&mut bounds, cutoff) {
            return cutoff;
        }
        let floor = self.floor(&bounds).min(cutoff);
        if floor == cutoff || self.stopped() {
            return floor;
        }
        let priced = self
            .price
            .iter()
            .copied()
            .filter(|&(j, _)| bounds[j].0 < bounds[j].1)
            .max_by_key(|&(j, c)| c.abs() * (bounds[j].1 - bounds[j].0));
        if priced.is_none() && self.overloaded(&bounds) {
            return cutoff;
        }
        let Some((j, c)) = priced.or_else(|| {
            bounds
                .iter()
                .enumerate()
                .filter(|&(_, &(l, u))| u - l > 1)
                .max_by_key(|&(j, _)| self.p.a_matrix.col_slice(j).0.len())
                .map(|(j, _)| (j, 1))
        }) else {
            return floor;
        };
        let (l, u) = bounds[j];
        let mid = l + (u - l) / 2;
        let mut left = bounds.clone();
        left[j].1 = mid;
        bounds[j].0 = mid + 1;
        if c < 0 {
            std::mem::swap(&mut left, &mut bounds);
        }
        let first = self.visit(left, cutoff, depth + 1);
        if first == floor {
            return floor;
        }
        self.visit(bounds, first, depth + 1)
    }
}

pub(super) fn analyze(
    p: &LpProblem,
    incumbent: f64,
    end: Instant,
) -> Option<(f64, Option<Vec<f64>>)> {
    // At most 2^20 terms with factors <= 2^20 give activities <= 2^60.
    // The bounded cost and every unit-pivot image fit exactly in f64.
    if p.sense != ObjSense::Minimize
        || p.num_cols > 250_000
        || p.num_rows > 100_000
        || p.a_matrix.nnz() > LIMIT
        || !small(p.offset)
        || !incumbent.is_finite()
        || incumbent.fract() != 0.
        || incumbent.abs() > (1u64 << 48) as f64
        || Instant::now() >= end
        || xepa_core::execution::cancelled()
    {
        return None;
    }
    let mut price = Vec::new();
    for (j, &c) in p.cost.iter().enumerate() {
        if c != 0. {
            if !small(c) || price.len() == 1024 {
                return None;
            }
            price.push((j, c as i64));
        }
    }
    if price.is_empty() || p.integrality.contains(&Integrality::Continuous) {
        return None;
    }
    let mut bounds = Vec::with_capacity(p.num_cols);
    for (&l, &u) in p.col_lower.iter().zip(&p.col_upper) {
        if !small(l) || !small(u) || l > u {
            return None;
        }
        bounds.push((l as i64, u as i64));
    }
    if p.row_lower
        .iter()
        .chain(&p.row_upper)
        .any(|&v| !small(v) && !v.is_infinite())
        || p.a_matrix.values.iter().any(|&v| !small(v))
    {
        return None;
    }
    let rows = p.a_matrix.to_csr();
    for i in 0..p.num_rows {
        if !rows.row_slice(i).0.windows(2).all(|w| w[0] < w[1]) {
            return None;
        }
    }
    let groups = encoding::groups(p, &rows, end, true).unwrap_or_default();
    let box_deadline = end.min(Instant::now() + std::time::Duration::from_millis(240));
    let mut bound = f64::NEG_INFINITY;
    let mut candidate = None;
    if groups.len() > 1 && Instant::now() < end {
        let stop = Instant::now();
        if let Some((v, x)) = marginal::project(
            p,
            &rows,
            &groups,
            &price,
            &bounds,
            incumbent as i64,
            stop + end.saturating_duration_since(stop) * 3 / 4,
        ) {
            bound = v.min(incumbent);
            candidate = x;
        }
    }
    if price.len() > 8
        || p.num_cols > 100_000
        || Instant::now() >= box_deadline
        || bound >= incumbent
        || candidate
            .as_ref()
            .is_some_and(|x| bound >= crate::compute_objective(p, x))
    {
        return bound.is_finite().then_some((bound, candidate));
    }
    let mut proof = Proof {
        p,
        rows: &rows,
        groups,
        price,
        end: box_deadline,
        remaining: 128,
    };
    Some((
        bound.max(proof.visit(bounds, incumbent as i64, 0) as f64),
        candidate,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xepa_core::CscMatrix;

    fn lower_bound(p: &LpProblem, incumbent: f64, end: Instant) -> Option<f64> {
        analyze(p, incumbent, end).map(|(b, _)| b)
    }

    fn deadline() -> Instant {
        Instant::now() + Duration::from_secs(2)
    }

    // Three choices must each occupy one of two shared resources.
    // Each resource alone permits z=1. Their sum implies 2z >= 3.
    fn pool() -> LpProblem {
        LpProblem::from_parsed_mps(
            &xepa_core::mps::parse_mps_str(
                "NAME pooled
ROWS
 N cost
 E one
 E two
 E three
 E a
 E b
 E c
 L plus
 G minus
COLUMNS
 a1 one 1 plus 1
 a2 one 1 a -2
 a2 minus -1
 b1 two -1 plus 1
 b2 two -1 b -2
 b2 minus -1
 c1 three 1 plus 1
 c2 three 1 c -2
 c2 minus -1
 x a 1
 y b 1
 w c 1
 z plus -1 minus 1
 z cost 1
RHS
 r one 1 two -1
 r three 1
BOUNDS
 BV B a1
 BV B a2
 BV B b1
 BV B b2
 BV B c1
 BV B c2
 UI B x 2
 UI B y 2
 UI B w 2
 UI B z 3
ENDATA
",
            )
            .unwrap(),
        )
    }

    #[test]
    fn exact_row_sum_excludes_a_fractional_capacity() {
        let p = pool();
        assert_eq!(lower_bound(&p, 3., deadline()), Some(2.));
        assert_eq!(lower_bound(&p, 1., deadline()), Some(1.));
        let rows = p.a_matrix.to_csr();
        let groups = encoding::groups(&p, &rows, deadline(), true).unwrap();
        let proof = Proof {
            p: &p,
            rows: &rows,
            groups,
            price: vec![(9, 1)],
            end: deadline(),
            remaining: 1,
        };
        let mut b = vec![(0, 1); 10];
        b[6..9].fill((0, 2));
        b[9] = (1, 1);
        assert!(proof.overloaded(&b));
        b[9] = (2, 2);
        assert!(!proof.overloaded(&b));
        // Unexplored descendants cannot be discarded on budget exhaustion.
        let mut limited = proof;
        b[9] = (0, 3);
        assert!(limited.visit(b, 3, 0) <= 2);
    }

    #[test]
    fn implicit_empty_choices_cannot_force_resource_demand() {
        let mut p = pool();
        p.row_lower[0] = f64::NEG_INFINITY;
        p.row_upper[1] = f64::INFINITY;
        p.row_lower[2] = f64::NEG_INFINITY;
        assert_eq!(lower_bound(&p, 3., deadline()), Some(0.));
        p.col_lower[6] = 2.;
        assert_eq!(lower_bound(&p, 3., deadline()), Some(1.));
        p.col_lower[7] = 2.;
        assert_eq!(lower_bound(&p, 3., deadline()), Some(2.));
    }

    #[test]
    fn unsupported_domains_and_arithmetic_defer_to_the_tree() {
        let mut p = pool();
        assert_eq!(lower_bound(&p, 3., Instant::now()), None);
        p.integrality[7] = Integrality::Continuous;
        assert_eq!(lower_bound(&p, 3., deadline()), None);
        p.integrality[7] = Integrality::Integer;
        p.col_lower[7] = f64::NEG_INFINITY;
        assert_eq!(lower_bound(&p, 3., deadline()), None);
        p.col_lower[7] = 0.;
        for v in [0.5, (LIMIT + 1) as f64, f64::NAN] {
            p.a_matrix.values[0] = v;
            assert_eq!(lower_bound(&p, 3., deadline()), None);
        }
    }

    #[test]
    fn signed_group_bounds_never_exclude_an_enumerated_point() {
        let mut state = 155u64;
        let mut pick = |n| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as usize % n
        };
        let mut p = pool();
        let cases = if cfg!(debug_assertions) { 500 } else { 50_000 };
        for trial in 0..cases {
            let mut rows = vec![];
            let mut cols = vec![];
            let mut values = vec![];
            let mut add = |i, j, v| {
                if v != 0. {
                    rows.push(i);
                    cols.push(j);
                    values.push(v);
                }
            };
            for k in 0..3 {
                let sign = if k == 1 { -1. } else { 1. };
                add(k, 2 * k, sign);
                add(k, 2 * k + 1, sign);
                add(3 + k, 2 * k + 1, -2.);
                add(3 + k, 6 + k, 1.);
            }
            for i in 6..8 {
                for j in 0..10 {
                    add(i, j, pick(9) as f64 - 4.);
                }
                p.row_lower[i] = pick(12) as f64 - 13.;
                p.row_upper[i] = pick(12) as f64;
            }
            p.a_matrix = CscMatrix::from_coo(&rows, &cols, &values, 8, 10);
            p.col_lower[9] = -2.;
            p.offset = pick(23) as f64 - 11.;
            p.cost.fill(0.);
            p.cost[pick(9)] = pick(11) as f64 - 5.;
            p.cost[9] = if pick(2) == 0 { -3. } else { 4. };
            let mut best = f64::INFINITY;
            for mask in 0..8 {
                let mut x = [0.; 10];
                for k in 0..3 {
                    let choice = (mask >> k) & 1;
                    x[2 * k + choice] = 1.;
                    x[6 + k] = 2. * choice as f64;
                }
                for z in -2..=3 {
                    x[9] = z as f64;
                    if crate::is_integer_feasible(&p, &x) {
                        best = best.min(crate::compute_objective(&p, &x));
                    }
                }
            }
            let cap = pick(40) as f64 - 10.;
            let bound = lower_bound(&p, cap, deadline()).unwrap();
            assert!(
                bound <= cap.min(best),
                "trial {trial}: {bound}, cap {cap}, optimum {best}"
            );
        }
    }
}
