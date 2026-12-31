//! Move disjoint groups of zero-cost columns to the boundary before
//! selecting a basis. This is a crash heuristic, never an optimality test.
//!
//! On an active row, two groups with equal absolute coefficients can
//! move in lockstep with suitable signs. Merging groups only restricts
//! earlier directions, so one sweep preserves every active row visited.
//! Remaining unpaired terms are pinned. Each surviving group can then
//! take a step up to its first blocking row or bound without a basis solve.

use crate::data::SimplexData;
use std::time::Instant;

const WIDTH: f64 = 1e-7;
const MAX_SWEEPS: usize = 128;

struct Groups {
    parent: Vec<usize>,
    size: Vec<usize>,
    // Direction relative to parent. A zero freezes the entire subtree.
    sign: Vec<i8>,
}

impl Groups {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
            sign: vec![1; n],
        }
    }

    fn reset(&mut self, d: &SimplexData, x: &[f64]) {
        for (j, &v) in x.iter().enumerate() {
            self.parent[j] = j;
            self.size[j] = 1;
            self.sign[j] = i8::from(movable(d, j, v));
        }
    }

    fn find(&mut self, j: usize) -> (usize, i8) {
        let p = self.parent[j];
        if p != j {
            let (root, sign) = self.find(p);
            self.parent[j] = root;
            self.sign[j] *= sign;
        }
        (self.parent[j], self.sign[j])
    }

    fn merge(&mut self, mut a: usize, mut b: usize, sign: i8) {
        if self.size[a] > self.size[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[a] = b;
        self.sign[a] = sign;
        self.size[b] += self.size[a];
    }

    fn constrain(&mut self, row: impl Iterator<Item = (usize, f64)>, terms: &mut Scatter) {
        for (j, a) in row {
            let (root, sign) = self.find(j);
            if sign != 0 {
                terms.add(root, f64::from(sign) * a);
            }
        }
        // Pair in reverse traversal order. Only adjacent nonzero terms are
        // considered, keeping work linear even for a long linking row.
        let mut pending = None;
        for &root in terms.indices.iter().rev() {
            let a = terms.value[root];
            if a == 0. {
                continue;
            }
            if let Some((other, b)) = pending.take() {
                if a != b && -a != b {
                    self.sign[other] = 0;
                    pending = Some((root, a));
                } else {
                    self.merge(root, other, if a == b { -1 } else { 1 });
                }
            } else {
                pending = Some((root, a));
            }
        }
        if let Some((root, _)) = pending {
            self.sign[root] = 0;
        }
        terms.clear();
    }
}

struct Scatter {
    value: Vec<f64>,
    seen: Vec<bool>,
    indices: Vec<usize>,
}

impl Scatter {
    fn new(n: usize) -> Self {
        Self {
            value: vec![0.; n],
            seen: vec![false; n],
            indices: Vec::new(),
        }
    }

    fn add(&mut self, j: usize, a: f64) {
        if !self.seen[j] {
            self.seen[j] = true;
            self.indices.push(j);
        }
        self.value[j] += a;
    }

    fn clear(&mut self) {
        for j in self.indices.drain(..) {
            self.seen[j] = false;
            self.value[j] = 0.;
        }
    }
}

fn movable(d: &SimplexData, j: usize, value: f64) -> bool {
    d.cost[j] == 0. && value - d.lower[j] > WIDTH && d.upper[j] - value > WIDTH
}

struct Segment {
    lo: f64,
    hi: f64,
}

impl Segment {
    fn intersect(&mut self, v: f64, a: f64, lower: f64, upper: f64) {
        if a == 0. {
            return;
        }
        let l = (lower - v) / a;
        let u = (upper - v) / a;
        self.lo = self.lo.max(l.min(u));
        self.hi = self.hi.min(l.max(u));
    }

    fn endpoint(&self) -> Option<f64> {
        // Another group may already have activated a blocking row.
        if self.lo >= -WIDTH || self.hi <= WIDTH {
            return None;
        }
        let t = if -self.lo < self.hi { self.lo } else { self.hi };
        t.is_finite().then_some(t)
    }
}

/// Match columns with the same neighbors consistently across linking rows.
/// In a transportation block, each arc occurs at two endpoints. Within
/// either endpoint the sum of row IDs orders arcs by the other endpoint.
/// Adjacent pairs on both sides then form short alternating cycles, even
/// when the columns are shuffled. For general matrices this is only an
/// ordering key. A collision cannot bypass the signed coefficient check.
struct LinkOrder {
    key: Vec<usize>,
    scratch: Vec<(usize, f64)>,
}

impl LinkOrder {
    // Cap each sort. Keep the linear scan for very long rows and for
    // short constraints, which are processed first to pin directions.
    const DEGREE: std::ops::RangeInclusive<usize> = 16..=4096;

    fn new(d: &SimplexData, active: &[(usize, usize)], end: Instant) -> Option<Self> {
        let mut links = active
            .iter()
            .filter(|&&(count, _)| Self::DEGREE.contains(&count))
            .peekable();
        links.peek()?;
        let mut key = vec![0usize; d.num_cols];
        for &(_, i) in links {
            if stopped(end) {
                return None;
            }
            for (j, _) in d.row(i) {
                key[j] = key[j].wrapping_add(i + 1);
            }
        }
        Some(Self {
            key,
            scratch: Vec::new(),
        })
    }

    fn constrain(&mut self, d: &SimplexData, i: usize, groups: &mut Groups, terms: &mut Scatter) {
        self.scratch.clear();
        self.scratch
            .extend(d.row(i).filter(|&(j, _)| groups.sign[j] != 0));
        self.scratch
            .sort_unstable_by_key(|&(j, _)| (self.key[j], j));
        groups.constrain(self.scratch.iter().copied(), terms);
    }
}

fn stopped(end: Instant) -> bool {
    xepa_core::execution::cancelled() || Instant::now() >= end
}

/// Limit speculative work to broad, nearly feasible optimal faces. A
/// skipped attempt falls through to the original point and rank policy.
pub(crate) fn candidate(d: &SimplexData, x: &[f64], end: Instant) -> Option<Vec<f64>> {
    let n = d.num_cols;
    if n < 4096 || super::large(d) || x.len() != n || stopped(end) {
        return None;
    }
    let free = x
        .iter()
        .enumerate()
        .filter(|&(j, &v)| movable(d, j, v))
        .count();
    if free < (n / 4).max(2048) {
        return None;
    }
    let now = Instant::now();
    let until =
        now + (end.saturating_duration_since(now) / 6).min(std::time::Duration::from_secs(6));
    walk(d, x, until, free / 100)
}

fn walk(d: &SimplexData, x: &[f64], end: Instant, minimum: usize) -> Option<Vec<f64>> {
    let n = d.num_cols;
    let m = d.num_rows;
    let mut z = x.to_vec();
    let mut slack = vec![0.; m];
    for (j, &v) in x.iter().enumerate() {
        if (j % 4096 == 0 && stopped(end))
            || !v.is_finite()
            || v < d.lower[j] - WIDTH
            || v > d.upper[j] + WIDTH
        {
            return None;
        }
        for (i, a) in d.column(j) {
            slack[i] -= a * v;
        }
    }
    let mut groups = Groups::new(n);
    let mut head = vec![n; n];
    let mut next = vec![n; n];
    let mut active = Vec::new();
    let mut terms = Scatter::new(n.max(m));
    let mut moved = 0;
    let mut order = None;
    for sweep in 0..MAX_SWEEPS {
        groups.reset(d, &z);
        active.clear();
        for (i, &v) in slack.iter().enumerate() {
            if i % 4096 == 0 && stopped(end) {
                return (moved > minimum).then_some(z);
            }
            let distance = (v - d.lower[n + i]).min(d.upper[n + i] - v);
            if !v.is_finite() || distance < -WIDTH {
                return None;
            }
            if distance <= WIDTH {
                let count = d.row(i).filter(|&(j, _)| groups.sign[j] != 0).count();
                if count > 0 {
                    active.push((count, i));
                }
            }
        }
        // Pin singletons before processing links between free groups.
        active.sort_unstable();
        if sweep == 0 {
            order = LinkOrder::new(d, &active, end);
        }
        for (k, &(count, i)) in active.iter().enumerate() {
            if k % 4096 == 0 && stopped(end) {
                return (moved > minimum).then_some(z);
            }
            if LinkOrder::DEGREE.contains(&count)
                && let Some(links) = &mut order
            {
                links.constrain(d, i, &mut groups, &mut terms);
            } else {
                groups.constrain(d.row(i), &mut terms);
            }
        }
        head.fill(n);
        for j in 0..n {
            let (root, sign) = groups.find(j);
            if sign != 0 {
                next[j] = head[root];
                head[root] = j;
            }
        }
        let before = moved;
        for (k, &first) in head.iter().enumerate() {
            if k % 4096 == 0 && stopped(end) {
                return (moved > minimum).then_some(z);
            }
            if first == n {
                continue;
            }
            let mut range = Segment {
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
            };
            let members =
                || std::iter::successors(Some(first), |&j| (next[j] != n).then_some(next[j]));
            for j in members() {
                let sign = f64::from(groups.sign[j]);
                range.intersect(z[j], sign, d.lower[j], d.upper[j]);
                for (i, a) in d.column(j) {
                    terms.add(i, -sign * a);
                }
            }
            for &i in &terms.indices {
                range.intersect(slack[i], terms.value[i], d.lower[n + i], d.upper[n + i]);
            }
            if let Some(step) = range.endpoint() {
                for j in members() {
                    z[j] += f64::from(groups.sign[j]) * step;
                }
                for &i in &terms.indices {
                    slack[i] += terms.value[i] * step;
                }
                moved += 1;
            }
            terms.clear();
        }
        if moved == before || moved <= minimum {
            break;
        }
    }
    (moved > minimum).then_some(z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn deadline() -> Instant {
        Instant::now() + Duration::from_secs(30)
    }

    #[test]
    fn shuffled_transportation_arcs_form_short_cycles() {
        // Pairing in file order can instead give one long cycle and
        // fail the progress threshold despite many independent moves.
        const N: usize = 32;
        const ARCS: usize = N * N;
        let mut state = 41u64;
        let mut shuffle = |items: &mut [usize]| {
            for i in (1..items.len()).rev() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                items.swap(i, (state >> 32) as usize % (i + 1));
            }
        };
        for _ in 0..16 {
            let mut rows = (0..2 * N).collect::<Vec<_>>();
            let mut columns = (0..ARCS).collect::<Vec<_>>();
            shuffle(&mut rows);
            shuffle(&mut columns);
            let mut indices = Vec::with_capacity(2 * ARCS);
            for j in columns {
                let mut arc = [rows[j / N], rows[N + j % N]];
                arc.sort_unstable();
                indices.extend(arc);
            }
            let d = SimplexData::from_raw(
                2 * N,
                ARCS,
                &(0..=ARCS).map(|i| 2 * i).collect::<Vec<_>>(),
                &indices,
                &[1.; 2 * ARCS],
                &[0.; ARCS],
                &[0.; ARCS],
                &[1.; ARCS],
                &[1.; 2 * N],
                &[1.; 2 * N],
            );
            let x = [1. / N as f64; ARCS];
            let z = walk(&d, &x, deadline(), ARCS / 100).unwrap();
            assert!(z.iter().all(|v| (0.0..=1.0).contains(v)));
            assert!(z.iter().filter(|&&v| v == 0.).count() >= ARCS / 2);
            for i in 0..2 * N {
                assert_eq!(d.row(i).map(|(j, a)| a * z[j]).sum::<f64>(), 1.);
            }
        }
    }

    #[test]
    fn signed_chain_respects_a_ranged_row_and_pins_the_objective() {
        // x+y=1, y-z=0, 0.3 <= x-z <= 0.7. The last column
        // is unconstrained but has a nonzero objective coefficient.
        let d = SimplexData::from_raw(
            3,
            4,
            &[0, 2, 4, 6, 6],
            &[0, 2, 0, 1, 1, 2],
            &[1., 1., 1., 1., -1., -1.],
            &[0., 0., 0., 1.],
            &[0.; 4],
            &[1.; 4],
            &[1., 0., 0.3],
            &[1., 0., 0.7],
        );
        let x = [0.8, 0.2, 0.2, 0.4];
        let z = walk(&d, &x, deadline(), 0).unwrap();
        assert!((z[0] + z[1] - 1.).abs() < 1e-12);
        assert_eq!(z[1], z[2]);
        assert!((z[0] - z[2] - 0.7).abs() < 1e-12);
        assert_eq!(z[3], x[3]);
        assert!(walk(&d, &x, Instant::now(), 0).is_none());
        assert!(walk(&d, &[0.9, 0.2, 0.2, 0.4], deadline(), 0).is_none());
    }

    #[test]
    fn another_group_can_consume_the_remaining_row_slack() {
        let d = SimplexData::from_raw(
            1,
            2,
            &[0, 1, 2],
            &[0, 0],
            &[1., 1.],
            &[0.; 2],
            &[0.; 2],
            &[1.; 2],
            &[0.75],
            &[1.25],
        );
        let z = walk(&d, &[0.5; 2], deadline(), 0).unwrap();
        assert!((z.iter().sum::<f64>() - 1.25).abs() < 1e-12);
        assert!(z.contains(&1.));
    }

    #[test]
    fn signed_cycle_and_repeated_group_entries() {
        let mut groups = Groups::new(4);
        let mut terms = Scatter::new(4);
        groups.constrain([(0, 1.), (1, 1.)].into_iter(), &mut terms);
        groups.constrain([(2, 1.), (3, -1.)].into_iter(), &mut terms);
        groups.constrain([(0, 1.), (1, -1.), (2, 2.)].into_iter(), &mut terms);
        let signs: Vec<_> = (0..4).map(|j| groups.find(j).1).collect();
        assert_ne!(signs[0], 0);
        assert_eq!(signs[1], -signs[0]);
        assert_eq!(signs[1], signs[3]);
        groups.constrain([(0, 1.), (3, -1.)].into_iter(), &mut terms);
        assert!((0..4).all(|j| groups.find(j).1 == 0));
    }

    #[test]
    fn random_faces_preserve_objective_and_constraints() {
        let end = deadline();
        let mut seed = 913_u64;
        let mut draw = |m: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 24) % m
        };
        let mut accepted = 0;
        for _ in 0..512 {
            let (m, n) = (12, 32);
            let x: Vec<_> = (0..n).map(|_| (1 + draw(7)) as f64 / 8.).collect();
            let mut costs = Vec::new();
            let mut ptr = vec![0];
            let mut idx = Vec::new();
            let mut values = Vec::new();
            let mut lo = vec![0.; m];
            for &v in &x {
                costs.push(if draw(4) == 0 { 2. } else { 0. });
                for (i, a) in lo.iter_mut().enumerate() {
                    if draw(6) == 0 {
                        let c = [-2., -1., 1., 2.][draw(4) as usize];
                        idx.push(i);
                        values.push(c);
                        *a += c * v;
                    }
                }
                ptr.push(idx.len());
            }
            let mut hi = lo.clone();
            for i in 0..m {
                if draw(3) != 0 {
                    lo[i] -= draw(4) as f64 / 8.;
                    hi[i] += draw(4) as f64 / 8.;
                }
            }
            let d = SimplexData::from_raw(
                m,
                n,
                &ptr,
                &idx,
                &values,
                &costs,
                &vec![0.; n],
                &vec![1.; n],
                &lo,
                &hi,
            );
            if let Some(z) = walk(&d, &x, end, 0) {
                accepted += 1;
                for j in 0..n {
                    assert!(z[j] >= -1e-10 && z[j] <= 1. + 1e-10);
                    if costs[j] != 0. {
                        assert_eq!(z[j], x[j]);
                    }
                }
                for i in 0..m {
                    let sum: f64 = d.row(i).map(|(j, a)| a * z[j]).sum();
                    assert!(lo[i] - 1e-10 <= sum && sum <= hi[i] + 1e-10);
                }
            }
        }
        assert!(accepted > 480);
    }
}
