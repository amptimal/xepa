//! Verify a target bound for fixed-charge flows by conditioning on both
//! terminal covers. A feasible positive flow contains simple source-sink
//! paths totaling at least the sink demand (discard cycles and excess).
//! Their union buys both covers and connects each selected endpoint to
//! at least one opposite endpoint. We relax the internal capacities.
//!
//! All certificate arithmetic uses a binary grid. Round prices and demand
//! down, capacities up. The radius LP only proposes potential values.
use super::*;
type Cost = u64;
pub(super) const SCALE: f64 = (1u64 << 36) as f64;
const INF: Cost = 1 << 60;
fn floor(v: f64) -> Option<Cost> {
    (0.0..=10000.).contains(&v).then(|| (v * SCALE) as Cost)
}

#[derive(Clone, Copy)]
struct Item {
    v: usize,
    cap: Cost,
    fee: Cost,
    radius: Cost,
}
impl Item {
    fn price(self) -> Cost {
        self.fee + self.radius
    }
}
struct Covers {
    jobs: Vec<Item>,
    // For each suffix store the cheapest attainable prices at increasing
    // capacities. This prunes enumeration, never discards a tied cover.
    suffix: Vec<Vec<(Cost, Cost)>>,
}
impl Covers {
    fn new(mut jobs: Vec<Item>, need: Cost, end: Instant) -> Option<Self> {
        jobs.sort_by(|a, b| {
            (b.price() as u128 * a.cap as u128).cmp(&(a.price() as u128 * b.cap as u128))
        });
        let mut suffix = vec![vec![(0, 0)]];
        let mut memory = 1;
        for &j in jobs.iter().rev() {
            if Instant::now() >= end {
                return None;
            }
            let prev = suffix.last()?;
            let mut next = prev.clone();
            next.extend(
                prev.iter()
                    .map(|&(a, c)| ((a + j.cap).min(need), c + j.price())),
            );
            next.sort_unstable_by_key(|&(a, c)| (c, Reverse(a)));
            let mut high = None;
            next.retain(|&(a, _)| {
                if high.is_some_and(|v| a <= v) {
                    return false;
                }
                high = Some(a);
                true
            });
            memory += next.len();
            if memory > 500_000 {
                return None;
            }
            suffix.push(next);
        }
        suffix.reverse();
        Some(Self { jobs, suffix })
    }
    fn minimum(&self, k: usize, need: Cost) -> Cost {
        let table = &self.suffix[k];
        table
            .get(table.partition_point(|&(cap, _)| cap < need))
            .map_or(INF, |v| v.1)
    }
    fn enumerate(&self, need: Cost, budget: Cost, end: Instant) -> Option<Vec<(Cost, u128)>> {
        let mut out = vec![];
        let mut stack = vec![(0, need, 0, 0u128)];
        while let Some((k, left, price, mask)) = stack.pop() {
            if Instant::now() >= end || out.len() > 40000 {
                return None;
            }
            if price + self.minimum(k, left) >= budget {
                continue;
            }
            if k == self.jobs.len() {
                out.push((price, mask));
                continue;
            }
            // Include supersets. Another paid endpoint can change the
            // cheapest connections even when the capacity already suffices.
            let j = self.jobs[k];
            stack.push((k + 1, left, price, mask));
            stack.push((
                k + 1,
                left.saturating_sub(j.cap),
                price + j.price(),
                mask | (1u128 << k),
            ));
        }
        Some(out)
    }
}

#[derive(Clone, Copy)]
struct Arc {
    u: usize,
    v: usize,
    fee: Cost,
    rest: Cost,
}
struct Graph {
    adj: Vec<[Vec<(usize, usize)>; 2]>,
    arcs: Vec<Arc>,
}
impl Graph {
    fn new(n: usize, arcs: Vec<Arc>) -> Self {
        let mut adj = vec![[vec![], vec![]]; n];
        for (j, e) in arcs.iter().enumerate() {
            adj[e.u][0].push((e.v, j));
            adj[e.v][1].push((e.u, j));
        }
        Self { adj, arcs }
    }
    fn dist(&self, roots: &[usize], side: usize, cost: &[Cost]) -> Vec<Cost> {
        let mut d = vec![INF; self.adj.len()];
        let mut heap = BinaryHeap::new();
        for &v in roots {
            d[v] = 0;
            heap.push(Reverse((0, v)));
        }
        while let Some(Reverse((a, v))) = heap.pop() {
            if d[v] != a {
                continue;
            }
            for &(w, j) in &self.adj[v][side] {
                let z = a + cost[j];
                if z < d[w] {
                    d[w] = z;
                    heap.push(Reverse((z, w)));
                }
            }
        }
        d
    }
    // Debit the increase of a potential on every arc. A path going
    // from 0 to h must pay at least h by telescoping. Reject any
    // overdraw, including overlapping balls or rounding errors.
    fn debit(&self, cost: &mut [Cost], d: &[Cost], side: usize, h: Cost) -> Option<()> {
        for (e, c) in self.arcs.iter().zip(cost) {
            let (a, b) = if side == 0 { (e.u, e.v) } else { (e.v, e.u) };
            *c = c.checked_sub(d[b].min(h).saturating_sub(d[a]))?;
        }
        Some(())
    }
    // Try both orientations. Later terminals pay only the portion
    // left over after earlier path certificates.
    fn paths(
        &self,
        roots: &[Vec<usize>; 2],
        mut cost: Vec<Cost>,
        rev: usize,
        mut need: Cost,
        end: Instant,
    ) -> Option<bool> {
        for side in [rev, 1 - rev] {
            for &v in &roots[side] {
                if Instant::now() >= end {
                    return None;
                }
                let d = self.dist(&[v], side, &cost);
                let h = roots[1 - side].iter().map(|&w| d[w]).min()?;
                if h >= need {
                    return Some(true);
                }
                if h != 0 {
                    self.debit(&mut cost, &d, side, h)?;
                    need -= h;
                }
            }
        }
        Some(false)
    }
    // Directed cut ascent. Grow the smallest current zero-cost
    // reachable set boundary until another arc becomes tight.
    fn cuts(&self, roots: &[Vec<usize>; 2], mut need: Cost, end: Instant) -> Option<bool> {
        let mut cost: Vec<_> = self.arcs.iter().map(|e| e.fee).collect();
        let mut seen = vec![false; self.adj.len()];
        let mut stack = vec![];
        let mut border = vec![];
        let mut cut = vec![];
        loop {
            cut.clear();
            for side in 0..2 {
                for &v in &roots[side] {
                    if Instant::now() >= end {
                        return None;
                    }
                    stack.clear();
                    border.clear();
                    seen.fill(false);
                    stack.push(v);
                    seen[v] = true;
                    while let Some(u) = stack.pop() {
                        for &(w, j) in &self.adj[u][side] {
                            if seen[w] {
                                continue;
                            }
                            if cost[j] == 0 {
                                seen[w] = true;
                                stack.push(w);
                            } else {
                                border.push((w, j));
                            }
                        }
                    }
                    if roots[1 - side].iter().any(|&w| seen[w]) {
                        continue;
                    }
                    border.retain(|&(w, _)| !seen[w]);
                    if border.is_empty() {
                        return Some(true);
                    }
                    if cut.is_empty() || border.len() < cut.len() {
                        cut.clear();
                        cut.extend(border.iter().map(|&(_, j)| j));
                    }
                }
            }
            if cut.is_empty() {
                return Some(false);
            }
            let amount = cut.iter().map(|&j| cost[j]).min()?;
            if amount >= need {
                return Some(true);
            }
            need -= amount;
            for &j in &cut {
                cost[j] -= amount;
            }
        }
    }
}

pub(super) fn certify(
    p: &LpProblem,
    g: &Network,
    radii: &[f64],
    target: f64,
    end: Instant,
) -> Option<bool> {
    if p.offset != 0. || Instant::now() >= end {
        return None;
    }
    let cutoff = floor(target)?;
    let need = floor(g.demand)?;
    if need == 0 || cutoff == 0 {
        return None;
    }
    let mut index = vec![usize::MAX; p.num_rows];
    let mut n = 0;
    let mut vertex = |v: usize| {
        if index[v] == usize::MAX {
            index[v] = n;
            n += 1;
        }
        index[v]
    };
    let mut sides = [vec![], vec![]];
    let mut arcs = vec![];
    let mut radius = radii.iter();
    for e in &g.edges {
        let fee = floor(p.cost[e.y])?;
        if e.from == g.source || e.to == g.sink {
            let side = usize::from(e.to == g.sink);
            let v = vertex(if side == 0 { e.to } else { e.from });
            floor(e.cap)?;
            sides[side].push(Item {
                v,
                cap: (e.cap * SCALE).ceil() as Cost,
                fee,
                radius: floor(*radius.next()?)?,
            });
        } else {
            arcs.push(Arc {
                u: vertex(e.from),
                v: vertex(e.to),
                fee,
                rest: fee,
            });
        }
    }
    if sides.iter().any(Vec::is_empty) || n * radii.len() > 3_000_000 {
        return None;
    }
    let mut graph = Graph::new(n, arcs);
    let fees: Vec<_> = graph.arcs.iter().map(|e| e.fee).collect();
    let mut residual = fees.clone();
    let endpoints = sides
        .each_ref()
        .map(|s| s.iter().map(|x| x.v).collect::<Vec<_>>());
    for side in 0..2 {
        for item in &mut sides[side] {
            if Instant::now() >= end {
                return None;
            }
            // Shortest simple paths have fewer than n arcs. Reserve a
            // grid unit per arc before rounding suggested ball radii.
            item.radius = item.radius.saturating_sub(n as Cost + 1);
            if item.radius == 0 {
                continue;
            }
            let d = graph.dist(&[item.v], side, &fees);
            if endpoints[1 - side].iter().any(|&v| d[v] < item.radius) {
                return None;
            }
            graph.debit(&mut residual, &d, side, item.radius)?;
        }
    }
    for (e, &c) in graph.arcs.iter_mut().zip(&residual) {
        e.rest = c;
    }
    let [a, b] = sides;
    let covers = [Covers::new(a, need, end)?, Covers::new(b, need, end)?];
    let a = covers[0].enumerate(need, cutoff.saturating_sub(covers[1].minimum(0, need)), end)?;
    let b = covers[1].enumerate(need, cutoff.saturating_sub(covers[0].minimum(0, need)), end)?;
    if a.len() * b.len() > 100000 {
        return None;
    }
    let mut paths = [vec![], vec![]];
    for side in 0..2 {
        for j in &covers[side].jobs {
            if Instant::now() >= end {
                return None;
            }
            paths[side].push(graph.dist(&[j.v], side, &residual));
        }
    }
    for &(ca, ma) in &a {
        'pair: for &(cb, mb) in &b {
            if Instant::now() >= end {
                return None;
            }
            if ca + cb >= cutoff {
                continue;
            }
            let room = cutoff - ca - cb;
            let masks = [ma, mb];
            let mut price = 0;
            let mut roots = [vec![], vec![]];
            for side in 0..2 {
                for (i, j) in covers[side].jobs.iter().enumerate() {
                    if masks[side] >> i & 1 != 0 {
                        roots[side].push(j.v);
                        price += j.fee;
                    }
                }
            }
            for side in 0..2 {
                for (i, d) in paths[side].iter().enumerate() {
                    if masks[side] >> i & 1 != 0 && roots[1 - side].iter().all(|&v| d[v] >= room) {
                        continue 'pair;
                    }
                }
            }
            // Any arc in a cheaper path union has an affordable prefix
            // and suffix on that same simple path. Drop the rest locally.
            let ds = graph.dist(&roots[0], 0, &residual);
            let dt = graph.dist(&roots[1], 1, &residual);
            let allowed = graph
                .arcs
                .iter()
                .copied()
                .filter(|e| ds[e.u] + e.rest + dt[e.v] < room)
                .collect();
            let small = Graph::new(n, allowed);
            for side in 0..2 {
                if small.paths(
                    &roots,
                    small.arcs.iter().map(|e| e.rest).collect(),
                    side,
                    room,
                    end,
                )? || small.paths(
                    &roots,
                    small.arcs.iter().map(|e| e.fee).collect(),
                    side,
                    cutoff - price,
                    end,
                )? {
                    continue 'pair;
                }
            }
            if !small.cuts(&roots, cutoff - price, end)? {
                return Some(false);
            }
        }
    }
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn covers_keep_supersets_and_ties() {
        let end = Instant::now() + Duration::from_secs(2);
        let jobs = (0..9)
            .map(|i| Item {
                v: i,
                cap: 1 + (i % 3) as Cost,
                fee: (i % 4) as Cost,
                radius: 0,
            })
            .collect();
        let covers = Covers::new(jobs, 7, end).unwrap();
        let mut expected = vec![];
        for mask in 0u128..512 {
            let mut capacity = 0;
            let mut cost = 0;
            for (i, item) in covers.jobs.iter().enumerate() {
                if mask >> i & 1 != 0 {
                    capacity += item.cap;
                    cost += item.price();
                }
            }
            if capacity >= 7 && cost < 8 {
                expected.push((cost, mask));
            }
        }
        let mut got = covers.enumerate(7, 8, end).unwrap();
        got.sort_unstable();
        expected.sort_unstable();
        assert_eq!(got, expected);
        assert_eq!(covers.minimum(0, 7), got[0].0);
        assert!(covers.enumerate(7, 8, Instant::now()).is_none());
    }

    #[test]
    fn shared_trunk_cannot_be_charged_twice() {
        let end = Instant::now() + Duration::from_secs(2);
        let edges = [(0, 2, 3), (1, 2, 1), (2, 3, 9), (3, 4, 2), (3, 5, 1)];
        let arcs = edges
            .iter()
            .map(|&(u, v, fee)| Arc {
                u,
                v,
                fee,
                rest: fee,
            })
            .collect();
        let graph = Graph::new(6, arcs);
        let roots = [vec![0, 1], vec![4, 5]];
        assert_eq!(graph.cuts(&roots, 16, end), Some(true));
        assert_eq!(graph.cuts(&roots, 17, end), Some(false));
        for side in 0..2 {
            let fees = edges.iter().map(|e| e.2).collect();
            assert_eq!(graph.paths(&roots, fees, side, 17, end), Some(false));
        }
        assert_eq!(graph.cuts(&roots, 1, Instant::now()), None);
        assert_eq!(floor(f64::INFINITY), None);
        assert_eq!(floor(-0.01), None);
    }
}
