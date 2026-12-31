//! Starting bases for capacitated flow LPs with a paid variable on each
//! arc. Eliminate the singleton in f <= M y, find a flow by successive
//! shortest paths, then lift a tight forest through the linking rows.
//! For basis proposals, LpSession refactors and checks the
//! original primal, dual, complementary slackness and objective.
mod terminal;
use crate::{SimplexBasis, VarStatus, crash, data::SimplexData};
use std::{cmp::Reverse, collections::BinaryHeap, time::Instant};
pub use terminal::{targeted_bound, terminal_bound};
use xepa_core::{LpProblem, ObjSense};

struct Edge {
    from: usize,
    to: usize,
    link: usize,
    f: usize,
    y: usize,
    cap: f64,
    cost: f64,
}
struct Network {
    edges: Vec<Edge>,
    source: usize,
    sink: usize,
    demand: f64,
    incident: Vec<Vec<(usize, bool)>>,
}

pub fn candidate(p: &LpProblem) -> bool {
    p.sense == ObjSense::Minimize
        && p.num_cols >= 4
        && p.num_cols <= 1_000_000
        && p.num_cols % 2 == 0
        && p.num_rows > p.num_cols / 2
        && p.num_rows <= 2 * p.num_cols
        && p.a_matrix.values.len() == 2 * p.num_cols
        && p.a_matrix
            .col_ptrs
            .windows(2)
            .all(|v| matches!(v[1] - v[0], 1 | 3))
}

fn identify(p: &LpProblem) -> Option<Network> {
    if !candidate(p) {
        return None;
    }
    let n = p.num_rows;
    let mut degrees = vec![0usize; n];
    for &i in &p.a_matrix.row_indices {
        degrees[i] += 1;
    }
    let mut paid = vec![None; n];
    let mut source = None;
    let mut sink = None;
    let mut endpoints = vec![];
    for j in 0..p.num_cols {
        if p.col_lower[j] < 0.
            || p.col_upper[j] < p.col_lower[j]
            || !p.col_upper[j].is_finite()
            || !p.cost[j].is_finite()
            || p.cost[j] < 0.
        {
            return None;
        }
        let (rs, vs) = p.a_matrix.col_slice(j);
        if let &[r] = rs {
            if !(vs[0] < 0. && vs[0].is_finite())
                || degrees[r] != 2
                || p.row_upper[r] != 0.
                || p.row_lower[r] != f64::NEG_INFINITY
                || paid[r].replace(j).is_some()
            {
                return None;
            }
        }
    }
    let mut edges = Vec::with_capacity(p.num_cols / 2);
    for f in 0..p.num_cols {
        let (rs, vs) = p.a_matrix.col_slice(f);
        if rs.len() != 3 {
            continue;
        }
        let h = rs.iter().position(|&r| paid[r].is_some())?;
        let link = rs[h];
        let y = paid[link].take()?;
        let (i, j) = ((h + 1) % 3, (h + 2) % 3);
        if vs[h] != 1.
            || vs[i].abs() != 1.
            || vs[j].abs() != 1.
            || rs[i] == rs[j]
            || vs[i] + vs[j] < 0.
        {
            return None;
        }
        let (from, to) = if vs[j] < 0. {
            (rs[j], rs[i])
        } else {
            (rs[i], rs[j])
        };
        if vs[i] == vs[j] {
            endpoints.push((from, to));
        }
        edges.push(Edge {
            from,
            to,
            link,
            f,
            y,
            cap: p.col_upper[f].min(-p.a_matrix.col_slice(y).1[0] * p.col_upper[y]),
            cost: p.cost[f] + p.cost[y] / (-p.a_matrix.col_slice(y).1[0]),
        });
    }
    if edges.len() * 2 != p.num_cols {
        return None;
    }
    // Source throughput may be written with positive signs on all
    // outgoing arcs. Its minimum is then implied by the sink's demand.
    if endpoints.len() > 1
        && !endpoints.iter().all(|&(u, v)| {
            u == endpoints[0].0 || v == endpoints[0].0 || u == endpoints[0].1 || v == endpoints[0].1
        })
    {
        return None;
    }
    let mut demand = 0.;
    for i in 0..n {
        if p.row_upper[i] == 0. && p.row_lower[i] == f64::NEG_INFINITY {
            continue;
        }
        if p.row_upper[i] != f64::INFINITY || !p.row_lower[i].is_finite() {
            return None;
        }
        if p.row_lower[i] < 0. {
            if source.replace(i).is_some() {
                return None;
            }
        } else if p.row_lower[i] > 0. {
            if !endpoints.is_empty() && endpoints.iter().all(|&(u, v)| u == i || v == i) {
                if source.replace(i).is_some() {
                    return None;
                }
            } else {
                if sink.replace(i).is_some() {
                    return None;
                }
                demand = p.row_lower[i];
            }
        }
    }
    let (source, sink) = (source?, sink?);
    let mut incident = vec![vec![]; n];
    for (k, e) in edges.iter_mut().enumerate() {
        if !endpoints.is_empty() && e.to == source {
            std::mem::swap(&mut e.from, &mut e.to);
        }
        incident[e.from].push((k, true));
        incident[e.to].push((k, false));
    }
    Some(Network {
        edges,
        source,
        sink,
        demand,
        incident,
    })
}

impl Network {
    fn route(&self, prices: &[f64], end: Instant) -> Option<(Vec<f64>, Vec<f64>)> {
        let n = self.incident.len();
        let mut potential = vec![0.; n];
        let mut flow = vec![0.; self.edges.len()];
        let mut left = self.demand;
        let mut dist = vec![f64::INFINITY; n];
        let mut via = vec![None; n];
        let mut heap = BinaryHeap::new();
        for _ in 0..512 {
            if xepa_core::execution::cancelled() || Instant::now() >= end {
                return None;
            }
            dist.fill(f64::INFINITY);
            dist[self.source] = 0.;
            heap.clear();
            heap.push(Reverse((0u64, self.source)));
            while let Some(Reverse((bits, u))) = heap.pop() {
                let d = f64::from_bits(bits);
                if d > dist[u] {
                    continue;
                }
                if u == self.sink {
                    break;
                }
                for &(k, forward) in &self.incident[u] {
                    let e = &self.edges[k];
                    let (v, rc) = if forward {
                        if flow[k] >= e.cap {
                            continue;
                        }
                        (e.to, prices[k])
                    } else {
                        if flow[k] <= 0. {
                            continue;
                        }
                        (e.from, -prices[k])
                    };
                    let cost = d + (rc + potential[u] - potential[v]).max(0.);
                    if cost < dist[v] {
                        dist[v] = cost;
                        via[v] = Some((k, forward));
                        heap.push(Reverse((cost.to_bits(), v)));
                    }
                }
            }
            let cutoff = dist[self.sink];
            if !cutoff.is_finite() {
                return None;
            }
            for i in 0..n {
                potential[i] += dist[i].min(cutoff);
            }
            let mut add = left;
            let mut v = self.sink;
            while v != self.source {
                let (k, forward) = via[v]?;
                let e = &self.edges[k];
                add = add.min(if forward { e.cap - flow[k] } else { flow[k] });
                v = if forward { e.from } else { e.to };
            }
            v = self.sink;
            while v != self.source {
                let (k, forward) = via[v]?;
                let e = &self.edges[k];
                if forward {
                    flow[k] += add;
                    v = e.from;
                } else {
                    flow[k] -= add;
                    v = e.to;
                }
            }
            left -= add;
            if left <= 1e-10 {
                return Some((flow, potential));
            }
        }
        None
    }
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while i != parent[i] {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}
pub(crate) fn basis(p: &LpProblem, d: &SimplexData, end: Instant) -> Option<SimplexBasis> {
    let g = identify(p)?;
    let cost: Vec<_> = g.edges.iter().map(|e| e.cost).collect();
    let (x, pi) = g.route(&cost, end)?;
    // The last augmentation caps distances at the sink. Recover extreme
    // prices for vertices outside the reached tree by traversing residual
    // arcs backwards. Tight paths to the sink anchor every positive price.
    let mut distance = vec![f64::INFINITY; pi.len()];
    let mut queue = BinaryHeap::new();
    queue.push(Reverse((0u64, g.sink)));
    distance[g.sink] = 0.;
    while let Some(Reverse((bits, v))) = queue.pop() {
        let d = f64::from_bits(bits);
        if d > distance[v] {
            continue;
        }
        for &(k, forward) in &g.incident[v] {
            let e = &g.edges[k];
            let (u, w) = if forward {
                if x[k] <= 0. {
                    continue;
                }
                (e.to, -cost[k])
            } else {
                if x[k] >= e.cap {
                    continue;
                }
                (e.from, cost[k])
            };
            let next = d + (w + pi[u] - pi[v]).max(0.);
            if next < distance[u] {
                distance[u] = next;
                queue.push(Reverse((next.to_bits(), u)));
            }
        }
    }
    let pi: Vec<_> = pi
        .iter()
        .zip(distance)
        .map(|(p, d)| (p - d).max(0.))
        .collect();
    let mut b = crash::slack_basis(d);
    let mut tree = vec![vec![]; p.num_rows];
    let mut parent: Vec<_> = (0..p.num_rows).collect();
    for (k, e) in g.edges.iter().enumerate() {
        b.pivot(e.y, e.link, VarStatus::AtLower);
        b.var_status[e.f] = if x[k] > 0. && x[k] >= e.cap - 1e-9 {
            VarStatus::AtUpper
        } else {
            VarStatus::AtLower
        };
    }
    // First include every interior arc, then complete the forest with
    // zero-reduced-cost arcs. Leave one basic slack at a zero-price root.
    for interior in [true, false] {
        for (k, e) in g.edges.iter().enumerate() {
            if (x[k] > 1e-9 && x[k] < e.cap - 1e-9) != interior {
                continue;
            }
            if !interior && (cost[k] + pi[e.from] - pi[e.to]).abs() > 1e-9 {
                continue;
            }
            let u = root(&mut parent, e.from);
            let v = root(&mut parent, e.to);
            if u == v {
                continue;
            }
            parent[u] = v;
            tree[e.from].push((e.to, e.f));
            tree[e.to].push((e.from, e.f));
        }
    }
    let mut seen = vec![false; p.num_rows];
    for i in std::iter::once(g.source).chain(0..p.num_rows) {
        if seen[i] || tree[i].is_empty() || pi[i].abs() > 1e-9 {
            continue;
        }
        let mut stack = vec![i];
        seen[i] = true;
        while let Some(u) = stack.pop() {
            for &(v, j) in &tree[u] {
                if seen[v] {
                    continue;
                }
                seen[v] = true;
                b.pivot(j, v, VarStatus::AtUpper);
                stack.push(v);
            }
        }
    }
    (Instant::now() < end).then_some(b)
}
/// Pairs (flow, payment) of isolated two-term link rows.
pub fn links(p: &LpProblem) -> Option<Vec<(usize, usize)>> {
    let g = identify(p)?;
    Some(g.edges.iter().map(|e| (e.f, e.y)).collect())
}

/// Price an activation at its estimated cost per unit of flow. This
/// suggestion is a primal heuristic only. The caller checks feasibility.
pub fn fixed_charge_point(p: &LpProblem, end: Instant) -> Option<Vec<f64>> {
    let g = identify(p)?;
    let mut best = f64::INFINITY;
    let mut point = None;
    let mut slopes: Vec<f64> = g
        .edges
        .iter()
        .map(|e| p.cost[e.y] / e.cap.min(g.demand).max(1e-9))
        .collect();
    for iteration in 0..10 {
        if xepa_core::execution::cancelled() || Instant::now() >= end {
            break;
        }
        let prices: Vec<_> = g
            .edges
            .iter()
            .zip(&slopes)
            .map(|(e, w)| p.cost[e.f] + w)
            .collect();
        let Some((flow, _)) = g.route(&prices, end) else {
            break;
        };
        let mut x = vec![0.; p.num_cols];
        let mut cost = 0.;
        for (k, e) in g.edges.iter().enumerate() {
            let v = flow[k].max(0.);
            if v > 1e-10 {
                x[e.f] = v;
                x[e.y] = 1.;
                cost += p.cost[e.y] + p.cost[e.f] * v;
            }
            if e.from != g.source && e.to != g.sink {
                slopes[k] = p.cost[e.y]
                    / if v > 1e-9 {
                        v
                    } else {
                        g.demand * (0.15 / (1. + iteration as f64))
                    };
            }
        }
        if cost < best {
            best = cost;
            point = Some(x);
        }
    }
    // Favor already open arcs, then test rerouting around individual
    // activations. Use distinct arcs with the largest charges first.
    let mut point = point?;
    let mut order: Vec<_> = (0..g.edges.len())
        .filter(|&k| point[g.edges[k].y] > 0.)
        .collect();
    order.sort_by(|&l, &r| p.cost[g.edges[r].y].total_cmp(&p.cost[g.edges[l].y]));
    for k in order.into_iter().take(192) {
        if xepa_core::execution::cancelled() || Instant::now() >= end {
            break;
        }
        if point[g.edges[k].y] == 0. {
            continue;
        }
        let costs: Vec<_> = g
            .edges
            .iter()
            .enumerate()
            .map(|(i, e)| {
                if k == i {
                    return f64::INFINITY;
                }
                if point[e.y] == 1. {
                    return e.cost * 1e-8;
                }
                p.cost[e.f] + p.cost[e.y] / e.cap.min(g.demand).max(1e-9)
            })
            .collect();
        let Some((flow, _)) = g.route(&costs, end) else {
            continue;
        };
        let mut cost = 0.;
        for (e, &v) in g.edges.iter().zip(&flow) {
            if v > 1e-10 {
                cost += p.cost[e.y] + p.cost[e.f] * v;
            }
        }
        if cost < best {
            best = cost;
            for (e, &v) in g.edges.iter().zip(&flow) {
                point[e.f] = v.max(0.);
                point[e.y] = f64::from(v > 1e-10);
            }
        }
    }
    // A cheap small terminal may be the best replacement even when
    // its price per unit is high. Test the full fixed charge, screening
    // out any single replacement that cannot restore capacity.
    for side in [true, false] {
        let terminals = &g.incident[if side { g.source } else { g.sink }];
        if terminals.len() > 128 || terminals.iter().any(|&(_, f)| f != side) {
            continue;
        }
        let mut selected: Vec<_> = terminals
            .iter()
            .map(|&(i, _)| i)
            .filter(|&k| point[g.edges[k].y] > 0.)
            .collect();
        selected.sort_unstable_by(|&l, &r| p.cost[g.edges[r].y].total_cmp(&p.cost[g.edges[l].y]));
        for k in selected {
            if xepa_core::execution::cancelled() || Instant::now() >= end {
                break;
            }
            if point[g.edges[k].y] == 0. {
                continue;
            }
            let retained: f64 = terminals
                .iter()
                .filter(|&&(i, _)| i != k && point[g.edges[i].y] > 0.)
                .map(|&(i, _)| g.edges[i].cap)
                .sum();
            let mut prices: Vec<_> = g
                .edges
                .iter()
                .map(|e| {
                    if point[e.y] > 0. {
                        e.cost * 1e-9
                    } else if e.from == g.source || e.to == g.sink {
                        f64::INFINITY
                    } else {
                        p.cost[e.y] + p.cost[e.f] * g.demand
                    }
                })
                .collect();
            prices[k] = f64::INFINITY;
            for &(i, _) in terminals {
                let e = &g.edges[i];
                if point[e.y] == 0. && retained + e.cap + 1e-10 >= g.demand {
                    prices[i] = p.cost[e.y] + p.cost[e.f] * g.demand;
                }
            }
            let Some((flow, _)) = g.route(&prices, end) else {
                continue;
            };
            let cost: f64 = g
                .edges
                .iter()
                .zip(&flow)
                .filter(|&(_, &v)| v > 1e-10)
                .map(|(e, &v)| p.cost[e.y] + p.cost[e.f] * v)
                .sum();
            if cost < best {
                best = cost;
                for (e, &v) in g.edges.iter().zip(&flow) {
                    point[e.y] = f64::from(v > 1e-10);
                    point[e.f] = v.max(0.);
                }
            }
        }
    }
    Some(point)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SimplexConfig, SimplexStatus, session::LpSession};
    fn model() -> LpProblem {
        LpProblem::from_owned_mps(
            xepa_core::mps::parse_mps_str(
                "NAME routes
ROWS
 N cost
 G source
 G middle
 G sink
 L cap1
 L cap2
 L cap3
COLUMNS
 a source 1 middle 1
 a cap1 1
 b middle -1 sink 1
 b cap2 1
 c source 1 sink 1
 c cap3 1
 x cost 1 cap1 -2
 y cost 1 cap2 -1
 z cost 5 cap3 -1
RHS
 r source 1 sink 1
BOUNDS
 UP b a 0.7
 UP b b 1
 UP b c 1
 UP b x 1
 UP b y 1
 UP b z 1
ENDATA
",
            )
            .unwrap(),
        )
    }
    #[test]
    fn replacement_respects_terminal_capacity() {
        let mut p = model();
        p.col_upper[0] = 1.;
        let end = Instant::now() + std::time::Duration::from_secs(1);
        let x = fixed_charge_point(&p, end).unwrap();
        assert_eq!(x, vec![1., 1., 0., 1., 1., 0.]);
        p.col_upper[0] = 0.7;
        let x = fixed_charge_point(&p, end).unwrap();
        assert_eq!(x, vec![0., 0., 1., 0., 0., 1.]);
        assert!(fixed_charge_point(&p, Instant::now()).is_none());
    }

    #[test]
    fn lift_and_reoptimize() {
        let mut s = LpSession::new(model());
        assert!(s.try_linked(0.).is_none());
        let r = s.try_linked(1.).unwrap();
        assert!(s.has_basis());
        assert!((r.objective - 2.55).abs() < 1e-8);
        assert!(
            crate::session::check_solution(s.model(), &r.x, &r.y)
                .unwrap()
                .acceptable(1e-8)
        );
        s.set_col_bounds(0, 0., 0.4);
        let r = s.solve(SimplexConfig::default());
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert!((r.objective - 3.6).abs() < 1e-8);
    }
    #[test]
    fn reject_unverified_or_malformed_network() {
        let mut p = model();
        p.col_lower[2] = 0.8;
        let mut s = LpSession::new(p);
        assert!(s.try_linked(1.).is_none());
        assert!(!s.has_basis());
        let mut p = model();
        p.row_upper[4] = 1.;
        assert!(links(&p).is_none());
        let mut p = model();
        p.cost[0] = -1.;
        assert!(links(&p).is_none());
    }
}
