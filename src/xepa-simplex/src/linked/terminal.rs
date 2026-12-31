//! Lower bound for fixed-charge flow. A positive source-to-sink flow
//! contains paths with terminal arcs of sufficient combined capacity at
//! both ends. Each used terminal must also buy a path out of a ball
//! around its interior endpoint. Use disjoint balls so no piece of an
//! internal edge is charged twice, even when several flows share it.
mod charged;
use super::*;
use xepa_core::lp::Integrality;

fn cover(items: &[(usize, f64, f64)], demand: f64, end: Instant) -> Option<(f64, u128)> {
    // Relax capacities upward, costs downward. Keep just the cheapest
    // prefixes at each attainable amount. A dominated item set can be
    // replaced in any extension because all later items are untouched.
    let mut frontier = vec![(0f64, 0f64, 0u128)];
    for &(i, cap, price) in items {
        if frontier.len() > 65536 || Instant::now() >= end {
            return None;
        }
        let mut next = frontier.clone();
        for &(cost, amount, set) in &frontier {
            if amount < demand {
                next.push((
                    (cost + price).next_down().max(0.),
                    (amount + cap).next_up().min(demand),
                    set | (1u128 << i),
                ));
            }
        }
        next.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
        let mut max = -1.;
        next.retain(|&v| {
            if v.1 > max {
                max = v.1;
                true
            } else {
                false
            }
        });
        frontier = next;
    }
    let &(value, amount, set) = frontier.last()?;
    (amount >= demand && value.is_finite()).then_some((value, set))
}

pub fn terminal_bound(p: &LpProblem, end: Instant) -> Option<f64> {
    targeted_bound(p, None, end)
}

/// Attempt to certify a specific lower bound, falling back to terminal
/// pricing if the cover enumeration or cut search cannot finish.
pub fn targeted_bound(p: &LpProblem, target: Option<f64>, end: Instant) -> Option<f64> {
    let g = identify(p)?;
    if !p.offset.is_finite() || g.demand <= 0. || Instant::now() >= end {
        return None;
    }
    let mut nodes = Vec::new();
    let mut graph = vec![vec![]; p.num_rows];
    for e in &g.edges {
        if p.integrality[e.y] == Integrality::Continuous
            || p.col_upper[e.y] != 1.
            || e.from == g.sink
            || e.to == g.source
            || (e.from == g.source && e.to == g.sink)
        {
            return None;
        }
        // Check the oriented incidence explicitly, independently of the
        // starting basis heuristic's handling of a positive source row.
        let (rs, vs) = p.a_matrix.col_slice(e.f);
        for (&i, &v) in rs.iter().zip(vs) {
            if i == e.link {
                continue;
            }
            if p.row_upper[i] != f64::INFINITY
                || i != g.source && p.row_lower[i] < 0.
                || i == e.to && v != 1.
                || i == e.from && i != g.source && v != -1.
            {
                return None;
            }
        }
        if e.from == g.source || e.to == g.sink {
            let outgoing = e.from == g.source;
            nodes.push((
                if outgoing { e.to } else { e.from },
                outgoing,
                e.cap,
                p.cost[e.y],
            ));
        } else {
            graph[e.to].push((e.from, p.cost[e.y]));
            graph[e.from].push((e.to, p.cost[e.y]));
        }
    }
    let n = nodes.len();
    if !(2..=128).contains(&n) || g.edges.len() * n > 24_000_000 {
        return None;
    }
    // Shortest distances in the undirected internal multigraph. Round
    // each path length down. A disconnected terminal can be ignored
    // for ball pricing, while still participating in the relaxed cover.
    let mut matrix = vec![vec![f64::INFINITY; n]; n];
    let mut dist = vec![f64::INFINITY; p.num_rows];
    let mut heap = BinaryHeap::new();
    for (i, &(root, _, _, _)) in nodes.iter().enumerate() {
        if Instant::now() >= end {
            return None;
        }
        dist.fill(f64::INFINITY);
        dist[root] = 0.;
        heap.push(Reverse((0u64, root)));
        while let Some(Reverse((bits, u))) = heap.pop() {
            let d = f64::from_bits(bits);
            if d > dist[u] {
                continue;
            }
            for &(v, w) in &graph[u] {
                // Clamping to d also avoids artificial negative cycles
                // along zero-length links.
                let t = (d + w).next_down().max(d);
                if t < dist[v] {
                    dist[v] = t;
                    heap.push(Reverse((t.to_bits(), v)));
                }
            }
        }
        for (j, &(v, _, _, _)) in nodes.iter().enumerate() {
            if i != j {
                matrix[i][j] = dist[v];
            }
        }
    }
    // For any i,j keep r_i+r_j <= dist(i,j). A used terminal at i
    // must connect to a terminal of the other type. The part of an
    // internal path inside its ball costs at least r_i.
    let mut radius: Vec<_> = matrix
        .iter()
        .map(|r| {
            let d = r.iter().copied().fold(f64::INFINITY, f64::min);
            if d.is_finite() {
                (0.5 * d).next_down().max(0.)
            } else {
                0.
            }
        })
        .collect();
    for i in 0..n {
        let room = (0..n)
            .filter(|&j| i != j)
            .map(|j| {
                (matrix[i][j].min(matrix[j][i]) - radius[j])
                    .next_down()
                    .max(0.)
            })
            .fold(f64::INFINITY, f64::min);
        if room.is_finite() {
            radius[i] = room;
        }
    }
    let mut best: Option<f64> = None;
    let mut radii = Vec::new();
    let mut cuts = vec![];
    // Maximize the minimum prices of both covers by separating the
    // cheapest current choices. The auxiliary LP only suggests radii.
    // Never take its objective or reported status as a certificate.
    'round: for _ in 0..16 {
        let mut bound = p.offset;
        let start = cuts.len();
        for side in [true, false] {
            let items: Vec<_> = nodes
                .iter()
                .enumerate()
                .filter(|(_, v)| v.1 == side)
                .map(|(i, v)| (i, v.2, (v.3 + radius[i]).next_down().max(0.)))
                .collect();
            let Some((v, mask)) = cover(&items, g.demand, end) else {
                break 'round;
            };
            bound = (bound + v).next_down();
            let cost: f64 = nodes
                .iter()
                .enumerate()
                .filter(|(i, _)| mask >> i & 1 == 1)
                .map(|(_, v)| v.3)
                .sum();
            if !cuts.contains(&(side, mask, cost)) {
                cuts.push((side, mask, cost));
            }
        }
        if bound.is_finite() {
            if best.is_none_or(|v| bound > v) {
                radii.clone_from(&radius);
                best = Some(bound);
            }
        }
        if cuts.len() == start || Instant::now() >= end {
            break;
        }
        let Some(proposal) = propose(&matrix, &cuts, end) else {
            break;
        };
        for i in 0..n {
            let room = (0..i)
                .map(|j| {
                    (matrix[i][j].min(matrix[j][i]) - radius[j])
                        .next_down()
                        .max(0.)
                })
                .fold(f64::INFINITY, f64::min);
            radius[i] = proposal[i].max(0.).min(room);
        }
    }
    if let Some(t) = target
        && let Some(v) = best
        && t > v
        && t - v < t.abs() * 0.05
        && charged::certify(p, &g, &radii, t, end) == Some(true)
    {
        return Some((t * charged::SCALE).floor() / charged::SCALE);
    }
    best
}

fn propose(d: &[Vec<f64>], cuts: &[(bool, u128, f64)], end: Instant) -> Option<Vec<f64>> {
    use crate::{DualSimplexSolver, SimplexConfig, SimplexStatus};
    let n = d.len();
    let (mut ri, mut cj, mut vs, mut upper) = (vec![], vec![], vec![], vec![]);
    for i in 0..n {
        for j in 0..i {
            if !d[i][j].is_finite() {
                continue;
            }
            ri.extend([upper.len(); 2]);
            cj.extend([i, j]);
            vs.extend([1.; 2]);
            upper.push(d[i][j]);
        }
    }
    for &(side, mask, cost) in cuts {
        if !cost.is_finite() {
            return None;
        }
        ri.push(upper.len());
        cj.push(n + usize::from(side));
        vs.push(1.);
        for i in 0..n {
            if mask >> i & 1 == 1 {
                ri.push(upper.len());
                cj.push(i);
                vs.push(-1.);
            }
        }
        upper.push(cost);
    }
    let mut cost = vec![0.; n + 2];
    cost[n..].fill(-1.);
    let m = upper.len();
    let p = LpProblem {
        name: String::new(),
        num_cols: n + 2,
        num_rows: m,
        a_matrix: xepa_core::CscMatrix::from_coo(&ri, &cj, &vs, m, n + 2),
        cost,
        col_lower: vec![0.; n + 2],
        col_upper: vec![f64::INFINITY; n + 2],
        row_lower: vec![f64::NEG_INFINITY; m],
        row_upper: upper,
        offset: 0.,
        sense: ObjSense::Minimize,
        col_names: vec![],
        row_names: vec![],
        integrality: vec![Integrality::Continuous; n + 2],
    };
    let time_limit = end.checked_duration_since(Instant::now())?.as_secs_f64();
    if time_limit == 0. {
        return None;
    }
    let res = DualSimplexSolver::new(SimplexConfig {
        time_limit,
        ..Default::default()
    })
    .solve_lp(&p);
    (res.status == SimplexStatus::Optimal
        && res.x.len() == n + 2
        && res.x.iter().all(|v| v.is_finite()))
    .then_some(res.x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    const ARCS: [(usize, usize); 9] = [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 3),
        (2, 3),
        (2, 4),
        (3, 4),
        (3, 5),
        (4, 5),
    ];
    fn network(seed: usize) -> LpProblem {
        let (mut ri, mut cj, mut vs) = (vec![], vec![], vec![]);
        let mut hi = vec![1.; 18];
        let mut cost = vec![0.; 18];
        for (j, &(a, b)) in ARCS.iter().enumerate() {
            ri.extend([a, b, 6 + j, 6 + j]);
            cj.extend([j, j, j, 9 + j]);
            vs.extend([if a == 0 { 1. } else { -1. }, 1., 1., -3.]);
            hi[j] = 1. + ((seed * 5 + j * 7) % 3) as f64;
            cost[9 + j] = ((19 * seed + 13 * j * j + 3 * j * seed) % 37) as f64 / 4.;
        }
        let mut lower = vec![f64::NEG_INFINITY; 15];
        lower[..6].fill(0.);
        lower[0] = 2.;
        lower[5] = 2.;
        let mut upper = vec![0.; 15];
        upper[..6].fill(f64::INFINITY);
        let mut integrality = vec![Integrality::Continuous; 18];
        integrality[9..].fill(Integrality::Binary);
        LpProblem {
            name: String::new(),
            num_rows: 15,
            num_cols: 18,
            offset: -2.,
            sense: ObjSense::Minimize,
            cost,
            integrality,
            col_lower: vec![0.; 18],
            col_upper: hi,
            row_lower: lower,
            row_upper: upper,
            a_matrix: xepa_core::CscMatrix::from_coo(&ri, &cj, &vs, 15, 18),
            col_names: vec![],
            row_names: vec![],
        }
    }
    #[test]
    fn terminal_certificate_is_below_exhaustive_min_cut_optima() {
        let end = Instant::now() + Duration::from_secs(30);
        let mut improved = false;
        for seed in 1..=48 {
            let p = network(seed);
            // Exact capacities. Check every source/sink cut for every subset.
            let feasible = |mask: usize| {
                (0..16).all(|s| {
                    let side = 2 * s + 1;
                    ARCS.iter()
                        .enumerate()
                        .filter(|&(j, &(a, b))| {
                            mask >> j & 1 == 1 && side >> a & 1 == 1 && side >> b & 1 == 0
                        })
                        .map(|(j, _)| p.col_upper[j])
                        .sum::<f64>()
                        >= 2.
                })
            };
            let exact = (0usize..512)
                .filter(|&mask| feasible(mask))
                .map(|mask| {
                    p.offset
                        + (0..9)
                            .filter(|j| mask >> j & 1 == 1)
                            .map(|j| p.cost[9 + j])
                            .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min);
            let bound = terminal_bound(&p, end).unwrap();
            // Test the conditional verifier independently of the
            // automatic gap gate, including more expensive supersets.
            let mut plain = p.clone();
            plain.offset = 0.;
            let g = identify(&plain).unwrap();
            let exact_cost = exact - p.offset;
            let radii = [0.; 5];
            for requested in [exact_cost + 0.01, exact_cost + 2.] {
                assert_eq!(
                    charged::certify(&plain, &g, &radii, requested, end),
                    Some(false)
                );
            }
            // Even deliberately invalid radii cannot buy a false proof.
            assert_ne!(
                charged::certify(&plain, &g, &[1.; 5], exact_cost + 0.1, end),
                Some(true)
            );
            assert_eq!(
                charged::certify(&plain, &g, &radii, exact_cost, Instant::now()),
                None
            );
            assert!(
                exact.is_finite() && bound <= exact,
                "seed {seed}: {bound} > {exact}"
            );
            improved |= bound > p.offset;
        }
        assert!(improved);
    }
    #[test]
    fn refuses_unpriced_or_continuous_switch_and_expired_deadline() {
        let mut p = network(1);
        assert!(terminal_bound(&p, Instant::now()).is_none());
        p.integrality[12] = Integrality::Continuous;
        assert!(terminal_bound(&p, Instant::now() + Duration::from_secs(1)).is_none());
        p.integrality[12] = Integrality::Binary;
        p.cost[12] = -1.;
        assert!(terminal_bound(&p, Instant::now() + Duration::from_secs(1)).is_none());
    }
}
