//! Primal-only construction. The patterns here suggest moves, never a bound.
use super::{Instant, LpProblem, ObjSense, is_integer_feasible};
#[cfg(test)]
use super::{Integrality, compute_objective};
use xepa_core::CsrMatrix;

#[cfg(test)]
#[derive(Clone, Copy)]
struct Edge {
    from: usize,
    to: usize,
    flow: usize,
    switch: usize,
}

// A single supply feeding many demands over individually activated arcs.
// Price a new connection by its setup plus the demand's entire path cost.
// Reparent whole subtrees to trade fixed costs against transport costs.
#[cfg(test)]
fn flow_tree(p: &LpProblem, a: &CsrMatrix, end: Instant) -> Option<Vec<f64>> {
    if p.num_cols > 500_000 || p.num_cols != 2 * p.num_integers() {
        return None;
    }
    let mut nodes = vec![usize::MAX; p.num_rows];
    let mut demand = vec![];
    let mut supply = None;
    for i in 0..p.num_rows {
        if p.row_lower[i] != p.row_upper[i] {
            continue;
        }
        let (js, _) = a.row_slice(i);
        if js.len() < 2
            || js
                .iter()
                .any(|&j| p.integrality[j] != Integrality::Continuous)
        {
            continue;
        }
        nodes[i] = demand.len();
        if p.row_lower[i] < 0. && supply.replace(demand.len()).is_some() {
            return None;
        }
        demand.push(p.row_lower[i]);
    }
    let root = supply?;
    let n = demand.len();
    if !(3..=512).contains(&n) {
        return None;
    }
    let mut edges = vec![];
    for j in 0..p.num_cols {
        if p.integrality[j] != Integrality::Continuous {
            continue;
        }
        let mut from = None;
        let mut to = None;
        let mut switch = None;
        let (rows, vals) = p.a_matrix.col_slice(j);
        for (&i, &v) in rows.iter().zip(vals) {
            if nodes[i] != usize::MAX {
                if v == 1. {
                    to = Some(nodes[i]);
                } else if v == -1. {
                    from = Some(nodes[i]);
                } else {
                    return None;
                }
            } else if v > 0. && p.row_upper[i] == 0. {
                let (js, vs) = a.row_slice(i);
                if js.len() != 2 {
                    continue;
                }
                let k = usize::from(js[0] == j);
                if vs[k] < 0. && p.integrality[js[k]] != Integrality::Continuous {
                    switch = Some(js[k]);
                }
            }
        }
        if p.col_upper[j] > 0. {
            let e = Edge {
                from: from?,
                to: to?,
                flow: j,
                switch: switch?,
            };
            if p.col_upper[e.switch] >= 1. && e.from != e.to && e.to != root {
                edges.push(e);
            }
        }
    }
    // For each directed pair remember a return arc. This lets a detached
    // subtree reconnect at a descendant by reversing the connecting path.
    let mut arc = vec![None; n * n];
    for &e in &edges {
        arc[e.from * n + e.to] = Some(e);
    }
    let mut best = None;
    let mut value = f64::INFINITY;
    let mut rng = 938113u32;
    for attempt in 0..64 {
        let weight = [1., 2., 0.5, 4., 0., 8., 1.5, 0.75][attempt % 8];
        let mut price = vec![0.; p.num_cols];
        for e in &edges {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            price[e.switch] = p.cost[e.switch]
                * if attempt < 8 {
                    1.
                } else {
                    0.5 + (rng % 1000) as f64 * 0.001
                };
        }
        let mut parent = vec![None; n];
        let mut dist = vec![f64::INFINITY; n];
        dist[root] = 0.;
        for _ in 1..n {
            if Instant::now() >= end {
                return best;
            }
            let mut least = f64::INFINITY;
            let mut choice = None;
            for &e in &edges {
                if dist[e.to].is_finite() || !dist[e.from].is_finite() {
                    continue;
                }
                let cost =
                    price[e.switch] + weight * demand[e.to] * (dist[e.from] + p.cost[e.flow]);
                if cost < least {
                    least = cost;
                    choice = Some(e);
                }
            }
            let e = choice?;
            dist[e.to] = dist[e.from] + p.cost[e.flow];
            parent[e.to] = Some(e);
        }
        let mut reverse_enabled = attempt >= 6;
        for _ in 0..2 * n {
            if Instant::now() >= end {
                return best;
            }
            let mut load = demand.clone();
            for i in 0..n {
                let mut k = i;
                dist[i] = 0.;
                while let Some(e) = parent[k] {
                    k = e.from;
                    load[k] += demand[i];
                    dist[i] += p.cost[e.flow];
                }
            }
            let mut gain = 1e-8;
            let mut change = None;
            for &e in &edges {
                let mut k = e.to;
                let mut new_dist = dist[e.from] + p.cost[e.flow];
                let mut detached = 0.;
                let mut saving = 0.;
                let mut incoming = e;
                while k != root {
                    let old = parent[k]?;
                    // Only the demand outside the previously priced branch
                    // pays this path difference.
                    saving += p.cost[old.switch] - p.cost[incoming.switch]
                        + (load[k] - detached) * (dist[k] - new_dist);
                    if saving > gain && saving.is_finite() {
                        let mut ancestor = e.from;
                        while ancestor != root && ancestor != k {
                            ancestor = parent[ancestor]?.from;
                        }
                        if ancestor == k {
                            break;
                        }
                        gain = saving;
                        change = Some((e, k));
                    }
                    if !reverse_enabled {
                        break;
                    }
                    let Some(reverse) = arc[k * n + old.from] else {
                        break;
                    };
                    incoming = reverse;
                    new_dist += p.cost[reverse.flow];
                    detached = load[k];
                    k = old.from;
                }
            }
            if let Some((mut incoming, top)) = change {
                loop {
                    let k = incoming.to;
                    let old = parent[k].replace(incoming)?;
                    if k == top {
                        break;
                    }
                    incoming = arc[k * n + old.from]?;
                }
            } else {
                let mut x = vec![0.; p.num_cols];
                for e in parent.iter().flatten() {
                    x[e.flow] = load[e.to];
                    x[e.switch] = 1.;
                }
                let cost = compute_objective(p, &x);
                if cost < value && is_integer_feasible(p, &x) {
                    best = Some(x);
                    value = cost;
                }
                if reverse_enabled {
                    break;
                }
                reverse_enabled = true;
            }
        }
    }
    best
}

// Build a cover rarest row first. Then destroy a small fraction of the
// cover, greedily repair it and delete redundant choices in reverse order.
pub(super) fn guided_cover(p: &LpProblem, lp: &[f64], end: Instant) -> Option<Vec<f64>> {
    if p.sense != ObjSense::Minimize
        || p.num_cols < 4 * p.num_rows
        || p.num_rows > 8192
        || p.num_cols > 500_000
        || lp.len() != p.num_cols
        || Instant::now() >= end
    {
        return None;
    }
    cover(p, &p.a_matrix.to_csr(), end, Some(lp))
}

fn cover(p: &LpProblem, a: &CsrMatrix, end: Instant, guide: Option<&[f64]>) -> Option<Vec<f64>> {
    if Instant::now() >= end
        || p.num_cols < 4 * p.num_rows
        || p.num_rows > 8192
        || p.num_cols > 500_000
    {
        return None;
    }
    let mut order = Vec::new();
    let mut weight = vec![0.; p.num_rows];
    for i in 0..p.num_rows {
        if p.row_lower[i] <= 0. {
            continue;
        }
        let (js, vs) = a.row_slice(i);
        if p.row_lower[i] != 1. || js.is_empty() || vs.iter().any(|&v| v != 1.) {
            return None;
        }
        order.push(i);
        weight[i] = 1. / (js.len() as f64).sqrt();
    }
    if order.len() < p.num_rows / 2 || order.is_empty() {
        return None;
    }
    let mut support = vec![Vec::new(); p.num_rows];
    if let Some(lp) = guide {
        for &i in &order {
            support[i].extend(
                a.row_slice(i)
                    .0
                    .iter()
                    .copied()
                    .filter(|&j| lp[j] > 1e-8 && p.col_upper[j] >= 1.),
            );
            if support[i].is_empty() {
                return None;
            }
            weight[i] = 1. / (support[i].len() as f64).sqrt();
        }
    }
    let options = |i: usize| {
        if guide.is_some() {
            support[i].as_slice()
        } else {
            a.row_slice(i).0
        }
    };
    order.sort_by_key(|&i| options(i).len());
    let mut fixed = vec![];
    for j in 0..p.num_cols {
        if p.col_lower[j] > 0. {
            if p.col_lower[j] != 1. {
                return None;
            }
            fixed.push(j);
        }
        if p.cost[j] <= 0. || p.col_lower[j] < 0. {
            return None;
        }
    }
    let mut best = Vec::new();
    let mut cost = f64::INFINITY;
    let mut rng = 1234567u32;
    let mut random = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng
    };
    let mut counts = vec![0usize; p.num_rows];
    let mut x = vec![0.; p.num_cols];
    'passes: for pass in 0..if guide.is_some() { 8192 } else { 512 } {
        if Instant::now() >= end || xepa_core::execution::cancelled() {
            break;
        }
        counts.fill(0);
        let mut selected = fixed.clone();
        let discard = 10 + random() % 30;
        if pass % 12 != 0 {
            selected.extend(
                best.iter()
                    .copied()
                    .skip(fixed.len())
                    .filter(|_| random() % 100 >= discard),
            );
        }
        for &j in &selected {
            for &i in p.a_matrix.col_slice(j).0 {
                counts[i] += 1;
            }
        }
        let mut work = 0;
        for &i in &order {
            if counts[i] > 0 {
                continue;
            }
            let mut pick = None;
            let mut score = 0.;
            for &j in options(i) {
                if p.col_upper[j] < 1. {
                    continue;
                }
                let rows = p.a_matrix.col_slice(j).0;
                let mut gain = 0.;
                for &r in rows {
                    if counts[r] == 0 && weight[r] > 0. {
                        gain += if pass % 3 == 0 { 1. } else { weight[r] };
                    }
                }
                let tilt = guide.map_or(1., |lp| 1. + (pass % 5) as f64 * lp[j]);
                let merit = tilt * gain / p.cost[j]
                    * (1. + (random() % 100) as f64 * if guide.is_some() { 0.007 } else { 0.001 });
                if merit > score {
                    score = merit;
                    pick = Some(j);
                }
                work += rows.len();
                if work > 32768 {
                    work = 0;
                    if Instant::now() >= end {
                        break 'passes;
                    }
                }
            }
            let Some(j) = pick else {
                return None;
            };
            for &r in p.a_matrix.col_slice(j).0 {
                counts[r] += 1;
            }
            selected.push(j);
        }
        for k in (fixed.len()..selected.len()).rev() {
            let rows = p.a_matrix.col_slice(selected[k]).0;
            if rows.iter().all(|&i| weight[i] == 0. || counts[i] > 1) {
                for &i in rows {
                    counts[i] -= 1;
                }
                selected.swap_remove(k);
            }
        }
        let next = selected.iter().map(|&j| p.cost[j]).sum::<f64>();
        if next < cost {
            x.fill(0.);
            for &j in &selected {
                x[j] = 1.;
            }
            if is_integer_feasible(p, &x) {
                cost = next;
                best = selected;
            }
        }
    }
    if !cost.is_finite() {
        return None;
    }
    x.fill(0.);
    for j in best {
        x[j] = 1.;
    }
    Some(x)
}

// One option per group, with a continuous variable paying for the
// maximum resource load. Move a group off a peak row and score candidate
// replacements by the incremental overload above a target below the best.
#[cfg(test)]
fn peak_load(p: &LpProblem, a: &CsrMatrix, end: Instant) -> Option<Vec<f64>> {
    if p.num_rows > 4096 || p.num_cols > 50000 {
        return None;
    }
    let mut peak = None;
    for j in 0..p.num_cols {
        if p.col_upper[j] == 0. && p.col_lower[j] == 0. {
            continue;
        }
        if p.integrality[j] == Integrality::Continuous {
            if p.cost[j] <= 0. || peak.replace(j).is_some() {
                return None;
            }
        } else if p.cost[j] != 0. || p.col_lower[j] != 0. || p.col_upper[j] != 1. {
            return None;
        }
    }
    let t = peak?;
    let mut options = vec![];
    let mut assigned = vec![false; p.num_cols];
    let mut resources = vec![false; p.num_rows];
    for i in 0..p.num_rows {
        let (js, vs) = a.row_slice(i);
        if p.row_lower[i] == 1. && p.row_upper[i] == 1. {
            if js.is_empty() || js.len() > 2048 {
                return None;
            }
            for (&j, &v) in js.iter().zip(vs) {
                if assigned[j] || j == t || v != 1. || p.col_upper[j] != 1. {
                    return None;
                }
                assigned[j] = true;
            }
            options.push(js);
        } else {
            if p.row_lower[i] != f64::NEG_INFINITY
                || p.row_upper[i] != 0.
                || !js.contains(&t)
                || js
                    .iter()
                    .zip(vs)
                    .any(|(&j, &v)| if j == t { v != -1. } else { v < 0. })
            {
                return None;
            }
            resources[i] = true;
        }
    }
    if options.is_empty() || !resources.contains(&true) || p.a_matrix.values.len() > 250_000 {
        return None;
    }
    let mut rng = 17u32;
    let mut draw = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        (rng >> 8) as usize
    };
    let mut load = vec![0.; p.num_rows];
    let mut current = vec![];
    let change = |load: &mut [f64], j: usize, sign: f64| {
        let (rows, vals) = p.a_matrix.col_slice(j);
        for (&i, &v) in rows.iter().zip(vals) {
            if resources[i] {
                load[i] += v * sign;
            }
        }
    };
    for js in &options {
        let j = js[draw() % js.len()];
        current.push(j);
        change(&mut load, j, 1.);
    }
    let mut best = None;
    let mut limit = f64::INFINITY;
    let mut weights = vec![1.; p.num_rows];
    let mut active = vec![];
    let mut last = None;
    for _ in 0..100_000 {
        if Instant::now() >= end {
            break;
        }
        let (i, &high) = load.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        if high < limit {
            let mut x = vec![0.; p.num_cols];
            for &j in &current {
                x[j] = 1.;
            }
            x[t] = high.max(p.col_lower[t]);
            if is_integer_feasible(p, &x) {
                best = Some(x);
                limit = high;
                weights.fill(1.);
            }
        }
        if high <= 0. {
            break;
        }
        let target = limit.min(high) - 1.;
        weights[i] = (weights[i] + 0.25_f64).min(10.);
        active.clear();
        for (g, &j) in current.iter().enumerate() {
            if Some(g) != last && p.a_matrix.col_slice(j).0.contains(&i) {
                active.push(g);
            }
        }
        let g = if active.is_empty() || draw() % 10 == 0 {
            draw() % current.len()
        } else {
            active[draw() % active.len()]
        };
        last = Some(g);
        let old = current[g];
        change(&mut load, old, -1.);
        let js = options[g];
        let mut pick = js[draw() % js.len()];
        if draw() % 20 != 0 {
            let mut min = f64::INFINITY;
            for &j in js {
                if j == old {
                    continue;
                }
                let (rs, vs) = p.a_matrix.col_slice(j);
                let mut score = 0.;
                for (&r, &v) in rs.iter().zip(vs) {
                    if !resources[r] {
                        continue;
                    }
                    let excess = load[r] - target;
                    score += weights[r] * ((excess + v).max(0.).powi(2) - excess.max(0.).powi(2));
                }
                score *= 1. + (draw() % 100) as f64 * 0.001;
                if score < min {
                    min = score;
                    pick = j;
                }
            }
        }
        current[g] = pick;
        change(&mut load, pick, 1.);
    }
    best
}

#[cfg(test)]
pub(super) fn seed(p: &LpProblem, a: &CsrMatrix, end: Instant) -> Option<Vec<f64>> {
    if p.sense != ObjSense::Minimize || p.num_rows == 0 || Instant::now() >= end {
        return None;
    }
    peak_load(p, a, end)
        .or_else(|| flow_tree(p, a, end))
        .or_else(|| cover(p, a, end, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    fn model(mps: &str) -> LpProblem {
        LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(mps).unwrap())
    }

    #[test]
    fn balancing_selects_one_option_per_group_and_checks_peak() {
        let mut p = model(
            "NAME peak\nROWS\n N obj\n E g1\n E g2\n L a\n L b\nCOLUMNS\n t obj 1 a -1\n t b -1\n x g1 1 a 3\n y g1 1 b 3\n u g2 1 a 2\n v g2 1 b 2\nRHS\n rhs g1 1 g2 1\nBOUNDS\n BV b x\n BV b y\n BV b u\n BV b v\nENDATA\n",
        );
        let a = p.a_matrix.to_csr();
        let x = peak_load(&p, &a, Instant::now() + Duration::from_millis(20)).unwrap();
        assert!(is_integer_feasible(&p, &x));
        assert_eq!(compute_objective(&p, &x), 3.);
        p.row_upper[2] = 1.;
        assert!(peak_load(&p, &a, Instant::now() + Duration::from_millis(20)).is_none());
    }

    #[test]
    fn activated_flow_uses_subtree_demand() {
        let p = model(
            "NAME tree\nROWS\n N obj\n E root\n E a\n E b\n L l1\n L l2\n L l3\nCOLUMNS\n f obj 1 root -1\n f a 1 l1 1\n g obj 1 a -1\n g b 1 l2 1\n h obj 4 root -1\n h b 1 l3 1\n x obj 2 l1 -3\n y obj 2 l2 -3\n z obj 8 l3 -3\nRHS\n rhs root -3 a 1\n rhs b 2\nBOUNDS\n BV b x\n BV b y\n BV b z\nENDATA\n",
        );
        let a = p.a_matrix.to_csr();
        let x = seed(&p, &a, Instant::now() + Duration::from_secs(1)).unwrap();
        assert_eq!(x, vec![3., 2., 0., 1., 1., 0.]);
        assert!(is_integer_feasible(&p, &x));
        assert!(seed(&p, &a, Instant::now()).is_none());
    }

    #[test]
    fn cover_preserves_forced_choices_and_checks_side_rows() {
        let mut p = model(
            "NAME cover\nROWS\n N obj\n G a\n G b\nCOLUMNS\n x obj 2 a 1\n y obj 1 b 1\n z obj 3 a 1\n z b 1\n t obj 7 a 1\n u obj 7 b 1\n v obj 7 b 1\n w obj 7 b 1\n q obj 7 b 1\nRHS\n rhs a 1 b 1\nBOUNDS\n BV b x\n BV b y\n BV b z\n BV b t\n BV b u\n BV b v\n BV b w\n BV b q\nENDATA\n",
        );
        p.col_lower[0] = 1.;
        let a = p.a_matrix.to_csr();
        let x = seed(&p, &a, Instant::now() + Duration::from_secs(1)).unwrap();
        assert!(is_integer_feasible(&p, &x));
        assert_eq!(compute_objective(&p, &x), 3.);
        let deadline = Instant::now() + Duration::from_secs(1);
        let guide = [1., 1., 0., 0., 0., 0., 0., 0.];
        assert_eq!(guided_cover(&p, &guide, deadline).unwrap(), x);
        assert!(guided_cover(&p, &[0.; 8], deadline).is_none());
        assert!(guided_cover(&p, &guide, Instant::now()).is_none());
        p.row_upper[0] = 0.;
        assert!(guided_cover(&p, &guide, deadline).is_none());
        assert!(seed(&p, &a, Instant::now() + Duration::from_secs(1)).is_none());
    }
}
