//! Global separators. All coefficients and domains come from the original
//! problem, even when the separating point belongs to a descendant.
use super::*;
use cuts::{CutSense, CutType};
use std::collections::{BTreeMap, VecDeque};
fn row(indices: Vec<usize>, coefficients: Vec<f64>, rhs: f64, cut_type: CutType) -> Cut {
    Cut {
        indices,
        coefficients,
        rhs,
        cut_type,
        sense: CutSense::Le,
        efficacy: 0.,
        age: 0,
    }
}
#[derive(Default)]
pub(super) struct Graph {
    pub(super) packing: crate::packing_cliques::PackingRows,
    edges: BTreeMap<usize, Vec<usize>>,
    /// Complemented-literal (`2n`) conflict graph: `lit = 2*j` (`x_j=1`) or `2*j+1` (`x_j=0`).
    lit_edges: BTreeMap<usize, Vec<usize>>,
    rows: Vec<Cut>,
    groups: Vec<Vec<(usize, f64)>>,
}
impl Graph {
    pub fn build(p: &LpProblem, csr: &xepa_core::sparse::CsrMatrix) -> Self {
        let mut g = Self {
            packing: crate::packing_cliques::PackingRows::build(p, csr),
            ..Self::default()
        };
        let bin = |j: usize| {
            p.integrality[j] != Integrality::Continuous
                && p.col_lower[j] == 0.
                && p.col_upper[j] == 1.
        };
        let mut upper = std::collections::HashSet::new();
        let mut lower = vec![];
        let mut edges = 0;
        for i in 0..p.num_rows {
            let (js, a) = csr.row_slice(i);
            if js.len() < 2 || js.len() > 64 || js.windows(2).any(|w| w[0] >= w[1]) {
                continue;
            }
            for (sign, rhs) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
                if !rhs.is_finite() {
                    continue;
                }
                if js.len() == 2 {
                    for k in 0..2 {
                        let (j, h) = (js[k], js[1 - k]);
                        let (c, d) = (sign * a[k], sign * a[1 - k]);
                        if !bin(j) || d == 0. {
                            continue;
                        }
                        if rhs == 0. && c == -1. && d == 1. {
                            upper.insert((h, j));
                        }
                        // For b=0,1 bound z=sign(d)*x from above. The
                        // chord of the two endpoints holds by disjunction.
                        let integer = p.integrality[h] != Integrality::Continuous;
                        let limit = if d > 0. {
                            p.col_upper[h]
                        } else {
                            -p.col_lower[h]
                        };
                        let endpoint = |v: f64| {
                            let cap = ((-c).mul_add(v, rhs).next_up() / d.abs()).next_up();
                            if integer {
                                cap.min(limit).floor()
                            } else {
                                cap.min(limit)
                            }
                        };
                        let (l, u) = (endpoint(0.), endpoint(1.));
                        if !l.is_finite()
                            || !u.is_finite()
                            || l.abs().max(u.abs()) >= 1e12
                            || l == u
                        {
                            continue;
                        }
                        // Integer endpoints in this range subtract exactly.
                        // For continuous endpoints round the LHS down.
                        let delta = if integer { l - u } else { (l - u).next_down() };
                        if !integer && l != limit && u != limit {
                            continue;
                        }
                        g.rows
                            .push(row(vec![h, j], vec![d.signum(), delta], l, CutType::MIR));
                    }
                }
                if js.len() == 3 && rhs == 1. && a.iter().all(|c| c.abs() == 1.) {
                    let pos: Vec<_> = (0..3).filter(|&k| sign * a[k] > 0.).collect();
                    if pos.len() == 2 {
                        let (i, j, z) = (js[pos[0]], js[pos[1]], js[3 - pos[0] - pos[1]]);
                        if bin(i) && bin(j) && p.col_lower[z] >= 0. {
                            lower.push((i, j, z));
                        }
                    }
                }
                if rhs < 0. || !js.iter().all(|&j| bin(j)) || !a.iter().all(|v| v * sign > 0.) {
                    continue;
                }
                if edges < 150000 {
                    for (k, &j) in js.iter().enumerate() {
                        for l in k + 1..js.len() {
                            if (sign * a[k] + sign * a[l]).next_down() > rhs.next_up() {
                                g.edges.entry(j).or_default().push(js[l]);
                                g.edges.entry(js[l]).or_default().push(j);
                                edges += 1;
                            }
                        }
                    }
                }
                if js.len() >= 3 && g.groups.len() < 4096 {
                    let mut group: Vec<_> =
                        js.iter().zip(a).map(|(&j, &v)| (j, sign * v)).collect();
                    group.push((usize::MAX, rhs));
                    g.groups.push(group);
                }
            }
        }
        for v in g.edges.values_mut() {
            v.sort_unstable();
            v.dedup();
        }
        // Populate 2n complemented-literal conflict graph from PresolveHandoff
        // (captures mixed-sign binary rows, cliques, and binary implications).
        let handoff = xepa_presolve::PresolveHandoff::extract(p);
        let mut lit_edge_count = 0usize;
        let mut add_lit_edge = |u: usize, v: usize| {
            if u == v || (u ^ 1) == v || lit_edge_count >= 200_000 {
                return;
            }
            g.lit_edges.entry(u).or_default().push(v);
            g.lit_edges.entry(v).or_default().push(u);
            lit_edge_count += 1;
        };
        for (&u, nbrs) in &g.edges {
            for &v in nbrs {
                if u < v {
                    add_lit_edge(2 * u, 2 * v);
                }
            }
        }
        for clique in &handoff.cliques {
            if clique.len() > 64 {
                continue;
            }
            for a_i in 0..clique.len() {
                for b_i in (a_i + 1)..clique.len() {
                    add_lit_edge(clique[a_i], clique[b_i]);
                }
            }
        }
        for &(a, b) in &handoff.implications {
            // a => b is equivalent to conflict(a, !b): lit(a) + lit(b^1) <= 1.
            add_lit_edge(a, b ^ 1);
        }
        for v in g.lit_edges.values_mut() {
            v.sort_unstable();
            v.dedup();
        }
        // A certified product z=x*y needs both upper bounds and the
        // corresponding lower facet. Only then use triangle inequalities.
        let mut products = BTreeMap::new();
        for (i, j, z) in lower {
            if upper.contains(&(z, i)) && upper.contains(&(z, j)) {
                products.insert((i, j), z);
                products.insert((j, i), z);
            }
        }
        // First-level RLT. Multiply a binary packing row by one
        // column, replacing every product by a proven auxiliary.
        if !products.is_empty() {
            for v in g.groups.iter().take(1024) {
                let (tail, terms) = v.split_last().unwrap();
                let rhs = tail.1;
                for &(k, _) in terms.iter().take(8) {
                    let Some(ids) = terms
                        .iter()
                        .map(|&(j, _)| {
                            if j == k {
                                Some(j)
                            } else {
                                products.get(&(j, k)).copied()
                            }
                        })
                        .collect::<Option<Vec<_>>>()
                    else {
                        continue;
                    };
                    let mut coeff: Vec<_> = terms.iter().map(|&(_, w)| w).collect();
                    let pos = terms.iter().position(|e| e.0 == k).unwrap();
                    coeff[pos] = (coeff[pos] - rhs).next_down();
                    g.rows.push(row(ids, coeff, 0., CutType::MIR));
                }
            }
        }
        let mut work = 0;
        'outer: for (&(i, j), &ij) in &products {
            for (&(_, k), &ik) in products.range((i, 0)..=(i, usize::MAX)) {
                work += 1;
                if work > 30000 {
                    break 'outer;
                }
                if j < k
                    && let Some(&jk) = products.get(&(j, k))
                {
                    g.rows.push(row(
                        vec![ij, ik, jk, i],
                        vec![1., 1., -1., -1.],
                        0.,
                        CutType::MIR,
                    ));
                    if i < j {
                        g.rows.push(row(
                            vec![i, j, k, ij, ik, jk],
                            vec![1., 1., 1., -1., -1., -1.],
                            1.,
                            CutType::MIR,
                        ));
                    }
                }
            }
        }
        if super::DIAGNOSTIC {
            g.rows.extend(choice::deferred(
                p,
                csr,
                Instant::now() + Duration::from_millis(10),
            ));
        }
        g
    }
    fn adjacent(&self, i: usize, j: usize) -> bool {
        self.edges
            .get(&i)
            .is_some_and(|v| v.binary_search(&j).is_ok())
    }
    fn lit_adjacent(&self, u: usize, v: usize) -> bool {
        self.lit_edges
            .get(&u)
            .is_some_and(|nbrs| nbrs.binary_search(&v).is_ok())
    }
    /// Convert a literal inequality `sum_{l in lits} coeff[k] * lit(l) <= rhs_lit`
    /// into a variable-space `Cut` (`sum a_j x_j <= rhs`).
    fn lit_cut(lits: &[(usize, f64)], mut rhs: f64, cut_type: CutType) -> Option<Cut> {
        let mut by_col: BTreeMap<usize, f64> = BTreeMap::new();
        for &(lit, w) in lits {
            if w == 0.0 {
                continue;
            }
            let col = lit >> 1;
            if (lit & 1) == 0 {
                *by_col.entry(col).or_insert(0.0) += w;
            } else {
                // w * (1 - x_col) = w - w * x_col
                *by_col.entry(col).or_insert(0.0) -= w;
                rhs -= w;
            }
        }
        let mut indices = Vec::with_capacity(by_col.len());
        let mut coefficients = Vec::with_capacity(by_col.len());
        for (col, coeff) in by_col {
            if coeff.abs() > 1e-12 {
                indices.push(col);
                coefficients.push(coeff);
            }
        }
        if indices.len() < 2 {
            return None;
        }
        Some(row(indices, coefficients, rhs, cut_type))
    }
    pub fn separate(&self, x: &[f64]) -> Vec<Cut> {
        let mut out = vec![];
        let mut emit = |mut c: Cut| {
            if out.len() < 128 && c.is_violated_by(x) {
                c.efficacy = c.normalized_efficacy(x);
                out.push(c);
            }
        };
        for c in &self.rows {
            if c.is_violated_by(x) {
                emit(c.clone())
            }
        }
        // Group disjoint mutually exclusive items. A cover of the group
        // minima is a valid cover on group activations.
        for group in &self.groups {
            let mut blocks: Vec<(Vec<usize>, f64, f64)> = vec![];
            for &(j, w) in &group[..group.len() - 1] {
                if x[j] <= 1e-8 {
                    continue;
                }
                if let Some((v, c, z)) = blocks
                    .iter_mut()
                    .find(|(v, _, _)| v.iter().all(|&i| self.adjacent(i, j)))
                {
                    v.push(j);
                    *c = c.min(w);
                    *z += x[j];
                } else {
                    blocks.push((vec![j], w, x[j]));
                }
            }
            if blocks.iter().all(|b| b.0.len() == 1) {
                continue;
            }
            blocks.sort_by(|a, b| b.2.total_cmp(&a.2));
            let (mut weight, mut ids) = (0f64, vec![]);
            for (k, (v, w, _)) in blocks.into_iter().enumerate() {
                ids.extend(v);
                weight = (weight + w).next_down();
                if weight > group.last().unwrap().1.next_up() {
                    emit(row(
                        ids.clone(),
                        vec![1.; ids.len()],
                        k as f64,
                        CutType::Cover,
                    ));
                    break;
                }
            }
        }
        let mut roots: Vec<_> = self
            .edges
            .keys()
            .copied()
            .filter(|&i| x[i] > 1e-6 && x[i] < 1. - 1e-6)
            .collect();
        roots.sort_by(|&i, &j| x[j].total_cmp(&x[i]));
        let mut work = 0;
        for &r in roots.iter().take(128) {
            let mut clique = vec![r];
            for &j in self.edges[&r].iter().take(512) {
                if x[j] > 1e-6 && clique.iter().all(|&i| self.adjacent(i, j)) {
                    clique.push(j)
                }
            }
            if clique.len() > 2 {
                emit(row(
                    clique.clone(),
                    vec![1.; clique.len()],
                    1.,
                    CutType::Clique,
                ))
            }
            // Two equal-depth endpoints joined by an edge close an odd
            // cycle after removing the common prefix of their BFS paths.
            let mut paths = BTreeMap::from([(r, vec![r])]);
            let mut q = VecDeque::from([r]);
            while let Some(i) = q.pop_front() {
                for &j in &self.edges[&i] {
                    work += 1;
                    if work > 30000 {
                        return out;
                    }
                    if x[j] < 1e-6 {
                        continue;
                    }
                    let a = &paths[&i];
                    if let Some(b) = paths.get(&j) {
                        if i >= j || a.len() != b.len() {
                            continue;
                        }
                        let k = a.iter().zip(b).take_while(|(v, w)| v == w).count();
                        let ids: Vec<_> = a[k - 1..].iter().chain(&b[k..]).copied().collect();
                        if ids.len() >= 5 {
                            emit(row(
                                ids.clone(),
                                vec![1.; ids.len()],
                                (ids.len() / 2) as f64,
                                CutType::Clique,
                            ))
                        }
                    } else if a.len() < 8 {
                        let mut v = a.clone();
                        v.push(j);
                        paths.insert(j, v);
                        q.push_back(j);
                    }
                }
            }
        }
        drop(emit);
        // 2n complemented-literal weighted max-cliques & Hoffman–Padberg
        // weighted shortest-path lifted odd holes.
        if !self.lit_edges.is_empty() && out.len() < 128 {
            let lit_val = |l: usize| -> f64 {
                let v = x[l >> 1].clamp(0.0, 1.0);
                if (l & 1) == 0 { v } else { 1.0 - v }
            };
            let mut lit_roots: Vec<(f64, usize)> = self
                .lit_edges
                .keys()
                .copied()
                .filter_map(|l| {
                    let v = lit_val(l);
                    (v > 1e-4 && v < 1.0 - 1e-4).then_some((v, l))
                })
                .collect();
            lit_roots.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

            // (a) Weighted greedy max-clique over 2n literals (prefers highest value * degree).
            for &(_, r) in lit_roots.iter().take(64) {
                if out.len() >= 128 {
                    break;
                }
                let mut cand: Vec<usize> = self.lit_edges[&r]
                    .iter()
                    .copied()
                    .filter(|&l| lit_val(l) > 1e-6)
                    .take(256)
                    .collect();
                cand.sort_by(|&a, &b| lit_val(b).total_cmp(&lit_val(a)));
                let mut clique = vec![r];
                let mut mass = lit_val(r);
                for l in cand {
                    if clique.iter().all(|&u| self.lit_adjacent(u, l)) {
                        clique.push(l);
                        mass += lit_val(l);
                    }
                }
                if clique.len() >= 3 && mass > 1.0 + 1e-4 {
                    // Lift in zero-mass literals adjacent to the full clique to strengthen the facet.
                    for &l in self.lit_edges[&r].iter().take(128) {
                        if !clique.contains(&l) && clique.iter().all(|&u| self.lit_adjacent(u, l)) {
                            clique.push(l);
                        }
                    }
                    let terms: Vec<(usize, f64)> = clique.into_iter().map(|l| (l, 1.0)).collect();
                    if let Some(mut c) = Self::lit_cut(&terms, 1.0, CutType::Clique) {
                        if out.len() < 128 && c.is_violated_by(x) {
                            c.efficacy = c.normalized_efficacy(x);
                            out.push(c);
                        }
                    }
                }
            }

            // (b) Weighted shortest-path lifted odd holes on bipartite doubled graph.
            //     Edge weight w(u, v) = max(0, 1 - val(u) - val(v)).
            //     A path from (r, even=0) to (r, odd=1) with total weight < 1 is a violated odd cycle!
            let mut oh_work = 0usize;
            for &(_, r) in lit_roots.iter().take(32) {
                if out.len() >= 128 || oh_work > 40_000 {
                    break;
                }
                let mut dist: BTreeMap<(usize, u8), f64> = BTreeMap::new();
                let mut parent: BTreeMap<(usize, u8), (usize, u8)> = BTreeMap::new();
                let mut heap: std::collections::BinaryHeap<
                    std::cmp::Reverse<(u64, usize, u8, u8)>,
                > = std::collections::BinaryHeap::new();
                dist.insert((r, 0), 0.0);
                heap.push(std::cmp::Reverse((0.0_f64.to_bits(), r, 0, 0)));
                let mut found_cycle: Option<Vec<usize>> = None;

                while let Some(std::cmp::Reverse((d_bits, u, par, depth))) = heap.pop() {
                    let d = f64::from_bits(d_bits);
                    if d >= 0.99 || depth >= 9 {
                        break;
                    }
                    if dist.get(&(u, par)).is_some_and(|&best| d > best + 1e-12) {
                        continue;
                    }
                    if u == r && par == 1 {
                        // Reconstruct odd cycle vertices.
                        let mut cyc = Vec::new();
                        let mut cur = (r, 1);
                        let mut valid = true;
                        while let Some(&prev) = parent.get(&cur) {
                            if prev.0 != r {
                                if cyc.contains(&prev.0) {
                                    valid = false;
                                    break;
                                }
                                cyc.push(prev.0);
                            }
                            cur = prev;
                            if cur == (r, 0) {
                                break;
                            }
                        }
                        cyc.push(r);
                        if valid && cyc.len() >= 5 && cyc.len() % 2 == 1 {
                            found_cycle = Some(cyc);
                        }
                        break;
                    }
                    let Some(nbrs) = self.lit_edges.get(&u) else {
                        continue;
                    };
                    let vu = lit_val(u);
                    for &v in nbrs.iter().take(128) {
                        oh_work += 1;
                        if oh_work > 40_000 {
                            break;
                        }
                        if v != r && lit_val(v) <= 1e-4 {
                            continue;
                        }
                        let w = (1.0 - vu - lit_val(v)).max(0.0);
                        let nd = d + w;
                        if nd >= 0.99 {
                            continue;
                        }
                        let npar = par ^ 1;
                        if dist.get(&(v, npar)).is_none_or(|&best| nd < best - 1e-12) {
                            dist.insert((v, npar), nd);
                            parent.insert((v, npar), (u, par));
                            heap.push(std::cmp::Reverse((nd.to_bits(), v, npar, depth + 1)));
                        }
                    }
                }

                if let Some(cyc) = found_cycle {
                    let rhs = (cyc.len() / 2) as f64;
                    let mut terms: Vec<(usize, f64)> = cyc.iter().map(|&l| (l, 1.0)).collect();
                    // Sequential lifting: any external literal adjacent to ALL cycle vertices
                    // (a wheel hub) can be lifted with exact coefficient `rhs = (|C|-1)/2`!
                    if let Some(nbrs) = self.lit_edges.get(&cyc[0]) {
                        let mut lifted = Vec::new();
                        for &cand in nbrs.iter().take(128) {
                            if !cyc.contains(&cand)
                                && !lifted.contains(&cand)
                                && cyc.iter().all(|&u| self.lit_adjacent(u, cand))
                                && lifted.iter().all(|&u| self.lit_adjacent(u, cand))
                            {
                                lifted.push(cand);
                                terms.push((cand, rhs));
                            }
                        }
                    }
                    if let Some(mut c) = Self::lit_cut(&terms, rhs, CutType::Clique) {
                        if out.len() < 128 && c.is_violated_by(x) {
                            c.efficacy = c.normalized_efficacy(x);
                            out.push(c);
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn binary(n: usize, rows: &[Vec<(usize, f64)>], rhs: Vec<f64>) -> LpProblem {
        let mut i = vec![];
        let mut j = vec![];
        let mut v = vec![];
        for (r, a) in rows.iter().enumerate() {
            for &(k, w) in a {
                i.push(r);
                j.push(k);
                v.push(w)
            }
        }
        LpProblem {
            name: "test".into(),
            num_cols: n,
            num_rows: rows.len(),
            a_matrix: xepa_core::CscMatrix::from_coo(&i, &j, &v, rows.len(), n),
            cost: vec![0.; n],
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            row_lower: vec![f64::NEG_INFINITY; rows.len()],
            row_upper: rhs,
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Binary; n],
        }
    }
    fn verify(p: &LpProblem, cuts: &[Cut]) {
        for mask in 0..1usize << p.num_cols {
            let x: Vec<_> = (0..p.num_cols).map(|j| ((mask >> j) & 1) as f64).collect();
            if is_integer_feasible(p, &x) {
                for cut in cuts {
                    assert!(cut.is_satisfied_by(&x), "{x:?} {cut:?}")
                }
            }
        }
    }
    #[test]
    fn packing_triples_lift_zero_mass_columns_and_respect_row_orientation() {
        use std::time::{Duration, Instant};
        let rows = [
            vec![(0, 1.), (1, 1.), (3, 1.)],
            vec![(1, -2.), (2, -2.), (3, -2.)],
            vec![(2, 1.), (0, 1.)],
        ];
        let mut p = binary(4, &rows, vec![1., f64::INFINITY, 1.]);
        p.row_lower[1] = -2.;
        let x = [0.5, 0.5, 0.5, 0.];
        let deadline = Instant::now() + Duration::from_secs(10);
        let build =
            |p: &LpProblem| crate::packing_cliques::PackingRows::build(p, &p.a_matrix.to_csr());
        let graph = build(&p);
        assert!(graph.separate(&x, Instant::now()).is_empty());
        let cuts = graph.separate(&x, deadline);
        assert_eq!(cuts.len(), 1);
        assert_eq!(cuts[0].indices, [0, 1, 2, 3]);
        assert!(cuts[0].efficacy > 0.);
        verify(&p, &cuts);
        p.integrality[2] = Integrality::Continuous;
        assert!(build(&p).separate(&x, deadline).is_empty());
        p.integrality[2] = Integrality::Binary;
        p.col_lower[3] = -1.;
        assert!(build(&p).separate(&x, deadline).is_empty());
        p.col_lower[3] = 0.;
        p.row_upper[0] = 2.;
        assert!(build(&p).separate(&x, deadline).is_empty());
    }

    #[test]
    fn long_packing_rows_do_not_require_expanding_all_pairs() {
        let rows: Vec<_> = (0..3)
            .map(|i| {
                let mut row = vec![(i, 1.), ((i + 1) % 3, 1.)];
                row.extend((0..1000).map(|k| (3 + 1000 * i + k, 1.)));
                row
            })
            .collect();
        let p = binary(3003, &rows, vec![1.; 3]);
        let mut x = vec![0.; 3003];
        x[..3].fill(0.5);
        let cuts = Graph::build(&p, &p.a_matrix.to_csr()).packing.separate(
            &x,
            std::time::Instant::now() + std::time::Duration::from_secs(1),
        );
        assert_eq!(cuts.len(), 1);
        assert_eq!(cuts[0].indices, [0, 1, 2]);
    }
    #[test]
    fn odd_hole_and_clique() {
        for n in [3, 5, 7, 9] {
            let rows: Vec<_> = (0..n).map(|i| vec![(i, 1.), ((i + 1) % n, 1.)]).collect();
            let p = binary(n, &rows, vec![1.; n]);
            let cuts = Graph::build(&p, &p.a_matrix.to_csr()).separate(&vec![0.5; n]);
            assert!(
                cuts.iter()
                    .any(|c| c.indices.len() == n && c.rhs == (n / 2) as f64)
            );
            verify(&p, &cuts);
        }
    }
    #[test]
    fn group_cover_and_lifted_profit() {
        let p = binary(
            4,
            &[
                vec![(0, 1.), (1, 1.)],
                vec![(0, 3.), (1, 3.), (2, 3.), (3, 3.)],
            ],
            vec![1., 8.],
        );
        let cuts = Graph::build(&p, &p.a_matrix.to_csr()).separate(&[0.45, 0.45, 0.8, 0.8]);
        assert!(cuts.iter().any(|c| c.indices.len() == 4 && c.rhs == 2.));
        verify(&p, &cuts);
        let mut lifted = 0;
        for seed in 0..200usize {
            let weights = (0..8)
                .map(|j| (j, ((seed * 13 + seed * j + 3 * j) % 14 + 1) as f64))
                .collect();
            let p = binary(8, &[weights], vec![(10 + seed % 20) as f64]);
            let cuts = CoverCutGenerator::new().separate(&p, &[0.8; 8], &p.a_matrix.to_csr());
            lifted += cuts
                .iter()
                .filter(|c| c.coefficients.iter().any(|&v| v > 1.))
                .count();
            verify(&p, &cuts);
        }
        assert!(lifted > 10);
    }
    #[test]
    fn product_triangles_and_rlt_require_every_link() {
        let mut rows = vec![vec![(0, 1.), (1, 1.), (2, 1.)]];
        let mut rhs = vec![2.];
        for (i, j, z) in [(0, 1, 3), (0, 2, 4), (1, 2, 5)] {
            rows.extend([
                vec![(i, -1.), (z, 1.)],
                vec![(j, -1.), (z, 1.)],
                vec![(i, 1.), (j, 1.), (z, -1.)],
            ]);
            rhs.extend([0., 0., 1.]);
        }
        let p = binary(6, &rows, rhs.clone());
        let g = Graph::build(&p, &p.a_matrix.to_csr());
        assert!(g.rows.iter().any(|c| c.indices.len() == 6));
        assert!(g.rows.iter().any(|c| c.indices.len() == 3));
        verify(&p, &g.rows);
        rhs[1] = 0.001;
        let p = binary(6, &rows, rhs);
        let g = Graph::build(&p, &p.a_matrix.to_csr());
        assert!(!g.rows.iter().any(|c| c.indices.len() == 6));
        verify(&p, &g.rows);
    }
    #[test]
    fn continuous_chords_cover_both_polarities_and_signed_domains() {
        for sign in [1., -1.] {
            for flip in [false, true] {
                // z <= 0.25 + 2*b with z <= 1, or its complement.
                let mut p = binary(
                    2,
                    &[vec![(0, if flip { 2. } else { -2. }), (1, sign)]],
                    vec![if flip { 2.25 } else { 0.25 }],
                );
                p.integrality[1] = Integrality::Continuous;
                p.col_lower[1] = -1.;
                let cuts = Graph::build(&p, &p.a_matrix.to_csr()).separate(&[0.5, sign]);
                assert!(!cuts.is_empty());
                for b in [0., 1.] {
                    let cap = if (b == 1.) ^ flip { 1. } else { 0.25 };
                    for z in [-1., cap] {
                        assert!(cuts.iter().all(|c| c.is_satisfied_by(&[b, sign * z])));
                    }
                }
            }
        }
    }

    #[test]
    fn implied_integer_chord() {
        let p = binary(2, &[vec![(0, -1.), (1, 2.)]], vec![1.]);
        let cuts = Graph::build(&p, &p.a_matrix.to_csr()).separate(&[0., 0.5]);
        assert!(!cuts.is_empty());
        verify(&p, &cuts);
    }
}
