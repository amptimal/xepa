//! Mixed-integer automorphisms. Refinement is a candidate generator only. An
//! involution must preserve the complete weighted row multiset exactly.
//! Every active ordering uses the same global column order, so the
//! lexicographically largest member of each orbit survives all of them.
use super::*;
mod automorphism;
mod orbitope;
use std::collections::{BTreeMap, HashMap};
use xepa_core::sparse::CsrMatrix;
type Row = (u64, u64, Vec<(usize, u64)>);
type Pair = (usize, usize);
#[derive(Default, Clone)]
pub(super) struct Symmetry {
    canonical_zeros: Vec<usize>,
    row_generators: usize,
    order: orbitope::Order,
    swaps: Vec<(Vec<Pair>, bool)>,
    generators: Vec<automorphism::Generator>,
    binary_cols: Vec<bool>,
    limits: HashMap<usize, (f64, f64)>,
}
fn rows(p: &LpProblem, a: &CsrMatrix, perm: &[usize]) -> Vec<Row> {
    let mut out = vec![];
    for i in 0..p.num_rows {
        let (j, v) = a.row_slice(i);
        let mut r: Vec<_> = j
            .iter()
            .zip(v)
            .map(|(&j, c)| (perm[j], c.to_bits()))
            .collect();
        r.sort_unstable();
        out.push((p.row_lower[i].to_bits(), p.row_upper[i].to_bits(), r))
    }
    out.sort_unstable();
    out
}
fn binary(p: &LpProblem, j: usize) -> bool {
    p.integrality[j] != Integrality::Continuous && p.col_lower[j] == 0. && p.col_upper[j] == 1.
}
fn verify(p: &LpProblem, a: &CsrMatrix, reference: &[Row], swap: &[Pair]) -> bool {
    let mut perm: Vec<_> = (0..p.num_cols).collect();
    for &(i, j) in swap {
        if i >= j
            || perm[i] != i
            || perm[j] != j
            || p.col_lower[i].to_bits() != p.col_lower[j].to_bits()
            || p.col_upper[i].to_bits() != p.col_upper[j].to_bits()
            || p.cost[i].to_bits() != p.cost[j].to_bits()
            || p.integrality[i] != p.integrality[j]
        {
            return false;
        }
        perm.swap(i, j);
    }
    rows(p, a, &perm) == reference
}
// Stable color signatures, including individualization of a seed vertex.
// Collisions can miss a generator but cannot bypass exact verification.
fn colors(p: &LpProblem, a: &CsrMatrix, seed: Option<usize>) -> Vec<u64> {
    use std::hash::{Hash, Hasher};
    fn hash(v: impl Hash) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }
    fn refine(js: &[usize], cs: &[f64], v: &[u64]) -> u64 {
        let mut w: Vec<_> = js
            .iter()
            .zip(cs)
            .map(|(&j, c)| (v[j], c.to_bits()))
            .collect();
        w.sort_unstable();
        hash(w)
    }
    let mut v: Vec<_> = (0..p.num_cols)
        .map(|j| {
            hash((
                Some(j) == seed,
                p.cost[j].to_bits(),
                p.col_lower[j].to_bits(),
                p.col_upper[j].to_bits(),
                p.integrality[j] as u8,
            ))
        })
        .collect();
    for _ in 0..3 {
        let r: Vec<_> = (0..p.num_rows)
            .map(|i| {
                let (js, c) = a.row_slice(i);
                hash((
                    p.row_lower[i].to_bits(),
                    p.row_upper[i].to_bits(),
                    refine(js, c, &v),
                ))
            })
            .collect();
        for j in 0..p.num_cols {
            let (is, c) = p.a_matrix.col_slice(j);
            v[j] = hash((v[j], refine(is, c, &r)));
        }
    }
    v
}
fn packing(p: &LpProblem, a: &CsrMatrix, u: usize, v: usize) -> bool {
    p.a_matrix.col_slice(u).0.iter().any(|&i| {
        let (js, cs) = a.row_slice(i);
        p.row_upper[i] == 1.
            && js.contains(&v)
            && js
                .iter()
                .zip(cs)
                .all(|(&j, &c)| p.col_lower[j] >= 0. && c == 1.)
    })
}
impl Symmetry {
    pub(super) fn ordered_members(&self) -> &[bool] {
        &self.order.members
    }
    pub(super) fn ordered(&self, j: usize) -> bool {
        self.order.members.get(j).copied().unwrap_or(false)
    }
    pub fn count(&self) -> usize {
        self.swaps.len() + self.row_generators + self.generators.len()
    }
    pub fn detect(p: &LpProblem, end: Instant) -> Self {
        let mut out = Self::default();
        if p.num_cols > 500_000
            || p.num_rows > 500_000
            || p.a_matrix.values.len() > 5_000_000
            || Instant::now() >= end
        {
            return out;
        }
        let a = p.a_matrix.to_csr();
        // Use one canonical order only. Generic lex leaders need not
        // agree with the rank order selected by the orbitope.
        (out.canonical_zeros, out.row_generators, out.order) = orbitope::fix(p, &a, end);
        if !out.canonical_zeros.is_empty() {
            return out;
        }
        if p.num_cols <= 15_000 && p.num_rows <= 15_000 && p.a_matrix.values.len() <= 80_000 {
            let base = colors(p, &a, None);
            let mut classes = BTreeMap::<u64, Vec<usize>>::new();
            for (j, c) in base.iter().enumerate() {
                if p.integrality[j] != Integrality::Continuous && p.col_lower[j] < p.col_upper[j] {
                    classes.entry(*c).or_default().push(j)
                }
            }
            if !classes.values().all(|v| v.len() < 2) {
                let reference = rows(p, &a, &(0..p.num_cols).collect::<Vec<_>>());
                let mut seen = std::collections::HashSet::new();
                for class in classes.values() {
                    for w in class.windows(2) {
                        if out.swaps.len() >= 256
                            || Instant::now() >= end
                            || xepa_core::execution::cancelled()
                        {
                            break;
                        }
                        let (u, v) = (w[0], w[1]);
                        if seen.contains(&(u, v)) {
                            continue;
                        }
                        let mut pairs = vec![(u, v)];
                        if !verify(p, &a, &reference, &pairs) {
                            let x = colors(p, &a, Some(u));
                            let y = colors(p, &a, Some(v));
                            let mut different = BTreeMap::<(u64, u64), Vec<usize>>::new();
                            for j in 0..p.num_cols {
                                if x[j] != y[j] {
                                    different.entry((x[j], y[j])).or_default().push(j)
                                }
                            }
                            pairs.clear();
                            for (&(l, h), ids) in &different {
                                if l >= h {
                                    continue;
                                }
                                if let Some(other) = different.get(&(h, l)) {
                                    pairs.extend(
                                        ids.iter().zip(other).map(|(&i, &j)| (i.min(j), i.max(j))),
                                    );
                                }
                            }
                            pairs.sort_unstable();
                            if !pairs.contains(&(u, v)) || !verify(p, &a, &reference, &pairs) {
                                continue;
                            }
                        }
                        // The objective and all rows were checked with the full
                        // permutation. Only integer coordinates enter the ordering.
                        pairs.retain(|&(i, _)| p.integrality[i] != Integrality::Continuous);
                        for &(i, j) in &pairs {
                            if !binary(p, i) {
                                for id in [i, j] {
                                    out.limits.insert(
                                        id,
                                        (p.col_lower[id].ceil(), p.col_upper[id].floor()),
                                    );
                                }
                            }
                        }
                        let orbitopal = pairs.len() > 1
                            && pairs
                                .iter()
                                .all(|&(i, j)| binary(p, i) && packing(p, &a, i, j));
                        seen.extend(pairs.iter().copied());
                        out.swaps.push((pairs, orbitopal));
                    }
                }
            }
        }
        // Sovereign Bliss/Saucy individualization-refinement fallback/extension:
        // handles large models (> 15k vars), non-involution cyclic symmetries, and
        // variables untouched by pairwise swaps (filtered to disjoint support so
        // lex orders never conflict).
        if Instant::now() < end && (out.swaps.is_empty() || out.swaps.len() < 4) {
            let mut swap_vars = std::collections::HashSet::new();
            for (pairs, _) in &out.swaps {
                for &(i, j) in pairs {
                    swap_vars.insert(i);
                    swap_vars.insert(j);
                }
            }
            let gens: Vec<_> = automorphism::detect_generators(p, &a, end, 64)
                .into_iter()
                .filter(|g| {
                    g.moves
                        .iter()
                        .all(|&(u, v)| !swap_vars.contains(&u) && !swap_vars.contains(&v))
                })
                .collect();
            if !gens.is_empty() {
                out.binary_cols = (0..p.num_cols).map(|j| binary(p, j)).collect();
                out.generators = gens;
            }
        }
        out
    }
    /// The root path owns these restrictions. All children inherit it.
    pub(super) fn fix_root(&self, b: &mut Vec<(usize, f64, f64)>) {
        b.extend(self.canonical_zeros.iter().map(|&j| (j, 0., 0.)));
    }
    pub fn fix(&self, b: &mut Vec<(usize, f64, f64)>) -> bool {
        if !self.generators.is_empty()
            && !automorphism::dynamic_orbital_fix(&self.generators, &self.binary_cols, b)
        {
            return false;
        }
        if self.swaps.is_empty() {
            return self.order.propagate(b);
        }
        let mut ranges = self.limits.clone();
        let mut fixed = HashMap::new();
        for &(j, l, u) in b.iter() {
            if let Some((a, b)) = ranges.get_mut(&j) {
                *a = a.max(l.ceil());
                *b = b.min(u.floor());
                if *a > *b {
                    return false;
                }
            } else if l > 0. {
                fixed.insert(j, true);
            } else if u < 1. {
                fixed.insert(j, false);
            }
        }
        for _ in 0..self.swaps.len().min(12) {
            let start = b.len();
            for (pairs, packing) in &self.swaps {
                for &(i, j) in pairs {
                    if let Some(&(l, u)) = ranges.get(&i) {
                        let (v, w) = ranges[&j];
                        if u < v {
                            return false;
                        }
                        if l < v {
                            ranges.insert(i, (v, u));
                            b.push((i, v, u));
                        }
                        if w > u {
                            ranges.insert(j, (v, u));
                            b.push((j, v, u));
                        }
                        if l.max(v) == u && v == w.min(u) && u == v {
                            continue;
                        }
                        break;
                    }
                    let (left, right) = (fixed.get(&i).copied(), fixed.get(&j).copied());
                    match (left, right) {
                        (Some(false), Some(true)) => return false,
                        (Some(true), Some(true)) if *packing => return false,
                        (Some(a), Some(c)) if a == c => continue,
                        (Some(false), None) => {
                            b.push((j, 0., 0.));
                            fixed.insert(j, false);
                        }
                        (None, Some(true)) => {
                            if *packing {
                                return false;
                            }
                            b.push((i, 1., 1.));
                            fixed.insert(i, true);
                        }
                        _ if *packing => {
                            // In a packing orbitope the right member
                            // cannot be first in a tied prefix.
                            if right.is_none() {
                                b.push((j, 0., 0.));
                                fixed.insert(j, false);
                            }
                            break;
                        }
                        _ => break,
                    }
                }
            }
            if b.len() == start {
                break;
            }
        }
        true
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> LpProblem {
        LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N z\n L a\n L b\n L c\n L d\nCOLUMNS\n w z 1 a 1\n w c 1\n x z 1 a 1\n x d 1\n y z 2 b 1\n y c 1\n q z 2 b 1\n q d 1\nRHS\n r a 1 b 1\n r c 1 d 1\nBOUNDS\n BV p w\n BV p x\n BV p y\n BV p q\nENDATA\n").unwrap())
    }
    #[test]
    fn ordered_assignment_is_invariant_to_column_names_but_not_cost_edits() {
        let mut p = model();
        p.row_lower[2..].fill(1.);
        let end = Instant::now() + Duration::from_secs(2);
        let s = Symmetry::detect(&p, end);
        let mut fixed = vec![];
        s.fix_root(&mut fixed);
        assert_eq!(fixed, vec![(1, 0., 0.), (2, 0., 0.)]);
        assert_eq!(s.count(), 1);
        let r = MipSolver::with_config(p.clone(), MipConfig::default()).solve_without_presolve();
        assert_eq!(r.status, MipStatus::Optimal);
        assert_eq!(r.solution.unwrap().objective, 3.);
        p.cost[0] = p.cost[0].next_up();
        assert!(Symmetry::detect(&p, end).canonical_zeros.is_empty());
        p.cost[0] = 1.;
        p.row_upper[0] = 2.;
        assert!(Symmetry::detect(&p, end).canonical_zeros.is_empty());
    }

    #[test]
    fn integer_order_survives_continuous_companions() {
        let mut p = model();
        p.integrality = vec![
            Integrality::Integer,
            Integrality::Integer,
            Integrality::Continuous,
            Integrality::Continuous,
        ];
        p.col_upper = vec![5.; 4];
        p.row_upper = vec![5.; 4];
        let end = Instant::now() + Duration::from_secs(1);
        let s = Symmetry::detect(&p, end);
        assert_eq!(s.count(), 1);
        let mut b = vec![(1, 3., 5.)];
        assert!(s.fix(&mut b));
        assert!(b.contains(&(0, 3., 5.)));
        assert!(!s.fix(&mut vec![(0, 0., 2.), (1, 3., 5.)]));
        p.col_upper[3] = 4.;
        assert_eq!(Symmetry::detect(&p, end).count(), 0);
    }
    #[test]
    fn verifies_induced_row_permutations_and_rejects_near_symmetry() {
        let mut p = model();
        let end = Instant::now() + Duration::from_secs(2);
        let s = Symmetry::detect(&p, end);
        assert_eq!(s.swaps, vec![(vec![(0, 1), (2, 3)], true)]);
        let mut b = vec![(0, 0., 0.)];
        assert!(s.fix(&mut b));
        assert!(b.contains(&(3, 0., 0.)));
        assert!(!s.fix(&mut vec![(1, 1., 1.)]));
        p.cost[0] = 1f64.next_up();
        assert!(Symmetry::detect(&p, end).swaps.is_empty());
        p = model();
        p.row_upper[2] = 1f64.next_up();
        assert!(Symmetry::detect(&p, end).swaps.is_empty());
        p = model();
        p.a_matrix.values[0] = 1f64.next_up();
        assert!(Symmetry::detect(&p, end).swaps.is_empty());
        p = model();
        p.integrality[0] = Integrality::Continuous;
        assert!(Symmetry::detect(&p, end).swaps.is_empty());
    }
}
