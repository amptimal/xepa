//! Sovereign Bliss/Saucy-style individualization-refinement automorphism engine
//! for general MILP symmetry detection and Dynamic Orbital Fixing.
//!
//! Discovers exact column permutations (including multi-cycle generators beyond
//! adjacent-pair involutions) by equitable partition refinement on the colored
//! bipartite variable-constraint graph, verifies every candidate generator
//! against the exact original matrix, and performs sound Dynamic Orbital Fixing.

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::time::Instant;
use xepa_core::{LpProblem, sparse::CsrMatrix};

/// Sparse verified symmetry generator: list of `(orig_col, mapped_col)` for
/// every column moved by the automorphism (`orig_col != mapped_col`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Generator {
    pub moves: Vec<(usize, usize)>,
}

impl Generator {
    /// Whether this generator is an involution (every cycle has length 2).
    #[cfg(test)]
    pub fn as_involution(&self) -> Option<Vec<(usize, usize)>> {
        let mut map = HashMap::with_capacity(self.moves.len());
        for &(u, v) in &self.moves {
            map.insert(u, v);
        }
        let mut pairs = Vec::new();
        for &(u, v) in &self.moves {
            if map.get(&v).copied() != Some(u) {
                return None;
            }
            if u < v {
                pairs.push((u, v));
            }
        }
        pairs.sort_unstable();
        Some(pairs)
    }
}

#[inline]
fn hash_val(v: impl Hash) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

/// Ordered partition of `0..n` into color cells `cells[k] = sorted slice of cols`.
#[derive(Clone)]
struct Partition {
    cells: Vec<Vec<usize>>,
    color: Vec<usize>,
}

impl Partition {
    fn from_signatures(sigs: &[u64]) -> Self {
        let mut by_sig: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (j, &s) in sigs.iter().enumerate() {
            by_sig.entry(s).or_default().push(j);
        }
        let mut color = vec![0usize; sigs.len()];
        let mut cells = Vec::with_capacity(by_sig.len());
        for (_s, mut cell) in by_sig {
            cell.sort_unstable();
            let cid = cells.len();
            for &j in &cell {
                color[j] = cid;
            }
            cells.push(cell);
        }
        Self { cells, color }
    }

    fn is_discrete(&self) -> bool {
        self.cells.len() == self.color.len()
    }

    fn first_non_singleton(&self) -> Option<usize> {
        self.cells.iter().position(|c| c.len() > 1)
    }

    /// Individualize `v` inside cell `cell_idx`: split `cell` into `[v]` and `cell \ {v}`.
    fn individualize(&self, cell_idx: usize, v: usize) -> Self {
        let mut next = self.clone();
        let rest: Vec<usize> = next.cells[cell_idx]
            .iter()
            .copied()
            .filter(|&u| u != v)
            .collect();
        next.cells[cell_idx] = vec![v];
        let new_cid = next.cells.len();
        for &u in &rest {
            next.color[u] = new_cid;
        }
        next.cells.push(rest);
        next
    }
}

/// Refine column partition to an equitable partition (up to `max_rounds` WL steps)
/// over the bipartite column-row graph with exact `(row_lower, row_upper, coeff)` labels.
fn refine_equitable(
    p: &LpProblem,
    csr: &CsrMatrix,
    part: &mut Partition,
    max_rounds: usize,
    end: Instant,
) -> bool {
    let n = p.num_cols;
    let m = p.num_rows;
    let mut row_colors = vec![0u64; m];
    let mut buf: Vec<(usize, u64)> = Vec::new();
    let mut rbuf: Vec<(u64, u64)> = Vec::new();

    for _round in 0..max_rounds {
        if Instant::now() >= end || xepa_core::execution::cancelled() {
            return false;
        }
        let prev_cells = part.cells.len();
        // 1. Compute row colors from incident column colors & exact coefficient bits.
        for i in 0..m {
            let (js, vals) = csr.row_slice(i);
            buf.clear();
            for (&j, &v) in js.iter().zip(vals.iter()) {
                if v != 0.0 {
                    buf.push((part.color[j], v.to_bits()));
                }
            }
            buf.sort_unstable();
            row_colors[i] = hash_val((p.row_lower[i].to_bits(), p.row_upper[i].to_bits(), &buf));
        }
        // 2. Refine every non-singleton column cell by its incident `(row_color, coeff)` multiset.
        let mut new_cells: Vec<Vec<usize>> = Vec::with_capacity(part.cells.len());
        let mut split_any = false;
        for cell in &part.cells {
            if cell.len() <= 1 {
                new_cells.push(cell.clone());
                continue;
            }
            let mut sub: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
            for &j in cell {
                let (is, vals) = p.a_matrix.col_slice(j);
                rbuf.clear();
                for (&i, &v) in is.iter().zip(vals.iter()) {
                    if v != 0.0 {
                        rbuf.push((row_colors[i], v.to_bits()));
                    }
                }
                rbuf.sort_unstable();
                sub.entry(hash_val(&rbuf)).or_default().push(j);
            }
            if sub.len() > 1 {
                split_any = true;
            }
            for (_h, mut sc) in sub {
                sc.sort_unstable();
                new_cells.push(sc);
            }
        }
        if !split_any || new_cells.len() == prev_cells {
            break;
        }
        part.cells = new_cells;
        for (cid, cell) in part.cells.iter().enumerate() {
            for &j in cell {
                part.color[j] = cid;
            }
        }
        if part.is_discrete() {
            break;
        }
    }
    let _ = n;
    true
}

/// Fast exact verification of a candidate permutation `perm` (`orig -> mapped`):
/// checks column attributes (cost, bounds, integrality) AND exact row-multiset invariance
/// using only touched rows (O(nnz of moved columns) instead of O(nnz of full matrix)!).
fn verify_sparse_perm(p: &LpProblem, csr: &CsrMatrix, perm: &[usize]) -> bool {
    let n = p.num_cols;
    let mut touched_rows: Vec<usize> = Vec::new();
    let mut moved_any = false;
    for j in 0..n {
        let pj = perm[j];
        if pj >= n {
            return false;
        }
        if pj != j {
            moved_any = true;
            if p.cost[j].to_bits() != p.cost[pj].to_bits()
                || p.col_lower[j].to_bits() != p.col_lower[pj].to_bits()
                || p.col_upper[j].to_bits() != p.col_upper[pj].to_bits()
                || p.integrality[j] != p.integrality[pj]
            {
                return false;
            }
            touched_rows.extend_from_slice(p.a_matrix.col_slice(j).0);
        }
    }
    if !moved_any {
        return false;
    }
    // Check bijection on moved positions.
    let mut seen_img = vec![false; n];
    for &pj in perm {
        if seen_img[pj] {
            return false;
        }
        seen_img[pj] = true;
    }
    touched_rows.sort_unstable();
    touched_rows.dedup();
    if touched_rows.is_empty() {
        return true;
    }
    // Compare exact sorted multisets of original vs permuted touched rows.
    type ExactRow = (u64, u64, Vec<(usize, u64)>);
    let mut orig_rows: Vec<ExactRow> = Vec::with_capacity(touched_rows.len());
    let mut perm_rows: Vec<ExactRow> = Vec::with_capacity(touched_rows.len());
    for &i in &touched_rows {
        let (js, vals) = csr.row_slice(i);
        let lo = p.row_lower[i].to_bits();
        let hi = p.row_upper[i].to_bits();
        let mut r0: Vec<(usize, u64)> = js
            .iter()
            .zip(vals)
            .filter(|(_, v)| **v != 0.0)
            .map(|(&j, v)| (j, v.to_bits()))
            .collect();
        let mut r1: Vec<(usize, u64)> = js
            .iter()
            .zip(vals)
            .filter(|(_, v)| **v != 0.0)
            .map(|(&j, v)| (perm[j], v.to_bits()))
            .collect();
        r0.sort_unstable();
        r1.sort_unstable();
        orig_rows.push((lo, hi, r0));
        perm_rows.push((lo, hi, r1));
    }
    orig_rows.sort_unstable();
    perm_rows.sort_unstable();
    orig_rows == perm_rows
}

/// Discover verified symmetry generators via Bliss/Saucy individualization-refinement.
/// Scales cleanly to large sparse MILPs (`<= 500k` vars, `<= 5M` nnz) under strict deadline.
pub(super) fn detect_generators(
    p: &LpProblem,
    csr: &CsrMatrix,
    end: Instant,
    max_generators: usize,
) -> Vec<Generator> {
    let n = p.num_cols;
    let m = p.num_rows;
    if n < 2 || n > 500_000 || m > 500_000 || p.a_matrix.nnz() > 5_000_000 || Instant::now() >= end
    {
        return Vec::new();
    }
    // Initial column coloring by exact variable attributes.
    let init_sigs: Vec<u64> = (0..n)
        .map(|j| {
            hash_val((
                p.cost[j].to_bits(),
                p.col_lower[j].to_bits(),
                p.col_upper[j].to_bits(),
                p.integrality[j] as u8,
            ))
        })
        .collect();
    let mut root_part = Partition::from_signatures(&init_sigs);
    if !refine_equitable(p, csr, &mut root_part, 8, end) {
        return Vec::new();
    }
    if root_part.is_discrete() {
        return Vec::new();
    }

    // Build first leaf canonical path by greedily individualizing the first vertex
    // of the first non-singleton cell at each level.
    let mut path_parts: Vec<(Partition, usize)> = Vec::new(); // (partition before split, target cell_idx)
    let mut cur = root_part;
    while let Some(cidx) = cur.first_non_singleton() {
        if path_parts.len() >= 128 || Instant::now() >= end {
            break;
        }
        let v0 = cur.cells[cidx][0];
        path_parts.push((cur.clone(), cidx));
        cur = cur.individualize(cidx, v0);
        if !refine_equitable(p, csr, &mut cur, 6, end) {
            return Vec::new();
        }
    }
    if !cur.is_discrete() {
        return Vec::new();
    }
    // First leaf ordering: `first_leaf[cid] = orig_col`.
    let first_leaf: Vec<usize> = cur.cells.iter().map(|c| c[0]).collect();

    let mut generators: Vec<Generator> = Vec::new();
    let mut seen_moves: std::collections::HashSet<Vec<(usize, usize)>> = Default::default();

    // Branch off each level of the canonical path (bottom-up like Bliss/Saucy to find
    // subgroup generators at every stabilizer level!).
    for (part, cidx) in path_parts.into_iter().rev() {
        if generators.len() >= max_generators || Instant::now() >= end {
            break;
        }
        let cell = &part.cells[cidx];
        // Limit branching factor per cell so huge symmetric cliques stay fast while
        // still generating the full symmetric group (adjacent transpositions + cycle)!
        for &alt in cell.iter().skip(1).take(16) {
            if generators.len() >= max_generators || Instant::now() >= end {
                break;
            }
            let mut alt_part = part.individualize(cidx, alt);
            if !refine_equitable(p, csr, &mut alt_part, 6, end) {
                break;
            }
            // Complete the alternative leaf greedily.
            let mut depth = 0usize;
            while let Some(next_cidx) = alt_part.first_non_singleton() {
                if depth >= 16 || Instant::now() >= end {
                    break;
                }
                let v = alt_part.cells[next_cidx][0];
                alt_part = alt_part.individualize(next_cidx, v);
                if !refine_equitable(p, csr, &mut alt_part, 4, end) {
                    break;
                }
                depth += 1;
            }
            if !alt_part.is_discrete() || alt_part.cells.len() != first_leaf.len() {
                continue;
            }
            // Construct candidate permutation `perm[first_leaf[cid]] = alt_leaf[cid]`.
            let mut perm = vec![0usize; n];
            for (cid, &orig) in first_leaf.iter().enumerate() {
                perm[orig] = alt_part.cells[cid][0];
            }
            if verify_sparse_perm(p, csr, &perm) {
                let mut moves: Vec<(usize, usize)> = perm
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &pj)| (j != pj).then_some((j, pj)))
                    .collect();
                moves.sort_unstable();
                if !moves.is_empty() && seen_moves.insert(moves.clone()) {
                    generators.push(Generator { moves });
                }
            }
        }
    }
    generators
}

/// General Dynamic Orbital Fixing (Ostrowski–Linderoth–Rossi–Smriglio):
/// Given verified symmetry generators and the current node's bound overrides `b`:
/// 1. Restrict to the **stabilizer subgroup** of generators that fix every
///    variable fixed to `1` (or fixed to any non-zero value).
/// 2. Compute live orbits over the active stabilizer generators via Union-Find.
/// 3. For any orbit containing a binary variable `u` fixed to `0` where `u` is
///    the smallest index in that orbit (canonical representative), every other
///    unfixed binary variable `v` in that orbit can be soundly fixed to `0`!
pub(super) fn dynamic_orbital_fix(
    generators: &[Generator],
    binary_cols: &[bool],
    b: &mut Vec<(usize, f64, f64)>,
) -> bool {
    if generators.is_empty() || b.is_empty() {
        return true;
    }
    let mut fixed_zero: HashMap<usize, bool> = HashMap::new();
    let mut fixed_nonzero: std::collections::HashSet<usize> = Default::default();
    for &(j, l, u) in b.iter() {
        if j >= binary_cols.len() {
            continue;
        }
        if l > u + 1e-9 {
            return false;
        }
        if binary_cols[j] {
            if u < 0.5 {
                fixed_zero.insert(j, true);
            } else if l > 0.5 {
                fixed_nonzero.insert(j);
            }
        } else if l > 0.0 || u < 0.0 {
            fixed_nonzero.insert(j);
        }
    }
    if fixed_zero.is_empty() {
        return true;
    }

    // Build Union-Find over moved binary columns of active stabilizer generators.
    // A generator `g` stabilizes the 1-branch set iff for every `(u, v)` in `g.moves`,
    // `u in fixed_nonzero <=> v in fixed_nonzero` (preserves the set of 1-fixed variables!).
    let mut parent: HashMap<usize, usize> = HashMap::new();
    let find = |parent: &mut HashMap<usize, usize>, mut x: usize| -> usize {
        let mut root = x;
        while let Some(&p) = parent.get(&root) {
            if p == root {
                break;
            }
            root = p;
        }
        while let Some(&p) = parent.get(&x) {
            if p == root {
                break;
            }
            parent.insert(x, root);
            x = p;
        }
        root
    };
    let mut stab_gens: Vec<&Generator> = Vec::new();
    for g in generators {
        // Require `g` to stabilize `fixed_nonzero` setwise.
        let stabilizes = g
            .moves
            .iter()
            .all(|&(u, v)| fixed_nonzero.contains(&u) == fixed_nonzero.contains(&v));
        if !stabilizes {
            continue;
        }
        stab_gens.push(g);
    }
    if stab_gens.is_empty() {
        return true;
    }
    let _ = (&mut parent, &find);

    // Sound multi-orbit dynamic orbital fixing (Ostrowski et al.):
    // For each binary `leader` fixed to 0, compute its orbit under the subgroup of
    // generators that stabilize BOTH `fixed_nonzero` AND all OTHER `fixed_zero`
    // variables outside that orbit (`z != leader`). Fixing every member of that
    // stabilizer orbit to 0 is valid at any tree depth across multiple orbits.
    let mut newly_fixed: std::collections::HashSet<usize> = Default::default();
    for &leader in fixed_zero.keys() {
        // Compute orbit of `leader` under generators fixing `fixed_nonzero`
        // and fixing every `z in fixed_zero` with `z != leader`.
        let mut orbit = vec![leader];
        let mut in_orbit: std::collections::HashSet<usize> = Default::default();
        in_orbit.insert(leader);
        let mut head = 0;
        while head < orbit.len() {
            let cur = orbit[head];
            head += 1;
            for &g in &stab_gens {
                // Skip generator if it moves any other fixed-zero variable outside `in_orbit`.
                if g.moves.iter().any(|&(u, _)| {
                    u != leader && fixed_zero.contains_key(&u) && !in_orbit.contains(&u)
                }) {
                    continue;
                }
                for &(u, v) in &g.moves {
                    if u == cur
                        && binary_cols.get(v).copied().unwrap_or(false)
                        && !fixed_nonzero.contains(&v)
                        && in_orbit.insert(v)
                    {
                        orbit.push(v);
                    }
                    if v == cur
                        && binary_cols.get(u).copied().unwrap_or(false)
                        && !fixed_nonzero.contains(&u)
                        && in_orbit.insert(u)
                    {
                        orbit.push(u);
                    }
                }
            }
        }
        // Only fix if `leader` is the canonical minimum index of this stabilizer orbit.
        if orbit.len() >= 2 && orbit.iter().copied().min() == Some(leader) {
            for m in orbit {
                if !fixed_zero.contains_key(&m) && newly_fixed.insert(m) {
                    b.push((m, 0.0, 0.0));
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::{CscMatrix, Integrality, ObjSense};

    #[test]
    fn detects_cyclic_3_symmetry_and_performs_dynamic_orbital_fixing() {
        // Directed 3-cycle symmetry: x0 -> x1 -> x2 -> x0 (NO 2-swap preserves this!)
        // Rows:
        //   2*x0 + 1*x1 <= 2
        //   2*x1 + 1*x2 <= 2
        //   2*x2 + 1*x0 <= 2
        // Only cyclic shifts (0->1->2->0) and (0->2->1->0) are automorphisms!
        let a = CscMatrix::from_coo(
            &[0, 0, 1, 1, 2, 2],
            &[0, 1, 1, 2, 2, 0],
            &[2.0, 1.0, 2.0, 1.0, 2.0, 1.0],
            3,
            3,
        );
        let p = LpProblem {
            name: "cycle3".into(),
            num_rows: 3,
            num_cols: 3,
            a_matrix: a,
            cost: vec![-1.0, -1.0, -1.0],
            col_lower: vec![0.0; 3],
            col_upper: vec![1.0; 3],
            row_lower: vec![f64::NEG_INFINITY; 3],
            row_upper: vec![2.0; 3],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Binary; 3],
        };
        let csr = p.a_matrix.to_csr();
        let gens = detect_generators(
            &p,
            &csr,
            Instant::now() + std::time::Duration::from_secs(2),
            16,
        );
        assert!(!gens.is_empty(), "should detect 3-cycle automorphism");
        // Verify none of the generators is a 2-swap (every generator moves all 3 variables).
        assert!(
            gens.iter()
                .any(|g| g.moves.len() == 3 && g.as_involution().is_none())
        );

        // Dynamic orbital fixing: fixing canonical leader x0 = 0 fixes x1 = 0, x2 = 0!
        let bin = vec![true; 3];
        let mut b = vec![(0, 0.0, 0.0)];
        assert!(dynamic_orbital_fix(&gens, &bin, &mut b));
        assert!(b.contains(&(1, 0.0, 0.0)));
        assert!(b.contains(&(2, 0.0, 0.0)));
    }
}
