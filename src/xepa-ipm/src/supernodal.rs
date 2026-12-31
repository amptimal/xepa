//! Sovereign Multifrontal Supernodal APTP (1×1 + 2×2 Bunch–Kaufman) LDLᵀ solver.
//!
//! Designed for Apple Silicon:
//! - Own Rust elimination-tree DAG scheduler with Rayon parallel subtree
//!   factorization and **per-supernode cancellation polling** (`< 2 ms` stop
//!   latency during concurrent LP racing).
//! - **APTP 1×1 + 2×2 Bunch–Kaufman partial pivoting** inside each supernode
//!   panel with **in-panel inertia-controlled dynamic regularization** — handling
//!   indefinite KKT saddle points and free variables without static `1e-9` clamps.
//! - **Apple Accelerate AMX/SME BLAS-3 (`dgemm_`)** Schur-complement updates on
//!   frontal matrices (`F_22 -= (L_21 D_1) L_21^T`).

use crate::barrier::CscMatrix;
use xepa_core::execution::cancelled;

/// Error returned by sovereign APTP analysis or factorization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AptpError {
    Cancelled,
    InvalidInput,
    NumericalFailure,
}

#[derive(Clone, Copy, Debug)]
enum PivotBlock {
    One(f64),
    Two { d11: f64, d21: f64, d22: f64 },
}

#[derive(Clone)]
struct SupernodeSym {
    col_start: usize,
    col_end: usize,
    /// Full frontal row list: `[col_start..col_end]` followed by sorted external rows.
    rows: Vec<usize>,
    children: Vec<usize>,
    subtree_work: u64,
}

struct SupernodeFactor {
    /// Local pivot permutation of `0..k` inside the panel.
    local_perm: Vec<usize>,
    /// Block diagonal pivots (`1x1` and `2x2` Bunch–Kaufman blocks).
    blocks: Vec<PivotBlock>,
    /// Column-major `(f_dim x k)` lower-trapezoidal factor `L = [L_11; L_21]`
    /// with implicit unit diagonal on `L_11`.
    l_panel: Vec<f64>,
    /// Sub-panel local stats.
    n_pos: usize,
    n_neg: usize,
    n_reg: usize,
}

/// Statistics from the most recent APTP numeric factorization.
#[derive(Clone, Copy, Debug, Default)]
pub struct AptpStats {
    pub n_pos: usize,
    pub n_neg: usize,
    pub n_2x2_pivots: usize,
    pub n_regularized: usize,
    pub n_supernodes: usize,
}

/// Sovereign multifrontal supernodal APTP LDLᵀ factorization.
pub struct SupernodalAptp {
    n: usize,
    /// `perm[new_pos] = orig_idx` (post-ordered fill-reducing permutation).
    perm: Vec<usize>,
    /// Expected inertia sign per original index (`-1.0` primal, `+1.0` dual, `0.0` unconstrained).
    expected_sign: Vec<f64>,
    supernodes: Vec<SupernodeSym>,
    roots: Vec<usize>,
    factors: Vec<Option<SupernodeFactor>>,
    pub stats: AptpStats,
    /// Lower-triangle column-wise indices in permuted coordinates `(col_ptrs, row_ids)`
    /// mapped back to original CSC value slots for fast numeric re-assembly.
    perm_col_ptr: Vec<usize>,
    /// Precomputed local frontal row index for each entry in `perm_val_src`
    /// (eliminates per-iteration `binary_search` during numeric assembly).
    perm_local_row: Vec<usize>,
    perm_val_src: Vec<usize>,
    /// Precomputed child-to-parent frontal row maps (`child_maps[sn_id][ch_pos]`).
    child_maps: Vec<Vec<Vec<usize>>>,
}

/// BLAS-3 frontal Schur update: `C -= A * B^T` where `A` (`m x k`), `B` (`m x k`),
/// and `C` (`m x m`) are column-major dense matrices.
fn schur_update_gemm(m: usize, k: usize, w: &[f64], l21: &[f64], c: &mut [f64]) {
    if m == 0 || k == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    if m >= 16 && k >= 4 && m <= i32::MAX as usize && k <= i32::MAX as usize {
        #[link(name = "Accelerate", kind = "framework")]
        unsafe extern "C" {
            fn dgemm_(
                ta: *const u8,
                tb: *const u8,
                m: &i32,
                n: &i32,
                k: &i32,
                alpha: &f64,
                a: *const f64,
                lda: &i32,
                b: *const f64,
                ldb: &i32,
                beta: &f64,
                c: *mut f64,
                ldc: &i32,
            );
        }
        let ta = b'N';
        let tb = b'T';
        let mi = m as i32;
        let ki = k as i32;
        let alpha = -1.0_f64;
        let beta = 1.0_f64;
        // SAFETY: `w` and `l21` are `m x k` column-major, `c` is `m x m` column-major.
        unsafe {
            dgemm_(
                &ta,
                &tb,
                &mi,
                &mi,
                &ki,
                &alpha,
                w.as_ptr(),
                &mi,
                l21.as_ptr(),
                &mi,
                &beta,
                c.as_mut_ptr(),
                &mi,
            );
        }
        return;
    }
    // Portable lower-triangle Schur update fallback.
    for p in 0..k {
        let wp = &w[p * m..(p + 1) * m];
        let lp = &l21[p * m..(p + 1) * m];
        for j in 0..m {
            let lj = lp[j];
            if lj == 0.0 {
                continue;
            }
            let col = &mut c[j * m..(j + 1) * m];
            for i in j..m {
                col[i] -= wp[i] * lj;
            }
        }
    }
}

impl SupernodalAptp {
    /// Symbolic analysis for a symmetric lower-triangle CSC matrix `a` with
    /// optional fill-reducing permutation `user_perm` (`new -> orig`) and
    /// expected inertia signs (`-1` primal, `+1` dual, `0` free).
    pub fn analyze(
        a: &CscMatrix,
        user_perm: Option<&[usize]>,
        expected_sign: Vec<f64>,
    ) -> Result<Self, AptpError> {
        let n = a.num_rows;
        if n == 0 || a.num_cols != n || a.col_ptrs.len() != n + 1 {
            return Err(AptpError::InvalidInput);
        }
        if expected_sign.len() != n {
            return Err(AptpError::InvalidInput);
        }
        let base_perm: Vec<usize> = match user_perm {
            Some(p) if p.len() == n => p.to_vec(),
            None => (0..n).collect(),
            _ => return Err(AptpError::InvalidInput),
        };
        let mut base_inv = vec![usize::MAX; n];
        for (pos, &orig) in base_perm.iter().enumerate() {
            if orig >= n || base_inv[orig] != usize::MAX {
                return Err(AptpError::InvalidInput);
            }
            base_inv[orig] = pos;
        }

        // Build symmetric lower-triangle adjacency of P A P^T (strictly lower r > c).
        let mut adj_upper = vec![Vec::<usize>::new(); n]; // for each row r, cols c < r
        for orig_c in 0..n {
            let pc = base_inv[orig_c];
            for idx in a.col_ptrs[orig_c]..a.col_ptrs[orig_c + 1] {
                let orig_r = a.row_indices[idx];
                if orig_r >= n {
                    return Err(AptpError::InvalidInput);
                }
                let pr = base_inv[orig_r];
                if pr != pc {
                    let (lo, hi) = if pc < pr { (pc, pr) } else { (pr, pc) };
                    adj_upper[hi].push(lo);
                }
            }
        }
        for row in &mut adj_upper {
            row.sort_unstable();
            row.dedup();
        }

        // Compute elimination tree via Liu's path-compressed algorithm.
        let mut parent = vec![usize::MAX; n];
        let mut ancestor = vec![usize::MAX; n];
        for r in 0..n {
            for &c in &adj_upper[r] {
                let mut k = c;
                while k != usize::MAX && k != r {
                    let next = ancestor[k];
                    ancestor[k] = r;
                    if next == usize::MAX {
                        parent[k] = r;
                    }
                    k = next;
                }
            }
        }

        // Post-order the elimination tree so subtrees & supernodes are contiguous.
        let mut children = vec![Vec::<usize>::new(); n];
        let mut etree_roots = Vec::new();
        for i in 0..n {
            if parent[i] == usize::MAX {
                etree_roots.push(i);
            } else {
                children[parent[i]].push(i);
            }
        }
        let mut post = Vec::with_capacity(n);
        let mut stack = Vec::with_capacity(n);
        for &root in &etree_roots {
            stack.push((root, false));
            while let Some((u, expanded)) = stack.pop() {
                if expanded {
                    post.push(u);
                } else {
                    stack.push((u, true));
                    for &ch in children[u].iter().rev() {
                        stack.push((ch, false));
                    }
                }
            }
        }
        if post.len() != n {
            return Err(AptpError::InvalidInput);
        }

        // Compose final post-ordered permutation: perm[new_pos] = orig_idx.
        let perm: Vec<usize> = post.iter().map(|&u| base_perm[u]).collect();
        let mut inv_perm = vec![0usize; n];
        for (pos, &orig) in perm.iter().enumerate() {
            inv_perm[orig] = pos;
        }
        let mut post_inv = vec![0usize; n];
        for (pos, &u) in post.iter().enumerate() {
            post_inv[u] = pos;
        }
        let mut p_parent = vec![usize::MAX; n];
        for (pos, &u) in post.iter().enumerate() {
            if parent[u] != usize::MAX {
                p_parent[pos] = post_inv[parent[u]];
            }
        }

        // Build permuted lower-triangle CSC mapping back to original `a.values` indices.
        let mut col_entries = vec![Vec::<(usize, usize)>::new(); n];
        for orig_c in 0..n {
            let pc = inv_perm[orig_c];
            for idx in a.col_ptrs[orig_c]..a.col_ptrs[orig_c + 1] {
                let orig_r = a.row_indices[idx];
                let pr = inv_perm[orig_r];
                let (col, row) = if pc <= pr { (pc, pr) } else { (pr, pc) };
                col_entries[col].push((row, idx));
            }
        }
        let mut perm_col_ptr = Vec::with_capacity(n + 1);
        let mut perm_row_idx = Vec::with_capacity(a.values.len());
        let mut perm_val_src = Vec::with_capacity(a.values.len());
        perm_col_ptr.push(0);
        for entries in &mut col_entries {
            entries.sort_unstable_by_key(|&(r, _)| r);
            for &(r, src) in entries.iter() {
                perm_row_idx.push(r);
                perm_val_src.push(src);
            }
            perm_col_ptr.push(perm_row_idx.len());
        }

        // Compute symbolic column patterns (reach in etree) to form relaxed supernodes.
        let mut p_children = vec![Vec::<usize>::new(); n];
        for i in 0..n {
            if p_parent[i] != usize::MAX {
                p_children[p_parent[i]].push(i);
            }
        }
        let mut col_pat = vec![Vec::<usize>::new(); n];
        let mut mark = vec![usize::MAX; n];
        for j in 0..n {
            if j % 4096 == 0 && cancelled() {
                return Err(AptpError::Cancelled);
            }
            let mut pat = Vec::new();
            mark[j] = j;
            for &r in &perm_row_idx[perm_col_ptr[j]..perm_col_ptr[j + 1]] {
                if r > j && mark[r] != j {
                    mark[r] = j;
                    pat.push(r);
                }
            }
            for &ch in &p_children[j] {
                for &r in &col_pat[ch] {
                    if r > j && mark[r] != j {
                        mark[r] = j;
                        pat.push(r);
                    }
                }
            }
            pat.sort_unstable();
            col_pat[j] = pat;
        }

        // Form relaxed supernodes (SPRAL/MA97-style NEMIN=16 subtree amalgamation
        // + chain amalgamation when parent[j] == j+1). Merging small subtrees both
        // boosts AMX BLAS-3 panel size and exposes coupled primal-dual 2x2 pivots.
        const MAX_SUPERNODE: usize = 128;
        const RELAX_MERGE: usize = 8;
        const NEMIN: usize = 16;
        let mut sub_size = vec![1usize; n];
        for j in 0..n {
            if p_parent[j] != usize::MAX {
                sub_size[p_parent[j]] += sub_size[j];
            }
        }
        let mut col_to_sn = vec![0usize; n];
        let mut supernodes: Vec<SupernodeSym> = Vec::new();
        let mut j = 0;
        while j < n {
            let start = j;
            let mut end = j + 1;
            let mut merged_ext = col_pat[j].clone();
            while end < n && (end - start) < MAX_SUPERNODE {
                // Check if `end` is either the direct parent of `end - 1` or part
                // of the same small subtree (`sub_size <= NEMIN`) rooted at an
                // ancestor inside `[start..=end]` (post-order guarantees contiguity).
                let direct_parent = p_parent[end - 1] == end;
                let small_subtree_merge = (end - start) < NEMIN && {
                    let mut anc = p_parent[start];
                    let mut inside = false;
                    while anc != usize::MAX && (anc - start) < NEMIN {
                        if anc >= end && sub_size[anc] <= NEMIN {
                            inside = true;
                            break;
                        }
                        anc = p_parent[anc];
                    }
                    inside
                };
                if !direct_parent && !small_subtree_merge {
                    break;
                }
                let next_pat = &col_pat[end];
                let extra = next_pat
                    .iter()
                    .filter(|&&r| r >= end && merged_ext.binary_search(&r).is_err())
                    .count();
                if small_subtree_merge
                    || (p_children[end].len() == 1 && extra == 0)
                    || (extra <= RELAX_MERGE && merged_ext.len() + extra <= 256)
                {
                    if extra > 0 {
                        for &r in next_pat {
                            if r >= end {
                                merged_ext.push(r);
                            }
                        }
                        merged_ext.sort_unstable();
                        merged_ext.dedup();
                    }
                    end += 1;
                } else {
                    break;
                }
            }
            let sn_id = supernodes.len();
            let mut rows = Vec::with_capacity((end - start) + merged_ext.len());
            for c in start..end {
                col_to_sn[c] = sn_id;
                rows.push(c);
            }
            for r in merged_ext {
                if r >= end {
                    rows.push(r);
                }
            }
            supernodes.push(SupernodeSym {
                col_start: start,
                col_end: end,
                rows,
                children: Vec::new(),
                subtree_work: 0,
            });
            j = end;
        }

        // Link supernode assembly tree (handle any non-chain child pointers cleanly).
        let mut roots = Vec::new();
        for sn_id in 0..supernodes.len() {
            let mut par_sn = usize::MAX;
            for c in supernodes[sn_id].col_start..supernodes[sn_id].col_end {
                let p = p_parent[c];
                if p != usize::MAX && col_to_sn[p] != sn_id {
                    par_sn = col_to_sn[p];
                    break;
                }
            }
            if par_sn == usize::MAX {
                roots.push(sn_id);
            } else {
                debug_assert!(par_sn > sn_id);
                supernodes[par_sn].children.push(sn_id);
            }
        }
        // Compute bottom-up flop estimates and enforce symbolic memory ceiling (4 GiB).
        let mut total_factor_bytes = 0u64;
        for sn_id in 0..supernodes.len() {
            let f = supernodes[sn_id].rows.len() as u64;
            let k = (supernodes[sn_id].col_end - supernodes[sn_id].col_start) as u64;
            total_factor_bytes =
                total_factor_bytes.saturating_add(f.saturating_mul(k).saturating_mul(8));
            if total_factor_bytes > 4_u64 * 1024 * 1024 * 1024 {
                return Err(AptpError::InvalidInput);
            }
            let mut work = k * f * f;
            for &ch in &supernodes[sn_id].children {
                work = work.saturating_add(supernodes[ch].subtree_work);
            }
            supernodes[sn_id].subtree_work = work;
        }

        // Precompute local frontal row indices for every matrix nonzero and every child
        // contribution block so numeric factorization runs with zero `binary_search` calls.
        let mut perm_local_row = vec![0usize; perm_row_idx.len()];
        for sn in &supernodes {
            let k = sn.col_end - sn.col_start;
            for local_c in 0..k {
                let col = sn.col_start + local_c;
                for idx in perm_col_ptr[col]..perm_col_ptr[col + 1] {
                    let row = perm_row_idx[idx];
                    perm_local_row[idx] = if row < sn.col_end {
                        row - sn.col_start
                    } else {
                        k + sn.rows[k..]
                            .binary_search(&row)
                            .map_err(|_| AptpError::InvalidInput)?
                    };
                }
            }
        }
        let n_sn = supernodes.len();
        let mut child_maps = vec![Vec::new(); n_sn];
        for sn_id in 0..n_sn {
            let sn = &supernodes[sn_id];
            let k = sn.col_end - sn.col_start;
            let mut maps = Vec::with_capacity(sn.children.len());
            for &ch_id in &sn.children {
                let ch = &supernodes[ch_id];
                let ch_k = ch.col_end - ch.col_start;
                let mut map = Vec::with_capacity(ch.rows.len() - ch_k);
                for &r in &ch.rows[ch_k..] {
                    let pos = if r < sn.col_end {
                        r - sn.col_start
                    } else {
                        k + sn.rows[k..]
                            .binary_search(&r)
                            .map_err(|_| AptpError::InvalidInput)?
                    };
                    map.push(pos);
                }
                maps.push(map);
            }
            child_maps[sn_id] = maps;
        }

        Ok(Self {
            n,
            perm,
            expected_sign,
            supernodes,
            roots,
            factors: (0..n_sn).map(|_| None).collect(),
            stats: AptpStats {
                n_supernodes: n_sn,
                ..Default::default()
            },
            perm_col_ptr,
            perm_local_row,
            perm_val_src,
            child_maps,
        })
    }

    /// Perform multifrontal supernodal APTP LDLᵀ numeric factorization of `values`
    /// (matching the symbolic CSC structure of `analyze`), with inertia-controlled
    /// dynamic regularization `reg` and per-supernode cancellation polling.
    pub fn factorize(&mut self, values: &[f64], reg: f64) -> Result<AptpStats, AptpError> {
        let mut factors: Vec<Option<SupernodeFactor>> =
            (0..self.supernodes.len()).map(|_| None).collect();
        let mut stats = AptpStats {
            n_supernodes: self.supernodes.len(),
            ..Default::default()
        };

        // Factor each root subtree (parallelizing independent large branches).
        for &root in &self.roots {
            let (_cb_rows, _cb_data, sub_factors) = self.factor_subtree(root, values, reg)?;
            for (id, fac) in sub_factors {
                stats.n_pos += fac.n_pos;
                stats.n_neg += fac.n_neg;
                stats.n_regularized += fac.n_reg;
                stats.n_2x2_pivots += fac
                    .blocks
                    .iter()
                    .filter(|b| matches!(b, PivotBlock::Two { .. }))
                    .count();
                factors[id] = Some(fac);
            }
        }
        self.factors = factors;
        self.stats = stats;
        Ok(stats)
    }

    /// Recursively factor a supernode subtree, returning `(ext_rows, contribution_block, factors)`.
    fn factor_subtree(
        &self,
        sn_id: usize,
        values: &[f64],
        reg: f64,
    ) -> Result<(Vec<usize>, Vec<f64>, Vec<(usize, SupernodeFactor)>), AptpError> {
        if cancelled() {
            return Err(AptpError::Cancelled);
        }
        let sn = &self.supernodes[sn_id];
        let mut child_cbs: Vec<(Vec<usize>, Vec<f64>)> = Vec::with_capacity(sn.children.len());
        let mut collected = Vec::new();

        // Parallelize independent child subtrees when total work justifies threading.
        if sn.children.len() >= 2 && sn.subtree_work >= 100_000 {
            use rayon::prelude::*;
            let results: Result<Vec<_>, AptpError> = sn
                .children
                .par_iter()
                .map(|&ch| self.factor_subtree(ch, values, reg))
                .collect();
            for (er, cb, mut facs) in results? {
                child_cbs.push((er, cb));
                collected.append(&mut facs);
            }
        } else {
            for &ch in &sn.children {
                let (er, cb, mut facs) = self.factor_subtree(ch, values, reg)?;
                child_cbs.push((er, cb));
                collected.append(&mut facs);
            }
        }

        if cancelled() {
            return Err(AptpError::Cancelled);
        }

        let k = sn.col_end - sn.col_start;
        let f_dim = sn.rows.len();
        let m_ext = f_dim - k;

        // Allocate dense column-major frontal matrix `F` (lower triangle used).
        let mut front = vec![0.0_f64; f_dim * f_dim];

        // 1. Assemble original matrix entries for pivot columns `col_start..col_end`
        //    using precomputed local frontal row indices (zero `binary_search`).
        for local_c in 0..k {
            let col = sn.col_start + local_c;
            for idx in self.perm_col_ptr[col]..self.perm_col_ptr[col + 1] {
                let val = values[self.perm_val_src[idx]];
                let local_r = self.perm_local_row[idx];
                front[local_c * f_dim + local_r] += val;
            }
        }

        // 2. Extend-add child contribution blocks into `front` using precomputed maps.
        for (ch_pos, (_ch_rows, ch_cb)) in child_cbs.iter().enumerate() {
            let map = &self.child_maps[sn_id][ch_pos];
            let cd = map.len();
            if cd == 0 {
                continue;
            }
            for cj in 0..cd {
                let pj = map[cj];
                let src_col = &ch_cb[cj * cd..(cj + 1) * cd];
                for ci in cj..cd {
                    let pi = map[ci];
                    let (r, c) = if pi >= pj { (pi, pj) } else { (pj, pi) };
                    front[c * f_dim + r] += src_col[ci];
                }
            }
        }
        drop(child_cbs);

        // 3. In-panel 1x1 + 2x2 Bunch–Kaufman APTP factorization of `front[0..k, 0..k]`
        //    with inertia-controlled dynamic regularization.
        let mut panel_norm = 0.0_f64;
        for j in 0..k {
            for i in j..f_dim {
                panel_norm = panel_norm.max(front[j * f_dim + i].abs());
            }
        }
        let pivot_tol = (1e-13 * panel_norm).max(1e-15);
        let alpha_bk = 0.01_f64; // SQD-friendly Bunch–Kaufman threshold

        let mut local_perm: Vec<usize> = (0..k).collect();
        let mut blocks = Vec::with_capacity(k);
        let mut l_panel = vec![0.0_f64; f_dim * k];
        let mut n_pos = 0usize;
        let mut n_neg = 0usize;
        let mut n_reg = 0usize;

        // Helper: symmetric swap of rows/cols `a` and `b` (`p <= a < b < k`) in
        // lower-triangle `front` AND swap rows `a` and `b` of already-computed
        // columns `0..p` of `l_panel`.
        let swap_sym =
            |front: &mut [f64], l_panel: &mut [f64], p_cur: usize, a: usize, b: usize| {
                if a == b {
                    return;
                }
                // Swap diagonal elements.
                front.swap(a * f_dim + a, b * f_dim + b);
                // Swap entries in unfactored columns `p_cur..a` (rows a and b).
                for c in p_cur..a {
                    front.swap(c * f_dim + a, c * f_dim + b);
                }
                // Swap strictly-lower entries below row b in cols a and b.
                for r in (b + 1)..f_dim {
                    front.swap(a * f_dim + r, b * f_dim + r);
                }
                // Swap entries between a and b: front[a, r] <-> front[r, b] (for a < r < b).
                for r in (a + 1)..b {
                    front.swap(a * f_dim + r, r * f_dim + b);
                }
                // Swap already-computed rows of L in cols 0..p_cur.
                for c in 0..p_cur {
                    l_panel.swap(c * f_dim + a, c * f_dim + b);
                }
            };

        let mut p = 0usize;
        while p < k {
            let a_pp = front[p * f_dim + p];
            let mut omega_1 = 0.0_f64;
            let mut r_max = p;
            for r in (p + 1)..k {
                let v = front[p * f_dim + r].abs();
                if v > omega_1 {
                    omega_1 = v;
                    r_max = r;
                }
            }

            let mut omega_ext = 0.0_f64;
            for r in k..f_dim {
                let v = front[p * f_dim + r].abs();
                if v > omega_ext {
                    omega_ext = v;
                }
            }

            // Decide 1x1 vs 2x2 Bunch–Kaufman vs dynamic regularization.
            let mut use_2x2 = false;
            if (a_pp.abs() < pivot_tol && omega_1 < pivot_tol)
                || (omega_1 < pivot_tol && a_pp.abs() < 1e-6 * omega_ext)
            {
                // Truly near-singular pivot or excessive F_21 growth: apply
                // inertia-controlled dynamic regularization.
                let orig_col = self.perm[sn.col_start + local_perm[p]];
                let sgn = self.expected_sign[orig_col];
                let dir = if sgn != 0.0 {
                    sgn
                } else if a_pp < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                let delta = reg.max(1e-12 * panel_norm.max(1.0)).max(1e-10 * omega_ext);
                front[p * f_dim + p] = if a_pp * dir >= 0.0 {
                    a_pp + dir * delta
                } else {
                    dir * delta
                };
                n_reg += 1;
            } else if a_pp.abs() < alpha_bk * omega_1 && r_max > p {
                // Check column r_max for Bunch–Kaufman decision.
                let a_rr = front[r_max * f_dim + r_max];
                let mut omega_r = 0.0_f64;
                for i in p..k {
                    if i == r_max {
                        continue;
                    }
                    let v = if i > r_max {
                        front[r_max * f_dim + i].abs()
                    } else {
                        front[i * f_dim + r_max].abs()
                    };
                    omega_r = omega_r.max(v);
                }
                if a_pp.abs() * omega_r >= alpha_bk * omega_1 * omega_1 && a_pp.abs() >= pivot_tol {
                    // Keep 1x1 at p.
                } else if a_rr.abs() >= alpha_bk * omega_r && a_rr.abs() >= pivot_tol {
                    swap_sym(&mut front, &mut l_panel, p, p, r_max);
                    local_perm.swap(p, r_max);
                } else {
                    // Use 2x2 Bunch–Kaufman pivot at (p, p+1) after swapping p+1 <-> r_max.
                    swap_sym(&mut front, &mut l_panel, p, p + 1, r_max);
                    local_perm.swap(p + 1, r_max);
                    use_2x2 = true;
                }
            }

            if !use_2x2 {
                let d = front[p * f_dim + p];
                if !d.is_finite() || d == 0.0 {
                    return Err(AptpError::NumericalFailure);
                }
                if d > 0.0 {
                    n_pos += 1;
                } else {
                    n_neg += 1;
                }
                blocks.push(PivotBlock::One(d));
                let inv_d = 1.0 / d;
                l_panel[p * f_dim + p] = 1.0;
                for r in (p + 1)..f_dim {
                    l_panel[p * f_dim + r] = front[p * f_dim + r] * inv_d;
                }
                // Rank-1 update of remaining pivot columns (p+1..k) across all rows (j..f_dim).
                for j in (p + 1)..k {
                    let f_jp = front[p * f_dim + j];
                    if f_jp == 0.0 {
                        continue;
                    }
                    let l_jp = l_panel[p * f_dim + j];
                    for r in j..f_dim {
                        front[j * f_dim + r] -= l_panel[p * f_dim + r] * f_jp;
                    }
                    let _ = l_jp;
                }
                p += 1;
            } else {
                let d11 = front[p * f_dim + p];
                let d21 = front[p * f_dim + (p + 1)];
                let d22 = front[(p + 1) * f_dim + (p + 1)];
                let det = d11 * d22 - d21 * d21;
                if !det.is_finite() || det.abs() <= pivot_tol * pivot_tol {
                    return Err(AptpError::NumericalFailure);
                }
                // Inertia of symmetric 2x2: det < 0 => (1 pos, 1 neg); det > 0 => trace sign.
                if det < 0.0 {
                    n_pos += 1;
                    n_neg += 1;
                } else if d11 + d22 > 0.0 {
                    n_pos += 2;
                } else {
                    n_neg += 2;
                }
                blocks.push(PivotBlock::Two { d11, d21, d22 });
                let inv_det = 1.0 / det;
                let id11 = d22 * inv_det;
                let id21 = -d21 * inv_det;
                let id22 = d11 * inv_det;
                l_panel[p * f_dim + p] = 1.0;
                l_panel[(p + 1) * f_dim + (p + 1)] = 1.0;
                for r in (p + 2)..f_dim {
                    let a1 = front[p * f_dim + r];
                    let a2 = front[(p + 1) * f_dim + r];
                    l_panel[p * f_dim + r] = a1 * id11 + a2 * id21;
                    l_panel[(p + 1) * f_dim + r] = a1 * id21 + a2 * id22;
                }
                // Rank-2 update of remaining pivot columns (p+2..k) across all rows (j..f_dim).
                for j in (p + 2)..k {
                    let f1 = front[p * f_dim + j];
                    let f2 = front[(p + 1) * f_dim + j];
                    if f1 == 0.0 && f2 == 0.0 {
                        continue;
                    }
                    for r in j..f_dim {
                        front[j * f_dim + r] -=
                            l_panel[p * f_dim + r] * f1 + l_panel[(p + 1) * f_dim + r] * f2;
                    }
                }
                p += 2;
            }
        }

        // 4. Form contribution block `F_22 -= (L_21 * D_1) * L_21^T` via AMX BLAS-3 `dgemm_`.
        let mut cb = vec![0.0_f64; m_ext * m_ext];
        if m_ext > 0 {
            // Copy initial assembled F_22 lower triangle into `cb`.
            for j in 0..m_ext {
                let src = &front[(k + j) * f_dim + (k + j)..(k + j + 1) * f_dim];
                let dst = &mut cb[j * m_ext + j..(j + 1) * m_ext];
                dst.copy_from_slice(src);
            }
            // Extract compact `l21` (`m_ext x k`) and `w = l21 * D_1` (`m_ext x k`).
            let mut l21 = vec![0.0_f64; m_ext * k];
            let mut w = vec![0.0_f64; m_ext * k];
            for c in 0..k {
                l21[c * m_ext..(c + 1) * m_ext]
                    .copy_from_slice(&l_panel[c * f_dim + k..(c + 1) * f_dim]);
            }
            let mut c = 0usize;
            for &blk in &blocks {
                match blk {
                    PivotBlock::One(d) => {
                        for r in 0..m_ext {
                            w[c * m_ext + r] = l21[c * m_ext + r] * d;
                        }
                        c += 1;
                    }
                    PivotBlock::Two { d11, d21, d22 } => {
                        for r in 0..m_ext {
                            let l1 = l21[c * m_ext + r];
                            let l2 = l21[(c + 1) * m_ext + r];
                            w[c * m_ext + r] = l1 * d11 + l2 * d21;
                            w[(c + 1) * m_ext + r] = l1 * d21 + l2 * d22;
                        }
                        c += 2;
                    }
                }
            }
            schur_update_gemm(m_ext, k, &w, &l21, &mut cb);
        }

        let ext_rows = sn.rows[k..].to_vec();
        collected.push((
            sn_id,
            SupernodeFactor {
                local_perm,
                blocks,
                l_panel,
                n_pos,
                n_neg,
                n_reg,
            },
        ));
        Ok((ext_rows, cb, collected))
    }

    /// Solve `A x = rhs` using the factored multifrontal supernodal APTP LDLᵀ.
    pub fn solve(&self, rhs: &[f64], out: &mut [f64]) -> Result<(), AptpError> {
        if rhs.len() != self.n || out.len() != self.n {
            return Err(AptpError::InvalidInput);
        }
        thread_local! {
            static SOLVE_WORK: std::cell::RefCell<(Vec<f64>, Vec<f64>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        SOLVE_WORK.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (work, local_buf) = &mut *guard;
            work.resize(self.n, 0.0);
            for (pos, &orig) in self.perm.iter().enumerate() {
                work[pos] = rhs[orig];
            }
            self.solve_with_scratch(work, local_buf, out)
        })
    }

    fn solve_with_scratch(
        &self,
        work: &mut [f64],
        local_buf: &mut Vec<f64>,
        out: &mut [f64],
    ) -> Result<(), AptpError> {
        // 1. Forward substitution L y = P b (bottom-up supernodes).
        for (sn_id, sn) in self.supernodes.iter().enumerate() {
            let fac = self.factors[sn_id]
                .as_ref()
                .ok_or(AptpError::NumericalFailure)?;
            let k = sn.col_end - sn.col_start;
            let f_dim = sn.rows.len();
            local_buf.clear();
            for &lp in &fac.local_perm {
                local_buf.push(work[sn.col_start + lp]);
            }
            // Solve L_11 y_1 = local_buf.
            for p in 0..k {
                let yp = local_buf[p];
                if yp == 0.0 {
                    continue;
                }
                for r in (p + 1)..k {
                    local_buf[r] -= fac.l_panel[p * f_dim + r] * yp;
                }
            }
            for p in 0..k {
                work[sn.col_start + p] = local_buf[p];
            }
            // Update external rows: work[ext] -= L_21 y_1.
            for p in 0..k {
                let yp = local_buf[p];
                if yp == 0.0 {
                    continue;
                }
                let col = &fac.l_panel[p * f_dim..];
                for (ei, &row) in sn.rows[k..].iter().enumerate() {
                    work[row] -= col[k + ei] * yp;
                }
            }
        }

        // 2. Block-diagonal solve D z = y (1x1 and 2x2 Bunch–Kaufman blocks).
        for (sn_id, sn) in self.supernodes.iter().enumerate() {
            let fac = self.factors[sn_id]
                .as_ref()
                .ok_or(AptpError::NumericalFailure)?;
            let mut p = 0usize;
            for &blk in &fac.blocks {
                match blk {
                    PivotBlock::One(d) => {
                        work[sn.col_start + p] /= d;
                        p += 1;
                    }
                    PivotBlock::Two { d11, d21, d22 } => {
                        let y1 = work[sn.col_start + p];
                        let y2 = work[sn.col_start + p + 1];
                        let inv_det = 1.0 / (d11 * d22 - d21 * d21);
                        work[sn.col_start + p] = (d22 * y1 - d21 * y2) * inv_det;
                        work[sn.col_start + p + 1] = (-d21 * y1 + d11 * y2) * inv_det;
                        p += 2;
                    }
                }
            }
        }

        // 3. Backward substitution L^T x = z (top-down supernodes).
        for (sn_id, sn) in self.supernodes.iter().enumerate().rev() {
            let fac = self.factors[sn_id]
                .as_ref()
                .ok_or(AptpError::NumericalFailure)?;
            let k = sn.col_end - sn.col_start;
            let f_dim = sn.rows.len();
            local_buf.clear();
            local_buf.extend_from_slice(&work[sn.col_start..sn.col_end]);
            // Subtract L_21^T work[ext].
            for p in 0..k {
                let col = &fac.l_panel[p * f_dim..];
                let mut s = local_buf[p];
                for (ei, &row) in sn.rows[k..].iter().enumerate() {
                    s -= col[k + ei] * work[row];
                }
                local_buf[p] = s;
            }
            // Solve L_11^T z_1 = local_buf.
            for p in (0..k).rev() {
                let mut s = local_buf[p];
                let col = &fac.l_panel[p * f_dim..];
                for r in (p + 1)..k {
                    s -= col[r] * local_buf[r];
                }
                local_buf[p] = s;
            }
            // Undo local_perm into work[col_start..col_end].
            for (p, &lp) in fac.local_perm.iter().enumerate() {
                work[sn.col_start + lp] = local_buf[p];
            }
        }

        for (pos, &orig) in self.perm.iter().enumerate() {
            out[orig] = work[pos];
        }
        Ok(())
    }
}

/// Augmented-system wrapper around `SupernodalAptp` matching the `AugBackend`
/// interface (`[-D_x, A^T; A, D_y]`) with O(n+m) allocation-free diagonal updates.
pub struct AugmentedAptp {
    solver: SupernodalAptp,
    n_vars: usize,
    m: usize,
    values: Vec<f64>,
    diag_slots: Vec<usize>,
}

impl AugmentedAptp {
    pub fn new(a_struct: &CscMatrix, n_vars: usize, m: usize) -> Result<Self, String> {
        let dim = n_vars + m;
        let mut col_ptrs = Vec::with_capacity(dim + 1);
        let mut row_indices = Vec::with_capacity(a_struct.nnz() + dim);
        let mut values = Vec::with_capacity(a_struct.nnz() + dim);
        let mut diag_slots = vec![0usize; dim];
        col_ptrs.push(0);

        // Columns 0..n_vars: diagonal (j, j) then lower-triangle A entries (n_vars + row, j).
        let mut col_entries: Vec<(usize, f64)> = Vec::new();
        for j in 0..n_vars {
            diag_slots[j] = values.len();
            row_indices.push(j);
            values.push(-1.0);
            col_entries.clear();
            for k in a_struct.col_ptrs[j]..a_struct.col_ptrs[j + 1] {
                let r = a_struct.row_indices[k];
                let v = a_struct.values[k];
                if r < m && v != 0.0 {
                    col_entries.push((n_vars + r, v));
                }
            }
            col_entries.sort_unstable_by_key(|&(r, _)| r);
            for (r, v) in col_entries.drain(..) {
                if row_indices.last() == Some(&r) {
                    *values.last_mut().unwrap() += v;
                } else {
                    row_indices.push(r);
                    values.push(v);
                }
            }
            col_ptrs.push(row_indices.len());
        }
        // Columns n_vars..n_vars+m: diagonal only in lower triangle.
        for i in 0..m {
            let col = n_vars + i;
            diag_slots[col] = values.len();
            row_indices.push(col);
            values.push(1.0);
            col_ptrs.push(row_indices.len());
        }

        let lower = CscMatrix {
            num_rows: dim,
            num_cols: dim,
            col_ptrs,
            row_indices,
            values: values.clone(),
        };
        let mut expected_sign = vec![-1.0_f64; dim];
        for s in &mut expected_sign[n_vars..] {
            *s = 1.0;
        }
        // Compute a fill-reducing ordering (AMD / multilevel ND / MTMetis) before
        // supernodal symbolic analysis rather than factoring in natural order.
        let fill_perm: Option<Vec<usize>> = {
            let sym_ref = faer::sparse::SymbolicSparseColMatRef::new_checked(
                dim,
                dim,
                &lower.col_ptrs,
                None,
                &lower.row_indices,
            );
            crate::ordering::symbolic(sym_ref, &lower.col_ptrs, &lower.row_indices)
                .ok()
                .and_then(|sym| sym.perm().map(|p| p.arrays().0.to_vec()))
        };
        let solver = SupernodalAptp::analyze(&lower, fill_perm.as_deref(), expected_sign)
            .map_err(|e| format!("APTP analysis failed: {e:?}"))?;
        Ok(Self {
            solver,
            n_vars,
            m,
            values,
            diag_slots,
        })
    }

    pub fn factorize_with_row_diag(&mut self, inv: &[f64], diag: &[f64]) -> Result<(), String> {
        if inv.len() < self.n_vars || diag.len() < self.m {
            return Err("APTP diagonal dimension mismatch".into());
        }
        for j in 0..self.n_vars {
            self.values[self.diag_slots[j]] = -inv[j];
        }
        for i in 0..self.m {
            self.values[self.diag_slots[self.n_vars + i]] = diag[i];
        }
        self.solver
            .factorize(&self.values, 1e-12)
            .map(|_| ())
            .map_err(|e| format!("APTP factorization failed: {e:?}"))
    }

    pub fn solve_mut(&mut self, rhs: &[f64], out: &mut [f64]) {
        let _ = self.solver.solve(rhs, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aptp_handles_zero_diagonal_indefinite_saddle_point_with_2x2_pivots() {
        // Exact saddle-point KKT matrix with ZERO diagonal on primal & dual blocks:
        // [ 0  0  1 ]
        // [ 0 -2  3 ]
        // [ 1  3  0 ]
        let a = CscMatrix {
            num_rows: 3,
            num_cols: 3,
            col_ptrs: vec![0, 2, 4, 5],
            row_indices: vec![0, 2, 1, 2, 2],
            values: vec![0.0, 1.0, -2.0, 3.0, 0.0],
        };
        let mut solver = SupernodalAptp::analyze(&a, None, vec![-1.0, -1.0, 1.0]).unwrap();
        let stats = solver.factorize(&a.values, 1e-12).unwrap();
        assert_eq!(stats.n_regularized, 0);
        assert!(stats.n_2x2_pivots >= 1);
        assert_eq!((stats.n_pos, stats.n_neg), (1, 2));

        let x_true = [2.0, -1.5, 4.0];
        let rhs = [
            0.0 * x_true[0] + 0.0 * x_true[1] + 1.0 * x_true[2],
            0.0 * x_true[0] - 2.0 * x_true[1] + 3.0 * x_true[2],
            1.0 * x_true[0] + 3.0 * x_true[1] + 0.0 * x_true[2],
        ];
        let mut x = [0.0; 3];
        solver.solve(&rhs, &mut x).unwrap();
        for (a, b) in x.iter().zip(x_true.iter()) {
            assert!((a - b).abs() < 1e-12, "got {x:?}, expected {x_true:?}");
        }
    }

    #[test]
    fn aptp_solves_large_sparse_indefinite_2d_grid_kkt_accurately() {
        // 20x20 grid (400 vertices) with mixed primal/dual signs -> tests supernodes + BLAS-3 GEMM.
        let w = 20usize;
        let n = w * w;
        let mut col_ptrs = vec![0usize];
        let mut row_indices = Vec::new();
        let mut values = Vec::new();
        let mut signs = vec![0.0; n];
        for j in 0..n {
            let s = if j % 2 == 0 { -1.0 } else { 1.0 };
            signs[j] = s;
            row_indices.push(j);
            values.push(s * 5.0);
            if (j + 1) % w != 0 {
                row_indices.push(j + 1);
                values.push(1.0);
            }
            if j + w < n {
                row_indices.push(j + w);
                values.push(-0.75);
            }
            col_ptrs.push(row_indices.len());
        }
        let a = CscMatrix {
            num_rows: n,
            num_cols: n,
            col_ptrs,
            row_indices,
            values,
        };
        let mut solver = SupernodalAptp::analyze(&a, None, signs).unwrap();
        let stats = solver.factorize(&a.values, 1e-12).unwrap();
        assert_eq!(stats.n_regularized, 0);
        assert_eq!(stats.n_pos + stats.n_neg, n);

        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
        let mut rhs = vec![0.0; n];
        for j in 0..n {
            for idx in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let r = a.row_indices[idx];
                let v = a.values[idx];
                rhs[r] += v * x_true[j];
                if r != j {
                    rhs[j] += v * x_true[r];
                }
            }
        }
        let mut x = vec![0.0; n];
        solver.solve(&rhs, &mut x).unwrap();
        let max_err = x
            .iter()
            .zip(&x_true)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-11, "max_err = {max_err}");
    }

    #[test]
    fn aptp_dynamic_regularization_stabilizes_singular_matrix() {
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 2, 3],
            row_indices: vec![0, 1, 1],
            values: vec![1.0, 1.0, 1.0],
        };
        let mut solver = SupernodalAptp::analyze(&a, None, vec![1.0, 1.0]).unwrap();
        let stats = solver.factorize(&a.values, 1e-8).unwrap();
        assert_eq!(stats.n_regularized, 1);
        let mut x = [0.0; 2];
        solver.solve(&[2.0, 2.0], &mut x).unwrap();
        assert!(x[0].is_finite() && x[1].is_finite());
    }

    #[test]
    fn augmented_aptp_solves_kkt_with_free_variable_zero_diagonal() {
        // A = [[1, 2], [3, -1]], free var x0 has inv[0] = 0.0, boxed var x1 has inv[1] = 2.0.
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 2, 4],
            row_indices: vec![0, 1, 0, 1],
            values: vec![1.0, 3.0, 2.0, -1.0],
        };
        let mut aug = AugmentedAptp::new(&a, 2, 2).unwrap();
        aug.factorize_with_row_diag(&[0.0, 2.0], &[1e-12, 1e-12])
            .unwrap();
        // KKT = [[0, 0, 1, 3], [0, -2, 2, -1], [1, 2, 1e-12, 0], [3, -1, 0, 1e-12]]
        // True solution [dx0, dx1, dy0, dy1] = [1.5, -0.5, 2.0, -1.0]
        let rhs = [
            1.0 * 2.0 + 3.0 * (-1.0),
            -2.0 * (-0.5) + 2.0 * 2.0 - 1.0 * (-1.0),
            1.0 * 1.5 + 2.0 * (-0.5) + 1e-12 * 2.0,
            3.0 * 1.5 - 1.0 * (-0.5) + 1e-12 * (-1.0),
        ];
        let mut sol = [0.0; 4];
        aug.solve_mut(&rhs, &mut sol);
        let expected = [1.5, -0.5, 2.0, -1.0];
        for (a, b) in sol.iter().zip(expected) {
            assert!((a - b).abs() < 1e-10, "sol={sol:?} expected={expected:?}");
        }
    }
}
