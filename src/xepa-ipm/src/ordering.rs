//! Optional graph separators for symmetric faer factorizations.
//! Keep AMD order inside leaves and separators, and compare complete
//! symbolic storage before committing to a different numeric ordering.

mod multilevel;
use faer::sparse::linalg::cholesky::{
    SymbolicCholesky, SymbolicCholeskyRaw, SymmetricOrdering, factorize_symbolic_cholesky,
};

/// The numeric factor and both reusable work buffers coexist. Check the
/// symbolic counts before allocating any of them. This is a lower bound
/// on peak memory, which also includes input and symbolic storage.
#[derive(Debug)]
pub(crate) enum FactorError {
    MemoryLimit,
    Analysis(String),
}

impl From<String> for FactorError {
    fn from(error: String) -> Self {
        Self::Analysis(error)
    }
}

impl std::fmt::Display for FactorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MemoryLimit => write!(f, "numeric factor exceeds memory limit"),
            Self::Analysis(error) => f.write_str(error),
        }
    }
}

pub(crate) fn check_storage(
    entries: usize,
    factor_bytes: usize,
    solve_bytes: usize,
    budget: usize,
) -> Result<(), FactorError> {
    let required = entries
        .checked_mul(std::mem::size_of::<f64>())
        .and_then(|n| n.checked_add(factor_bytes))
        .and_then(|n| n.checked_add(solve_bytes));
    if required.is_some_and(|bytes| bytes <= budget) {
        Ok(())
    } else {
        Err(FactorError::MemoryLimit)
    }
}

#[cfg(test)]
#[test]
fn storage_includes_both_workspaces_and_rejects_overflow() {
    assert!(check_storage(8, 16, 32, 112).is_ok());
    assert!(check_storage(8, 16, 32, 111).is_err());
    assert!(check_storage(usize::MAX, 0, 0, usize::MAX).is_err());
    assert!(check_storage(1, usize::MAX, 0, usize::MAX).is_err());
    assert!(check_storage(0, 1, usize::MAX, usize::MAX).is_err());
}

struct Graph {
    offsets: Vec<usize>,
    edges: Vec<usize>,
    distance: Vec<usize>,
    queue: Vec<usize>,
}

impl Graph {
    fn new(ptr: &[usize], idx: &[usize]) -> Self {
        let n = ptr.len() - 1;
        let mut offsets = vec![0; n + 1];
        for j in 0..n {
            for &i in &idx[ptr[j]..ptr[j + 1]] {
                if i != j {
                    offsets[i + 1] += 1;
                    offsets[j + 1] += 1;
                }
            }
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut edges = vec![0; offsets[n]];
        let mut pos = offsets.clone();
        for j in 0..n {
            for &i in &idx[ptr[j]..ptr[j + 1]] {
                if i != j {
                    edges[pos[i]] = j;
                    pos[i] += 1;
                    edges[pos[j]] = i;
                    pos[j] += 1;
                }
            }
        }
        Self {
            offsets,
            edges,
            distance: vec![usize::MAX; n],
            queue: Vec::with_capacity(n),
        }
    }

    // Mark only vertices of this subproblem as traversable.
    fn sweep(&mut self, vertices: &[usize], root: usize) -> usize {
        self.queue.clear();
        for &v in vertices {
            self.distance[v] = usize::MAX - 1;
        }
        self.queue.push(root);
        self.distance[root] = 0;
        let mut i = 0;
        while i < self.queue.len() {
            let v = self.queue[i];
            i += 1;
            for &u in &self.edges[self.offsets[v]..self.offsets[v + 1]] {
                if self.distance[u] == usize::MAX - 1 {
                    self.distance[u] = self.distance[v] + 1;
                    self.queue.push(u);
                }
            }
        }
        self.queue[i - 1]
    }

    fn order(&mut self, vs: &[usize], depth: usize, out: &mut Vec<usize>) {
        if vs.len() <= 128 || depth >= 16 {
            out.extend_from_slice(vs);
            return;
        }
        let far = self.sweep(vs, vs[0]);
        let reached = self.queue.len();
        let mut left = vec![];
        let mut right = vec![];
        let mut separator = vec![];
        if reached < vs.len() {
            // Split off disconnected components without padding them.
            for &v in vs {
                if self.distance[v] == usize::MAX - 1 {
                    right.push(v);
                } else {
                    left.push(v);
                }
            }
        } else {
            let last = self.sweep(vs, far);
            let mut counts = vec![0; self.distance[last] + 1];
            for &v in vs {
                counts[self.distance[v]] += 1;
            }
            // Any complete BFS layer disconnects the sides. Prefer a
            // short layer with at least one quarter of the vertices on each side.
            let mut before = 0;
            let mut best = (usize::MAX, usize::MAX, 0);
            for (level, &size) in counts.iter().enumerate() {
                let after = vs.len() - before - size;
                if before.min(after) >= vs.len() / 4 {
                    best = best.min((size, before.abs_diff(after), level));
                }
                before += size;
            }
            if best.0 <= vs.len() / 8 {
                for &v in vs {
                    match self.distance[v].cmp(&best.2) {
                        std::cmp::Ordering::Less => left.push(v),
                        std::cmp::Ordering::Equal => separator.push(v),
                        std::cmp::Ordering::Greater => right.push(v),
                    }
                }
            }
        }
        for &v in vs {
            self.distance[v] = usize::MAX;
        }
        if left.is_empty() || right.is_empty() {
            out.extend_from_slice(vs);
            return;
        }
        self.order(&left, depth + 1, out);
        self.order(&right, depth + 1, out);
        out.extend_from_slice(&separator);
    }
}

// A 256 MB factor with severe fill warrants extra symbolic analysis
// even if the factor has few large fronts.
fn severe_fill(entries: usize, factor: usize) -> bool {
    factor >= 32_000_000 && factor >= entries.saturating_mul(32)
}

/// Sum squared column heights for Cholesky. Supernode panels include
/// padding above the diagonal, which costs storage but no elimination.
fn flops(factor: &SymbolicCholesky<usize>) -> f64 {
    match factor.raw() {
        SymbolicCholeskyRaw::Simplicial(f) => f
            .col_ptr()
            .windows(2)
            .map(|w| ((w[1] - w[0]) as f64).powi(2))
            .sum(),
        SymbolicCholeskyRaw::Supernodal(f) => (0..f.n_supernodes())
            .map(|k| {
                let width = f.supernode_end()[k] - f.supernode_begin()[k];
                let height = f.supernode(k).pattern().len();
                (1..=width)
                    .map(|j| ((height + j) as f64).powi(2))
                    .sum::<f64>()
            })
            .sum(),
    }
}

// Exact minimum degree for small KKT blocks. Each vertex's live neighbors
// fit in one u128. Eliminating a pivot replaces its neighborhood by a
// clique, so no approximate quotient graph or hash buckets are needed.
fn small_order(ptr: &[usize], idx: &[usize]) -> Vec<usize> {
    let n = ptr.len() - 1;
    debug_assert!(n <= 128);
    let mut adjacent = [0_u128; 128];
    for i in 0..n {
        for &j in &idx[ptr[i]..ptr[i + 1]] {
            if i != j {
                adjacent[i] |= 1u128 << j;
                adjacent[j] |= 1u128 << i;
            }
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut live = if n == 128 {
        u128::MAX
    } else {
        (1u128 << n) - 1
    };
    while live != 0 {
        let mut scan = live;
        let mut degree = u32::MAX;
        let mut pivot = 0;
        while scan != 0 {
            let i = scan.trailing_zeros() as usize;
            let d = (adjacent[i] & live).count_ones();
            if d < degree {
                degree = d;
                pivot = i;
                if d == 0 {
                    break;
                }
            }
            scan &= scan - 1;
        }
        order.push(pivot);
        live &= !(1u128 << pivot);
        let front = adjacent[pivot] & live;
        scan = front;
        while scan != 0 {
            let i = scan.trailing_zeros() as usize;
            adjacent[i] |= front & !(1u128 << i);
            scan &= scan - 1;
        }
    }
    order
}

#[test]
fn exact_min_degree_includes_top_bit_and_accounts_for_fill() {
    for n in [1, 12, 21, 64, 65, 127, 128] {
        let mut ptr = vec![0];
        let mut idx = vec![];
        let mut rows = vec![std::collections::BTreeSet::new(); n];
        for i in 0..n {
            idx.push(i);
            for j in i + 1..n {
                if (i * 31 + j * 17) % 11 < 3 {
                    idx.push(j);
                    rows[i].insert(j);
                    rows[j].insert(i);
                }
            }
            ptr.push(idx.len());
        }
        let mut live: std::collections::BTreeSet<_> = (0..n).collect();
        for i in small_order(&ptr, &idx) {
            assert_eq!(Some(&i), live.iter().min_by_key(|&&j| rows[j].len()));
            live.remove(&i);
            let adj = std::mem::take(&mut rows[i]);
            for &j in &adj {
                rows[j].remove(&i);
                rows[j].extend(adj.iter().copied().filter(|&k| k != j));
            }
        }
        assert!(live.is_empty());
    }
}

pub(crate) fn symbolic(
    a: faer::sparse::SymbolicSparseColMatRef<'_, usize>,
    ptr: &[usize],
    idx: &[usize],
) -> Result<SymbolicCholesky<usize>, String> {
    let n = ptr.len() - 1;
    if n <= 128 {
        let order = small_order(ptr, idx);
        let mut inv = [0; 128];
        for (k, &i) in order.iter().enumerate() {
            inv[i] = k;
        }
        let perm = faer::perm::PermRef::new_checked(&order, &inv[..n], n);
        return factorize_symbolic_cholesky(
            a,
            faer::Side::Lower,
            SymmetricOrdering::Custom(perm),
            Default::default(),
        )
        .map_err(|e| format!("minimum degree symbolic factorization failed: {e:?}"));
    }
    let amd = factorize_symbolic_cholesky(
        a,
        faer::Side::Lower,
        SymmetricOrdering::Amd,
        Default::default(),
    )
    .map_err(|e| format!("AMD symbolic factorization failed: {e:?}"))?;
    if !(4096..=500_000).contains(&n) || idx.len() > 5_000_000 {
        return Ok(amd);
    }
    let ordering = std::env::var("XEPA_IPM_ORDERING");
    let request = ordering.as_deref().unwrap_or("auto");
    // Ordering a banded system can cost more than the factorization.
    // Compare on expensive, wide fronts or when storage is the bottleneck.
    let severe = severe_fill(idx.len(), amd.len_val());
    let initial_storage = amd.len_val().max(1) as f64;
    let initial_flops = flops(&amd).max(1.);
    let auto = request == "auto"
        && (severe || (initial_flops >= 2e8 && initial_flops >= 128. * initial_storage));
    if !auto && !matches!(request, "compare" | "multilevel" | "metis" | "layers") {
        return Ok(amd);
    }
    let Some(perm) = amd.perm() else {
        return Ok(amd);
    };
    let original = perm.arrays().0.to_vec();
    let verbose = ordering.is_ok() || std::env::var("XEPA_IPM_PROFILE").as_deref() == Ok("1");
    let mut best = amd;
    let mut best_score = 1.;
    let mut choice = "AMD";
    let mut consider = |label: &'static str, order: Vec<usize>| {
        if order.len() != n || order == original || xepa_core::execution::cancelled() {
            return;
        }
        let mut inv = vec![usize::MAX; n];
        for (k, &v) in order.iter().enumerate() {
            if v >= n || inv[v] != usize::MAX {
                return;
            }
            inv[v] = k;
        }
        let custom = SymmetricOrdering::Custom(faer::perm::PermRef::new_checked(&order, &inv, n));
        if let Ok(nd) =
            factorize_symbolic_cholesky(a, faer::Side::Lower, custom, Default::default())
        {
            let ops = flops(&nd);
            let storage = nd.len_val() as f64 / initial_storage;
            let score = 0.4 * storage + 0.6 * ops / initial_flops;
            if verbose {
                eprintln!(
                    "IPM ordering {label} n={n} entries={} flops={ops:.4e} score={score:.4}",
                    nd.len_val()
                );
            }
            // Modest savings seldom amortize a second analysis and a
            // changed crossover trajectory. Respect the memory envelope.
            let target = if auto && !severe { 0.75 } else { 0.95 };
            if storage <= 1. && score < target && score < best_score {
                choice = label;
                best = nd;
                best_score = score;
            }
        }
    };
    if matches!(request, "compare" | "layers") {
        let mut order = Vec::with_capacity(n);
        Graph::new(ptr, idx).order(&original, 0, &mut order);
        consider("layers", order);
    }
    if (auto && (!cfg!(xepa_accelerate) || severe)) || matches!(request, "compare" | "multilevel") {
        let mut order = Vec::with_capacity(n);
        if Graph::new(ptr, idx)
            .multilevel(&original, &mut order)
            .is_some()
        {
            consider("multilevel", order);
        }
    }
    #[cfg(xepa_accelerate)]
    if (auto || matches!(request, "metis" | "compare"))
        && !xepa_core::execution::cancelled()
        && let Some(order) = crate::accelerate::dissection(ptr, idx)
    {
        consider("MTMetis", order);
    }
    if verbose {
        eprintln!(
            "IPM ordering n={n} AMD={initial_storage} flops={initial_flops:.4e} using {choice}"
        );
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compare_storage_only_when_both_fill_thresholds_hold() {
        assert!(severe_fill(1_000_000, 32_000_000));
        assert!(!severe_fill(1_000_001, 32_000_000));
        assert!(!severe_fill(500_000, 31_999_999));
        assert!(!severe_fill(usize::MAX, 32_000_000));
    }

    #[test]
    fn path_and_isolates_keep_every_vertex_and_separate_children() {
        let mut ptr = vec![0];
        let mut idx = vec![];
        for j in 0..514 {
            idx.push(j);
            if j < 510 {
                idx.push(j + 1);
            }
            ptr.push(idx.len());
        }
        let mut g = Graph::new(&ptr, &idx);
        let vs: Vec<_> = (0..514).collect();
        let mut order = vec![];
        g.order(&vs, 0, &mut order);
        assert_eq!(order[510], 255);
        assert!(order[..255].iter().all(|&i| i > 255 && i <= 510));
        assert!(order[255..510].iter().all(|&i| i < 255));
        order.sort_unstable();
        assert_eq!(order, vs);
    }
}
