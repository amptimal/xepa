//! Strip degree-one vertices from the quasi-definite augmented system.
//! A leaf has exactly one off-diagonal, so eliminating it modifies only
//! its neighbor's diagonal. The signs of the two pivots are opposite.

use crate::augmented::AugmentedSystemSolver;
use crate::barrier::CscMatrix;

struct Leaf {
    node: usize,
    neighbor: usize,
    value: f64,
    multiplier: f64,
}

pub(crate) struct ReducedSystem {
    pub(crate) refine: bool,
    system: System,
}

enum System {
    Full(Box<AugmentedSystemSolver>),
    Stripped(Box<Stripped>),
}

// Keep the reduced CSC only while using Accelerate. A numerical failure
// permanently switches to portable LDL on exactly the same matrix.
enum Factor {
    Portable(Box<AugmentedSystemSolver>),
    #[cfg(xepa_accelerate)]
    Native {
        solver: crate::accelerate::Native,
        matrix: CscMatrix,
    },
}

fn portable(a: &CscMatrix) -> Result<Box<AugmentedSystemSolver>, String> {
    AugmentedSystemSolver::new(a, a.num_cols, a.num_rows).map(Box::new)
}

impl Factor {
    fn new(matrix: CscMatrix, _native_budget: Option<usize>) -> Result<Self, String> {
        #[cfg(xepa_accelerate)]
        if let Some(budget) = _native_budget
            && let Ok(solver) = crate::accelerate::Native::new(&matrix, false, budget)
        {
            return Ok(Self::Native { solver, matrix });
        }
        portable(&matrix).map(Self::Portable)
    }

    fn factorize(&mut self, d: &[f64], diag: &[f64]) -> Result<(), String> {
        match self {
            Self::Portable(core) => core.factorize_with_row_diag(d, diag),
            #[cfg(xepa_accelerate)]
            Self::Native { solver, matrix } => {
                if solver.factor(d, diag) {
                    return Ok(());
                }
                let mut core = portable(matrix)?;
                let result = core.factorize_with_row_diag(d, diag);
                *self = Self::Portable(core);
                result
            }
        }
    }

    fn solve(&mut self, rhs: &[f64], out: &mut [f64], refine: bool) {
        match self {
            Self::Portable(core) => core.solve_direction(rhs, out, refine),
            #[cfg(xepa_accelerate)]
            Self::Native { solver, .. } if refine => solver.solve(rhs, out),
            #[cfg(xepa_accelerate)]
            Self::Native { solver, .. } => solver.direct(rhs, out),
        }
    }
}

struct Stripped {
    core: Factor,
    cols: usize,
    leaves: Vec<Leaf>,
    kept: Vec<usize>,
    diag: Vec<f64>,
    packed: Vec<f64>,
    solution: Vec<f64>,
}

impl ReducedSystem {
    pub(crate) fn new(
        a: &CscMatrix,
        enable: bool,
        native_budget: Option<usize>,
    ) -> Result<Self, String> {
        let (n, m) = (a.num_cols, a.num_rows);
        let mut leaves = Vec::new();
        let mut kept = Vec::new();
        let mut reduced = CscMatrix {
            num_cols: 0,
            num_rows: 0,
            col_ptrs: vec![0],
            row_indices: Vec::new(),
            values: Vec::new(),
        };
        if enable {
            // XOR of incident edge indices identifies the last edge in O(1).
            let mut degree = vec![0usize; n + m];
            let mut edge = vec![0usize; n + m];
            let mut owner = vec![0usize; a.values.len()];
            for j in 0..n {
                for k in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                    let i = n + a.row_indices[k];
                    degree[j] += 1;
                    degree[i] += 1;
                    edge[j] ^= k;
                    edge[i] ^= k;
                    owner[k] = j;
                }
            }
            let mut pending: Vec<_> = (0..n).filter(|&j| degree[j] == 1).collect();
            let mut index = 0;
            while index < pending.len() {
                let v = pending[index];
                index += 1;
                if degree[v] != 1 {
                    continue;
                }
                let k = edge[v];
                let u = if v < n {
                    n + a.row_indices[k]
                } else {
                    owner[k]
                };
                degree[v] = usize::MAX;
                degree[u] -= 1;
                edge[u] ^= k;
                if degree[u] == 1 {
                    pending.push(u);
                }
                leaves.push(Leaf {
                    node: v,
                    neighbor: u,
                    value: a.values[k],
                    multiplier: 0.,
                });
            }
            drop(owner);
            drop(pending);
            if leaves.len() < (n + m) / 8 {
                leaves.clear();
            }
            if !leaves.is_empty() {
                for v in 0..n + m {
                    if degree[v] == usize::MAX {
                        continue;
                    }
                    kept.push(v);
                    if v < n {
                        reduced.num_cols += 1;
                    } else {
                        edge[v] = reduced.num_rows;
                        reduced.num_rows += 1;
                    }
                }
                for &j in &kept[..reduced.num_cols] {
                    for k in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                        let i = n + a.row_indices[k];
                        if degree[i] != usize::MAX {
                            reduced.row_indices.push(edge[i]);
                            reduced.values.push(a.values[k]);
                        }
                    }
                    reduced.col_ptrs.push(reduced.values.len());
                }
            }
        }
        let system = if leaves.is_empty() {
            System::Full(portable(a)?)
        } else {
            System::Stripped(Box::new(Stripped {
                cols: reduced.num_cols,
                core: Factor::new(reduced, native_budget)?,
                diag: vec![0.; n + m],
                packed: vec![0.; kept.len()],
                solution: vec![0.; kept.len()],
                leaves,
                kept,
            }))
        };
        Ok(Self {
            system,
            refine: true,
        })
    }

    pub(crate) fn factorize(&mut self, a: &CscMatrix, d: &[f64], delta: f64) -> Result<(), String> {
        match &mut self.system {
            System::Full(core) => core.factorize(a, d, delta),
            System::Stripped(core) => core.factorize(d, delta),
        }
    }

    pub(crate) fn solve(&mut self, rhs: &[f64], out: &mut [f64]) {
        match &mut self.system {
            System::Full(core) => core.solve(rhs, out),
            System::Stripped(core) => core.solve(rhs, out, self.refine),
        }
    }
}

impl Stripped {
    fn factorize(&mut self, d: &[f64], delta: f64) -> Result<(), String> {
        let n = d.len();
        for (entry, &value) in self.diag[..n].iter_mut().zip(d) {
            *entry = -value;
        }
        self.diag[n..].fill(delta);
        for leaf in &mut self.leaves {
            let pivot = self.diag[leaf.node];
            leaf.multiplier = leaf.value / pivot;
            self.diag[leaf.neighbor] -= leaf.value * leaf.multiplier;
            if !leaf.multiplier.is_finite() || !self.diag[leaf.neighbor].is_finite() {
                return Err("Invalid leaf pivot".into());
            }
        }
        let nc = self.cols;
        for (entry, &v) in self.packed.iter_mut().zip(&self.kept) {
            *entry = self.diag[v];
        }
        for v in &mut self.packed[..nc] {
            *v = -*v;
        }
        self.core.factorize(&self.packed[..nc], &self.packed[nc..])
    }

    fn solve(&mut self, rhs: &[f64], out: &mut [f64], refine: bool) {
        out.copy_from_slice(rhs);
        for leaf in &self.leaves {
            out[leaf.neighbor] -= leaf.multiplier * out[leaf.node];
        }
        for (entry, &v) in self.packed.iter_mut().zip(&self.kept) {
            *entry = out[v];
        }
        self.core.solve(&self.packed, &mut self.solution, refine);
        for (&entry, &v) in self.solution.iter().zip(&self.kept) {
            out[v] = entry;
        }
        for leaf in self.leaves.iter().rev() {
            out[leaf.node] =
                (-leaf.value).mul_add(out[leaf.neighbor], out[leaf.node]) / self.diag[leaf.node];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(a: CscMatrix, should_reduce: bool) {
        for budget in [None, Some(0), Some(1 << 24)] {
            check_backend(&a, should_reduce, budget);
        }
    }
    fn check_backend(a: &CscMatrix, should_reduce: bool, budget: Option<usize>) {
        let (n, m) = (a.num_cols, a.num_rows);
        let mut system = ReducedSystem::new(a, true, budget).unwrap();
        assert_eq!(matches!(system.system, System::Stripped(_)), should_reduce);
        #[cfg(xepa_accelerate)]
        if let System::Stripped(reduced) = &system.system {
            let usable = reduced.cols > 0 && reduced.cols < reduced.kept.len();
            assert_eq!(
                matches!(reduced.core, Factor::Native { .. }),
                usable && budget == Some(1 << 24)
            );
        }
        for run in 0..5 {
            let d: Vec<_> = (0..n).map(|i| (i + 1) as f64 / (1 + run) as f64).collect();
            let delta = 0.002 * (1 + run) as f64;
            system.factorize(a, &d, delta).unwrap();
            for k in 1..4 {
                system.refine = k != 2;
                let rhs: Vec<_> = (0..m + n).map(|i| ((i + k) * 7 % 13) as f64 - 5.).collect();
                let mut x = vec![0.; m + n];
                system.solve(&rhs, &mut x);
                let mut y = vec![0.; m + n];
                a.mul_transpose_vec(&x[n..], &mut y[..n]);
                a.mul_vec(&x[..n], &mut y[n..]);
                for i in 0..m + n {
                    y[i] += x[i] * if i < n { -d[i] } else { delta };
                    assert!(
                        (y[i] - rhs[i]).abs() < 1e-9,
                        "row {i}: {} != {}",
                        y[i],
                        rhs[i]
                    );
                }
            }
        }
    }

    #[test]
    fn leaf_chain_and_shared_slacks_are_reconstructed() {
        // 2x2 core with a pendant chain, two slacks, and an isolated variable.
        check(
            CscMatrix {
                num_rows: 4,
                num_cols: 7,
                col_ptrs: vec![0, 2, 5, 7, 8, 9, 10, 10],
                row_indices: vec![0, 1, 0, 1, 2, 2, 3, 3, 1, 1],
                values: vec![1., 1., 2., -1., 1., 3., 2., -1., 1., -2.],
            },
            true,
        );
    }

    #[test]
    fn isolated_stars_keep_one_diagonal() {
        check(
            CscMatrix {
                num_rows: 2,
                num_cols: 3,
                col_ptrs: vec![0, 1, 2, 3],
                row_indices: vec![0, 0, 1],
                values: vec![1., -1., 2.],
            },
            true,
        );
    }

    #[test]
    fn fully_coupled_system_keeps_original_factorization() {
        check(
            CscMatrix {
                num_rows: 2,
                num_cols: 2,
                col_ptrs: vec![0, 2, 4],
                row_indices: vec![0, 1, 0, 1],
                values: vec![1., 2., 3., 4.],
            },
            false,
        );
    }
}
