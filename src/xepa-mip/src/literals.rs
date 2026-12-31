//! Persistent at-most-one constraints. Literal 2*j+b means x[j] == b.
//! A true member implies the complement of every other member. Storing
//! membership rather than all pairs keeps large cliques linear in size.
use super::{Cut, Integrality, LpProblem};
use std::sync::Arc;
use std::time::Instant;

#[derive(Default)]
struct CliqueData {
    rows: Vec<Vec<usize>>,
    membership: Vec<Vec<usize>>,
}

pub(crate) struct Cliques {
    data: Arc<CliqueData>,
    seen: Vec<bool>,
    queue: Vec<usize>,
}

impl Default for Cliques {
    fn default() -> Self {
        Self {
            data: Arc::new(CliqueData::default()),
            seen: Vec::new(),
            queue: Vec::new(),
        }
    }
}

/// Zero-copy clone of immutable clique storage; each worker owns only lightweight
/// reusable propagation scratch (`seen` / `queue`).
impl Clone for Cliques {
    fn clone(&self) -> Self {
        Self {
            data: Arc::clone(&self.data),
            seen: vec![false; self.data.membership.len()],
            queue: Vec::new(),
        }
    }
}

impl Cliques {
    fn add_to(data: &mut CliqueData, members: Vec<usize>) {
        let id = data.rows.len();
        for &lit in &members {
            data.membership[lit].push(id);
        }
        data.rows.push(members);
    }

    pub(crate) fn build(p: &LpProblem, implications: &[Cut], until: Instant) -> Self {
        if p.num_cols > 65536 || p.a_matrix.nnz() > 1_000_000 || Instant::now() >= until {
            return Self::default();
        }
        let binary = |j: usize| {
            p.integrality[j] != Integrality::Continuous
                && p.col_lower[j] == 0.
                && p.col_upper[j] == 1.
        };
        let mut data = CliqueData {
            rows: Vec::new(),
            membership: vec![Vec::new(); 2 * p.num_cols],
        };
        // Preserve directed binary implications found by root probing.
        for cut in implications {
            if let [i, j] = cut.indices[..]
                && i != j
                && binary(i)
                && binary(j)
                && matches!(cut.sense, super::cuts::CutSense::Le)
                && let [a, b] = cut.coefficients[..]
            {
                for x in 0..=1 {
                    for y in 0..=1 {
                        let lhs = a * x as f64 + b * y as f64;
                        if lhs > cut.rhs + 1e-6 * (1. + a.abs() + b.abs()) {
                            Self::add_to(&mut data, vec![2 * i + x, 2 * j + y]);
                        }
                    }
                }
            }
        }
        let csr = p.a_matrix.to_csr();
        for i in 0..p.num_rows {
            if i % 256 == 0 && Instant::now() >= until {
                break;
            }
            let (cols, vals) = csr.row_slice(i);
            if cols.len() < 2
                || !cols.iter().all(|&j| binary(j))
                || !vals.iter().all(|v| v.abs() == 1.)
            {
                continue;
            }
            for (sign, rhs) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
                if !rhs.is_finite() || rhs.fract() != 0. {
                    continue;
                }
                let neg = vals.iter().filter(|&&a| a * sign < 0.).count();
                if rhs + neg as f64 == 1. {
                    Self::add_to(
                        &mut data,
                        cols.iter()
                            .zip(vals)
                            .map(|(&j, &a)| 2 * j + usize::from(sign * a > 0.))
                            .collect(),
                    );
                }
            }
        }
        let n_lits = data.membership.len();
        Self {
            data: Arc::new(data),
            seen: vec![false; n_lits],
            queue: Vec::new(),
        }
    }

    // A partial closure is safe. Each appended bound follows independently
    // from existing bounds and one validated row.
    pub(crate) fn propagate(&mut self, bounds: &mut Vec<(usize, f64, f64)>) -> bool {
        if self.data.rows.is_empty() || bounds.is_empty() {
            return true;
        }
        let mut valid = true;
        for &(j, l, u) in bounds.iter() {
            if self.data.membership[2 * j].is_empty() && self.data.membership[2 * j + 1].is_empty()
            {
                continue;
            }
            let lit = if l >= 1. {
                2 * j + 1
            } else if u <= 0. {
                2 * j
            } else {
                continue;
            };
            if self.seen[lit ^ 1] {
                valid = false;
                break;
            }
            if !std::mem::replace(&mut self.seen[lit], true) {
                self.queue.push(lit);
            }
        }
        let mut work = 0;
        let mut head = 0;
        'closure: while valid && head < self.queue.len() {
            let lit = self.queue[head];
            head += 1;
            for &id in &self.data.membership[lit] {
                for &peer in &self.data.rows[id] {
                    work += 1;
                    if work > 8192 {
                        break 'closure;
                    }
                    if lit == peer {
                        continue;
                    }
                    if self.seen[peer] {
                        valid = false;
                        break 'closure;
                    }
                    let forced = peer ^ 1;
                    if !std::mem::replace(&mut self.seen[forced], true) {
                        let value = (forced & 1) as f64;
                        self.queue.push(forced);
                        bounds.push((forced / 2, value, value));
                    }
                }
            }
        }
        for lit in self.queue.drain(..) {
            self.seen[lit] = false;
        }
        valid
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transitive_conflict_and_sibling_reset() {
        let mut data = CliqueData {
            rows: Vec::new(),
            membership: vec![vec![]; 8],
        };
        Cliques::add_to(&mut data, vec![1, 3, 5]);
        Cliques::add_to(&mut data, vec![2, 6]);
        let mut graph = Cliques {
            data: Arc::new(data),
            seen: vec![false; 8],
            queue: Vec::new(),
        };
        assert!(!graph.propagate(&mut vec![(0, 1., 1.), (3, 0., 0.)]));
        let mut sibling = vec![(0, 1., 1.)];
        assert!(graph.propagate(&mut sibling));
        assert_eq!(
            sibling,
            [(0, 1., 1.), (1, 0., 0.), (2, 0., 0.), (3, 1., 1.)]
        );
        let mut opposite = vec![(0, 0., 0.)];
        assert!(graph.propagate(&mut opposite));
        assert_eq!(opposite.len(), 1);
        // Zero-copy clone shares the exact same Arc backing storage.
        let cloned = graph.clone();
        assert!(Arc::ptr_eq(&graph.data, &cloned.data));
    }
}
