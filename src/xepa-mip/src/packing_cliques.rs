//! Rank-one subset-row cuts without expanding long packing rows into
//! quadratic-size conflict graphs. If three sets each permit one selection,
//! the items belonging to at least two sets form a clique. The LP support
//! determines only which triples to try, never which items are valid.
use super::{
    Cut, Integrality, LpProblem,
    cuts::{CutSense, CutType},
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
use xepa_core::CsrMatrix;

#[derive(Default)]
pub(super) struct PackingRows(Vec<Vec<usize>>);

impl PackingRows {
    pub(super) fn build(p: &LpProblem, csr: &CsrMatrix) -> Self {
        let mut sets = Vec::new();
        for i in 0..p.num_rows {
            let (ids, a) = csr.row_slice(i);
            if ids.len() < 2 || ids.len() > 8192 {
                continue;
            }
            for (s, rhs) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
                if !rhs.is_finite()
                    || rhs <= 0.
                    || !ids
                        .iter()
                        .zip(a)
                        .all(|(&j, &v)| p.col_lower[j] >= 0. && s * v >= 0.)
                {
                    continue;
                }
                let mut set: Vec<_> = ids
                    .iter()
                    .zip(a)
                    .filter_map(|(&j, &v)| {
                        let c = s * v;
                        (p.integrality[j] != Integrality::Continuous
                            && p.col_upper[j] <= 1.
                            && c > 0.
                            && (c + c).next_down() > rhs.next_up())
                        .then_some(j)
                    })
                    .collect();
                set.sort_unstable();
                set.dedup();
                if set.len() >= 2 {
                    sets.push(set);
                }
            }
        }
        Self(sets)
    }

    pub(super) fn separate(&self, x: &[f64], deadline: Instant) -> Vec<Cut> {
        if self.0.len() < 3 || Instant::now() >= deadline {
            return Vec::new();
        }
        let mut incident = BTreeMap::<usize, Vec<usize>>::new();
        for (i, set) in self.0.iter().enumerate() {
            if i % 256 == 0 && Instant::now() >= deadline {
                return Vec::new();
            }
            for &j in set {
                if x[j] > 1e-6 && x[j] < 1. - 1e-6 {
                    incident.entry(j).or_default().push(i);
                }
            }
        }
        // A violated triple needs fractional mass in all three pairs.
        // Orient by row ID to enumerate each triangle once.
        let mut edges = BTreeMap::new();
        let mut budget = 100_000usize;
        for (index, (j, sets)) in incident.into_iter().enumerate() {
            if index % 256 == 0 && Instant::now() >= deadline {
                return Vec::new();
            }
            if sets.len() > 64 {
                continue;
            }
            for (pos, &i) in sets.iter().enumerate() {
                for &k in &sets[pos + 1..] {
                    *edges.entry((i, k)).or_insert(0.) += x[j];
                    budget -= 1;
                    if budget == 0 {
                        return Vec::new();
                    }
                }
            }
        }
        let mut sums = BTreeSet::new();

        let mut candidates = Vec::new();
        let mut visits = 0;
        for (&(i, j), &ij) in &edges {
            for (&(_, k), &jk) in edges.range((j, 0)..=(j, usize::MAX)) {
                visits += 1;
                if visits > 100_000 || (visits % 256 == 0 && Instant::now() >= deadline) {
                    break;
                }
                if let Some(&ik) = edges.get(&(i, k))
                    && ij + ik + jk > 1. + 1e-6
                {
                    candidates.push((ij + ik + jk, [i, j, k]));
                }
            }
            if visits > 100_000 || Instant::now() >= deadline {
                break;
            }
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        if candidates.is_empty() || Instant::now() >= deadline {
            return Vec::new();
        }
        let mut multiplicity = vec![0u8; x.len()];
        let mut touched = Vec::new();
        for (_, triple) in candidates.into_iter().take(256) {
            if Instant::now() >= deadline || sums.len() >= 32 {
                break;
            }
            touched.clear();
            for i in triple {
                for &j in &self.0[i] {
                    if multiplicity[j] == 0 {
                        touched.push(j);
                    }
                    multiplicity[j] += 1;
                }
            }
            let mut ids: Vec<_> = touched
                .iter()
                .filter_map(|&j| (std::mem::take(&mut multiplicity[j]) >= 2).then_some(j))
                .collect();
            if ids.len() >= 3 && ids.iter().map(|&j| x[j]).sum::<f64>() > 1. + 1e-6 {
                ids.sort_unstable();
                sums.insert(ids);
            }
        }
        sums.into_iter()
            .map(|indices| {
                let mut cut = Cut {
                    coefficients: vec![1.; indices.len()],
                    indices,
                    rhs: 1.,
                    sense: CutSense::Le,
                    cut_type: CutType::Clique,
                    efficacy: 0.,
                    age: 0,
                };
                cut.efficacy = cut.normalized_efficacy(x);
                cut
            })
            .collect()
    }
}
