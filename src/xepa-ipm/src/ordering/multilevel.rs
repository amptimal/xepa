//! Weighted graph contraction, balanced edge bisection and vertex separation.
//! Local vertex IDs follow the incoming AMD order. Preserve that order on
//! both sides and in the separator when descending into smaller subgraphs.
use super::Graph;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use xepa_core::execution::cancelled;

struct Level {
    weight: Vec<usize>,
    ptr: Vec<usize>,
    edge: Vec<(u32, u32)>,
}

impl Level {
    fn induced(g: &mut Graph, nodes: &[usize]) -> Self {
        for (i, &v) in nodes.iter().enumerate() {
            g.distance[v] = i;
        }
        let mut level = Self {
            weight: vec![1; nodes.len()],
            ptr: vec![0],
            edge: Vec::new(),
        };
        for &v in nodes {
            for &w in &g.edges[g.offsets[v]..g.offsets[v + 1]] {
                if g.distance[w] != usize::MAX {
                    level.edge.push((g.distance[w] as u32, 1));
                }
            }
            level.ptr.push(level.edge.len());
        }
        for &v in nodes {
            g.distance[v] = usize::MAX;
        }
        level
    }

    fn neighbors(&self, i: usize) -> &[(u32, u32)] {
        &self.edge[self.ptr[i]..self.ptr[i + 1]]
    }

    /// Heavy-edge matching, favoring the lower-degree neighbor on ties.
    /// Cap cluster weight so a coarse vertex cannot dominate the bisection.
    fn contract(&self) -> Option<(Self, Vec<usize>)> {
        let n = self.weight.len();
        let max_weight = (self.weight.iter().sum::<usize>() / 32).max(2);
        let mut parent = vec![usize::MAX; n];
        let mut pairs = Vec::with_capacity(n.div_ceil(2));
        for v in 0..n {
            if parent[v] != usize::MAX {
                continue;
            }
            parent[v] = pairs.len();
            let mate = self
                .neighbors(v)
                .iter()
                .map(|&(j, w)| (j as usize, w))
                .filter(|&(j, _)| {
                    parent[j] == usize::MAX && self.weight[v] + self.weight[j] <= max_weight
                })
                .max_by_key(|&(j, w)| (w, Reverse(self.neighbors(j).len()), Reverse(j)))
                .map(|(j, _)| j);
            if let Some(j) = mate {
                parent[j] = pairs.len();
            }
            pairs.push((v, mate));
        }
        if pairs.len() * 10 >= 9 * n {
            return None;
        }
        let mut coarse = Self {
            weight: Vec::with_capacity(pairs.len()),
            ptr: vec![0],
            edge: Vec::new(),
        };
        let mut pos = vec![usize::MAX; pairs.len()];
        for (i, (v, mate)) in pairs.into_iter().enumerate() {
            let mut size = 0;
            let start = coarse.edge.len();
            for u in std::iter::once(v).chain(mate) {
                size += self.weight[u];
                for &(j, w) in self.neighbors(u) {
                    let k = parent[j as usize];
                    if i == k {
                        continue;
                    }
                    if pos[k] == usize::MAX || pos[k] < start {
                        pos[k] = coarse.edge.len();
                        coarse.edge.push((k as u32, w));
                    } else {
                        let count = &mut coarse.edge[pos[k]].1;
                        *count = count.checked_add(w)?;
                    }
                }
            }
            coarse.ptr.push(coarse.edge.len());
            coarse.weight.push(size);
        }
        Some((coarse, parent))
    }

    /// Grow a connected part by repeatedly taking the strongest boundary
    /// connection. Restart at the first unused vertex on disconnected input.
    fn grow(&self, seed: usize) -> Vec<bool> {
        let n = self.weight.len();
        let total = self.weight.iter().sum::<usize>();
        let mut side = vec![false; n];
        let mut score = vec![0_u64; n];
        let mut queue = BinaryHeap::from([(0_u64, Reverse(seed))]);
        let mut size = 0;
        let mut first = 0;
        while 2 * size < total {
            let v = if let Some((_, Reverse(v))) = queue.pop() {
                if side[v] {
                    continue;
                }
                v
            } else {
                while side[first] {
                    first += 1;
                }
                first
            };
            side[v] = true;
            size += self.weight[v];
            for &(j, w) in self.neighbors(v) {
                let j = j as usize;
                if !side[j] {
                    score[j] += u64::from(w);
                    queue.push((score[j], Reverse(j)));
                }
            }
        }
        side
    }

    fn gain(&self, v: usize, side: &[bool]) -> i64 {
        self.neighbors(v)
            .iter()
            .map(|&(j, w)| {
                if side[j as usize] == side[v] {
                    -i64::from(w)
                } else {
                    i64::from(w)
                }
            })
            .sum()
    }

    /// Fiduccia-Mattheyses passes. Each vertex moves at most once per
    /// pass. Roll back the suffix after the best balanced prefix.
    fn refine(&self, side: &mut [bool]) {
        let total = self.weight.iter().sum::<usize>();
        let mut size: usize = self
            .weight
            .iter()
            .zip(side.iter())
            .filter(|(_, s)| **s)
            .map(|(w, _)| *w)
            .sum();
        for _ in 0..4 {
            if cancelled() {
                return;
            }
            let n = side.len();
            let mut gain: Vec<_> = (0..n).map(|v| self.gain(v, side)).collect();
            let mut movable = vec![true; n];
            let mut queue = BinaryHeap::new();
            for (v, &g) in gain.iter().enumerate() {
                if self
                    .neighbors(v)
                    .iter()
                    .any(|&(j, _)| side[j as usize] != side[v])
                {
                    queue.push((g, Reverse(v)));
                }
            }
            let mut path = Vec::new();
            let (mut sum, mut best, mut keep) = (0_i64, 0_i64, 0);
            while let Some((g, Reverse(v))) = queue.pop() {
                if !movable[v] || gain[v] != g {
                    continue;
                }
                let after = if side[v] {
                    size - self.weight[v]
                } else {
                    size + self.weight[v]
                };
                if after.min(total - after) * 5 < 2 * total {
                    continue;
                }
                movable[v] = false;
                path.push(v);
                side[v] = !side[v];
                size = after;
                sum += g;
                if sum > best {
                    best = sum;
                    keep = path.len();
                }
                if path.len() - keep > 64 + n / 128 {
                    break;
                }
                for &(j, w) in self.neighbors(v) {
                    let j = j as usize;
                    if !movable[j] {
                        continue;
                    }
                    let delta = 2 * i64::from(w);
                    gain[j] += if side[j] == side[v] { -delta } else { delta };
                    queue.push((gain[j], Reverse(j)));
                }
            }
            for &v in &path[keep..] {
                size = if side[v] {
                    size - self.weight[v]
                } else {
                    size + self.weight[v]
                };
                side[v] = !side[v];
            }
            if keep == 0 {
                break;
            }
        }
    }

    fn bisect(&self) -> Option<Vec<bool>> {
        if cancelled() {
            return None;
        }
        let n = self.weight.len();
        let mut side = if n >= 200
            && let Some((next, parent)) = self.contract()
        {
            let coarse = next.bisect()?;
            parent.iter().map(|&v| coarse[v]).collect()
        } else {
            let trials = if n < 200 { 6 } else { 1 };
            (0..trials)
                .map(|k| self.grow(k * n / trials))
                .min_by_key(|s| {
                    (0..n)
                        .filter(|&i| s[i])
                        .map(|i| {
                            self.neighbors(i)
                                .iter()
                                .filter(|&&(j, _)| !s[j as usize])
                                .map(|&(_, w)| u64::from(w))
                                .sum::<u64>()
                        })
                        .sum::<u64>()
                })?
        };
        self.refine(&mut side);
        Some(side)
    }

    /// Cover cross edges by repeatedly taking the vertex incident to
    /// most uncovered edges. No edge may connect the resulting children.
    fn separate(&self, side: &[bool]) -> Vec<bool> {
        let mut degree: Vec<_> = (0..side.len())
            .map(|i| {
                self.neighbors(i)
                    .iter()
                    .filter(|&&(j, _)| side[j as usize] != side[i])
                    .count()
            })
            .collect();
        let mut queue: BinaryHeap<_> = degree
            .iter()
            .enumerate()
            .filter(|(_, d)| **d > 0)
            .map(|(i, &d)| (d, Reverse(i)))
            .collect();
        let mut sep = vec![false; side.len()];
        while let Some((d, Reverse(i))) = queue.pop() {
            if sep[i] || degree[i] != d {
                continue;
            }
            sep[i] = true;
            for &(j, _) in self.neighbors(i) {
                let j = j as usize;
                if !sep[j] && side[j] != side[i] {
                    degree[j] -= 1;
                    if degree[j] > 0 {
                        queue.push((degree[j], Reverse(j)));
                    }
                }
            }
        }
        sep
    }
}

impl Graph {
    fn induced_subgraph(&mut self, nodes: &[usize]) -> Self {
        let k = nodes.len();
        for (i, &v) in nodes.iter().enumerate() {
            self.distance[v] = i;
        }
        let mut offsets = Vec::with_capacity(k + 1);
        let mut edges = Vec::new();
        offsets.push(0);
        for &v in nodes {
            for &w in &self.edges[self.offsets[v]..self.offsets[v + 1]] {
                let pos = self.distance[w];
                if pos != usize::MAX {
                    edges.push(pos);
                }
            }
            offsets.push(edges.len());
        }
        for &v in nodes {
            self.distance[v] = usize::MAX;
        }
        Self {
            offsets,
            edges,
            distance: vec![usize::MAX; k],
            queue: Vec::with_capacity(k),
        }
    }

    pub(super) fn multilevel(&mut self, nodes: &[usize], out: &mut Vec<usize>) -> Option<()> {
        if cancelled() {
            return None;
        }
        if nodes.len() < 200 {
            out.extend_from_slice(nodes);
            return Some(());
        }
        let level = Level::induced(self, nodes);
        let side = level.bisect()?;
        let sep = level.separate(&side);
        drop(level);
        let mut parts = [Vec::new(), Vec::new(), Vec::new()];
        for (i, &v) in nodes.iter().enumerate() {
            parts[if sep[i] { 2 } else { usize::from(side[i]) }].push(v);
        }
        if parts[0].len().min(parts[1].len()) < nodes.len() / 4 || parts[2].len() > nodes.len() / 6
        {
            self.order(nodes, 0, out);
        } else if nodes.len() >= 2048 && rayon::current_num_threads() > 1 {
            // Deterministic parallel recursive nested dissection via independent induced subgraphs.
            let mut left_g = self.induced_subgraph(&parts[0]);
            let mut right_g = self.induced_subgraph(&parts[1]);
            let left_ids: Vec<usize> = (0..parts[0].len()).collect();
            let right_ids: Vec<usize> = (0..parts[1].len()).collect();
            let mut left_out = Vec::with_capacity(parts[0].len());
            let mut right_out = Vec::with_capacity(parts[1].len());
            let (rl, rr) = rayon::join(
                || left_g.multilevel(&left_ids, &mut left_out),
                || right_g.multilevel(&right_ids, &mut right_out),
            );
            rl?;
            rr?;
            out.extend(left_out.into_iter().map(|i| parts[0][i]));
            out.extend(right_out.into_iter().map(|i| parts[1][i]));
            out.extend_from_slice(&parts[2]);
        } else {
            self.multilevel(&parts[0], out)?;
            self.multilevel(&parts[1], out)?;
            out.extend_from_slice(&parts[2]);
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_contraction_and_refinement_keep_a_true_vertex_separator() {
        for (width, height) in [(31, 37), (1, 500), (48, 48)] {
            let n = width * height;
            let mut ptr = vec![0];
            let mut idx = Vec::new();
            for i in 0..n {
                idx.push(i);
                if (i + 1) % width != 0 {
                    idx.push(i + 1);
                }
                if i + width < n {
                    idx.push(i + width);
                }
                ptr.push(idx.len());
            }
            let mut g = Graph::new(&ptr, &idx);
            let vs: Vec<_> = (0..n).collect();
            let level = Level::induced(&mut g, &vs);
            let (c, parents) = level.contract().unwrap();
            assert_eq!(c.weight.iter().sum::<usize>(), n);
            assert!(c.weight.len() < n);
            let weight = c.edge.iter().map(|&(_, w)| w as usize).sum::<usize>();
            let external = (0..n)
                .map(|i| {
                    level
                        .neighbors(i)
                        .iter()
                        .filter(|&&(j, _)| parents[i] != parents[j as usize])
                        .count()
                })
                .sum::<usize>();
            assert_eq!(weight, external);
            let s = level.bisect().unwrap();
            let cover = level.separate(&s);
            let mut sizes = [0; 2];
            for i in 0..n {
                if cover[i] {
                    continue;
                }
                sizes[s[i] as usize] += 1;
                for &(j, _) in level.neighbors(i) {
                    assert!(cover[j as usize] || s[i] == s[j as usize]);
                }
            }
            assert!(sizes.into_iter().min().unwrap() >= n / 4);
            let mut a = vec![];
            let mut b = vec![];
            g.multilevel(&vs, &mut a).unwrap();
            g.multilevel(&vs, &mut b).unwrap();
            assert_eq!(a, b);
            a.sort_unstable();
            assert_eq!(a, vs);
        }
    }

    #[test]
    fn isolates_and_star_graphs_keep_all_ids() {
        for star in [false, true] {
            let n = 500;
            let mut ptr = vec![0];
            let mut idx = vec![];
            for v in 0..n {
                if star && v == 0 {
                    idx.extend(1..n);
                }
                ptr.push(idx.len());
            }
            let mut graph = Graph::new(&ptr, &idx);
            let mut order = vec![];
            let ids: Vec<_> = (0..n).rev().collect();
            graph.multilevel(&ids, &mut order).unwrap();
            order.sort_unstable();
            assert!(order.into_iter().eq(0..n));
        }
    }

    #[test]
    fn parallel_multilevel_is_deterministic_on_large_grid() {
        let (width, height) = (64, 64);
        let n = width * height;
        let mut ptr = vec![0];
        let mut idx = Vec::new();
        for i in 0..n {
            idx.push(i);
            if (i + 1) % width != 0 {
                idx.push(i + 1);
            }
            if i + width < n {
                idx.push(i + width);
            }
            ptr.push(idx.len());
        }
        let mut g = Graph::new(&ptr, &idx);
        let vs: Vec<_> = (0..n).collect();
        let mut a = Vec::new();
        let mut b = Vec::new();
        g.multilevel(&vs, &mut a).unwrap();
        g.multilevel(&vs, &mut b).unwrap();
        assert_eq!(a, b);
        a.sort_unstable();
        assert_eq!(a, vs);
    }
}
