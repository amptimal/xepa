//! Hybrid node selection. Estimates guide search only. The open tree
//! remains a heap ordered by certified bounds, even during an estimate dive.
use super::{BinaryHeap, Node};

#[derive(Default)]
pub(super) struct Selector {
    choices: usize,
    candidates: Vec<Node>,
}

impl Selector {
    /// Alternate exact best-bound selection with best estimate among a
    /// bounded sample of the lowest-bound subtrees. Return all siblings
    /// before the caller reads the global lower bound.
    pub fn pop(&mut self, heap: &mut BinaryHeap<Node>, best_bound: bool) -> Option<Node> {
        if best_bound || heap.len() < 2 {
            return heap.pop();
        }
        self.choices += 1;
        if self.choices.is_multiple_of(2) {
            return heap.pop();
        }
        for _ in 0..heap.len().min(24) {
            self.candidates.push(heap.pop().unwrap());
        }
        let mut best = 0;
        for i in 1..self.candidates.len() {
            if score(&self.candidates[i]) < score(&self.candidates[best]) {
                best = i;
            }
        }
        let selected = self.candidates.swap_remove(best);
        heap.extend(self.candidates.drain(..));
        Some(selected)
    }
}

fn score(node: &Node) -> f64 {
    node.lower_bound.max(node.local_bounds.estimate)
}

/// Periodically visit the proof frontier, leaving a full 15–30 levels
/// for warm dives between these visits.
pub(super) fn plunge_limit(seeking: bool, explored: usize) -> usize {
    if seeking {
        30
    } else if explored % 64 < 4 {
        0
    } else {
        15
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: usize, lower_bound: f64, estimate: f64) -> Node {
        let mut n = Node {
            id,
            lower_bound,
            parent: None,
            depth: 0,
            branch_dir: crate::branching::BranchDirection::Down,
            branch_var: None,
            branch_value: 0.,
            local_bounds: Default::default(),
        };
        n.local_bounds.estimate = estimate;
        n
    }

    #[test]
    fn dives_preserve_all_open_bounds_and_alternate_with_proof_steps() {
        let mut queue: BinaryHeap<_> = (0..100)
            .map(|i| node(i, i as f64, if i == 17 { 18. } else { 200. }))
            .collect();
        let mut chooser = Selector::default();
        let selected = chooser.pop(&mut queue, false).unwrap();
        assert_eq!(selected.id, 17);
        assert_eq!(selected.lower_bound, 17.);
        assert_eq!(queue.peek().unwrap().lower_bound, 0.);
        assert_eq!(chooser.pop(&mut queue, false).unwrap().id, 0);
        let rest: Vec<_> = std::iter::from_fn(|| chooser.pop(&mut queue, true))
            .map(|n| n.id)
            .collect();
        assert_eq!(rest, (1..100).filter(|&i| i != 17).collect::<Vec<_>>());
        assert_eq!(plunge_limit(true, 256), 30);
        assert_eq!(plunge_limit(false, 256), 0);
        assert_eq!(plunge_limit(false, 260), 15);
    }
}
