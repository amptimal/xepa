//! Proof-only work exchange. A node is owned by exactly one heap, local
//! deque or active worker. Restricted primal neighborhoods never join.
//! The coordinator collects every remaining deque before computing a bound.
use super::*;
use crossbeam_deque::{Steal, Stealer, Worker};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

const MAX_PROOFS: usize = 128;
const MAX_SHARED_CUTS: usize = 128;

#[derive(Clone)]
enum Proof {
    Clause(domain::Clause),
    Inequality(Arc<Cut>),
}

struct Shared {
    proofs: Mutex<Vec<(usize, Proof)>>,
    published: AtomicUsize,
    /// Global high-efficacy cuts shared live mid-epoch across proof workers.
    cuts: Mutex<Vec<(usize, Cut)>>,
    published_cuts: AtomicUsize,
    queues: Vec<Stealer<Node>>,
    objective: AtomicU64,
    incumbent: Mutex<Option<Arc<MipSolution>>>,
}

pub(crate) struct Exchange {
    shared: Arc<Shared>,
    ready: Worker<Node>,
    index: usize,
    clauses: usize,
    rows: usize,
    cuts_seen: usize,
    read: usize,
    read_cuts: usize,
    visits: usize,
}

impl Exchange {
    pub(super) fn create(n: usize, incumbent: f64) -> Vec<Self> {
        let queues: Vec<_> = (0..n).map(|_| Worker::new_lifo()).collect();
        let shared = Arc::new(Shared {
            proofs: Mutex::default(),
            published: AtomicUsize::new(0),
            cuts: Mutex::default(),
            published_cuts: AtomicUsize::new(0),
            queues: queues.iter().map(Worker::stealer).collect(),
            objective: AtomicU64::new(incumbent.to_bits()),
            incumbent: Mutex::default(),
        });
        queues
            .into_iter()
            .enumerate()
            .map(|(index, ready)| Self {
                shared: shared.clone(),
                ready,
                index,
                clauses: 0,
                rows: 0,
                cuts_seen: 0,
                read: 0,
                read_cuts: 0,
                visits: 0,
            })
            .collect()
    }

    fn next(&self) -> Option<(Node, bool)> {
        if let Some(node) = self.ready.pop() {
            return Some((node, false));
        }
        for offset in 1..self.shared.queues.len() {
            let peer = (self.index + offset) % self.shared.queues.len();
            if let Steal::Success(node) = self.shared.queues[peer].steal() {
                return Some((node, true));
            }
        }
        None
    }

    // An atomic read avoids contention at ordinary nodes. Only improvements
    // enter the mutex. Store the witness before publishing its value.
    fn synchronize(&self, tree: &mut MipSolver) {
        let value = tree.best_objective;
        let shared = f64::from_bits(self.shared.objective.load(Ordering::Acquire));
        if value < shared
            && let Some(candidate) = &tree.best_solution
            && candidate.objective == value
            && verified(&tree.problem, candidate)
            && heuristics::valid_incumbent(&tree.problem, &candidate.x)
        {
            let mut slot = self.shared.incumbent.lock().unwrap();
            if value < f64::from_bits(self.shared.objective.load(Ordering::Relaxed)) {
                *slot = Some(Arc::new(candidate.clone()));
                self.shared
                    .objective
                    .store(value.to_bits(), Ordering::Release);
            }
        } else if value > shared {
            let solution = self.shared.incumbent.lock().unwrap().clone();
            if let Some(s) = solution
                && s.objective < value
            {
                tree.install_incumbent(s.x.clone(), s.objective);
                tree.stats.incumbent_receives += 1;
            }
        }
    }

    // Workers inherit the same root database. The cursor starts beyond
    // that prefix. Imported entries are consumed before advancing it,
    // so peers never republish one another's clauses.
    pub(super) fn attach(mut self, domain: &domain::Domain, cut_prefix: usize) -> Self {
        self.clauses = domain.count();
        self.rows = domain.numeric_count();
        self.cuts_seen = cut_prefix;
        self
    }

    /// Live mid-epoch sharing of sparse global cuts (`<= 32` nonzeros) across proof workers.
    fn relay_cuts(&mut self, tree: &mut MipSolver) {
        let cur_len = tree.cut_pool.len();
        let has_new = cur_len > self.cuts_seen;
        if !has_new && self.read_cuts == self.shared.published_cuts.load(Ordering::Acquire) {
            return;
        }
        let Ok(mut log) = self.shared.cuts.try_lock() else {
            return;
        };
        if has_new && log.len() < MAX_SHARED_CUTS {
            for cut in &tree.cut_pool.cuts()[self.cuts_seen..] {
                if log.len() == MAX_SHARED_CUTS {
                    break;
                }
                if cut.indices.len() <= 32 && cut.efficacy >= 1e-3 {
                    log.push((self.index, cut.clone()));
                }
            }
            self.shared
                .published_cuts
                .store(log.len(), Ordering::Release);
        }
        let incoming: Vec<Cut> = log[self.read_cuts..]
            .iter()
            .filter(|(source, _)| *source != self.index)
            .map(|(_, c)| c.clone())
            .collect();
        self.read_cuts = log.len();
        drop(log);
        let n_cols = tree.problem.num_cols;
        for cut in incoming {
            tree.cut_pool.add(cut, n_cols);
        }
        self.cuts_seen = tree.cut_pool.len();
    }

    fn relay(&mut self, tree: &mut MipSolver) {
        let d = &mut tree.domain;
        let added = d.count() != self.clauses || d.numeric_count() != self.rows;
        if !added && self.read == self.shared.published.load(Ordering::Acquire) {
            return;
        }
        let Ok(mut log) = self.shared.proofs.try_lock() else {
            return;
        };
        if added && log.len() < MAX_PROOFS {
            // Use only the same global deductions accepted by the epoch
            // coordinator. Neither a local LP cut nor a path bound qualifies.
            for c in d.export(self.clauses) {
                if log.len() == MAX_PROOFS {
                    break;
                }
                if c.len() <= 8 {
                    log.push((self.index, Proof::Clause(c)));
                }
            }
            for row in d.export_rows(self.rows) {
                if log.len() == MAX_PROOFS {
                    break;
                }
                if row.indices.len() <= 24 {
                    log.push((self.index, Proof::Inequality(row)));
                }
            }
            self.shared.published.store(log.len(), Ordering::Release);
        }
        let incoming: Vec<_> = log[self.read..]
            .iter()
            .filter(|(source, _)| *source != self.index)
            .map(|(_, proof)| proof.clone())
            .collect();
        self.read = log.len();
        drop(log);
        let before = d.count() + d.numeric_count();
        let generated = d.stats.numeric_learned;
        for proof in incoming {
            match proof {
                Proof::Clause(c) => d.add(&tree.problem, c),
                Proof::Inequality(row) => d.accept(row),
            }
        }
        d.stats.numeric_learned = generated;
        self.clauses = d.count();
        self.rows = d.numeric_count();
        tree.stats.proof_receives += self.clauses + self.rows - before;
    }

    pub(crate) fn balance(&mut self, tree: &mut MipSolver, dives: usize) {
        self.synchronize(tree);
        self.visits += 1;
        if self.visits % 16 == 0 || (tree.node_queue.is_empty() && dives == 0) {
            self.relay(tree);
            self.relay_cuts(tree);
        }
        if tree.node_queue.is_empty() && dives == 0 {
            if let Some((node, stolen)) = self.next() {
                tree.stats.stolen_nodes += usize::from(stolen);
                tree.node_queue.push(node);
            }
        } else if tree.node_queue.len() + dives > 1
            && self.ready.len() < 4
            && let Some(node) = tree.node_queue.pop()
        {
            self.ready.push(node);
        }
    }

    pub(super) fn reclaim(self, heap: &mut BinaryHeap<Node>) {
        while let Some(node) = self.ready.pop() {
            heap.push(node);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: usize) -> Node {
        Node {
            id,
            depth: 1,
            lower_bound: id as f64,
            parent: Some(0),
            branch_var: None,
            branch_value: 0.,
            branch_dir: BranchDirection::Down,
            local_bounds: Default::default(),
        }
    }

    #[test]
    fn relay_skips_parent_prefix_and_does_not_echo_imports() {
        let model=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME relay\nROWS\n N cost\n L capacity\nCOLUMNS\n x capacity 1\n y capacity 1\nRHS\n r capacity 1\nBOUNDS\n BV b x\n BV b y\nENDATA\n"
        ).unwrap());
        let mut donor = MipSolver::new(model.clone());
        let mut peer = MipSolver::new(model);
        for tree in [&mut donor, &mut peer] {
            tree.domain.add(&tree.problem, vec![(0, 1.), (2, 1.)]);
        }
        let mut endpoints = Exchange::create(2, f64::INFINITY).into_iter();
        let mut a = endpoints
            .next()
            .unwrap()
            .attach(&donor.domain, donor.cut_pool.len());
        let mut b = endpoints
            .next()
            .unwrap()
            .attach(&peer.domain, peer.cut_pool.len());
        a.relay(&mut donor);
        assert_eq!(a.shared.published.load(Ordering::Acquire), 0);
        let row = Cut {
            indices: vec![0, 1],
            coefficients: vec![1., 1.],
            rhs: 1.,
            sense: cuts::CutSense::Le,
            efficacy: 1.,
            cut_type: cuts::CutType::Cover,
            age: 0,
        };
        donor.cut_pool.add(row.clone(), donor.problem.num_cols);
        a.relay_cuts(&mut donor);
        b.relay_cuts(&mut peer);
        assert_eq!(peer.cut_pool.len(), 1);
        donor.domain.accept(Arc::new(row));
        donor
            .domain
            .add(&donor.problem, vec![(2, 1.), (0, 1.), (1, 0.)]);
        a.relay(&mut donor);
        b.relay(&mut peer);
        assert_eq!(peer.stats.proof_receives, 2);
        assert_eq!(peer.domain.stats.numeric_learned, 0);
        assert_eq!(peer.domain.numeric_count(), 1);
        assert_eq!(peer.domain.count(), 2);
        b.relay(&mut peer);
        a.relay(&mut donor);
        assert_eq!(a.shared.published.load(Ordering::Acquire), 2);
        assert_eq!(donor.stats.proof_receives, 0);
        assert_eq!(peer.stats.proof_receives, 2);
    }

    #[test]
    fn donors_and_thieves_return_every_unfinished_node_once() {
        for cap in [0, 1, 31, 4096] {
            let slots = Exchange::create(8, f64::INFINITY);
            for j in 0..4096 {
                slots[j % 2].ready.push(node(j));
            }
            let mut ids = std::thread::scope(|scope| {
                let tasks: Vec<_> = slots
                    .into_iter()
                    .map(|slot| {
                        scope.spawn(move || {
                            let mut heap = BinaryHeap::new();
                            for _ in 0..cap {
                                let Some((v, _)) = slot.next() else {
                                    break;
                                };
                                heap.push(v);
                            }
                            slot.reclaim(&mut heap);
                            heap.into_iter().map(|v| v.id).collect::<Vec<_>>()
                        })
                    })
                    .collect();
                tasks
                    .into_iter()
                    .flat_map(|t| t.join().unwrap())
                    .collect::<Vec<_>>()
            });
            ids.sort_unstable();
            assert!(ids.into_iter().eq(0..4096));
        }
    }

    #[test]
    fn idle_worker_steals_oldest_donation_before_owner_reclaims() {
        let mut slots = Exchange::create(2, f64::INFINITY);
        let thief = slots.pop().unwrap();
        let owner = slots.pop().unwrap();
        owner.ready.push(node(2));
        owner.ready.push(node(3));
        let (n, stolen) = thief.next().unwrap();
        assert!(stolen && n.id == 2);
        let (n, stolen) = owner.next().unwrap();
        assert!(!stolen && n.id == 3);
        assert!(thief.next().is_none());
    }
}
