//! Greedy primal search on models with a feasible origin. A profitable
//! column can need several other columns switched on together. Try the
//! whole move, check all affected capacities and validate the final vector
//! independently. No implication here is used for pruning.
use super::{Instant, LpProblem, ObjSense, compute_objective, heuristics};
use std::ops::Range;
use xepa_core::{Integrality, execution};

const MAX_SWITCHES: usize = 64;
const MAX_VISITS: usize = 2_000_000;

fn stopped(end: Instant) -> bool {
    Instant::now() >= end || execution::cancelled()
}

struct Move {
    column: usize,
    switches: Range<usize>,
    priority: f64,
}

struct Moves {
    order: Vec<Move>,
    switches: Vec<usize>,
}

// At a zero row side look for a unique column of the opposite sign.
// A non-unit upper bound or a second column disables this suggestion.
fn supports(p: &LpProblem, end: Instant) -> Option<Vec<[usize; 2]>> {
    let unseen = p.num_cols;
    let mut rows = vec![[unseen; 2]; p.num_rows];
    for j in 0..p.num_cols {
        if j % 512 == 0 && stopped(end) {
            return None;
        }
        let (indices, values) = p.a_matrix.col_slice(j);
        for (&i, &a) in indices.iter().zip(values) {
            let slot = &mut rows[i][usize::from(a < 0.)];
            *slot = if *slot == unseen && p.col_upper[j] == 1. {
                j
            } else {
                unseen + 1
            };
        }
    }
    Some(rows)
}

impl Moves {
    fn build(p: &LpProblem, end: Instant) -> Option<Self> {
        let required = supports(p, end)?;
        let mut seen = vec![usize::MAX; p.num_cols];
        let mut order = Vec::new();
        let mut switches = Vec::new();
        let mut visits = 0;
        for j in 0..p.num_cols {
            if p.cost[j] >= 0. || p.col_upper[j] <= 0. {
                continue;
            }
            if visits >= MAX_VISITS || stopped(end) {
                break;
            }
            // The flat switch list doubles as a queue. Each move has a
            // different starting column, so j is also its visit stamp.
            let start = switches.len();
            seen[j] = j;
            let mut next = start;
            let mut col = j;
            loop {
                let (indices, values) = p.a_matrix.col_slice(col);
                visits += indices.len();
                for (&i, &a) in indices.iter().zip(values) {
                    if (a > 0. && p.row_upper[i] == 0.) || (a < 0. && p.row_lower[i] == 0.) {
                        let g = required[i][usize::from(a > 0.)];
                        if g < p.num_cols && seen[g] != j {
                            switches.push(g);
                            seen[g] = j;
                        }
                    }
                }
                if switches.len() - start > MAX_SWITCHES || visits > MAX_VISITS {
                    switches.truncate(start);
                    break;
                }
                if next == switches.len() {
                    order.push(Move {
                        column: j,
                        switches: start..next,
                        priority: 0.,
                    });
                    break;
                }
                col = switches[next];
                next += 1;
            }
        }
        (!order.is_empty()).then_some(Self { order, switches })
    }
}

struct Assignment<'a> {
    p: &'a LpProblem,
    x: Vec<f64>,
    activity: Vec<f64>,
}

impl Assignment<'_> {
    fn change(&mut self, j: usize, delta: f64) {
        let (rows, values) = self.p.a_matrix.col_slice(j);
        for (&i, &a) in rows.iter().zip(values) {
            self.activity[i] += a * delta;
        }
    }

    fn feasible(&self, j: usize) -> bool {
        self.p.a_matrix.col_slice(j).0.iter().all(|&i| {
            self.activity[i] >= self.p.row_lower[i] - 1e-9
                && self.activity[i] <= self.p.row_upper[i] + 1e-9
        })
    }

    fn available(&self, j: usize) -> f64 {
        let (rows, values) = self.p.a_matrix.col_slice(j);
        let mut amount = self.p.col_upper[j];
        for (&i, &a) in rows.iter().zip(values) {
            if a > 0. {
                amount = amount.min((self.p.row_upper[i] - self.activity[i]) / a);
            } else if a < 0. {
                amount = amount.min((self.p.row_lower[i] - self.activity[i]) / a);
            }
            if amount <= 0. {
                return 0.;
            }
        }
        if self.p.integrality[j] == Integrality::Continuous {
            amount
        } else {
            (amount + 1e-10).floor()
        }
    }

    fn insert(&mut self, j: usize, switches: &[usize]) {
        if self.x[j] != 0. {
            return;
        }
        // Defer edits to x until commit. A switch that was already on
        // must be neither charged again nor undone after a failed move.
        let mut charge = 0.;
        for &g in switches {
            if self.x[g] == 0. {
                self.change(g, 1.);
                charge += self.p.cost[g];
            }
        }
        let amount = self.available(j);
        // A neutral move can pay the fixed charge of later moves. Only
        // strictly improving complete assignments reach the caller.
        if amount.is_finite() && amount > 1e-9 && self.p.cost[j] * amount + charge <= 0. {
            self.change(j, amount);
            if self.feasible(j)
                && switches
                    .iter()
                    .all(|&g| self.x[g] != 0. || self.feasible(g))
            {
                self.x[j] = amount;
                for &g in switches {
                    self.x[g] = 1.;
                }
                return;
            }
            self.change(j, -amount);
        }
        for &g in switches.iter().rev() {
            if self.x[g] == 0. {
                self.change(g, -1.);
            }
        }
    }
}

pub(super) fn start(
    p: &LpProblem,
    guide: &[f64],
    bound: f64,
    cutoff: f64,
    end: Instant,
) -> Option<Vec<f64>> {
    if guide.len() != p.num_cols
        || p.sense != ObjSense::Minimize
        || stopped(end)
        || p.num_cols > 200_000
        || p.num_rows > 500_000
        || p.a_matrix.nnz() > 2_500_000
        || cutoff <= bound + 1e-8
        || !p.cost.iter().any(|&v| v < 0.)
        || p.col_lower.iter().chain(&p.row_lower).any(|&l| l > 0.)
        || p.col_upper.iter().chain(&p.row_upper).any(|&u| u < 0.)
    {
        return None;
    }
    // Avoid diverting time from proof when the current incumbent has
    // already earned most of the possible gain over the zero assignment.
    if p.offset - cutoff >= 0.9 * (p.offset - bound) {
        return None;
    }
    let Moves {
        mut order,
        switches,
    } = Moves::build(p, end)?;
    let mut state = Assignment {
        p,
        x: vec![0.; p.num_cols],
        activity: vec![0.; p.num_rows],
    };
    let mut best: Option<Vec<f64>> = None;
    let mut value = cutoff;
    let mut seed = 981u64;
    let mut draw = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as f64 / 4294967296.
    };
    let rounds = (p.num_cols * 4).clamp(16, 8192);
    for round in 0..rounds {
        if stopped(end) || (round >= 8 && best.is_none()) {
            break;
        }
        state.x.fill(0.);
        state.activity.fill(0.);
        // Alternate LP support, sparse moves, profit and a random restart.
        // Progressively smaller perturbations let a nearly full packing
        // exchange a few items without losing the rest of its structure.
        let retain = [0.72, 0.92, 0.97, 0.99][round % 4];
        for item in &mut order {
            let j = item.column;
            let weight = match round % 4 {
                0 => guide[j].max(0.),
                1 => -p.cost[j] / (1 + p.a_matrix.col_slice(j).0.len()) as f64,
                2 => -p.cost[j],
                _ => 1.,
            };
            item.priority = if round == 0 {
                weight
            } else if best.as_ref().is_some_and(|z| z[j] > 0.) && draw() < retain && round % 5 != 0
            {
                1e12 + draw()
            } else {
                weight * (0.25 + draw()) + draw() * 1e-6
            };
        }
        order.sort_unstable_by(|a, b| b.priority.total_cmp(&a.priority));
        for (k, item) in order.iter().enumerate() {
            if k % 256 == 0 && stopped(end) {
                return best;
            }
            state.insert(item.column, &switches[item.switches.clone()]);
        }
        let next = compute_objective(p, &state.x);
        if next < value - 1e-8 && next < p.offset && heuristics::valid_incumbent(p, &state.x) {
            value = next;
            best = Some(state.x.clone());
            if value <= bound + 1e-8 {
                break;
            }
        }
    }
    best
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xepa_core::CscMatrix;

    fn model(
        n: usize,
        rows: &[(usize, usize, f64)],
        lower: Vec<f64>,
        upper: Vec<f64>,
    ) -> LpProblem {
        let m = lower.len();
        let i = rows.iter().map(|r| r.0).collect::<Vec<_>>();
        let j = rows.iter().map(|r| r.1).collect::<Vec<_>>();
        let v = rows.iter().map(|r| r.2).collect::<Vec<_>>();
        LpProblem {
            name: "signed rows".into(),
            num_rows: m,
            num_cols: n,
            a_matrix: CscMatrix::from_coo(&i, &j, &v, m, n),
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            row_lower: lower,
            row_upper: upper,
            integrality: vec![Integrality::Binary; n],
            sense: ObjSense::Minimize,
            cost: vec![1.; n],
            offset: -7.,
            row_names: vec![],
            col_names: vec![],
        }
    }

    fn end() -> Instant {
        Instant::now() + Duration::from_secs(1)
    }

    fn run(p: &LpProblem, bound: f64, cutoff: f64) -> Option<Vec<f64>> {
        start(p, &vec![1.; p.num_cols], bound, cutoff, end())
    }

    #[test]
    fn signed_gates_share_charges_and_commit_a_capacity_limited_move() {
        // x0 <= 8g, x1 <= 8g, g <= h, and x0+x1+7h <= 10.
        for sign in [-1., 1.] {
            let (lo, hi) = if sign == 1. {
                (f64::NEG_INFINITY, 0.)
            } else {
                (0., f64::INFINITY)
            };
            let mut p = model(
                4,
                &[
                    (0, 0, sign),
                    (0, 2, -8. * sign),
                    (1, 1, sign),
                    (1, 2, -8. * sign),
                    (2, 2, sign),
                    (2, 3, -sign),
                    (3, 0, 1.),
                    (3, 1, 1.),
                    (3, 3, 7.),
                ],
                vec![lo, lo, lo, f64::NEG_INFINITY],
                vec![hi, hi, hi, 10.],
            );
            p.cost = vec![-2., -2., 1., 2.];
            p.integrality[..2].fill(Integrality::Continuous);
            p.col_upper[..2].fill(1.5);
            let x = run(&p, -10., p.offset).unwrap();
            assert_eq!(x, [1.5, 1.5, 1., 1.]);
            assert_eq!(compute_objective(&p, &x), -10.);
            assert!(heuristics::valid_incumbent(&p, &x));
            assert!(run(&p, -10., -10.).is_none());
        }
    }

    #[test]
    fn failed_move_keeps_shared_switches_and_undoes_new_ones() {
        let mut p = model(
            4,
            &[
                (0, 0, 1.),
                (0, 2, -1.),
                (1, 1, 1.),
                (1, 2, -1.),
                (2, 1, 1.),
                (2, 3, -1.),
                (3, 2, 1.),
                (3, 3, 1.),
            ],
            vec![f64::NEG_INFINITY; 4],
            vec![0., 0., 0., 1.],
        );
        p.cost = vec![-1., -1., 0., 0.];
        let mut state = Assignment {
            p: &p,
            x: vec![0.; 4],
            activity: vec![0.; 4],
        };
        state.insert(0, &[2]);
        let before = (state.x.clone(), state.activity.clone());
        state.insert(1, &[2, 3]);
        assert_eq!((state.x, state.activity), before);
    }

    #[test]
    fn cycles_stop_at_the_starting_column_and_integer_capacity_rounds_down() {
        let mut p = model(
            4,
            &[
                (0, 0, 1.),
                (0, 1, -1.),
                (1, 1, 1.),
                (1, 2, -1.),
                (2, 2, 1.),
                (2, 0, -1.),
                (3, 3, 3.),
            ],
            vec![f64::NEG_INFINITY; 4],
            vec![0., 0., 0., 8.],
        );
        p.cost = vec![-1., 0., 0., -0.5];
        p.col_upper[3] = 5.;
        p.integrality[3] = Integrality::Integer;
        let moves = Moves::build(&p, end()).unwrap();
        assert_eq!(moves.switches, [1, 2]);
        assert_eq!(run(&p, -9., p.offset).unwrap(), [1., 1., 1., 2.]);
        assert!(start(&p, &[], -9., p.offset, end()).is_none());
        assert!(start(&p, &[0.; 4], -9., p.offset, Instant::now()).is_none());
        p.row_lower[3] = 1.;
        assert!(run(&p, -9., p.offset).is_none());
    }

    #[test]
    fn randomized_signed_moves_replay_against_the_full_matrix() {
        let mut seed = 901u64;
        let mut draw = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) % n
        };
        let mut accepted = 0;
        for _ in 0..2048 {
            let mut entries = Vec::new();
            let mut lower = Vec::new();
            let mut upper = Vec::new();
            for i in 0..8 {
                for j in 0..10 {
                    if draw(4) == 0 {
                        entries.push((i, j, if draw(2) == 0 { 1. } else { -1. }));
                    }
                }
                lower.push(-(draw(3) as f64));
                upper.push(draw(3) as f64);
            }
            let mut p = model(10, &entries, lower, upper);
            p.cost = (0..10).map(|_| draw(6) as f64 - 3.).collect();
            let Some(moves) = Moves::build(&p, end()) else {
                continue;
            };
            let mut state = Assignment {
                p: &p,
                x: vec![0.; 10],
                activity: vec![0.; 8],
            };
            for item in moves.order {
                let before = compute_objective(&p, &state.x);
                state.insert(item.column, &moves.switches[item.switches]);
                let after = compute_objective(&p, &state.x);
                assert!(after <= before);
                accepted += usize::from(after < before);
                assert!(heuristics::valid_incumbent(&p, &state.x));
                let mut y = vec![0.; 8];
                p.a_matrix.matvec(&state.x, &mut y);
                assert_eq!(y, state.activity);
            }
        }
        assert!(accepted > 1000);
    }
}
