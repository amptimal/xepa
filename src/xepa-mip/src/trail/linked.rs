//! A choice in an exactly-one row can determine several other columns.
//! Propagate the entire tuple before making the next choice. These tables
//! only propose starts. No table or approximate bound enters the proof.
use super::*;

use crate::encoding::{Group, groups};

// If a row translates to a*u <= b*v + c, choosing the smaller
// predecessor u before v leaves more options. Ambiguous ownership,
// cycles and non-pair rows merely forgo an ordering preference.
fn precedence(p: &LpProblem, a: &CsrMatrix, groups: &[Group<'_>]) -> Vec<usize> {
    use std::{cmp::Reverse, collections::BinaryHeap};
    let mut owner = vec![None; p.num_cols];
    for (id, g) in groups.iter().enumerate() {
        for link in &g.links {
            let slot = &mut owner[link.column];
            *slot = Some(if slot.is_none() { id } else { usize::MAX });
        }
    }
    let mut incoming = vec![0; groups.len()];
    let mut next = vec![vec![]; groups.len()];
    for i in 0..p.num_rows {
        let ([j, k], [b, c]) = a.row_slice(i) else {
            continue;
        };
        if b * c >= 0. || p.row_upper[i].is_finite() == p.row_lower[i].is_finite() {
            continue;
        }
        let (Some(left), Some(right)) = (owner[*j], owner[*k]) else {
            continue;
        };
        if left == right || left == usize::MAX || right == usize::MAX {
            continue;
        }
        let (before, after) = if (*b > 0.) == p.row_upper[i].is_finite() {
            (left, right)
        } else {
            (right, left)
        };
        incoming[after] += 1;
        next[before].push(after);
    }
    let mut order = Vec::with_capacity(groups.len());
    let mut ready: BinaryHeap<_> = (0..groups.len())
        .filter(|&i| incoming[i] == 0)
        .map(Reverse)
        .collect();
    while let Some(Reverse(i)) = ready.pop() {
        order.push(i);
        for &j in &next[i] {
            incoming[j] -= 1;
            if incoming[j] == 0 {
                ready.push(Reverse(j));
            }
        }
    }
    order.extend((0..groups.len()).filter(|&i| incoming[i] != 0));
    order
}

impl Search<'_> {
    fn assign_group(&mut self, g: &Group<'_>, random: bool) -> Option<()> {
        let mut best = f64::INFINITY;
        let mut selected = None;
        for k in 0..g.width() {
            let column = g.choices.get(k).copied();
            if k % 1024 == 0 && interrupted(self.end) {
                return None;
            }
            if column.is_some_and(|j| self.bounds[j].1 < 1.) {
                continue;
            }
            let mut score = column.map_or(0., |j| self.p.cost[j]);
            let compatible = g.links.iter().all(|link| {
                let v = link.values[k];
                let y = link.column;
                let (l, u) = self.bounds[y];
                score += self.p.cost[y] * v + (v - l) / (1. + u - l);
                v.is_finite()
                    && v >= l - EPS
                    && v <= u + EPS
                    && (self.p.integrality[y] == Integrality::Continuous
                        || (v.round() - v).abs() <= EPS)
            });
            if !compatible {
                continue;
            }
            if random {
                score = self.random() as f64;
            }
            if column.is_some_and(|j| self.bounds[j].0 == 1.) {
                selected = Some(k);
                break;
            }
            if score < best {
                selected = Some(k);
                best = score;
            }
        }
        let k = selected?;
        for (t, &j) in g.choices.iter().enumerate() {
            let v = f64::from(t == k);
            if t % 1024 == 0 && interrupted(self.end) {
                return None;
            }
            if self.bounds[j].0 > v || self.bounds[j].1 < v {
                return None;
            }
            if self.bounds[j].0 != self.bounds[j].1 {
                self.change(j, (v, v), false);
            }
        }
        for link in &g.links {
            let j = link.column;
            let mut v = link.values[k];
            if self.p.integrality[j] != Integrality::Continuous {
                v = v.round();
            }
            let (l, u) = self.bounds[j];
            if v < l - EPS || v > u + EPS {
                return None;
            }
            if l < u {
                let v = v.clamp(l, u);
                self.change(j, (v, v), false);
            }
        }
        self.propagate().then_some(())
    }

    // Try nested boxes between an incumbent and the independent
    // cost-minimizing endpoints. A failed restriction has no dual meaning.
    fn restrict_cost(&mut self, x: &[f64], fraction: f64) -> bool {
        let mut changed = false;
        for (j, &v) in x.iter().enumerate() {
            let (l, u) = self.bounds[j];
            let c = self.p.cost[j];
            if c == 0. || l == u {
                continue;
            }
            let discrete = self.p.integrality[j] != Integrality::Continuous;
            let goal = if c > 0. { l } else { u };
            let target = (v + fraction * (goal - v)).clamp(l, u);
            let bound = if c > 0. {
                (
                    l,
                    if discrete {
                        (target + EPS).floor()
                    } else {
                        target
                    },
                )
            } else {
                (
                    if discrete {
                        (target - EPS).ceil()
                    } else {
                        target
                    },
                    u,
                )
            };
            if bound != (l, u) {
                self.change(j, bound, false);
                changed = true;
            }
        }
        changed && self.propagate()
    }

    pub(super) fn linked_start(&mut self) -> Option<Vec<f64>> {
        let groups = groups(self.p, self.a, self.end, false)?;
        let order = precedence(self.p, self.a, &groups);
        let mut best: Option<Vec<f64>> = None;
        let mut value = f64::INFINITY;
        let mut fraction = 0.5;
        for attempt in 0..12 {
            if interrupted(self.end) {
                break;
            }
            self.restore(0);
            if let Some(x) = &best {
                if fraction < 0.05 {
                    break;
                }
                if !self.restrict_cost(x, fraction) {
                    fraction *= 0.5;
                    continue;
                }
            }
            let random = best.is_none() && attempt > 0;
            if order
                .iter()
                .all(|&i| self.assign_group(&groups[i], random).is_some())
                && self.complete(2048).is_some()
                && is_integer_feasible(self.p, &self.x)
                && compute_objective(self.p, &self.x) < value
            {
                value = compute_objective(self.p, &self.x);
                best = Some(self.x.clone());
                fraction = 0.5;
            } else if best.is_some() {
                fraction *= 0.5;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choices() -> LpProblem {
        LpProblem::from_parsed_mps(
            &xepa_core::mps::parse_mps_str(
                "NAME choices
ROWS
 N obj
 E vset
 E uset
 E ux
 E vy
 G order
 G cap
COLUMNS
 y vy 1 order 1
 a uset -2 ux 1
 a cap -4
 c vset 1
 x ux -1 order -1
 d vset 1 vy -3
 b uset -2 ux 2
 b cap -2
 z cap 1 obj 1
RHS
 r vset 1 uset -2
BOUNDS
 UI b y 3
 BV b a
 BV b c
 UI b x 2
 BV b d
 BV b b
 UI b z 6
ENDATA
",
            )
            .unwrap(),
        )
    }

    #[test]
    fn precedence_projects_implicit_zero_and_restricts_cost() {
        let p = choices();
        let end = Instant::now() + Duration::from_secs(1);
        let a = p.a_matrix.to_csr();
        let g = groups(&p, &a, end, false).unwrap();
        assert_eq!(g.len(), 2);
        assert_eq!(precedence(&p, &a, &g), vec![1, 0]);
        let x = super::super::linked(&p, end).unwrap();
        assert!(is_integer_feasible(&p, &x));
        assert_eq!(x, [3., 0., 0., 2., 1., 1., 2.]);
        assert_eq!(p.col_upper[6], 6.);
    }

    #[test]
    fn failed_dive_proves_nothing_and_restores_domains() {
        let mut p = choices();
        p.col_upper[0] = 2.;
        let end = Instant::now() + Duration::from_secs(1);
        assert!(super::super::linked(&p, end).is_none());
        p.col_upper[0] = 3.;
        assert!(super::super::linked(&p, Instant::now()).is_none());
        assert!(super::super::linked(&p, end).is_some());
    }
}
