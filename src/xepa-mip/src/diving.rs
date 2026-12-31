//! Directional LP diving scores. All quantities here are ordering hints.
//! No estimate supplies an objective bound or eliminates a child.
use super::{LpProblem, ObjSense, branching::ReliabilityBranching, domain::Domain};

#[derive(Clone, Copy, Default)]
pub(super) struct Hints<'a> {
    pub root: Option<&'a [f64]>,
    pub incumbent: Option<&'a [f64]>,
    pub history: Option<&'a ReliabilityBranching>,
    pub domain: Option<&'a Domain>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Rule {
    Fractional,
    Objective,
    VectorLength,
    Coefficient,
    LineSearch,
    Guided,
    Pseudocost,
    Conflict,
    Farkas,
}
use Rule::*;

impl Rule {
    pub fn portfolio(sparse: bool, hints: Hints<'_>, turn: usize) -> impl Iterator<Item = Rule> {
        let mut rules = [
            Fractional,
            Objective,
            VectorLength,
            Coefficient,
            LineSearch,
            Guided,
            Pseudocost,
            Conflict,
            Farkas,
        ];
        if sparse {
            rules.swap(1, 2);
        }
        if turn > 0 {
            // Give every applicable rule first access to a short node budget.
            let n = rules.len();
            rules.rotate_left(turn % n);
        }
        rules.into_iter().filter(move |r| match r {
            LineSearch => hints.root.is_some(),
            Guided => hints.incumbent.is_some(),
            Pseudocost => hints.history.and_then(|h| h.prior()).is_some(),
            Conflict => hints.domain.is_some_and(|d| !d.activity.is_empty()),
            Farkas => hints.domain.is_some_and(|d| !d.ray_pressure.is_empty()),
            _ => true,
        })
    }

    /// Return the preferred direction and the cost of taking it. Compute
    /// once per candidate, outside the sort (especially for column scans).
    pub fn score(self, p: &LpProblem, j: usize, x: f64, h: Hints<'_>) -> (bool, f64) {
        let down = x - x.floor();
        let up = x.ceil() - x;
        let near = (up < down, up.min(down));
        let choose = |a: f64, b: f64| {
            if a == b {
                (near.0, a)
            } else {
                (b < a, a.min(b))
            }
        };
        match self {
            Fractional => near,
            Objective => {
                let cost = if p.sense == ObjSense::Minimize {
                    p.cost[j]
                } else {
                    -p.cost[j]
                };
                if cost.abs() > 1e-9 {
                    (cost < 0., near.1)
                } else {
                    near
                }
            }
            VectorLength => (
                near.0,
                near.1 / (1. + p.a_matrix.col_slice(j).0.len() as f64).sqrt(),
            ),
            Coefficient => {
                // Count the constraints which can lose feasibility in each direction.
                let (rows, values) = p.a_matrix.col_slice(j);
                let mut locks = [0usize; 2];
                for (&i, &v) in rows.iter().zip(values) {
                    if v == 0. {
                        continue;
                    }
                    locks[usize::from(v < 0.)] += usize::from(p.row_lower[i].is_finite());
                    locks[usize::from(v > 0.)] += usize::from(p.row_upper[i].is_finite());
                }
                choose(locks[0] as f64 + down, locks[1] as f64 + up)
            }
            LineSearch => {
                let step = x - h.root.unwrap()[j];
                if step.abs() < 1e-8 {
                    return (near.0, 1e9 + near.1);
                }
                (step > 0., if step > 0. { up / step } else { -down / step })
            }
            Guided => {
                let higher = h.incumbent.unwrap()[j] > x;
                (higher, if higher { up } else { down })
            }
            Pseudocost => {
                let (d, u) = h.history.unwrap().directional_cost(j);
                choose(d * down, u * up)
            }
            Conflict => {
                let activity = h.domain.unwrap().activity.get(&j).copied().unwrap_or(0.);
                (near.0, near.1 / (1. + activity))
            }
            Farkas => {
                let Some(&a) = h.domain.unwrap().ray_pressure.get(&j) else {
                    return (near.0, 1. + near.1);
                };
                (a < 0., if a < 0. { up } else { down } / (1. + a.abs()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::branching::{BranchDirection, BranchingRule};
    #[test]
    fn missing_observations_skip_rules_and_signed_signals_choose_directions() {
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G a\nCOLUMNS\n x obj 1 a 1\n y a -1\nRHS\n r a 0\nBOUNDS\n BV b x\n BV b y\nENDATA\n"
        ).unwrap());
        let empty = Hints::default();
        assert_eq!(
            Rule::portfolio(true, empty, 0).collect::<Vec<_>>(),
            [Fractional, VectorLength, Objective, Coefficient]
        );
        assert!(Coefficient.score(&p, 0, 0.1, empty).0);
        assert!(!Coefficient.score(&p, 1, 0.9, empty).0);
        let mut d = Domain::default();
        d.activity.insert(0, 2.);
        d.ray_pressure.insert(1, -3.);
        let mut h = ReliabilityBranching::pooled();
        h.select_variable(&[0.4, 0.4], &p, 0.);
        h.update(0, BranchDirection::Down, 0.5, 0., 4.);
        h.update(0, BranchDirection::Up, 0.5, 0., 0.1);
        let hints = Hints {
            root: Some(&[0.1, 0.9]),
            incumbent: Some(&[0., 0.]),
            history: Some(&h),
            domain: Some(&d),
        };
        assert_eq!(Rule::portfolio(false, hints, 0).count(), 9);
        assert_eq!(Rule::portfolio(false, hints, 8).next(), Some(Farkas));
        assert!(Pseudocost.score(&p, 0, 0.2, hints).0);
        assert!(LineSearch.score(&p, 0, 0.3, hints).0);
        assert!(!Guided.score(&p, 0, 0.7, hints).0);
        assert!(Conflict.score(&p, 0, 0.2, hints).1 < Conflict.score(&p, 1, 0.2, hints).1);
        assert!(Farkas.score(&p, 1, 0.2, hints).0);
    }
}
