//! Rounding minimum-lot quantities with continuous recourse. Only the
//! private snapshot is modified. Failed dives make no claims about the tree.
use super::heuristics::is_integer_feasible;
use std::time::{Duration, Instant};
use xepa_core::lp::{Integrality, LpProblem};
use xepa_simplex::{SimplexConfig, SimplexStatus, pricing::PricingStrategy, session::LpSession};

struct Lot {
    quantity: usize,
    switch: usize,
    minimum: f64,
}

pub(super) fn candidate(p: &LpProblem) -> bool {
    p.num_rows > 20_000
        && p.num_rows <= 250_000
        && p.num_cols <= 500_000
        && p.a_matrix.values.len() <= 2_000_000
        && (2..=512).contains(&p.num_integers())
}

// Match L z <= q <= U z, with no other uses of z. This makes it
// possible to recover every switch from the integer quantities alone.
fn lots(p: &LpProblem) -> Option<Vec<Lot>> {
    let mut pairs = Vec::new();
    let mut seen = vec![false; p.num_cols];
    let a = p.a_matrix.to_csr();
    for z in 0..p.num_cols {
        if p.integrality[z] == Integrality::Continuous || p.col_upper[z] != 1. {
            continue;
        }
        let (rows, vs) = p.a_matrix.col_slice(z);
        if rows.len() != 2 || p.col_lower[z] != 0. || p.cost[z] != 0. {
            return None;
        }
        let mut quantity = None;
        let (mut lo, mut hi) = (0., 0.);
        for (&i, &v) in rows.iter().zip(vs) {
            if p.row_upper[i] != 0. || p.row_lower[i] != f64::NEG_INFINITY {
                return None;
            }
            let (js, cs) = a.row_slice(i);
            if js.len() != 2 {
                return None;
            }
            let k = usize::from(js[0] == z);
            let q = js[k];
            if p.integrality[q] == Integrality::Continuous
                || p.col_lower[q] != 0.
                || p.col_upper[q] <= 1.
                || quantity.replace(q).is_some_and(|prev| prev != q)
            {
                return None;
            }
            if cs[k] < 0. {
                lo = (-v / cs[k]).ceil();
            } else if cs[k] > 0. {
                hi = (-v / cs[k]).floor();
            }
        }
        let q = quantity?;
        if seen[q] || !lo.is_finite() || !hi.is_finite() || lo < 1. || hi < lo {
            return None;
        }
        seen[q] = true;
        pairs.push(Lot {
            quantity: q,
            switch: z,
            minimum: lo,
        });
    }
    (!pairs.is_empty() && pairs.len() * 2 == p.num_integers()).then_some(pairs)
}

pub(super) fn dive(lp: &LpSession, x: &[f64], end: Instant) -> Option<Vec<f64>> {
    let p = lp.model();
    if Instant::now() >= end || x.len() != p.num_cols {
        return None;
    }
    let pairs = lots(p)?;
    let mut trial = lp.snapshot();
    let mut y = x.to_vec();
    // Round lightly coupled supplies before shared resource consumers.
    // Adapt after each repair, since the next lot may no longer be needed.
    for _ in 0..=pairs.len() {
        if Instant::now() >= end {
            return None;
        }
        let next = pairs
            .iter()
            .filter(|lot| {
                let v = y[lot.quantity];
                (v - v.round()).abs() > 1e-6 || (v > 1e-6 && v < lot.minimum - 1e-6)
            })
            .min_by(|a, b| {
                let degree = |lot: &Lot| p.a_matrix.col_slice(lot.quantity).0.len();
                degree(a)
                    .cmp(&degree(b))
                    .then_with(|| y[b.quantity].total_cmp(&y[a.quantity]))
            });
        let Some(lot) = next else {
            for lot in &pairs {
                y[lot.switch] = if y[lot.quantity].round() > 0. { 1. } else { 0. };
            }
            return is_integer_feasible(p, &y).then_some(y);
        };
        let j = lot.quantity;
        let down = if y[j] < lot.minimum { 0. } else { y[j].floor() };
        let up = y[j].ceil().max(lot.minimum);
        let mut repaired = false;
        for value in [down, up] {
            if value < p.col_lower[j] || value > p.col_upper[j] {
                continue;
            }
            trial.set_col_bounds(j, value, value);
            let remaining = end.checked_duration_since(Instant::now())?;
            if remaining.is_zero() {
                return None;
            }
            let r = trial.solve(SimplexConfig {
                time_limit: remaining.min(Duration::from_millis(450)).as_secs_f64(),
                use_perturbation: false,
                pricing: PricingStrategy::Devex,
                ..Default::default()
            });
            if r.status == SimplexStatus::Optimal {
                y = r.x;
                repaired = true;
                break;
            }
        }
        if !repaired {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> LpProblem {
        let mut p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n L minimum\n L maximum\n G demand\nCOLUMNS\n q minimum -1 maximum 1\n q demand 1 obj 1\n z minimum 2 maximum -8\n y demand 1 obj 100\nRHS\n rhs demand 1.5\nBOUNDS\n UP b q 8\n UP b z 1\nENDATA\n"
        ).unwrap());
        p.integrality = vec![
            Integrality::Integer,
            Integrality::Binary,
            Integrality::Continuous,
        ];
        p
    }
    #[test]
    fn failed_downward_fix_can_recover_without_changing_tree() {
        let mut p = model();
        p.col_upper[2] = 0.;
        let mut session = LpSession::new(p);
        let root = session.solve(SimplexConfig::default());
        assert_eq!(root.status, SimplexStatus::Optimal);
        assert!((root.x[0] - 1.5).abs() < 1e-7);
        let y = dive(&session, &root.x, Instant::now() + Duration::from_secs(2)).unwrap();
        assert!((y[0] - 2.).abs() < 1e-7 && y[1] == 1.);
        assert_eq!(session.model().col_lower[0], 0.);
        assert_eq!(session.model().col_upper[0], 8.);
        assert!((session.solve(SimplexConfig::default()).x[0] - 1.5).abs() < 1e-7);
    }
    #[test]
    fn rejects_malformed_links_and_stopped_trials() {
        let mut p = model();
        assert_eq!(lots(&p).unwrap()[0].minimum, 2.);
        assert!(dive(&LpSession::new(p.clone()), &[1.5, 0.5, 0.], Instant::now()).is_none());
        p.row_upper[0] = 1.;
        assert!(lots(&p).is_none());
        p.row_upper[0] = 0.;
        p.integrality[2] = Integrality::Integer;
        assert!(lots(&p).is_none());
    }
}
