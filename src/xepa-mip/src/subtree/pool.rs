//! Integer assignments retained only as neighborhood centers. The store
//! owns no bounds, continuous recourse values, or LP certificates.
use super::*;

const CAPACITY: usize = 32;

#[derive(Default)]
pub(crate) struct Pool {
    entries: Vec<Center>,
}
struct Center {
    cost: f64,
    // Keep column indexing so crossover does not allocate a second map.
    values: Vec<f64>,
}
fn distance(p: &LpProblem, a: &[f64], b: &[f64]) -> usize {
    p.integrality
        .iter()
        .enumerate()
        .filter(|&(j, k)| *k != Integrality::Continuous && a[j].round() != b[j].round())
        .count()
}
impl Pool {
    pub(crate) fn insert(&mut self, p: &LpProblem, x: &[f64], cost: f64) {
        if p.num_cols > 50_000 || x.len() != p.num_cols || !cost.is_finite() {
            return;
        }
        let nearest = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| (distance(p, x, &e.values), i))
            .min();
        let slot = match nearest {
            Some((0, i)) if cost >= self.entries[i].cost => return,
            Some((0, i)) => Some(i),
            Some((d, i)) if self.entries.len() == CAPACITY => {
                let worst = self.entries.len() - 1;
                // Reserve the best center. Replace a close neighbor only
                // with a better sample, or trade the worst for diversity.
                if i != 0 && cost < self.entries[i].cost {
                    Some(i)
                } else if cost < self.entries[worst].cost || d > p.num_integers() / 8 {
                    Some(worst)
                } else {
                    return;
                }
            }
            _ => None,
        };
        let values = p
            .integrality
            .iter()
            .zip(x)
            .map(|(k, v)| {
                if *k == Integrality::Continuous {
                    0.
                } else {
                    v.round()
                }
            })
            .collect();
        let entry = Center { cost, values };
        if let Some(i) = slot {
            self.entries[i] = entry;
        } else {
            self.entries.push(entry);
        }
        self.entries.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    }
    pub(super) fn partner(&self, p: &LpProblem, x: &[f64], round: usize) -> Option<&[f64]> {
        // Alternate quality and diversity without sampling redundant centers.
        let mut ranked: Vec<_> = self
            .entries
            .iter()
            .filter_map(|e| {
                let d = distance(p, x, &e.values);
                (d > 0).then_some((d, &e.values))
            })
            .collect();
        if ranked.is_empty() {
            return None;
        }
        if round % 2 == 1 {
            ranked.sort_by_key(|e| std::cmp::Reverse(e.0));
        }
        Some(ranked[(round / 2) % ranked.len().min(8)].1.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplicate_recourse_does_not_displace_a_distinct_integer_center() {
        let mut text = String::from("NAME t\nROWS\n N obj\n G r\nCOLUMNS\n");
        for j in 0..7 {
            text.push_str(&format!(" x{j} obj 1 r 1\n"));
        }
        text.push_str("RHS\n rhs r 0\nBOUNDS\n");
        for j in 0..6 {
            text.push_str(&format!(" BV b x{j}\n"));
        }
        text.push_str("ENDATA\n");
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(&text).unwrap());
        let mut pool = Pool::default();
        let mut x = [0.; 7];
        pool.insert(&p, &x, 0.);
        x[6] = 5.;
        pool.insert(&p, &x, 5.);
        assert_eq!(pool.entries.len(), 1);
        assert!(pool.partner(&p, &x, 0).is_none());
        for mask in 1..64 {
            for (j, v) in x[..6].iter_mut().enumerate() {
                *v = ((mask >> j) & 1) as f64;
            }
            pool.insert(&p, &x, compute_objective(&p, &x));
        }
        assert_eq!(pool.entries.len(), CAPACITY);
        assert_eq!(pool.entries[0].cost, 0.);
        assert!(distance(&p, &x, pool.partner(&p, &x, 1).unwrap()) == 6);
    }
}
