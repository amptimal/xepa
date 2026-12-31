//! Bounded primal search for exact set partitions. A timeout, contradiction
//! or empty restricted support here says nothing about global feasibility.
use super::*;

struct Search<'a> {
    p: &'a LpProblem,
    options: Vec<Vec<usize>>,
    live: Vec<usize>,
    covered: Vec<bool>,
    available: Vec<bool>,
    removed: Vec<usize>,
    path: Vec<usize>,
    left: usize,
    end: Instant,
    best: f64,
    solution: Option<Vec<f64>>,
}
impl Search<'_> {
    fn visit(&mut self, cost: f64) {
        if self.left == 0 || xepa_core::execution::cancelled() || Instant::now() >= self.end {
            self.left = 0;
            return;
        }
        self.left -= 1;
        let row = (0..self.live.len())
            .filter(|&i| !self.covered[i])
            .min_by_key(|&i| self.live[i]);
        let Some(i) = row else {
            if cost < self.best {
                let mut x = vec![0.; self.p.num_cols];
                for &j in &self.path {
                    x[j] = 1.;
                }
                if is_integer_feasible(self.p, &x) {
                    self.best = cost;
                    self.solution = Some(x);
                }
            }
            return;
        };
        if self.live[i] == 0 {
            return;
        }
        for k in 0..self.options[i].len() {
            if self.left == 0 {
                break;
            }
            let j = self.options[i][k];
            if !self.available[j] {
                continue;
            }
            let mark = self.removed.len();
            let rows = self.p.a_matrix.col_slice(j).0;
            for &r in rows {
                self.covered[r] = true;
                for &h in &self.options[r] {
                    if self.available[h] {
                        self.available[h] = false;
                        self.removed.push(h);
                        for &s in self.p.a_matrix.col_slice(h).0 {
                            self.live[s] -= 1;
                        }
                    }
                }
            }
            self.path.push(j);
            self.visit(cost + self.p.cost[j]);
            self.path.pop();
            for &r in rows {
                self.covered[r] = false;
            }
            for h in self.removed.drain(mark..) {
                self.available[h] = true;
                for &s in self.p.a_matrix.col_slice(h).0 {
                    self.live[s] += 1;
                }
            }
        }
    }
}

pub(super) fn seed(
    p: &LpProblem,
    x: &[f64],
    budget: Duration,
    hint: impl FnOnce() -> Option<Vec<f64>>,
) -> Option<Vec<f64>> {
    let end = Instant::now().checked_add(budget)?;
    if budget.is_zero()
        || xepa_core::execution::cancelled()
        || !(2..=768).contains(&p.num_rows)
        || p.num_cols > 40000
        || p.num_integers() != p.num_cols
        || p.a_matrix.values.len() > 500_000
        || p.row_lower.iter().chain(&p.row_upper).any(|&b| b != 1.)
        || p.a_matrix.values.iter().any(|&a| a != 1.)
        || (0..p.num_cols).any(|j| {
            p.col_lower[j] != 0. || p.col_upper[j] != 1. || p.a_matrix.col_slice(j).0.is_empty()
        })
    {
        return None;
    }
    let mut s = Search {
        p,
        options: vec![vec![]; p.num_rows],
        live: vec![0; p.num_rows],
        covered: vec![false; p.num_rows],
        available: vec![true; p.num_cols],
        removed: vec![],
        path: vec![],
        left: 0,
        end,
        best: f64::INFINITY,
        solution: None,
    };
    let rc = hint()
        .filter(|r| r.len() == p.num_cols)
        .unwrap_or_else(|| p.cost.clone());
    let mut order: Vec<_> = (0..p.num_cols).collect();
    let mut rng = 71u64;
    // Keep a full-support first attempt. Later restarts admit a growing
    // pool of cheap columns and change tie breaks inside degenerate faces.
    for trial in 0..32 {
        if xepa_core::execution::cancelled() || Instant::now() >= end {
            break;
        }
        let score: Vec<_> = (0..p.num_cols)
            .map(|j| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let noise = (rng >> 32) as f64 / u32::MAX as f64;
                let v = rc[j].max(0.) / p.a_matrix.col_slice(j).0.len() as f64;
                (1. - x[j]) * (1. + if trial == 0 { 0. } else { noise * 0.4 }) + v / (1. + v)
            })
            .collect();
        order.sort_unstable_by(|&j, &k| score[j].total_cmp(&score[k]));
        let width = match trial % 5 {
            0 => p.num_cols,
            k => p.num_rows * (1 + k),
        };
        s.live.fill(0);
        for o in &mut s.options {
            o.clear();
        }
        for &j in order.iter().take(width) {
            for &i in p.a_matrix.col_slice(j).0 {
                s.options[i].push(j);
                s.live[i] += 1;
            }
        }
        s.left = 8192;
        s.visit(0.);
    }
    s.solution
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn backtracks_from_dead_end_and_respects_deadline() {
        let p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n E a\n E b\n E c\n E d\nCOLUMNS\n x a 1 b 1\n y a 1 c 1\n z b 1 d 1\n w a 1 d 1\n k b 1 c 1\nRHS\n rhs a 1 b 1\n rhs c 1 d 1\nBOUNDS\n BV b x\n BV b y\n BV b z\n BV b w\n BV b k\nENDATA\n"
        ).unwrap());
        let x = [0.9, 0.4, 0.4, 0.3, 0.3];
        assert!(seed(&p, &x, Duration::ZERO, || None).is_none());
        let sol = seed(&p, &x, Duration::from_secs(1), || None).unwrap();
        assert_eq!(sol[0], 0.);
        assert!(is_integer_feasible(&p, &sol));
    }
}
