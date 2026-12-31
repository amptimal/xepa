//! Sparse, exact MIR on sums of oriented row sides.
//!
//! Propose aggregates by grouping rows with the same cancellation
//! partners. A small residual support is allowed. The proposal uses the
//! current LP point, but the proof uses only signed global row sides.

use super::{
    Cut, Integrality, LpProblem,
    cuts::{CutSense, CutType},
};
use std::{collections::BTreeSet, time::Instant};
use xepa_core::CsrMatrix;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Side(usize, i64);

impl Side {
    fn rhs(self, p: &LpProblem) -> f64 {
        if self.1 == 1 {
            p.row_lower[self.0]
        } else {
            -p.row_upper[self.0]
        }
    }
}

// Each term and side is bounded by 2^24 and each aggregate uses
// at most 2^21 terms, including repeated column occurrences.
fn exact(v: f64) -> bool {
    v.abs() <= 16_777_216. && v.fract() == 0.
}

struct Sum {
    entries: Vec<i64>,
    touched: Vec<usize>,
    rhs: i64,
}
impl Sum {
    fn new(n: usize) -> Self {
        Self {
            entries: vec![0; n],
            touched: vec![],
            rhs: 0,
        }
    }
    fn clear(&mut self) {
        for j in self.touched.drain(..) {
            self.entries[j] = 0;
        }
        self.rhs = 0;
    }
    fn add(&mut self, p: &LpProblem, a: &CsrMatrix, s: Side) {
        self.rhs += s.rhs(p) as i64;
        let (js, cs) = a.row_slice(s.0);
        for (&j, &c) in js.iter().zip(cs) {
            if self.entries[j] == 0 {
                self.touched.push(j);
            }
            self.entries[j] += s.1 * c as i64;
        }
    }

    /// For d>0, write the integer coefficients as d*q + t, 0<=t<d.
    /// Cap each t at r = rhs mod d. If the integer part falls short
    /// by k>=1 units, the nonnegative residual must supply at least
    /// d*(k-1)+r, hence at least k*r after capping. Negative continuous
    /// terms may be dropped since every coordinate is nonnegative.
    fn round(&mut self, p: &LpProblem, x: &[f64]) -> Option<Cut> {
        self.touched.sort_unstable();
        self.touched.dedup();
        let mut divisors = BTreeSet::from([2, 3, 5]);
        for &j in &self.touched {
            let v = self.entries[j].abs();
            if v >= 2 && p.integrality[j] != Integrality::Continuous && divisors.len() < 10 {
                divisors.insert(v);
            }
        }
        let mut best = None;
        let mut score = 1e-6;
        for d in divisors {
            let r = self.rhs.rem_euclid(d);
            if r == 0 {
                continue;
            }
            let mut cut = Cut {
                indices: vec![],
                coefficients: vec![],
                rhs: ((self.rhs.div_euclid(d) + 1) * r) as f64,
                sense: CutSense::Ge,
                cut_type: CutType::MIR,
                age: 0,
                efficacy: 0.,
            };
            for &j in &self.touched {
                let c = self.entries[j];
                let v = if p.integrality[j] == Integrality::Continuous {
                    c.max(0)
                } else {
                    c.div_euclid(d) * r + c.rem_euclid(d).min(r)
                };
                if v != 0 {
                    cut.indices.push(j);
                    cut.coefficients.push(v as f64);
                }
            }
            if cut.indices.is_empty() || cut.indices.len() > 1024 {
                continue;
            }
            cut.efficacy = cut.normalized_efficacy(x);
            if cut.efficacy > score {
                score = cut.efficacy;
                best = Some(cut);
            }
        }
        best
    }
}

pub(super) fn separate(
    p: &LpProblem,
    a: &CsrMatrix,
    x: &[f64],
    end: Instant,
    combine: bool,
) -> Vec<Cut> {
    if p.a_matrix.nnz() > 500_000
        || p.num_cols > 100_000
        || p.num_rows > 100_000
        || !p.integrality.contains(&Integrality::Continuous)
        || Instant::now() >= end
    {
        return vec![];
    }
    let mut opposite = vec![None; p.num_cols];
    let mut sources = vec![];
    for i in 0..p.num_rows {
        if i % 256 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            return vec![];
        }
        let (js, cs) = a.row_slice(i);
        if js.len() < 2
            || js
                .iter()
                .any(|&j| p.col_lower[j].is_nan() || p.col_lower[j] < 0.)
            || !cs.iter().all(|&v| exact(v))
        {
            continue;
        }
        for side in [Side(i, 1), Side(i, -1)] {
            if !exact(side.rhs(p)) {
                continue;
            }
            let mut positive = false;
            let mut integral = false;
            for (&j, &c) in js.iter().zip(cs) {
                if p.integrality[j] != Integrality::Continuous {
                    integral = true;
                } else if c * (side.1 as f64) > 0. {
                    positive = true;
                }
            }
            if integral {
                for (&j, &c) in js.iter().zip(cs) {
                    if p.integrality[j] == Integrality::Continuous && c * (side.1 as f64) < 0. {
                        opposite[j] = Some(side);
                    }
                }
            }
            if positive && side.rhs(p) > 0. {
                sources.push(side);
            }
        }
    }
    if !opposite.iter().any(Option::is_some) {
        return vec![];
    }
    let mut seeds = BTreeSet::new();
    let mut partners = vec![];
    for s in sources {
        let (js, cs) = a.row_slice(s.0);
        let mut all = vec![];
        let mut active = vec![];
        for (&j, &c) in js.iter().zip(cs) {
            if c * (s.1 as f64) > 0.
                && let Some(t) = opposite[j]
                && s.0 != t.0
            {
                all.push(t);
                if x[j] > 1e-7 {
                    active.push(t);
                }
            }
        }
        if all.is_empty() {
            continue;
        }
        for set in [&mut all, &mut active] {
            set.sort_unstable();
            set.dedup();
            if (1..=128).contains(&set.len()) && seeds.len() < 512 {
                seeds.insert(set.clone());
            }
        }
        partners.push((s, all, active));
    }
    if combine {
        // A single neighborhood need not expose a fractional aggregate.
        // Merge frequent supports in pairs, then recompute the complete
        // inequality from scratch. No cancellation is assumed from overlap.
        let mut frequency = std::collections::BTreeMap::new();
        for (_, all, _) in &partners {
            if all.len() <= 64 {
                *frequency.entry(all).or_insert(0usize) += 1;
            }
        }
        let mut frequent: Vec<_> = frequency.into_iter().filter(|(_, n)| *n >= 2).collect();
        frequent.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        frequent.truncate(12);
        for (i, (left, _)) in frequent.iter().enumerate() {
            for (right, _) in &frequent[..i] {
                let mut pair = left.to_vec();
                pair.extend_from_slice(right);
                pair.sort_unstable();
                pair.dedup();
                seeds.insert(pair);
            }
        }
    }
    let mut out = vec![];
    let mut sum = Sum::new(p.num_cols);
    let mut picked = vec![0; p.num_rows];
    let mut work = 0;
    for set in seeds {
        for &Side(i, sign) in &set {
            picked[i] = sign;
        }
        for active_only in [false, true] {
            if Instant::now() >= end || xepa_core::execution::cancelled() || work > 2_000_000 {
                return out;
            }
            sum.clear();
            for &s in &set {
                sum.add(p, a, s);
            }
            let mut count = 0;
            for (s, all, active) in &partners {
                let list = if active_only { active } else { all };
                work += 1 + list.len();
                if !list.is_empty() && list.iter().all(|t| picked[t.0] == t.1) {
                    sum.add(p, a, *s);
                    count += 1;
                }
            }
            work += sum.touched.len();
            if count > 0
                && let Some(c) = sum.round(p, x)
            {
                out.push(c);
                if out.len() >= 64 {
                    return out;
                }
            }
        }
        for &Side(i, _) in &set {
            picked[i] = 0;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn problem() -> LpProblem {
        LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME rows\nROWS\n N obj\n G a\n L b\n L c\n G d\nCOLUMNS\n x obj 1 c -3\n y obj 1 d 3\n u a 1 c 1\n v b -1 d -1\n w a 1 d -1\n t b -1 c 1\nRHS\n r a 2 b -2\nBOUNDS\n BV b x\n BV b y\nENDATA\n"
        ).unwrap())
    }

    #[test]
    fn overlapping_supports_charge_the_shared_row_only_once() {
        // Four units in total. Each of the two repeated neighborhoods
        // can cover its two units with one activation. Their union
        // requires two because each activation supplies at most three.
        let p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME pair\nROWS\n N obj\n G a\n G b\n G c\n G d\n L u\n L v\n L w\nCOLUMNS\n x obj 1 u -3\n y obj 1 v -3\n z obj 1 w -3\n au a 1 u 1\n av a 1 v 1\n bu b 1 u 1\n bv b 1 v 1\n cv c 1 v 1\n cw c 1 w 1\n dv d 1 v 1\n dw d 1 w 1\nRHS\n r a 1 b 1\n r c 1 d 1\nBOUNDS\n BV b x\n BV b y\n BV b z\nENDATA\n"
        ).unwrap());
        let mut x = [0.5; 11];
        x[..3].copy_from_slice(&[1. / 3., 2. / 3., 1. / 3.]);
        let a = p.a_matrix.to_csr();
        let end = Instant::now() + Duration::from_secs(1);
        assert!(separate(&p, &a, &x, end, false).is_empty());
        let cuts = separate(&p, &a, &x, end, true);
        assert!(
            cuts.iter()
                .any(|c| c.indices == [0, 1, 2] && c.coefficients == [1., 1., 1.] && c.rhs == 2.)
        );
    }

    #[test]
    fn sparse_cancellation_cuts_fractional_activity_and_enters_pool() {
        let p = problem();
        let x = [2. / 3., 2. / 3., 2., 2., 0., 0.];
        let mut pool = crate::cuts::CutPool::new(64);
        let cuts = separate(
            &p,
            &p.a_matrix.to_csr(),
            &x,
            Instant::now() + Duration::from_secs(1),
            true,
        );
        for c in cuts {
            assert!(c.violation(&x) > 1e-6);
            for i in 0..=8 {
                for j in 0..=8 {
                    let (u, v) = (i as f64 / 4., j as f64 / 4.);
                    let pt = [1., 1., u, v, 2. - u, 2. - v];
                    if (u - v).abs() <= 1. {
                        assert!(c.is_satisfied_by(&pt));
                    }
                }
            }
            pool.add(c, p.num_cols);
        }
        assert!(!pool.is_empty());
    }

    #[test]
    fn signed_mir_preserves_continuous_endpoints_for_negative_quotients() {
        let p = problem();
        let mut sum = Sum::new(6);
        let mut found = 0;
        for b in -9..10 {
            for c in -11..12 {
                if c == 0 {
                    continue;
                }
                sum.clear();
                sum.rhs = b;
                sum.touched.extend([0, 1, 2, 3]);
                sum.entries[..4].copy_from_slice(&[c, 5, 2, -1]);
                for v in [0.2, 0.5, 0.8] {
                    let x = [
                        v,
                        0.4,
                        ((b as f64 - c as f64 * v - 2.) / 2.).max(0.),
                        0.,
                        0.,
                        0.,
                    ];
                    if let Some(cut) = sum.round(&p, &x) {
                        found += 1;
                        for a in [0, 1] {
                            for y in [0, 1] {
                                for h in [0, 1, 7] {
                                    let z = (b - c * a - 5 * y + h).max(0) as f64 / 2.;
                                    assert!(cut.is_satisfied_by(&[
                                        a as f64, y as f64, z, h as f64, 0., 0.
                                    ]));
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(found > 50);
    }

    #[test]
    fn refuses_rounded_input_and_negative_domains() {
        let mut p = problem();
        let run = |p: &LpProblem| {
            separate(
                p,
                &p.a_matrix.to_csr(),
                &[0.5; 6],
                Instant::now() + Duration::from_secs(1),
                true,
            )
        };
        assert!(!run(&p).is_empty());
        for c in &mut p.a_matrix.values {
            *c = c.next_up();
        }
        assert!(run(&p).is_empty());
        let mut p = problem();
        p.col_lower[2..].fill(-1.);
        assert!(run(&p).is_empty());
    }
}
