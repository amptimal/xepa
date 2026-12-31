//! Exact <= rows for conflict resolution and sparse MIR. Multipliers,
//! complement choices and divisor selection may be heuristic. Validity
//! depends only on signed global row sides, global endpoints and integrality.
use super::*;
use std::collections::BTreeMap;
use xepa_core::CsrMatrix;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Row {
    pub terms: BTreeMap<usize, i128>,
    pub rhs: i128,
}

const LIMIT: i128 = 1 << 48;

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

// Given v*x <= b in grid units, choose an integer q and an integer
// relaxation covering sup (q-v)*x over the global box. Multiplication
// by GRID above is exact. The outward steps cover both the subtraction
// and the product even when a tiny coefficient is rounded to zero.
fn round_term(v: f64, lo: f64, hi: f64) -> Option<(i128, i128)> {
    if v.fract() == 0. {
        return Some((v as i128, 0));
    }
    if lo >= 0. {
        return Some((v.floor() as i128, 0));
    }
    if hi <= 0. {
        return Some((v.ceil() as i128, 0));
    }
    let lower = v.floor();
    let upper = v.ceil();
    let down = ((v - lower).next_up() * -lo).next_up();
    let up = ((upper - v).next_up() * hi).next_up();
    let (q, extra) = if down <= up {
        (lower, down)
    } else {
        (upper, up)
    };
    (extra.is_finite() && extra <= LIMIT as f64).then(|| (q as i128, extra.ceil() as i128))
}

impl Row {
    fn finish(mut self) -> Option<Self> {
        self.terms.retain(|_, v| *v != 0);
        if self.terms.is_empty() || self.terms.len() > 128 {
            return None;
        }
        let mut g = self.rhs.checked_abs()?;
        for a in self.terms.values() {
            g = gcd(g, a.checked_abs()?);
        }
        self.rhs /= g;
        if self.rhs.abs() > LIMIT {
            return None;
        }
        for a in self.terms.values_mut() {
            *a /= g;
            if a.abs() > LIMIT {
                return None;
            }
        }
        Some(self)
    }

    // Nonnegative integer multipliers of oriented original rows. Each
    // input side is independently weakened on a common dyadic grid. Never
    // assume floating point cancellation between two different sides.
    pub fn aggregate(
        p: &LpProblem,
        csr: &CsrMatrix,
        sides: impl IntoIterator<Item = (usize, i128)>,
    ) -> Option<Self> {
        let mut out = Self::default();
        const GRID: f64 = 1048576.;
        let mut count = 0;
        for (side, w) in sides {
            if !(1..=1 << 26).contains(&w) {
                return None;
            }
            let i = side / 2;
            let (s, b) = if side % 2 == 0 {
                (1., p.row_upper[i])
            } else {
                (-1., -p.row_lower[i])
            };
            let (js, vs) = csr.row_slice(i);
            count += js.len();
            if count > 1024 || !b.is_finite() || b.abs() > 1e12 {
                return None;
            }
            out.rhs = out
                .rhs
                .checked_add(w.checked_mul((b * GRID).ceil() as i128)?)?;
            for (&j, &a) in js.iter().zip(vs) {
                if !a.is_finite() || a.abs() > 1e10 {
                    return None;
                }
                let v = s * a * GRID;
                let (q, slack) = round_term(v, p.col_lower[j], p.col_upper[j])?;
                out.rhs = out.rhs.checked_add(w.checked_mul(slack)?)?;
                let slot = out.terms.entry(j).or_default();
                *slot = slot.checked_add(w.checked_mul(q)?)?;
            }
        }
        out.finish()
    }

    // The MIR function for sum a*z <= b, z >= 0, after division by d.
    // Write r = b mod d. Multiply the whole cut by h=d-r to use
    // integers throughout. Euclidean remainders matter on negative terms.
    pub fn mir(&self, p: &LpProblem, d: i128, upper: impl Fn(usize, i128) -> bool) -> Option<Self> {
        if !(1..=LIMIT).contains(&d) {
            return None;
        }
        let mut b = self.rhs;
        let mut terms = Vec::with_capacity(self.terms.len());
        for (&j, &a) in &self.terms {
            let lo = p.col_lower[j].floor();
            let hi = p.col_upper[j].ceil();
            let (base, s) = if !lo.is_finite() || (hi.is_finite() && upper(j, a)) {
                (hi, -1)
            } else {
                (lo, 1)
            };
            if !base.is_finite() || base.abs() > 1e9 {
                return None;
            }
            let base = base as i128;
            b = b.checked_sub(a.checked_mul(base)?)?;
            terms.push((j, a.checked_mul(s)?, s, base));
        }
        let r = b.rem_euclid(d);
        let h = d - r;
        let mut out = Self {
            rhs: b.div_euclid(d).checked_mul(h)?,
            ..Default::default()
        };
        for (j, a, s, base) in terms {
            let c = if p.integrality[j] == Integrality::Continuous {
                a.min(0)
            } else {
                a.div_euclid(d)
                    .checked_mul(h)?
                    .checked_add((a.rem_euclid(d) - r).max(0))?
            };
            let signed = c.checked_mul(s)?;
            out.rhs = out.rhs.checked_add(signed.checked_mul(base)?)?;
            out.terms.insert(j, signed);
        }
        out.finish()
    }

    /// Complement positive terms to write a binary row as sum w*l >= D.
    /// A literal can contribute at most w, so omitting it costs w units
    /// of demand. Capping retained weights at D preserves every binary
    /// solution. Finally ceil both weights and demand after division:
    /// the new left side is integral and dominates the divided old one.
    pub fn binary_divide(
        &self,
        p: &LpProblem,
        divisor: i128,
        weaken: impl Fn(usize, i128) -> bool,
    ) -> Option<Self> {
        if !(1..=LIMIT).contains(&divisor) {
            return None;
        }
        let mut demand = self.rhs.checked_neg()?;
        let mut keep = Vec::with_capacity(self.terms.len());
        for (&j, &a) in &self.terms {
            if p.integrality[j] == Integrality::Continuous
                || !(p.col_lower[j] >= 0. && p.col_upper[j] <= 1.)
            {
                return None;
            }
            demand = demand.checked_add(a.max(0))?;
            if weaken(j, a) {
                demand = demand.checked_sub(a.checked_abs()?)?;
            } else {
                keep.push((j, a));
            }
        }
        if demand <= 0 {
            return None;
        }
        let ceil = |v: i128| v / divisor + i128::from(v % divisor != 0);
        let mut out = Self {
            rhs: -ceil(demand),
            ..Default::default()
        };
        for (j, a) in keep {
            let c = ceil(a.checked_abs()?.min(demand)) * a.signum();
            out.rhs = out.rhs.checked_add(c.max(0))?;
            out.terms.insert(j, c);
        }
        out.finish()
    }

    /// General bounded-integer saturation & weakening (extends `binary_divide`
    /// to arbitrary finite integer intervals `l_j <= x_j <= u_j`).
    /// Shifts each variable to nonnegative `z_j = u_j - x_j` (when `a_j > 0`) or
    /// `z_j = x_j - l_j` (when `a_j < 0`) so `0 <= z_j <= span_j`, weakens omitted
    /// terms by `|a_j| * span_j`, saturates retained weights at `demand`, and
    /// divides by `divisor` using exact integer ceiling.
    pub fn integer_divide(
        &self,
        p: &LpProblem,
        divisor: i128,
        weaken: impl Fn(usize, i128) -> bool,
    ) -> Option<Self> {
        if !(1..=LIMIT).contains(&divisor) {
            return None;
        }
        let mut demand = self.rhs.checked_neg()?;
        let mut keep = Vec::with_capacity(self.terms.len());
        for (&j, &a) in &self.terms {
            if p.integrality[j] == Integrality::Continuous {
                return None;
            }
            let lo = p.col_lower[j];
            let hi = p.col_upper[j];
            if !lo.is_finite() || !hi.is_finite() || lo.abs() > 1e9 || hi.abs() > 1e9 {
                return None;
            }
            let l = lo.ceil() as i128;
            let u = hi.floor() as i128;
            if l > u {
                return None;
            }
            let span = u.checked_sub(l)?;
            // `a * x_j <= b` <=> `-a * x_j >= -b`.
            // If `a > 0`: `x_j = u - z_j`, so `-a * (u - z_j) = a * z_j - a * u` => `demand += a * u`.
            // If `a < 0`: `x_j = l + z_j`, so `-a * (l + z_j) = |a| * z_j - |a| * l` => `demand += |a| * l` (= `-a * l`? Wait: `-a * l = |a| * l`, moving `-|a| * l` to RHS adds `+ |a| * l` to demand! Wait: `(-a) * (l + z_j) >= -b` => `|a| * z_j >= -b - |a| * l = -b + a * l`!).
            // Let's check with `a = -2, l = 1, u = 3, -2 x <= -4` (x >= 2):
            //   `rhs = -4`, initial `demand = 4`.
            //   `2 * (1 + z) >= 4` => `2 * z >= 2 = 4 - 2*1 = demand + a * l`!
            // Check with `a = +2, l = 1, u = 3, 2 x <= 4` (x <= 2):
            //   `rhs = 4`, initial `demand = -4`.
            //   `-2 * (3 - z) >= -4` => `2 * z >= -4 + 2*3 = 2 = demand + a * u`!
            let base = if a > 0 { u } else { l };
            demand = demand.checked_add(a.checked_mul(base)?)?;
            let w = a.checked_abs()?;
            if weaken(j, a) {
                demand = demand.checked_sub(w.checked_mul(span)?)?;
            } else {
                keep.push((j, a, base));
            }
        }
        if demand <= 0 {
            return None;
        }
        let ceil = |v: i128| v / divisor + i128::from(v % divisor != 0);
        let mut out = Self {
            rhs: -ceil(demand),
            ..Default::default()
        };
        for (j, a, base) in keep {
            // Saturation `w.min(demand)` is valid for ALL nonnegative integers z_j >= 0!
            let c_abs = ceil(a.checked_abs()?.min(demand));
            let c = c_abs * a.signum();
            // Converting back from `c_abs * z_j >= ceil(demand)`:
            //   If `a > 0`: `c_abs * (u - x_j) >= D'` => `c_abs * x_j <= c_abs * u - D'` => `rhs += c * u`.
            //   If `a < 0`: `c_abs * (x_j - l) >= D'` => `-c_abs * x_j <= -c_abs * l - D'` => `rhs += c * l` (since `c = -c_abs`).
            out.rhs = out.rhs.checked_add(c.checked_mul(base)?)?;
            out.terms.insert(j, c);
        }
        out.finish()
    }

    pub fn resolve(&self, reason: &Self, j: usize) -> Option<Self> {
        let (&a, &b) = (self.terms.get(&j)?, reason.terms.get(&j)?);
        if a == 0 || b == 0 || a.signum() == b.signum() {
            return None;
        }
        let (a, b) = (a.checked_abs()?, b.checked_abs()?);
        let g = gcd(a, b);
        let (u, v) = (b / g, a / g);
        let mut out = self.clone();
        for c in out.terms.values_mut() {
            *c = c.checked_mul(u)?;
        }
        out.rhs = self
            .rhs
            .checked_mul(u)?
            .checked_add(reason.rhs.checked_mul(v)?)?;
        for (&k, &c) in &reason.terms {
            let slot = out.terms.entry(k).or_default();
            *slot = slot.checked_add(c.checked_mul(v)?)?;
        }
        out.finish()
    }

    pub fn cut(&self) -> Option<Cut> {
        let peak = self.terms.values().map(|a| a.unsigned_abs()).max()?;
        if peak > 1 << 30 || self.rhs.unsigned_abs() > 1 << 45 {
            return None;
        }
        Some(Cut {
            indices: self.terms.keys().copied().collect(),
            coefficients: self.terms.values().map(|&a| a as f64).collect(),
            rhs: self.rhs as f64,
            sense: cuts::CutSense::Le,
            efficacy: 0.,
            cut_type: cuts::CutType::MIR,
            age: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binary_division_saturation_and_weakening_preserve_all_feasible_points() {
        let mut p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME m\nROWS\n N obj\n L c\nCOLUMNS\n x c 1\n y c 1\n z c 1\nRHS\n r c 1\nBOUNDS\n BV b x\n BV b y\n BV b z\nENDATA\n"
        ).unwrap());
        for a in [-9, -3, 2, 7] {
            for b in [-5, -1, 1, 4] {
                for rhs in -10..=10 {
                    let row = Row {
                        terms: BTreeMap::from([(0, a), (1, b), (2, -2)]),
                        rhs,
                    };
                    for divisor in 1..=6 {
                        for drop in 0..4 {
                            let Some(c) = row.binary_divide(&p, divisor, |j, _| j == drop) else {
                                continue;
                            };
                            for mask in 0usize..8 {
                                let valid = |r: &Row| {
                                    r.terms
                                        .iter()
                                        .filter(|(j, _)| (mask >> **j) & 1 == 1)
                                        .map(|(_, v)| v)
                                        .sum::<i128>()
                                        <= r.rhs
                                };
                                assert!(!valid(&row) || valid(&c));
                            }
                        }
                    }
                }
            }
        }
        p.integrality[0] = Integrality::Continuous;
        let row = Row {
            terms: BTreeMap::from([(0, 7), (1, 3)]),
            rhs: 1,
        };
        assert!(row.binary_divide(&p, 2, |_, _| false).is_none());
    }

    #[test]
    fn signed_mir_preserves_every_mixed_feasible_slice() {
        let p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME m\nROWS\n N obj\n L c\nCOLUMNS\n x c 1\n y c 1\n t c 1\nRHS\n r c 1\nBOUNDS\n LI b x -2\n UI b x 2\n BV b y\n LO b t -1\n UP b t 2\nENDATA\n").unwrap());
        assert_ne!(p.integrality[0], Integrality::Continuous);
        let mut checked = 0;
        for seed in 0..96 {
            let a = seed % 11 - 5;
            let b = seed * 7 % 13 - 6;
            let c = seed * 17 % 9 - 4;
            let rhs = seed * 19 % 15 - 7;
            if c == 0 {
                continue;
            }
            let row = Row {
                terms: BTreeMap::from([(0, a), (1, b), (2, c)]),
                rhs,
            };
            for mask in 0..8 {
                for d in 2..=9 {
                    let Some(v) = row
                        .mir(&p, d, |j, _| mask & (1 << j) != 0)
                        .and_then(|r| r.cut())
                    else {
                        continue;
                    };
                    for x in -2..=2 {
                        for y in 0..=1 {
                            let edge = (rhs - a * x - b * y) as f64 / c as f64;
                            for t in [-1., edge, 2.] {
                                if (-1. ..=2.).contains(&t)
                                    && (a * x + b * y) as f64 + c as f64 * t <= rhs as f64 + 1e-10
                                {
                                    assert!(
                                        v.is_satisfied_by(&[x as f64, y as f64, t]),
                                        "{row:?} {v:?}"
                                    );
                                    checked += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 10000);
    }
    #[test]
    fn directed_rounding_does_not_cancel_a_tiny_free_residual() {
        let mut p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME m\nROWS\n N obj\n L a\n G b\nCOLUMNS\n x a 1 b 2\n t a 1 b 1\nRHS\n r a 1\nBOUNDS\n BV b x\n FR b t\nENDATA\n").unwrap());
        let sides = [(0, 1), (3, 1)];
        let row = Row::aggregate(&p, &p.a_matrix.to_csr(), sides).unwrap();
        assert_eq!(row.terms, BTreeMap::from([(0, -1)]));
        let i = p.a_matrix.col_ptrs[1];
        p.a_matrix.values[i] = 1.0_f64.next_down();
        assert!(Row::aggregate(&p, &p.a_matrix.to_csr(), sides).is_none());
        p.col_lower[1] = 0.;
        let row = Row::aggregate(&p, &p.a_matrix.to_csr(), sides).unwrap();
        assert!(row.terms[&1] < 0);
        assert!(Row::aggregate(&p, &p.a_matrix.to_csr(), [(0, -1)]).is_none());
        assert!(Row::aggregate(&p, &p.a_matrix.to_csr(), [(1, 1)]).is_none());
    }

    #[test]
    fn signed_box_rounding_encloses_both_endpoints() {
        for numerator in -256_i128..=256 {
            let v = numerator as f64 / 16.;
            for lower in [-11_i128, -1, 0, 3] {
                for upper in [-3_i128, 0, 2, 19] {
                    if lower > upper {
                        continue;
                    }
                    let (q, slack) = round_term(v, lower as f64, upper as f64).unwrap();
                    for x in [lower, upper] {
                        assert!((16 * q - numerator) * x <= 16 * slack);
                    }
                }
            }
        }
        assert!(round_term(0.5, f64::NEG_INFINITY, f64::INFINITY).is_none());
        assert_eq!(round_term(0.5, -3., f64::INFINITY), Some((0, 2)));
        assert_eq!(round_term(0.5, f64::NEG_INFINITY, 3.), Some((1, 2)));
    }

    #[test]
    fn oversized_resolution_is_discarded_before_normalization() {
        let left = Row {
            terms: BTreeMap::from([(0, 1), (1, i128::MAX)]),
            rhs: 1,
        };
        let right = Row {
            terms: BTreeMap::from([(0, -2), (1, 2)]),
            rhs: 2,
        };
        assert!(left.resolve(&right, 0).is_none());
        let extreme = Row {
            terms: BTreeMap::from([(0, i128::MIN)]),
            rhs: 0,
        };
        assert!(extreme.resolve(&left, 0).is_none());
        assert!(extreme.cut().is_none());
        let huge = Row {
            terms: BTreeMap::from([(0, 1)]),
            rhs: i128::MAX,
        };
        assert!(huge.resolve(&right, 0).is_none());
    }

    #[test]
    fn signed_fractional_elimination_keeps_the_required_slack() {
        let mut p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME m\nROWS\n N obj\n L a\n G b\nCOLUMNS\n x a 1 b 2\n t a 1 b 1\nRHS\n r a 1\nBOUNDS\n BV b x\n LO b t -3\n UP b t 3\nENDATA\n").unwrap());
        let i = p.a_matrix.col_ptrs[1];
        p.a_matrix.values[i] = 1.0_f64.next_down();
        let row = Row::aggregate(&p, &p.a_matrix.to_csr(), [(0, 1), (3, 1)]).unwrap();
        assert_eq!(row.terms, BTreeMap::from([(0, -1048576)]));
        assert_eq!(row.rhs, 1048577);
    }

    #[test]
    fn general_bounded_integer_divide_preserves_all_feasible_assignments() {
        // x0 in [0, 3], x1 in [-2, 4], x2 in [1, 3] (all general integers)
        // Row: 5*x0 - 3*x1 + 2*x2 <= 10
        let p = LpProblem {
            name: "intdiv".into(),
            num_rows: 0,
            num_cols: 3,
            a_matrix: xepa_core::CscMatrix::empty(0, 3),
            cost: vec![0.0; 3],
            col_lower: vec![0.0, -2.0, 1.0],
            col_upper: vec![3.0, 4.0, 3.0],
            row_lower: vec![],
            row_upper: vec![],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Integer; 3],
        };
        let row = Row {
            terms: BTreeMap::from([(0, 5), (1, -3), (2, 2)]),
            rhs: 10,
        };
        for div in [1i128, 2, 3, 5] {
            for drop_col in [usize::MAX, 0, 1, 2] {
                let Some(derived) = row.integer_divide(&p, div, |j, _| j == drop_col) else {
                    continue;
                };
                for x0 in 0..=3i128 {
                    for x1 in -2..=4i128 {
                        for x2 in 1..=3i128 {
                            if 5 * x0 - 3 * x1 + 2 * x2 <= 10 {
                                let lhs = derived.terms.get(&0).copied().unwrap_or(0) * x0
                                    + derived.terms.get(&1).copied().unwrap_or(0) * x1
                                    + derived.terms.get(&2).copied().unwrap_or(0) * x2;
                                assert!(
                                    lhs <= derived.rhs,
                                    "div={div} drop={drop_col} violated at ({x0},{x1},{x2}): {derived:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
