//! Enclose the tableau equality before taking fractional parts. A weight
//! rounded up on a nonnegative distance weakens the >= cut. After the
//! distances are substituted back, round over the original variable box.
use super::{CmirSeparator, Cut, CutSense, CutType, LpProblem, MAX_CUT_NNZ};
use xepa_core::certificate::Interval;

/// v = base + sign * distance, distance >= 0.
fn endpoint(lo: f64, hi: f64, v: f64) -> Option<(f64, f64)> {
    if !v.is_finite() || lo.is_nan() || hi.is_nan() || lo > hi {
        return None;
    }
    if lo.is_finite() && (!hi.is_finite() || (v - lo).abs() <= (hi - v).abs()) {
        Some((lo, 1.))
    } else if hi.is_finite() {
        Some((hi, -1.))
    } else {
        None
    }
}

struct Slopes {
    positive: f64,
    negative: f64,
}

impl Slopes {
    fn from_rhs(b: Interval) -> Option<Self> {
        let (lo, hi) = b.endpoints();
        if lo.floor() != hi.floor() {
            return None;
        }
        let f = (lo - lo.floor()).next_down();
        let complement = (1. - (hi - hi.floor()).next_up()).next_down();
        if f < 0.05 || complement < 0.05 {
            return None;
        }
        Some(Self {
            positive: f.recip().next_up(),
            negative: complement.recip().next_up(),
        })
    }

    // Both slopes are upper bounds. An integer distance permits any
    // integer shift of its coefficient. Each such choice gives an upper
    // bound on the GMI weight, including intervals that cross an integer.
    fn weight(&self, (lo, hi): (f64, f64), sign: f64, integer: bool) -> f64 {
        let (lo, hi) = if sign > 0. { (lo, hi) } else { (-hi, -lo) };
        let shifted = |k: f64| {
            let up = if hi > k {
                ((hi - k).next_up() * self.positive).next_up()
            } else {
                0.
            };
            let down = if lo < k {
                ((k - lo).next_up() * self.negative).next_up()
            } else {
                0.
            };
            up.max(down)
        };
        if integer {
            shifted(lo.floor()).min(shifted(hi.ceil())).min(1.)
        } else {
            shifted(0.)
        }
    }
}

impl CmirSeparator {
    /// Mixed-orientation GMI fallback. The input multiplier only selects
    /// the equality. Decline when its fractional part or the final
    /// coefficient error cannot be bounded safely.
    pub fn gmi_from_multiplier(&self, model: &LpProblem, x: &[f64], y: &[f64]) -> Option<Cut> {
        let n = model.num_cols;
        let m = model.num_rows;
        if y.len() < m || m != self.csr.nrows || x.len() != n || n != self.is_int.len() {
            return None;
        }

        // y'A x - y'r = 0, r = Ax. Dropping a whole row is equivalent
        // to setting its multiplier to zero. Never drop part of a row.
        let mut rows = Vec::new();
        let mut b = Interval::default();
        let mut terms = vec![Interval::default(); n];
        let mut seen = vec![false; n];
        let mut cols = Vec::new();
        for (i, &yi) in y[..m].iter().enumerate() {
            if !yi.is_finite() || yi.abs() > 1e8 {
                return None;
            }
            if yi.abs() < 1e-10 {
                continue;
            }
            let (js, vs) = self.csr.row_slice(i);
            let mut activity = 0.;
            for (&j, &a) in js.iter().zip(vs) {
                activity += a * x[j];
                if a != 0. {
                    // Partial sums may cancel and then reappear.
                    if !std::mem::replace(&mut seen[j], true) {
                        cols.push(j);
                    }
                    terms[j].add(yi, a)?;
                }
            }
            let (z, s) = endpoint(model.row_lower[i], model.row_upper[i], activity)?;
            rows.push((i, yi, z, s));
            b.add(yi, z)?;
        }
        if cols.is_empty() {
            return None;
        }

        let mut shifts = Vec::with_capacity(cols.len());
        for &j in &cols {
            if terms[j].endpoints() == (0., 0.) {
                continue;
            }
            let (z, s) = endpoint(model.col_lower[j], model.col_upper[j], x[j])?;
            b.add_scaled(terms[j], -z)?;
            shifts.push((j, z, s));
        }
        let slopes = Slopes::from_rhs(b)?;
        let mut rhs = Interval::default();
        rhs.add(1., 1.)?;
        // Replace each aggregate with its contribution to d'x >= rhs.
        for (j, z, s) in shifts {
            let integer = self.is_int[j] && z.fract() == 0.;
            let coeff = std::mem::take(&mut terms[j]);
            let w = s * slopes.weight(coeff.endpoints(), s, integer);
            terms[j].add(w, 1.)?;
            rhs.add(w, z)?;
        }
        for (i, yi, z, s) in rows {
            let w = s * slopes.weight((-yi, -yi), s, false);
            rhs.add(w, z)?;
            let (js, vs) = self.csr.row_slice(i);
            for (&j, &a) in js.iter().zip(vs) {
                terms[j].add(w, a)?;
            }
        }

        // Normalize and reverse the inequality. For c'x <= r exported
        // as v'x <= r', require r' >= r - min (c-v)'x over the box.
        let mut peak = 0_f64;
        for &j in &cols {
            let (lo, hi) = terms[j].endpoints();
            peak = peak.max(lo.abs()).max(hi.abs());
        }
        if peak < 1e-10 {
            return None;
        }
        let scale = -peak.recip();
        let mut bound = Interval::default();
        bound.add_scaled(rhs, scale)?;
        cols.sort_unstable();
        let mut indices = Vec::new();
        let mut coefficients = Vec::new();
        let mut smallest = f64::INFINITY;
        let mut largest = 0_f64;
        for j in cols {
            let (l, u) = (model.col_lower[j], model.col_upper[j]);
            let mut c = Interval::default();
            c.add_scaled(terms[j], scale)?;
            let (lo, hi) = c.endpoints();
            let v = if lo.abs().max(hi.abs()) < 1e-7 {
                0.
            } else if l.is_finite() {
                lo
            } else {
                hi
            };
            c.add(-v, 1.)?;
            bound.add(-1., c.minimum_on(l, u)?)?;
            if v != 0. {
                if indices.len() >= MAX_CUT_NNZ {
                    return None;
                }
                indices.push(j);
                coefficients.push(v);
                smallest = smallest.min(v.abs());
                largest = largest.max(v.abs());
            }
        }
        if indices.is_empty() || largest > 1e6 * smallest {
            return None;
        }
        let mut cut = Cut {
            indices,
            coefficients,
            rhs: bound.endpoints().1,
            sense: CutSense::Le,
            efficacy: 0.,
            cut_type: CutType::Gomory,
            age: 0,
        };
        let norm = cut.norm();
        cut.efficacy = (cut.evaluate(x) - cut.rhs) / norm;
        (norm > 1e-8 && cut.efficacy.is_finite() && cut.efficacy > 1e-4).then_some(cut)
    }
}
