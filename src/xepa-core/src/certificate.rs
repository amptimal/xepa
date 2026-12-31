//! Original-space LP certificate checks shared by simplex, barrier and PDHG.
//! The matrix and bounds are borrowed. No scaled coefficient is used in
//! these tests, even when the candidate came from an equilibrated solve.

use crate::{LpProblem, ObjSense};

/// Accumulate original-space activities and costs for verification. Keep
/// the product residual (FMA) and addition residual (TwoSum) instead of
/// rounding every intermediate total. Ordinary sums need just two words
/// of precision. A further cancellation can expose still smaller terms.
#[derive(Default, Clone)]
pub struct ProductSum {
    high: f64,
    low: f64,
    rest: Option<Box<ProductSum>>,
}

impl ProductSum {
    #[inline]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let sum = a + b;
        let delta = sum - a;
        (sum, (a - (sum - delta)) + (b - delta))
    }

    #[inline]
    fn accumulate(&mut self, term: f64) {
        let (sum, error) = Self::two_sum(self.high, term);
        self.high = sum;
        if error != 0. {
            let (low, residual) = Self::two_sum(self.low, error);
            self.low = low;
            if residual != 0. && residual.is_finite() {
                self.rest
                    .get_or_insert_with(Default::default)
                    .accumulate(residual);
            }
        }
    }

    #[inline]
    pub fn add_product(&mut self, a: f64, b: f64) {
        let product = a * b;
        self.accumulate(product);
        let error = a.mul_add(b, -product);
        if error != 0. {
            self.accumulate(error);
        }
    }

    pub fn value(&self) -> f64 {
        let (sum, error) = Self::two_sum(self.high, self.low);
        match &self.rest {
            Some(rest) => sum + (error + rest.value()),
            None => sum,
        }
    }
}

/// Dot product plus a constant, including the constant in the accumulation.
pub fn dot(offset: f64, terms: impl IntoIterator<Item = (f64, f64)>) -> f64 {
    let mut sum = ProductSum {
        high: offset,
        ..Default::default()
    };
    for (a, x) in terms {
        sum.add_product(a, x);
    }
    sum.value()
}

impl LpProblem {
    /// A numerical failure on a singleton domain can sometimes be resolved
    /// exactly. Enclose the rounding errors separately so that a large
    /// intermediate activity does not widen the interval at every addition.
    pub fn fixed_row_conflict(&self) -> bool {
        if self.col_lower != self.col_upper || self.num_rows == 0 {
            return false;
        }
        let mut rows = vec![(0., Interval::default()); self.num_rows];
        for (j, &x) in self.col_lower.iter().enumerate() {
            if !x.is_finite() {
                return false;
            }
            let (indices, values) = self.a_matrix.col_slice(j);
            for (&i, &a) in indices.iter().zip(values) {
                let (main, errors) = &mut rows[i];
                let product = a * x;
                if product.abs() < f64::MIN_POSITIVE / f64::EPSILON {
                    // The product residual itself could underflow.
                    if errors.add(a, x).is_none() {
                        return false;
                    }
                    continue;
                }
                let (sum, residue) = ProductSum::two_sum(*main, product);
                *main = sum;
                if errors.add(residue, 1.).is_none()
                    || errors.add(a.mul_add(x, -product), 1.).is_none()
                {
                    return false;
                }
            }
        }
        rows.into_iter().enumerate().any(|(i, (main, mut errors))| {
            errors.add(main, 1.).is_some()
                && (errors.lo > self.row_upper[i] || errors.hi < self.row_lower[i])
        })
    }

    /// Recompute the objective in original units, including the offset.
    pub fn objective_at(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.num_cols);
        dot(
            self.offset,
            self.cost.iter().copied().zip(x.iter().copied()),
        )
    }
}

impl crate::CscMatrix {
    /// High-accuracy Ax for checking the original problem. The iterative
    /// kernels can continue to use the ordinary sparse product.
    pub fn checked_activity(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.ncols);
        let mut sums = vec![ProductSum::default(); self.nrows];
        for (j, &v) in x.iter().enumerate() {
            if v != 0. {
                let (rows, values) = self.col_slice(j);
                for (&i, &a) in rows.iter().zip(values) {
                    sums[i].add_product(a, v);
                }
            }
        }
        sums.iter().map(ProductSum::value).collect()
    }
}

pub struct Model<'a> {
    pub col_ptrs: &'a [usize],
    pub row_indices: &'a [usize],
    pub values: &'a [f64],
    pub row_lower: &'a [f64],
    pub row_upper: &'a [f64],
    pub col_lower: &'a [f64],
    pub col_upper: &'a [f64],
    pub cost: &'a [f64],
    pub minimize: bool,
}

impl<'a> From<&'a LpProblem> for Model<'a> {
    fn from(p: &'a LpProblem) -> Self {
        Self {
            col_ptrs: &p.a_matrix.col_ptrs,
            row_indices: &p.a_matrix.row_indices,
            values: &p.a_matrix.values,
            row_lower: &p.row_lower,
            row_upper: &p.row_upper,
            col_lower: &p.col_lower,
            col_upper: &p.col_upper,
            cost: &p.cost,
            minimize: p.sense == ObjSense::Minimize,
        }
    }
}

/// Outward enclosure of a scalar product, initially zero. Preserve exact
/// cancellation in free columns. Widen subnormal products even when their
/// FMA residual could have rounded to zero. Discard on arithmetic failure.
#[derive(Clone, Copy, Default)]
pub struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    pub fn endpoints(self) -> (f64, f64) {
        (self.lo, self.hi)
    }

    /// Accumulate a product of two represented values.
    pub fn add(&mut self, a: f64, b: f64) -> Option<()> {
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        if a == 0. || b == 0. {
            return Some(());
        }
        let p = a * b;
        let residual = a.mul_add(b, -p);
        let tiny = p.abs() < f64::MIN_POSITIVE / f64::EPSILON;
        let down = if tiny || residual < 0. {
            p.next_down()
        } else {
            p
        };
        let up = if tiny || residual > 0. {
            p.next_up()
        } else {
            p
        };
        let (lo, dl) = ProductSum::two_sum(self.lo, down);
        let (hi, dh) = ProductSum::two_sum(self.hi, up);
        self.lo = if dl < 0. { lo.next_down() } else { lo };
        self.hi = if dh > 0. { hi.next_up() } else { hi };
        (self.lo.is_finite() && self.hi.is_finite()).then_some(())
    }

    /// Accumulate scale times a previously enclosed quantity.
    pub fn add_scaled(&mut self, value: Self, scale: f64) -> Option<()> {
        if value.lo == value.hi {
            return self.add(value.lo, scale);
        }
        let (low, high) = if scale >= 0. {
            (value.lo, value.hi)
        } else {
            (value.hi, value.lo)
        };
        let mut upper = *self;
        self.add(low, scale)?;
        upper.add(high, scale)?;
        self.hi = upper.hi;
        Some(())
    }

    /// Lower bound for c*x for any c in this enclosure and x in [lo, hi].
    /// A zero coefficient needs no finite endpoint.
    pub fn minimum_on(self, lo: f64, hi: f64) -> Option<f64> {
        if lo > hi || lo.is_nan() || hi.is_nan() {
            return None;
        }
        let mut least = f64::INFINITY;
        for v in [self.lo, self.hi] {
            let mut term = Self::default();
            if v != 0. {
                term.add(v, if v > 0. { lo } else { hi })?;
            }
            least = least.min(term.lo);
        }
        Some(least)
    }
}

/// Certified lower support on the last columns of a minimization LP.
/// For any row multipliers, the row box bounds y'Ax from below. Minimize
/// the remaining cost (c - A'y) over the eliminated column intervals.
/// For kept columns, absorb coefficient rounding into the intercept using
/// their *global* bounds. Pass zero_cost for a pure feasibility inequality.
pub fn affine_support(
    lp: &LpProblem,
    y: &[f64],
    global: &[(f64, f64)],
    zero_cost: bool,
) -> Option<(f64, Vec<f64>)> {
    if lp.sense != ObjSense::Minimize || y.len() != lp.num_rows {
        return None;
    }
    let split = lp.num_cols.checked_sub(global.len())?;
    let mut intercept = Interval::default();
    if !zero_cost {
        intercept.add(lp.offset, 1.)?;
    }
    for (i, &v) in y.iter().enumerate() {
        if v != 0. {
            intercept.add(
                v,
                if v > 0. {
                    lp.row_lower[i]
                } else {
                    lp.row_upper[i]
                },
            )?;
        }
    }
    let mut slopes = Vec::with_capacity(global.len());
    for j in 0..lp.num_cols {
        let mut c = Interval::default();
        if !zero_cost {
            c.add(lp.cost[j], 1.)?;
        }
        let (rows, vals) = lp.a_matrix.col_slice(j);
        for (&i, &a) in rows.iter().zip(vals) {
            c.add(-a, y[i])?;
        }
        let (lo, hi) = if j < split {
            (lp.col_lower[j], lp.col_upper[j])
        } else {
            // Use one endpoint as the slope, so the correction is
            // one-sided even when the domain crosses zero.
            let domain = global[j - split];
            let slope = if domain.0.is_finite() { c.lo } else { c.hi };
            // Absorb negligible slopes into the intercept over the
            // whole box before any sparse kernel could discard them.
            let slope = if slope.abs() < 1e-10 && domain.0.is_finite() && domain.1.is_finite() {
                0.
            } else {
                slope
            };
            slopes.push(slope);
            c.add(-slope, 1.)?;
            domain
        };
        intercept.add(c.minimum_on(lo, hi)?, 1.)?;
    }
    Some((intercept.lo, slopes))
}

/// Farkas test min(y' row_box) > max((A'y)' col_box). Check both
/// endpoints of each enclosed coefficient before accepting a strict gap.
pub fn separates(lp: &Model<'_>, y: &[f64]) -> bool {
    if y.len() != lp.row_lower.len() {
        return false;
    }
    let mut lhs = Interval::default();
    for (i, &v) in y.iter().enumerate() {
        if v != 0.
            && lhs
                .add(
                    v,
                    if v > 0. {
                        lp.row_lower[i]
                    } else {
                        lp.row_upper[i]
                    },
                )
                .is_none()
        {
            return false;
        }
    }
    let mut rhs = Interval::default();
    for j in 0..lp.cost.len() {
        let mut c = Interval::default();
        for k in lp.col_ptrs[j]..lp.col_ptrs[j + 1] {
            if c.add(lp.values[k], y[lp.row_indices[k]]).is_none() {
                return false;
            }
        }
        let mut upper = f64::NEG_INFINITY;
        for v in [c.lo, c.hi] {
            let mut term = Interval::default();
            if v != 0.
                && term
                    .add(
                        v,
                        if v > 0. {
                            lp.col_upper[j]
                        } else {
                            lp.col_lower[j]
                        },
                    )
                    .is_none()
            {
                return false;
            }
            upper = upper.max(term.hi);
        }
        if rhs.add(upper, 1.).is_none() {
            return false;
        }
    }
    lhs.lo > rhs.hi
}

/// Dual infeasibility alone cannot prove primal unboundedness. Require
/// a feasible base point as well as a certified descent direction.
pub fn improving_ray(lp: &Model<'_>, d: &[f64], start: Option<&[f64]>) -> bool {
    if d.len() != lp.cost.len() || start.is_some_and(|x| x.len() != d.len()) {
        return false;
    }
    let mut base = vec![Interval::default(); lp.row_lower.len()];
    let mut ray = base.clone();
    let mut cost = Interval::default();
    for (j, &v) in d.iter().enumerate() {
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        if lo > hi
            || lo.is_nan()
            || hi.is_nan()
            || (v < 0. && lo.is_finite())
            || (v > 0. && hi.is_finite())
            || cost.add(v, lp.cost[j]).is_none()
        {
            return false;
        }
        let anchor = start.map_or(0., |x| x[j]).clamp(lo, hi);
        if !anchor.is_finite() {
            return false;
        }
        for k in lp.col_ptrs[j]..lp.col_ptrs[j + 1] {
            let i = lp.row_indices[k];
            let a = lp.values[k];
            if base[i].add(a, anchor).is_none() || ray[i].add(a, v).is_none() {
                return false;
            }
        }
    }
    (if lp.minimize {
        cost.hi < 0.
    } else {
        cost.lo > 0.
    }) && (0..lp.row_lower.len()).all(|i| {
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        base[i].lo >= lo
            && base[i].hi <= hi
            && (!lo.is_finite() || ray[i].lo >= 0.)
            && (!hi.is_finite() || ray[i].hi <= 0.)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dot_tracks_products_and_multiple_scales() {
        let e = f64::EPSILON;
        assert_eq!(dot(-1., [(1. + e, 1. - e)]), -e * e);
        assert_eq!(
            dot(1e100, [(1e50, 1.), (1., 1.), (-1e100, 1.), (-1e50, 1.)]),
            1.
        );
        assert!(!dot(0., [(f64::MAX, 2.)]).is_finite());
    }

    #[test]
    fn negative_scale_reverses_endpoints_and_support_checks_unbounded_sides() {
        let mut c = Interval::default();
        c.add(1., 1.).unwrap();
        c.add(1., f64::EPSILON / 2.).unwrap();
        let mut d = Interval::default();
        d.add_scaled(c, -2.).unwrap();
        assert_eq!(d.endpoints(), ((-2_f64).next_down(), -2.));
        assert_eq!(
            d.minimum_on(f64::NEG_INFINITY, 2.),
            Some((-4_f64).next_down())
        );
        assert_eq!(d.minimum_on(0., f64::INFINITY), None);
        d.add(1., 2.).unwrap();
        assert_eq!(d.minimum_on(-1., 0.), Some(0.));
    }

    #[test]
    fn underflow_and_cancellation_do_not_form_a_false_proof() {
        let mut s = Interval::default();
        s.add(1., 1.).unwrap();
        s.add(-1., 1.).unwrap();
        assert_eq!((s.lo, s.hi), (0., 0.));
        s.add(f64::from_bits(1), 0.5).unwrap();
        assert!(s.lo <= 0. && s.hi > 0.);
        assert!(s.add(f64::MAX, 2.).is_none());
    }
}
