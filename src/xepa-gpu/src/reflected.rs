//! Reflected Halpern PDHG on the original row intervals and column boxes.
//! Scaling and restart decisions are shared by the CPU and Metal backends.
use std::time::Instant;
use xepa_core::{LpProblem, ObjSense, execution};

#[derive(Debug)]
pub struct Point {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub iterations: usize,
    /// Number of the completed iterations using compensated arithmetic.
    pub compensated_iterations: usize,
    pub residual: f64,
}
// The public sparse type can be constructed with arbitrary raw arrays.
// Validate before exposing device indices to unchecked shader loads.
pub(crate) fn valid(p: &LpProblem) -> bool {
    let (m, n) = (p.num_rows, p.num_cols);
    let a = &p.a_matrix;
    m <= i32::MAX as usize
        && n <= i32::MAX as usize
        && m == a.nrows
        && n == a.ncols
        && p.row_lower.len() == m
        && p.row_upper.len() == m
        && p.cost.len() == n
        && p.integrality.len() == n
        && p.col_lower.len() == n
        && p.col_upper.len() == n
        && a.col_ptrs.len() == n + 1
        && a.col_ptrs[0] == 0
        && a.col_ptrs[n] == a.values.len()
        && a.col_ptrs.is_sorted()
        && a.row_indices.len() == a.values.len()
        && a.row_indices.iter().all(|&i| i < m)
        && a.values
            .iter()
            .chain(&p.cost)
            .all(|&v| (v as f32).is_finite())
        && p.row_lower
            .iter()
            .chain(&p.col_lower)
            .zip(p.row_upper.iter().chain(&p.col_upper))
            .all(|(&l, &u)| l <= u && l < f64::INFINITY && u > f64::NEG_INFINITY)
}

pub(crate) fn stopped(end: Instant) -> bool {
    execution::cancelled() || Instant::now() >= end
}
pub(crate) struct Scaling<T> {
    pub cs: Vec<f64>,
    pub rs: Vec<f64>,
    pub cols: Vec<f64>,
    pub rows: Vec<f64>,
    pub unit: f64,
    pub values: Vec<T>,
    #[cfg(target_os = "macos")]
    pub exact_f32: bool,
}

impl<T> Scaling<T> {
    pub fn new(
        p: &LpProblem,
        limit: usize,
        tight: bool,
        end: Instant,
        convert: impl Fn(f64) -> T,
    ) -> Option<Self> {
        let (m, n) = (p.num_rows, p.num_cols);
        let a = &p.a_matrix;
        let sign = if p.sense == ObjSense::Minimize {
            1.
        } else {
            -1.
        };
        use xepa_core::equilibration::{Mode, ruiz};
        let rounds = if tight {
            10
        } else if limit <= 128 {
            1
        } else {
            5
        };
        let factors = ruiz(a, Mode::Reflected, rounds, || stopped(end))?;
        let (mut rs, mut cs) = (factors.rows, factors.cols);
        // When tight precision is requested and every original matrix entry is
        // already exact in IEEE 754 binary32, snap Ruiz factors to exact powers
        // of two so every scaled entry stays bit-exact in f32 (zero mantissa
        // rounding), enabling half-bandwidth exact-fp32 + float2 accumulation.
        let orig_exact_f32 = tight
            && a.values
                .iter()
                .all(|&x| x.is_finite() && (x as f32) as f64 == x);
        if orig_exact_f32 {
            for s in rs.iter_mut().chain(cs.iter_mut()) {
                if *s > 0.0 && s.is_finite() {
                    let exp = s.log2().round().clamp(-30.0, 30.0) as i32;
                    *s = 2.0_f64.powi(exp);
                }
            }
        }
        let mut rows = vec![0f64; m];
        let mut cols = vec![0f64; n];
        rows.fill(0.);
        let mut v = Vec::with_capacity(a.nnz());
        #[cfg(target_os = "macos")]
        let mut exact_f32 = orig_exact_f32;
        for j in 0..n {
            if j % 16384 == 0 && stopped(end) {
                return None;
            }
            for k in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let i = a.row_indices[k];
                let t = a.values[k] * rs[i] * cs[j];
                if !(t as f32).is_finite() {
                    return None;
                }
                #[cfg(target_os = "macos")]
                if exact_f32 && (t as f32) as f64 != t {
                    exact_f32 = false;
                }
                cols[j] += t.abs();
                rows[i] += t.abs();
                v.push(convert(t));
            }
        }
        // Balance RHS and cost without changing the operator or its diagonal
        // steps. Count only the displacement required from zero: loose finite
        // bounds (big M) are poor estimates of the scale of the iterates.
        if tight {
            let mut rhs = 0f64;
            let mut count = 0;
            for (i, &scale) in rs.iter().enumerate() {
                let distance = p.row_lower[i].max(-p.row_upper[i]);
                if distance > 0. {
                    rhs += (distance * scale).powi(2);
                    count += 1;
                }
            }
            if count > 0 {
                // A power of two keeps both orientations bitwise consistent.
                let exponent = (rhs / count as f64).sqrt().log2().round().clamp(-30., 30.);
                let unit = 2f64.powi(exponent as i32);
                for c in &mut cs {
                    *c *= unit;
                }
                for r in &mut rs {
                    *r /= unit;
                }
            }
        }
        let objective = p
            .cost
            .iter()
            .zip(&cs)
            .map(|(c, s)| (c * s).abs())
            .fold(1e-8, f64::max);
        Some(Self {
            cs,
            rs,
            cols,
            rows,
            unit: sign / objective,
            values: v,
            #[cfg(target_os = "macos")]
            exact_f32,
        })
    }
}

pub(crate) fn chunk(nnz: usize, b: usize, tight: bool) -> usize {
    if tight {
        if nnz > 5_000_000 { 16 } else { 64 }
    } else if nnz.saturating_mul(b) > 5_000_000 {
        2
    } else if nnz * b > 500_000 {
        8
    } else {
        32
    }
}

pub(crate) struct Epoch {
    pub weight: f64,
    pub age: usize,
    initial: f64,
    previous: f64,
    integral: f64,
    last: f64,
}
impl Default for Epoch {
    fn default() -> Self {
        Self {
            weight: 1.,
            age: 0,
            initial: f64::INFINITY,
            previous: f64::INFINITY,
            integral: 0.,
            last: 0.,
        }
    }
}

impl Epoch {
    pub fn reset(&mut self) {
        self.initial = f64::INFINITY;
        self.previous = f64::INFINITY;
        self.age = 0;
    }
    pub fn should_restart(&mut self, error: f64, steps: usize, tight: bool) -> bool {
        if self.initial.is_infinite() {
            self.initial = error;
        }
        if !tight {
            return self.age >= 32 && (error < 0.35 * self.initial || self.age >= 256);
        }
        let previous = std::mem::replace(&mut self.previous, error);
        self.age >= 64
            && (error < 0.2 * self.initial
                || (error < 0.8 * self.initial && error > previous)
                || self.age >= ((steps as f64 * 0.36) as usize).clamp(128, 256))
    }
    pub fn restart(&mut self, a: f64, b: f64) {
        self.reset();
        if a > 1e-12 && b > 1e-12 {
            let err = (b / (a * self.weight)).ln().clamp(-2., 2.);
            self.integral = (self.integral + err).clamp(-4., 4.);
            self.weight = (self.weight
                * (0.25 * err + 0.02 * self.integral + 0.04 * (err - self.last)).exp())
            .clamp(1e-4, 1e4);
            self.last = err;
        }
    }
}

mod cpu;
pub use cpu::proposal;

/// Local movement test on the last projection of a dispatch. The diagonal
/// preconditioner is 0.94 / max(sum, 1e-4) on each coordinate. Compare
/// movement in that metric against twice the primal-dual interaction.
/// This is a step proposal, never a termination or feasibility test.
pub(crate) struct StepControl {
    pub(crate) multiplier: f64,
    ceiling: f64,
    previous: f64,
}

impl StepControl {
    pub(crate) fn new() -> Self {
        Self {
            multiplier: 1.,
            ceiling: 1.6,
            previous: f64::INFINITY,
        }
    }

    pub(crate) fn accept(&mut self, energy: f64, interaction: f64) -> bool {
        let cap = if interaction == 0. {
            f64::INFINITY
        } else {
            energy / (1.88 * interaction.abs())
        };
        let finite = energy.is_finite() && interaction.is_finite();
        // The base step has a global diagonal bound. After a failed local
        // trial restore the anchor and reduce future extrapolation.
        if !finite
            || (self.multiplier > 1. && (cap < self.multiplier || energy > 4. * self.previous))
        {
            self.ceiling = 1. + (self.multiplier - 1.) * 0.5;
            self.multiplier = 1.;
            self.previous = f64::INFINITY;
            return false;
        }
        if energy > 0. {
            self.multiplier = (1.08 * self.multiplier)
                .min(self.ceiling)
                .min(0.98 * cap)
                .max(1.);
        }
        self.previous = energy;
        true
    }

    pub(crate) fn restart(&mut self) {
        self.previous = f64::INFINITY;
    }
}

#[cfg(test)]
mod step_tests {
    use super::StepControl;

    #[test]
    fn growth_reject_and_rollback() {
        let mut control = StepControl::new();
        assert!(control.accept(2., 0.));
        assert!(control.multiplier > 1.);
        assert!(!control.accept(2., 1.));
        assert_eq!(control.multiplier, 1.);
        assert!(control.accept(2., 0.));
        assert!(!control.accept(20., 0.));
        assert!(control.accept(2., 0.));
        control.restart();
        assert!(control.accept(20., 0.));
        assert!(!control.accept(f64::NAN, 0.));
        assert_eq!(control.multiplier, 1.);
    }
}
