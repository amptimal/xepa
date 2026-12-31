//! Diagonal equilibration in caller coordinates: A' = R A C, x = C x'.
//! All modes visit the existing column storage without materializing a
//! transpose. Logical slacks are implicit and never enter the norms.
use crate::{CscMatrix, Integrality, matrix::DynamicSparseMatrix};

pub trait Columns {
    fn dimensions(&self) -> (usize, usize);
    fn entries(&self, j: usize) -> impl Iterator<Item = (usize, f64)>;
}

impl Columns for CscMatrix {
    fn dimensions(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }
    fn entries(&self, j: usize) -> impl Iterator<Item = (usize, f64)> {
        let (ids, values) = self.col_slice(j);
        ids.iter().copied().zip(values.iter().copied())
    }
}

impl Columns for DynamicSparseMatrix {
    fn dimensions(&self) -> (usize, usize) {
        self.shape()
    }
    fn entries(&self, j: usize) -> impl Iterator<Item = (usize, f64)> {
        self.column(j)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Barrier,
    Boxed,
    Reflected,
    Simplex,
}

#[derive(Debug)]
pub struct Factors {
    pub rows: Vec<f64>,
    pub cols: Vec<f64>,
}

impl Mode {
    // Retain the barrier engines' distinct stopping and safeguard rules.
    fn update(self, old: f64, norm: f64, converged: &mut bool) -> f64 {
        match self {
            Self::Barrier if norm > 0. => {
                let s = norm.sqrt().recip();
                *converged &= (s - 1.).abs() <= 0.01;
                old * s
            }
            Self::Boxed if norm > 1e-15 => {
                *converged &= (norm - 1.).abs() < 1e-4;
                (old * norm.sqrt().recip()).clamp(1e-8, 1e8)
            }
            Self::Reflected if norm > 1e-20 => {
                *converged = false;
                (old * norm.sqrt().recip().clamp(1e-4, 1e4)).clamp(1e-10, 1e10)
            }
            Self::Simplex if norm > 0. => {
                let value = power_of_two(old / norm.sqrt());
                *converged &= value == old;
                value
            }
            _ => old,
        }
    }
}

pub fn power_of_two(value: f64) -> f64 {
    if value <= 0. || !value.is_finite() {
        return 1.;
    }
    2f64.powi((value.log2().round() as i32).clamp(-20, 20))
}

fn movable(domain: &[Integrality], j: usize) -> bool {
    domain.is_empty() || domain[j] == Integrality::Continuous
}

/// Simultaneous infinity-norm Ruiz rounds. Updating a column immediately
/// after its scan is safe: rows are read-only until all columns finish.
pub fn ruiz(
    a: &impl Columns,
    mode: Mode,
    rounds: usize,
    stopped: impl Fn() -> bool,
) -> Option<Factors> {
    let (m, n) = a.dimensions();
    let mut f = Factors {
        rows: vec![1.; m],
        cols: vec![1.; n],
    };
    f.balance(a, mode, rounds, &[], stopped)?;
    Some(f)
}

impl Factors {
    fn balance(
        &mut self,
        a: &impl Columns,
        mode: Mode,
        rounds: usize,
        domain: &[Integrality],
        stopped: impl Fn() -> bool,
    ) -> Option<()> {
        let mut high = vec![0_f64; self.rows.len()];
        for _ in 0..rounds {
            high.fill(0.);
            let mut converged = true;
            for (j, s) in self.cols.iter_mut().enumerate() {
                if j % 16384 == 0 && stopped() {
                    return None;
                }
                let mut largest = 0_f64;
                for (i, v) in a.entries(j) {
                    let value = (v * self.rows[i] * *s).abs();
                    high[i] = high[i].max(value);
                    largest = largest.max(value);
                }
                if movable(domain, j) {
                    *s = mode.update(*s, largest, &mut converged);
                }
            }
            for (s, &v) in self.rows.iter_mut().zip(&high) {
                *s = mode.update(*s, v, &mut converged);
            }
            if converged {
                break;
            }
        }
        Some(())
    }
}

/// Solve the Curtis–Reid log least squares system by diagonally
/// preconditioned conjugate gradients. Minimize
/// sum (log2 |a_ij| + r_i + c_j)^2 over structural nonzeros. Each
/// component has a gauge freedom. Starting at zero keeps the residual
/// in the range of the normal operator, even on disconnected matrices.
/// Empty axes and integer column exponents are fixed to zero.
pub fn curtis_reid(
    a: &impl Columns,
    domain: &[Integrality],
    iterations: usize,
    stopped: impl Fn() -> bool,
) -> Option<Factors> {
    let (m, n) = a.dimensions();
    if (!domain.is_empty() && domain.len() != n) || stopped() {
        return None;
    }
    let mut residual = vec![0.; m + n];
    let mut inverse = vec![0_f64; m + n];
    for j in 0..n {
        if j % 16384 == 0 && stopped() {
            return None;
        }
        for (i, v) in a.entries(j) {
            if v == 0. {
                continue;
            }
            if !v.is_finite() {
                return None;
            }
            let target = -v.abs().log2();
            residual[i] += target;
            inverse[i] += 1.;
            if movable(domain, j) {
                residual[m + j] += target;
                inverse[m + j] += 1.;
            }
        }
    }
    for d in &mut inverse {
        if *d > 0. {
            *d = d.recip();
        }
    }
    let norm = |v: &[f64]| v.iter().zip(&inverse).map(|(r, d)| r * r * d).sum::<f64>();
    let mut rho = norm(&residual);
    let stop_at = (rho * 1e-20).max(1e-24);
    let mut step: Vec<_> = residual.iter().zip(&inverse).map(|(r, d)| r * d).collect();
    let mut product = vec![0.; m + n];
    let mut solution = vec![0.; m + n];
    for _ in 0..iterations {
        if rho <= stop_at {
            break;
        }
        product.fill(0.);
        // Apply the incidence normal operator without forming A'A.
        // Magnitudes affect only the right hand side of this system.
        for j in 0..n {
            if j % 16384 == 0 && stopped() {
                return None;
            }
            let free = movable(domain, j);
            let mut sum = 0.;
            for (i, v) in a.entries(j) {
                if v != 0. {
                    let row = step[i] + step[m + j];
                    product[i] += row;
                    sum += row;
                }
            }
            if free {
                product[m + j] = sum;
            }
        }
        let denom = step.iter().zip(&product).map(|(s, p)| s * p).sum::<f64>();
        if denom <= 0. || !denom.is_finite() {
            break;
        }
        let alpha = rho / denom;
        for k in 0..m + n {
            solution[k] += alpha * step[k];
            residual[k] -= alpha * product[k];
        }
        let next = norm(&residual);
        if !next.is_finite() {
            return None;
        }
        let beta = next / rho;
        for k in 0..m + n {
            step[k] = residual[k] * inverse[k] + beta * step[k];
        }
        rho = next;
    }
    for v in &mut solution {
        if !v.is_finite() {
            return None;
        }
        *v = 2f64.powi((v.round() as i32).clamp(-20, 20));
    }
    let cols = solution.split_off(m);
    let mut factors = Factors {
        rows: solution,
        cols,
    };
    factors.balance(a, Mode::Simplex, 4, domain, stopped)?;
    Some(factors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disconnected_log_system_is_solved_without_scaling_integers_or_empty_axes() {
        let a = CscMatrix::from_raw(
            vec![0, 2, 4, 5, 5],
            vec![0, 1, 0, 1, 2],
            vec![16., 1., -256., -16., 1. / 64.],
            4,
            4,
        );
        let dynamic = DynamicSparseMatrix::from_csc(&a).unwrap();
        let domain = [
            Integrality::Integer,
            Integrality::Continuous,
            Integrality::Binary,
            Integrality::Continuous,
        ];
        let f = curtis_reid(&a, &domain, 24, || false).unwrap();
        let g = curtis_reid(&dynamic, &domain, 24, || false).unwrap();
        assert_eq!(f.rows, vec![1. / 16., 1., 64., 1.]);
        assert_eq!(f.cols, vec![1., 1. / 16., 1., 1.]);
        assert_eq!(f.rows, g.rows);
        assert_eq!(f.cols, g.cols);
        for j in 0..4 {
            for (i, v) in a.entries(j) {
                assert_eq!((v * f.cols[j] * f.rows[i]).abs(), 1.);
            }
        }
        assert!(curtis_reid(&a, &domain[..2], 32, || false).is_none());
        assert!(curtis_reid(&a, &[], 32, || true).is_none());
    }

    #[test]
    fn ruiz_rounds_are_simultaneous_and_keep_isolated_coordinates() {
        let a = CscMatrix::from_raw(
            vec![0, 2, 3, 3],
            vec![0, 1, 0],
            vec![4., -16., 1. / 4.],
            3,
            3,
        );
        for mode in [Mode::Boxed, Mode::Barrier, Mode::Reflected, Mode::Simplex] {
            let f = ruiz(&a, mode, 1, || false).unwrap();
            assert_eq!(f.rows, vec![0.5, 0.25, 1.]);
            assert_eq!(f.cols, vec![0.25, 2., 1.]);
            assert!(ruiz(&a, mode, 1, || true).is_none());
        }
    }

    #[test]
    fn singular_gauge_and_extremes_produce_bounded_binary_factors() {
        let a = CscMatrix::from_raw(
            vec![0, 1, 2],
            vec![0, 1],
            vec![2f64.powi(300), -2f64.powi(-300)],
            2,
            2,
        );
        let f = curtis_reid(&a, &[], 32, || false).unwrap();
        assert_eq!(f.rows, vec![2f64.powi(-20), 2f64.powi(20)]);
        assert_eq!(f.rows, f.cols);
    }
}
