//! Integer equalities constrain residues even when they cannot fix a
//! variable over the reals. Only live equalities with integral
//! coefficients and right hand sides may contribute a parity row. A row containing a real variable is
//! ineligible, even when its coefficient is even.
use crate::{Integrality, PostsolveStep, PresolveError, PresolveProblem};

fn integer(v: f64) -> bool {
    v.fract() == 0. && v.abs() <= (1u64 << 50) as f64
}

fn tighten(v: f64, bit: bool, direction: f64) -> f64 {
    if integer(v) && (v as i64 & 1 != 0) != bit {
        v + direction
    } else {
        v
    }
}

/// A packed row contains the right side in the bit after the last column.
/// The first set bit is its pivot. A row with only the RHS set contradicts
/// integrality. No assumption about rank or an isolated slack is needed.
pub(super) fn propagate(
    q: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let n = q.ncols;
    if n == 0 || n > 4096 || q.nrows > 16384 || q.entries.len() > 500_000 {
        return Ok(0);
    }
    let width = (n + 1).div_ceil(64);
    let mut pivots = vec![Vec::<u64>::new(); n];
    let mut row = vec![0u64; width];
    // Cap fill-related work independent of solver deadlines. An unfinished
    // reduction can be skipped without transferring any partial deductions.
    let mut budget = 4_000_000usize;
    for i in 0..q.nrows {
        q.check_time(i)?;
        let rhs = q.row_lower[i];
        if q.row_deleted[i] || rhs != q.row_upper[i] || !integer(rhs) {
            continue;
        }
        // Divide out the largest common power of two before taking parity.
        let mut shift = 64;
        if !q.row_iter(i).all(|(j, a)| {
            if q.integrality[j] == Integrality::Continuous || !integer(a) {
                return false;
            }
            shift = shift.min((a as i64).trailing_zeros());
            true
        }) || shift == 64
        {
            continue;
        }
        if (rhs as i64).trailing_zeros() < shift {
            return Err(PresolveError::Infeasible);
        }
        row.fill(0);
        let mut bit = (rhs as i64 >> shift) & 1;
        for (j, a) in q.row_iter(i) {
            if (a as i64 >> shift) & 1 == 0 {
                continue;
            }
            let v = q.col_lower[j];
            if v == q.col_upper[j] && integer(v) {
                bit ^= v as i64 & 1;
            } else {
                row[j / 64] ^= 1 << (j % 64);
            }
        }
        row[n / 64] |= (bit as u64) << (n % 64);
        for w in 0..width {
            while row[w] != 0 {
                let j = w * 64 + row[w].trailing_zeros() as usize;
                if j == n {
                    return Err(PresolveError::Infeasible);
                }
                if pivots[j].is_empty() {
                    pivots[j] = row.clone();
                    break;
                }
                if budget < width {
                    return Ok(0);
                }
                budget -= width;
                for (v, p) in row[w..].iter_mut().zip(&pivots[j][w..]) {
                    *v ^= p;
                }
            }
            if row[w] != 0 {
                break;
            }
        }
    }

    // Substitute later pivots in reverse order. Free variables may occur in
    // several expressions and cancel. A nonzero free term forbids a fixing.
    let mut changes = 0;
    for j in (0..n).rev() {
        if j % 64 == 0 {
            q.check_time(0)?;
        }
        let (first, rest) = pivots.split_at_mut(j + 1);
        let r = &mut first[j];
        if r.is_empty() {
            continue;
        }
        r[j / 64] ^= 1 << (j % 64);
        let mut fixed = true;
        for w in j / 64..width {
            while r[w] != 0 {
                let k = w * 64 + r[w].trailing_zeros() as usize;
                if k == n {
                    break;
                }
                let p = &rest[k - j - 1];
                if p.is_empty() {
                    fixed = false;
                    break;
                }
                if budget < width {
                    return Ok(changes);
                }
                budget -= width;
                for (v, value) in r[w..].iter_mut().zip(&p[w..]) {
                    *v ^= value;
                }
            }
            if !fixed {
                break;
            }
        }
        // Keep each pivot row usable by lower-index equations even when
        // the first surviving free term prevented further substitution.
        r[j / 64] |= 1 << (j % 64);
        if !fixed {
            continue;
        }
        let odd = (r[n / 64] >> (n % 64)) & 1 != 0;
        let (old_lower, old_upper) = (q.col_lower[j], q.col_upper[j]);
        let lo = tighten(old_lower, odd, 1.);
        let hi = tighten(old_upper, odd, -1.);
        if lo > hi {
            return Err(PresolveError::Infeasible);
        }
        if lo != old_lower || hi != old_upper {
            stack.push(PostsolveStep::IntegerParity {
                col: j,
                old_lower,
                old_upper,
                odd,
            });
            q.col_lower[j] = lo;
            q.col_upper[j] = hi;
            q.bounds_changed(j);
            changes += 1;
        }
    }
    Ok(changes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Presolver, tests::make_lp};
    use xepa_core::LpProblem;

    fn equations(n: usize, a: &[(usize, usize, f64)], rhs: Vec<f64>) -> LpProblem {
        let mut p = make_lp(
            rhs.len(),
            n,
            a,
            vec![1.; n],
            vec![0.; n],
            vec![1.; n],
            rhs.clone(),
            rhs,
        );
        p.integrality.fill(Integrality::Integer);
        p
    }

    #[test]
    fn residues_cross_word_boundaries_with_free_and_fixed_terms() {
        for n in [64, 65, 127, 128, 129, 192] {
            let k = n - 1;
            // Combining the two equations fixes x[0] despite the common
            // free term. A negative fixed variable changes the residue.
            let mut p = equations(
                n,
                &[
                    (0, 0, 2.),
                    (0, 3, 2.),
                    (0, k, 2.),
                    (1, 3, -1.),
                    (1, k, -1.),
                    (1, 4, 1.),
                    (0, 2, 4.),
                ],
                vec![4., -2.],
            );
            p.col_lower[4] = -1.;
            p.col_upper[4] = -1.;
            let mut q = PresolveProblem::from_lp(&p);
            let mut steps = Vec::new();
            assert_eq!(propagate(&mut q, &mut steps).unwrap(), 1);
            assert_eq!(q.col_lower[0], 1.);
            assert_eq!(q.col_lower[k], 0.);
            assert_eq!(q.col_upper[k], 1.);
            assert!(steps[0].restore_row_price(&mut [0., 0.], p.sense).is_none());
        }
    }

    #[test]
    fn skips_nonintegral_data_inequalities_and_mixed_rows() {
        let mut p = equations(2, &[(0, 0, -1.), (0, 1, 2.)], vec![-1.]);
        for mode in 0..5 {
            let mut q = PresolveProblem::from_lp(&p);
            match mode {
                0 => q.integrality[1] = Integrality::Continuous,
                1 => q.entries[1].val = 2.5,
                2 => q.row_upper[0] = 0.,
                3 => {
                    q.row_upper[0] = -0.5;
                    q.row_lower[0] = -0.5;
                }
                _ => q.entries[0].val = 1e20,
            }
            assert_eq!(propagate(&mut q, &mut Vec::new()).unwrap(), 0);
        }
        p.col_lower[0] = -4.;
        p.col_upper[0] = 4.;
        let mut q = PresolveProblem::from_lp(&p);
        assert_eq!(propagate(&mut q, &mut Vec::new()).unwrap(), 1);
        assert_eq!((q.col_lower[0], q.col_upper[0]), (-3., 3.));
    }

    #[test]
    fn contradicting_rows_and_integral_postsolve() {
        let mut p = equations(
            2,
            &[(0, 0, 1.), (0, 1, 2.), (1, 0, 1.), (1, 1, -2.)],
            vec![1., 0.],
        );
        assert!(Presolver::new().presolve(&p).infeasible);
        p.row_lower[1] = 1.;
        p.row_upper[1] = 1.;
        let ps = Presolver::new().presolve(&p);
        assert!(!ps.infeasible && ps.stats.parity_bounds == 1);
        assert_eq!(ps.reduced.num_cols, 0);
        assert_eq!(ps.postsolve(&[]), vec![1., 0.]);
        assert!(ps.postsolve_basis(&p, &[], &[]).is_none());
        let bad = equations(2, &[(0, 0, -4.), (0, 1, 2.)], vec![-1.]);
        assert!(Presolver::new().presolve(&bad).infeasible);
    }

    #[test]
    fn signed_integer_reductions_preserve_every_feasible_assignment() {
        let mut seed = 458761u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        let mut hits = 0;
        for trial in 0..if cfg!(debug_assertions) { 300 } else { 20000 } {
            let n = 2 + draw() % 7;
            let m = 1 + draw() % 8;
            let known = draw() % (1 << n);
            let mut a = vec![];
            let mut b = vec![0.; m];
            for (i, rhs) in b.iter_mut().enumerate() {
                for j in 0..n {
                    let v = (draw() % 9) as f64 - 4.;
                    if v != 0. {
                        a.push((i, j, v));
                        *rhs += v * ((known >> j) & 1) as f64;
                    }
                }
            }
            if trial % 3 == 0 {
                b[draw() % m] += 1.;
            }
            let p = equations(n, &a, b.clone());
            let mut q = PresolveProblem::from_lp(&p);
            let result = propagate(&mut q, &mut vec![]);
            let mut ax = vec![0.; m];
            for bits in 0..(1usize << n) {
                ax.fill(0.);
                for &(i, j, v) in &a {
                    ax[i] += v * ((bits >> j) & 1) as f64;
                }
                if ax != b {
                    continue;
                }
                hits += 1;
                assert!(result.is_ok(), "trial {trial}");
                for j in 0..n {
                    let v = ((bits >> j) & 1) as f64;
                    assert!(q.col_lower[j] <= v && v <= q.col_upper[j], "trial {trial}");
                }
            }
        }
        assert!(hits > 100);
    }
}
