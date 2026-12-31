//! Mixed-integer cuts from exact dyadic aggregates. Basis multipliers
//! suggest aggregations only. Recompute the full row in integer arithmetic
//! and export coefficients exactly or relax them toward feasibility.
use super::*;
use xepa_core::lp::Integrality;
const D: i128 = 4096;

fn base(l: f64, h: f64, x: f64) -> Option<(i128, i128)> {
    // Rounding the chosen endpoint outward preserves a nonnegative distance.
    let (v, s) = if x - l <= h - x {
        (l.floor(), 1)
    } else {
        (h.ceil(), -1)
    };
    if !v.is_finite() || v.abs() > 1e7 {
        return None;
    }
    Some((v as i128, s))
}
/// For sum a*z = b, z>=0, use the two-slope mixed integer
/// subadditive inequality in units of unit^2. Integral z may be reduced
/// modulo one. Continuous variables keep their entire coefficients.
fn weight(a: i128, f: i128, integer: bool, unit: i128) -> Option<i128> {
    if integer {
        let r = a.rem_euclid(unit);
        Some((r * (unit - f)).min((unit - r) * f))
    } else {
        if a >= 0 {
            a.checked_mul(unit - f)
        } else {
            a.checked_mul(-f)
        }
    }
}

/// Restrict an arbitrary multiplier vector to its material source rows.
/// Dropping a whole row is equivalent to setting its multiplier to zero.
/// Never project away individual structural coefficients. Node bounds and
/// local cuts are deliberately absent from this reconstruction.
pub(super) fn sparse(p: &LpProblem, a: &xepa_core::CsrMatrix, x: &[f64], y: &[f64]) -> Option<Cut> {
    // The cached separator owns the immutable prefix of the tree LP.
    // Appended cuts need not be present in this view.
    if a.ncols != p.num_cols || a.nrows > p.num_rows || x.len() != p.num_cols || y.len() < a.nrows {
        return None;
    }
    let mut rows = decomposition::Rows::default();
    let mut multipliers = Vec::new();
    let mut cols = Vec::new();
    for (i, &v) in y[..a.nrows].iter().enumerate() {
        if !v.is_finite() {
            return None;
        }
        if v.abs() < 0.5 / (1u64 << 24) as f64 {
            continue;
        }
        let (js, vs) = a.row_slice(i);
        if cols.len() + js.len() > 131_072 {
            return None;
        }
        cols.extend_from_slice(js);
        rows.add(
            js.iter().copied().zip(vs.iter().copied()),
            p.row_lower[i],
            p.row_upper[i],
        );
        multipliers.push(v);
    }
    if cols.is_empty() {
        return None;
    }
    cols.sort_unstable();
    cols.dedup();
    for j in &mut rows.jj {
        *j = cols.binary_search(j).ok()?;
    }
    let select = |v: &[f64]| cols.iter().map(|&j| v[j]).collect::<Vec<_>>();
    let mut q = rows.model(
        vec![0.; cols.len()],
        select(&p.col_lower),
        select(&p.col_upper),
    );
    q.integrality = cols.iter().map(|&j| p.integrality[j]).collect();
    let point = select(x);
    let mut cut =
        separate(&q, &point, &multipliers).or_else(|| decimal(&q, &point, &multipliers))?;
    for j in &mut cut.indices {
        *j = cols[*j];
    }
    Some(cut)
}

pub(super) fn separate(p: &LpProblem, x: &[f64], multipliers: &[f64]) -> Option<Cut> {
    aggregate::<1>(p, x, multipliers)
}

pub(super) fn decimal(p: &LpProblem, x: &[f64], multipliers: &[f64]) -> Option<Cut> {
    // Directional rounding of both the surrogate and the final cut
    // requires nonnegative columns. Decline unsupported domains.
    if !p.col_lower.iter().all(|&l| l >= 0.) {
        return None;
    }
    aggregate::<1_048_576>(p, x, multipliers)
}

fn aggregate<const SCALE: i128>(p: &LpProblem, x: &[f64], multipliers: &[f64]) -> Option<Cut> {
    // Recover a small common denominator when the basis row is rational.
    let denom = if SCALE == 1 {
        let first = multipliers
            .iter()
            .copied()
            .find(|v| (v - v.round()).abs() > 1e-8);
        first
            .and_then(|a| {
                (2..=64i128).find(|&d| {
                    let near = |v: f64| {
                        let t = v * d as f64;
                        (t - t.round()).abs() <= 1e-7
                    };
                    near(a) && multipliers.iter().copied().all(near)
                })
            })
            .unwrap_or(D)
    } else {
        1 << 24
    };
    let unit = denom * SCALE;
    // Bound aggregate sizes even if a caller supplied duplicate entries.
    if p.num_rows.saturating_add(p.num_cols) > (1 << 25)
        // Decimal coefficients can exceed the two-slope product range.
        // Check every weight and signed slack substitution explicitly.
        // The RHS products with large endpoints are checked separately.
        || p.a_matrix.values.len() > 1 << 25
        || multipliers.len() != p.num_rows
        || x.len() != p.num_cols
    {
        return None;
    }
    let mut activity = vec![0.; p.num_rows];
    p.a_matrix.matvec(x, &mut activity);
    let mut y: Vec<i128> = multipliers
        .iter()
        .map(|v| (v * denom as f64).round() as i128)
        .collect();
    let limit = if SCALE == 1 { 1_000_000 } else { 1i128 << 30 };
    for v in &y {
        if !(-limit..=limit).contains(v) {
            return None;
        }
    }
    let mut integral = vec![SCALE == 1; p.num_rows];
    // Discard entire source rows with unsupported data, never individual entries.
    for j in 0..p.num_cols {
        let (rows, vs) = p.a_matrix.col_slice(j);
        for (&i, &a) in rows.iter().zip(vs) {
            if p.integrality[j] == Integrality::Continuous && a != 0. {
                integral[i] = false;
            }
            if !a.is_finite() || (SCALE == 1 && a.fract() != 0.) || a.abs() > 1e6 {
                y[i] = 0
            }
        }
    }
    // y A x - y r = 0 with r = A x. Keep even tiny residuals on basic columns.
    let mut side = vec![0i128; p.num_rows];
    let mut terms = vec![];
    let mut b = 0i128;
    for (i, &c) in y.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let lo = p.row_lower[i];
        let hi = p.row_upper[i];
        let (z, s) = if SCALE == 1 {
            base(lo, hi, activity[i])?
        } else {
            let (v, sgn) = if activity[i] - lo <= hi - activity[i] {
                ((lo * SCALE as f64).floor(), 1)
            } else {
                ((hi * SCALE as f64).ceil(), -1)
            };
            if !v.is_finite() || v.abs() > 1e14 {
                return None;
            }
            (v as i128, sgn)
        };
        side[i] = s;
        b = b.checked_add(c.checked_mul(z)?)?;
        terms.push((p.num_cols + i, -c, z, s, integral[i]))
    }
    // For nonnegative x, round coefficients up in a lower row and
    // down in an upper row. The chosen side stays valid. Use that same
    // relaxed row both when aggregating and when eliminating activity.
    let scaled = |i: usize, v: f64| {
        let t = v * SCALE as f64;
        if side[i] > 0 {
            t.ceil() as i128
        } else {
            t.floor() as i128
        }
    };
    for j in 0..p.num_cols {
        let (rows, vs) = p.a_matrix.col_slice(j);
        let mut c = 0i128;
        for (&i, &v) in rows.iter().zip(vs) {
            if y[i] != 0 {
                c += y[i] * scaled(i, v)
            }
        }
        if c == 0 {
            continue;
        }
        let (z, s) = base(p.col_lower[j], p.col_upper[j], x[j])?;
        b = b.checked_sub(c.checked_mul(z)?)?;
        terms.push((j, c, z, s, p.integrality[j] != Integrality::Continuous))
    }
    let f = b.rem_euclid(unit);
    if f * 32 < unit || f * 32 > 31 * unit {
        return None;
    }
    let mut rhs = f * (unit - f);
    let mut col = vec![0i128; p.num_cols];
    let mut row = vec![0i128; p.num_rows];
    for (j, c, z, s, integer) in terms {
        let coeff = weight(s * c, f, integer, unit)?.checked_mul(s)?;
        rhs = rhs.checked_add(coeff.checked_mul(z)?)?;
        if j < p.num_cols {
            col[j] = coeff
        } else {
            row[j - p.num_cols] = coeff
        }
    }
    // Keep small integer cuts exact, including when used by a later round.
    let mut scale = unit * unit;
    if SCALE == 1 {
        let mut divisor = rhs.abs();
        let mut peak = divisor;
        for (j, c) in col.iter_mut().enumerate() {
            let (rows, vs) = p.a_matrix.col_slice(j);
            for (&i, &a) in rows.iter().zip(vs) {
                if row[i] != 0 {
                    *c += row[i] * scaled(i, a);
                }
            }
            let mut t = c.abs();
            peak = peak.max(t);
            while t != 0 {
                (divisor, t) = (t, divisor % t);
            }
        }
        if divisor != 0 && peak <= divisor * 1024 {
            scale = divisor;
        } else if denom != D {
            return None;
        }
    }
    let export = |n: i128, upper: bool| {
        if (-(1i128 << 53)..=1i128 << 53).contains(&n) {
            Some(n as f64 / scale as f64)
        } else if SCALE > 1 {
            // Division by a power of two is exact here. One ulp covers
            // integer conversion error. A >= cut needs larger coefficients
            // and a smaller RHS when relaxing on nonnegative columns.
            let v = n as f64 / (unit * unit) as f64;
            Some(if upper { v.next_up() } else { v.next_down() })
        } else {
            None
        }
    };
    let mut indices = vec![];
    let mut coefficients = vec![];
    for (j, &c) in col.iter().enumerate() {
        let (rows, vs) = p.a_matrix.col_slice(j);
        let mut v = c;
        for (&i, &a) in rows.iter().zip(vs) {
            if SCALE != 1 && row[i] != 0 {
                v = v.checked_add(row[i].checked_mul(scaled(i, a))?)?;
            }
        }
        if v != 0 {
            indices.push(j);
            coefficients.push(export(v, true)?)
        }
    }
    if indices.is_empty() || indices.len() > 256 {
        return None;
    }
    let mut cut = Cut {
        indices,
        coefficients,
        rhs: export(rhs, false)?,
        sense: cuts::CutSense::Ge,
        efficacy: 0.,
        cut_type: cuts::CutType::MIR,
        age: 0,
    };
    let max_abs = cut
        .coefficients
        .iter()
        .fold(0.0_f64, |m, &v| m.max(v.abs()));
    if !max_abs.is_finite() || max_abs < 1e-12 {
        return None;
    }
    if max_abs > 1e4 || max_abs < 1e-4 {
        for v in &mut cut.coefficients {
            *v /= max_abs;
        }
        cut.rhs /= max_abs;
    }
    let norm = cut.norm();
    if !norm.is_finite() || norm < 1e-8 || norm > 1e5 {
        return None;
    }
    cut.efficacy = (cut.rhs - cut.evaluate(x)) / norm;
    (cut.efficacy > 1e-5).then_some(cut)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn large_sparse_tableau_ignores_node_rows_and_handles_opposite_slacks() {
        let n = 9001;
        let mut rows = decomposition::Rows::default();
        rows.add([(n - 1, 2.), (5, 1.)], 3., f64::INFINITY);
        // Identical one-sided rows whose opposite multipliers cannot
        // both select a finite upper bound in either orientation.
        rows.add([(n - 1, 2.), (5, 1.)], 3., f64::INFINITY);
        for j in 0..5000 {
            rows.add([(j, 1.)], 0., 7.);
        }
        let mut p = rows.model(vec![0.; n], vec![0.; n], vec![7.; n]);
        p.integrality[n - 1] = Integrality::Integer;
        let mut x = vec![0.; n];
        x[n - 1] = 1.5;
        let mut y = vec![0.; p.num_rows + 1];
        y[0] = 0.75;
        y[1] = -0.25;
        y[p.num_rows] = 1e6;
        let cut = sparse(&p, &p.a_matrix.to_csr(), &x, &y).unwrap();
        assert!(cut.is_violated_by(&x));
        for j in 0..=7 {
            x[n - 1] = j as f64;
            for v in [(3. - 2. * x[n - 1]).max(0.), 7.] {
                x[5] = v;
                assert!(!cut.is_violated_by(&x));
            }
        }
    }

    #[test]
    fn fractional_integer_with_continuous_recourse() {
        let mut p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
        "NAME t\nROWS\n N obj\n G r\nCOLUMNS\n x obj 1 r 2\n y obj 1 r 1\nRHS\n rhs r 3\nBOUNDS\n UI b x 7\nENDATA\n"
    ).unwrap());
        let cut = separate(&p, &[1.5, 0.], &[0.5]).unwrap();
        assert!(cut.is_violated_by(&[1.5, 0.]));
        for x in 0..8 {
            let y = (3. - 2. * x as f64).max(0.);
            assert!(!cut.is_violated_by(&[x as f64, y]));
            assert!(!cut.is_violated_by(&[x as f64, y + 0.25]));
        }
        p.a_matrix.values[0] = 2.00000000001;
        assert!(separate(&p, &[1.5, 0.], &[0.5]).is_none());
    }

    #[test]
    fn decimal_rows_preserve_both_ends_of_each_feasible_slice() {
        let mut p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G lo\n L hi\nCOLUMNS\n x lo 2.13 hi -1.17\n y lo 1.21 hi 0.89\nRHS\n r lo 3.37 hi 3.31\nBOUNDS\n UI b x 4\n UP b y 4\nENDATA\n"
        ).unwrap());
        let mut count = 0;
        for i in 0..=32 {
            let point = [i as f64 / 8., 0.];
            for a in -8..=8 {
                for b in -8..=8 {
                    let y = [a as f64 / 11., b as f64 / 17.];
                    let Some(cut) = decimal(&p, &point, &y) else {
                        continue;
                    };
                    for j in 0..=4 {
                        let x = j as f64;
                        let lo = ((3.37 - 2.13 * x) / 1.21).max(0.);
                        let hi = ((3.31 + 1.17 * x) / 0.89).min(4.);
                        if lo <= hi {
                            assert!(!cut.is_violated_by(&[x, lo]));
                            assert!(!cut.is_violated_by(&[x, hi]));
                            count += 1;
                        }
                    }
                }
            }
        }
        assert!(count > 100);
        p.col_lower[0] = -1.;
        assert!(decimal(&p, &[1.5, 0.], &[0.5, 0.]).is_none());
    }

    #[test]
    fn decimal_pure_integer_rounding_preserves_enumerated_hull() {
        let p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n L r\nCOLUMNS\n x r 3.000001\n y r 2.147877\nRHS\n v r 7.01\nBOUNDS\n UI b x 10\n UI b y 10\nENDATA\n"
        ).unwrap());
        let mut count = 0;
        for q in [1. / 3.000001, 1. / 2.147877, 0.2482371, 0.50000001] {
            for v in 0..=30 {
                let x = v as f64 / 15.;
                let y = (7.01 - 3.000001 * x) / 2.147877;
                if let Some(c) = decimal(&p, &[x, y], &[q]) {
                    count += 1;
                    for i in 0..=10 {
                        for j in 0..=10 {
                            let z = [i as f64, j as f64];
                            if is_integer_feasible(&p, &z) {
                                assert!(c.is_satisfied_by(&z));
                            }
                        }
                    }
                }
            }
        }
        assert!(count > 0);
        assert!(decimal(&p, &[0., 0.], &[1e40]).is_none());
    }

    #[test]
    fn signed_aggregates_preserve_mixed_feasible_points() {
        let mut p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G lo\n L hi\nCOLUMNS\n x lo 2 hi -3\n y lo -1 hi 2\nRHS\n rhs lo -1 hi 3\nBOUNDS\n UI b x 4\n LO b x -3\n UP b y 4\n LO b y -3\nENDATA\n"
        ).unwrap());
        p.integrality[0] = Integrality::Integer;
        let mut checked = 0;
        for i in -12..=16 {
            let fractional = [i as f64 / 4., -3.];
            for a in -4..=4 {
                for b in -4..=4 {
                    let Some(cut) = separate(&p, &fractional, &[a as f64 / 8., b as f64 / 8.])
                    else {
                        continue;
                    };
                    for j in -3..=4 {
                        for k in -24..=32 {
                            let (x, y) = (j as f64, k as f64 / 8.);
                            if 2. * x - y >= -1. && -3. * x + 2. * y <= 3. {
                                assert!(!cut.is_violated_by(&[x, y]));
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 1000);
    }
}

#[test]
fn small_denominator_aggregation_preserves_integer_points() {
    let p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
        "NAME thirds\nROWS\n N obj\n L r\nCOLUMNS\n x obj -1 r 3\n y obj -1 r 2\nRHS\n rhs r 5\nBOUNDS\n UI b x 3\n UI b y 3\nENDATA\n"
    ).unwrap());
    let x = [5. / 3., 0.];
    let cut = separate(&p, &x, &[1. / 3.]).unwrap();
    assert!(cut.is_violated_by(&x));
    assert!(cut.coefficients.iter().all(|c| c.fract() == 0.));
    for a in 0..=3 {
        for b in 0..=3 {
            if 3 * a + 2 * b <= 5 {
                assert!(cut.is_satisfied_by(&[a as f64, b as f64]))
            }
        }
    }
}
