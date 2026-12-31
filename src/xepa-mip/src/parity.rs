//! Separate zero-half cuts from sparse linear dependencies modulo two.
//! The elimination is guidance only. Every cut is rebuilt from its original
//! signed rows and valid integer endpoints, with exact integer coefficients.
use super::{
    Cut, Integrality, LpProblem,
    cuts::{CutSense, CutType},
};

struct Row {
    i: usize,
    sign: i64,
    rhs: i64,
    slack: f64,
}
fn xor(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut u, mut v) = (0, 0);
    while u < a.len() && v < b.len() {
        match a[u].cmp(&b[v]) {
            std::cmp::Ordering::Less => {
                out.push(a[u]);
                u += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[v]);
                v += 1;
            }
            std::cmp::Ordering::Equal => {
                u += 1;
                v += 1;
            }
        }
    }
    out.extend_from_slice(&a[u..]);
    out.extend_from_slice(&b[v..]);
    out
}

#[cfg(test)]
fn separate(p: &LpProblem, x: &[f64]) -> Vec<Cut> {
    separate_cached(p, x, &p.a_matrix.to_csr())
}

pub(super) fn separate_cached(p: &LpProblem, x: &[f64], a: &xepa_core::CsrMatrix) -> Vec<Cut> {
    let mut cuts = vec![];
    if p.num_rows > 16384 || p.num_cols > 32768 || p.a_matrix.values.len() > 500000 {
        return cuts;
    }

    // Cancel an odd coefficient at an active integral endpoint by adding
    // the matching bound. Otherwise require cancellation by another row.
    let ends: Vec<_> = (0..p.num_cols)
        .map(|j| {
            let lo = p.col_lower[j].ceil();
            let hi = p.col_upper[j].floor();
            if (x[j] - lo).abs() < 1e-6 && lo.abs() <= 1e7 {
                Some((-1i64, -(lo as i64)))
            } else if (hi - x[j]).abs() < 1e-6 && hi.abs() <= 1e7 {
                Some((1, hi as i64))
            } else {
                None
            }
        })
        .collect();
    let mut rows = vec![];
    for i in 0..p.num_rows {
        let (js, vs) = a.row_slice(i);
        if !(2..=256).contains(&js.len())
            || !js.windows(2).all(|w| w[0] < w[1])
            || !js.iter().zip(vs).all(|(&j, &v)| {
                p.integrality[j] != Integrality::Continuous && v.fract() == 0. && v.abs() <= 1e6
            })
        {
            continue;
        }
        let act = js.iter().zip(vs).map(|(&j, &v)| x[j] * v).sum::<f64>();
        for (b, s) in [(p.row_upper[i], 1i64), (-p.row_lower[i], -1)] {
            if b.abs() <= 1e8 && b.fract() == 0. {
                let slack = b - s as f64 * act;
                if slack < 0.85 {
                    rows.push(Row {
                        i,
                        sign: s,
                        rhs: b as i64,
                        slack,
                    });
                    break;
                }
            }
        }
    }
    rows.sort_by(|r, t| {
        r.slack
            .total_cmp(&t.slack)
            .then_with(|| a.row_slice(r.i).0.len().cmp(&a.row_slice(t.i).0.len()))
    });
    let mut basis: Vec<Option<(Vec<usize>, Vec<usize>)>> = (0..p.num_cols).map(|_| None).collect();
    let mut accum = vec![0i64; p.num_cols];
    let mut touched = vec![];
    let mut work = 0;
    for (k, r) in rows.iter().enumerate() {
        let (js, vs) = a.row_slice(r.i);
        let mut odd: Vec<_> = js
            .iter()
            .zip(vs)
            .filter_map(|(&j, &v)| (ends[j].is_none() && v as i64 & 1 != 0).then_some(j))
            .collect();
        let mut src = vec![k];
        while let Some(&j) = odd.last() {
            if let Some((ref mask, ref set)) = basis[j] {
                work += mask.len() + odd.len() + src.len() + set.len();
                if work > 500000 {
                    return cuts;
                }
                odd = xor(&odd, mask);
                src = xor(&src, set);
                if src.len() > 24 || odd.len() > 256 {
                    break;
                }
            } else {
                basis[j] = Some((odd.clone(), src.clone()));
                break;
            }
        }
        if !odd.is_empty() || src.len() > 24 {
            continue;
        }
        let mut rhs = 0;
        for &t in &src {
            let q = &rows[t];
            rhs += q.rhs;
            let (js, vs) = a.row_slice(q.i);
            for (&j, &v) in js.iter().zip(vs) {
                touched.push(j);
                accum[j] += q.sign * (v as i64);
            }
        }
        touched.sort_unstable();
        touched.dedup();
        let mut indices = vec![];
        let mut coefficients = vec![];
        let mut valid = true;
        for j in touched.drain(..) {
            let mut c = std::mem::take(&mut accum[j]);
            if c & 1 != 0 {
                if let Some((s, b)) = ends[j] {
                    c += s;
                    rhs += b;
                } else {
                    valid = false
                }
            }
            if c != 0 {
                indices.push(j);
                coefficients.push((c / 2) as f64);
            }
        }
        if valid && rhs & 1 != 0 && (1..=128).contains(&indices.len()) {
            let mut cut = Cut {
                indices,
                coefficients,
                rhs: rhs.div_euclid(2) as f64,
                sense: CutSense::Le,
                efficacy: 0.,
                cut_type: CutType::MIR,
                age: 0,
            };
            cut.efficacy = cut.normalized_efficacy(x);
            if cut.efficacy > 1e-6 {
                cuts.push(cut);
                if cuts.len() == 96 {
                    break;
                }
            }
        }
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odd_cover_rounds_negative_rhs_down() {
        let mut p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME cover\nROWS\n N obj\n G a\n G b\n G c\nCOLUMNS\n x a 1 b 1\n y b 1 c 1\n z a 1 c 1\nRHS\n rhs a 1 b 1\n rhs c 1\nBOUNDS\n BV b x\n BV b y\n BV b z\nENDATA\n"
        ).unwrap());
        let cuts = separate(&p, &[0.5; 3]);
        assert_eq!(cuts.len(), 1);
        let cut = &cuts[0];
        assert_eq!(cut.rhs, -2.);
        assert!(cut.is_violated_by(&[0.5; 3]));
        for x in [[1., 1., 0.], [1., 0., 1.], [0., 1., 1.], [1., 1., 1.]] {
            assert!(cut.is_satisfied_by(&x));
        }
        p.integrality[0] = Integrality::Continuous;
        assert!(separate(&p, &[0.5; 3]).is_empty());
        p.integrality[0] = Integrality::Integer;
        p.a_matrix.values[0] = 1.000001;
        assert!(separate(&p, &[0.5; 3]).is_empty());
    }

    #[test]
    fn bound_cancellation_preserves_signed_assignments() {
        let p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
           "NAME bounds\nROWS\n N obj\n L a\n L b\n L c\nCOLUMNS\n x a 1 b 1\n y b 1 c 1\n z a 1 c 1\n w a -1\nRHS\n rhs a 0 b 1\n rhs c 1\nBOUNDS\n BV b x\n BV b y\n BV b z\n BV b w\nENDATA\n"
        ).unwrap());
        let cuts = separate(&p, &[0.5, 0.5, 0.5, 1.]);
        assert!(!cuts.is_empty());
        for mask in 0..16 {
            let x = std::array::from_fn::<_, 4, _>(|i| ((mask >> i) & 1) as f64);
            if crate::is_integer_feasible(&p, &x) {
                assert!(cuts.iter().all(|c| c.is_satisfied_by(&x)));
            }
        }
    }
}
