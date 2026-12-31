//! Bounded proportional columns with a proportional objective.
//!
//! The normalized hash only proposes a pair. Every coefficient, the
//! objective and both ends of the aggregate interval are checked before
//! dropping a column. A failed check leaves the original columns in place.
use super::exact::{exact_axpy, exact_product};
use super::{Integrality, PostsolveStep, PresolveError, PresolveProblem, PresolveResult};
use std::{
    borrow::Cow,
    collections::HashMap,
    hash::{DefaultHasher, Hasher},
};

fn key(p: &PresolveProblem, j: usize) -> Option<u64> {
    let (_, pivot) = p.col_iter(j).next()?;
    let mut hash = DefaultHasher::new();
    hash.write_u8(u8::from(p.integrality[j] != Integrality::Continuous));
    for (i, value) in p.col_iter(j) {
        hash.write_usize(i);
        hash.write_u64((value / pivot).to_bits());
    }
    if p.cost[j] != 0. {
        hash.write_u64((p.cost[j] / pivot).to_bits());
    }
    Some(hash.finish())
}

pub(super) fn merge(
    p: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
    stats: &mut super::PresolveStats,
) -> Result<usize, PresolveError> {
    let mut groups = HashMap::new();
    let mut count = 0;
    for j in 0..p.ncols {
        p.check_time(j)?;
        let (l, u) = (p.col_lower[j], p.col_upper[j]);
        let integer = p.integrality[j] != Integrality::Continuous;
        if p.col_deleted[j]
            || p.col_nnz(j) == 0
            || !l.is_finite()
            || !u.is_finite()
            || l >= u
            || integer && (l.fract() != 0. || u.fract() != 0. || l.abs().max(u.abs()) > 1e12)
        {
            continue;
        }
        let Some(signature) = key(p, j) else {
            continue;
        };
        // Cap memory independently of the number of nonzeros.
        if groups.len() >= 1_000_000 && !groups.contains_key(&signature) {
            continue;
        }
        let &mut k = groups.entry(signature).or_insert(j);
        if k == j
            || p.col_nnz(k) != p.col_nnz(j)
            || integer != (p.integrality[k] != Integrality::Continuous)
        {
            continue;
        }
        let a = p.col_iter(j).next().unwrap().1 / p.col_iter(k).next().unwrap().1;
        // A scaled integer interval may have holes. Unit transfers are contiguous.
        if !(1e-3..=1e3).contains(&a.abs())
            || integer && a.abs() != 1.
            || !exact_product(a, p.cost[k], p.cost[j])
            || !p
                .col_iter(k)
                .zip(p.col_iter(j))
                .all(|((r, x), (s, y))| r == s && exact_product(a, x, y))
        {
            continue;
        }
        let kept = (p.col_lower[k], p.col_upper[k]);
        let (first, last) = if a > 0. { (l, u) } else { (u, l) };
        let (Some(lo), Some(hi)) = (exact_axpy(kept.0, a, first), exact_axpy(kept.1, a, last))
        else {
            continue;
        };
        if hi <= lo || integer && lo.abs().max(hi.abs()) > 1e12 {
            continue;
        }
        stack.push(PostsolveStep::ParallelColumns {
            keep: k,
            removed: j,
            scale: a,
            kept,
            other: (l, u),
        });
        p.col_lower[k] = lo;
        p.col_upper[k] = hi;
        if integer {
            p.integrality[k] = Integrality::Integer;
        }
        p.delete_col(j);
        p.bounds_changed(k);
        // A deadline may stop the scan after this complete edit.
        stats.merged_columns += 1;
        count += 1;
    }
    Ok(count)
}

/// Split from the closer endpoint of the Minkowski sum. One variable
/// stays at a bound, so a single original column can carry the basic slot.
pub(super) fn split(z: f64, a: f64, kept: (f64, f64), other: (f64, f64)) -> (f64, f64) {
    let (first, last) = if a > 0. {
        (other.0, other.1)
    } else {
        (other.1, other.0)
    };
    let lo = a.mul_add(first, kept.0);
    let hi = a.mul_add(last, kept.1);
    if z <= lo {
        return (kept.0, first);
    }
    if z >= hi {
        return (kept.1, last);
    }
    let y = if z - lo <= hi - z { first } else { last };
    let x = (-a).mul_add(y, z);
    if (kept.0..=kept.1).contains(&x) {
        return (x, y);
    }
    let bound = x.clamp(kept.0, kept.1);
    (bound, ((z - bound) / a).clamp(other.0, other.1))
}

impl PresolveResult {
    pub(super) fn combined_columns<'a>(&self, original: &'a [f64]) -> Cow<'a, [f64]> {
        let mut values = Cow::Borrowed(original);
        if self.stats.merged_columns != 0 {
            for step in &self.postsolve_stack {
                if let PostsolveStep::ParallelColumns {
                    keep,
                    removed,
                    scale,
                    ..
                } = *step
                {
                    let sum = scale.mul_add(values[removed], values[keep]);
                    values.to_mut()[keep] = sum;
                }
            }
        }
        values
    }

    /// Map an original point into the surviving coordinates. The caller
    /// must still check feasibility after any dual-based fixings.
    pub fn project_point(&self, original: &[f64]) -> Vec<f64> {
        let values = self.combined_columns(original);
        self.col_mapping.iter().map(|&j| values[j]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PresolveStats;
    use xepa_core::{CscMatrix, LpProblem, ObjSense};

    #[test]
    fn signed_integer_chains_cover_the_projected_domain_without_holes() {
        let p = LpProblem {
            name: "signed".into(),
            num_cols: 4,
            num_rows: 1,
            a_matrix: CscMatrix::from_coo(&[0; 4], &[0, 1, 2, 3], &[1., -1., 1., -1.], 1, 4),
            cost: vec![1., -1., 1., -1.],
            col_lower: vec![0., -2., 0., -1.],
            col_upper: vec![1., 2., 1., 4.],
            row_lower: vec![-6.],
            row_upper: vec![5.],
            integrality: vec![
                Integrality::Binary,
                Integrality::Integer,
                Integrality::Binary,
                Integrality::Integer,
            ],
            offset: 0.,
            sense: ObjSense::Maximize,
            col_names: vec![],
            row_names: vec![],
        };
        let mut pp = PresolveProblem::from_lp(&p);
        let mut stats = PresolveStats::default();
        let mut stack = vec![];
        assert_eq!(merge(&mut pp, &mut stack, &mut stats).unwrap(), 3);
        let result = PresolveResult {
            orig_ncols: 4,
            reduced: pp.to_lp(),
            postsolve_stack: stack,
            stats,
            col_mapping: vec![0],
            row_mapping: vec![0],
            infeasible: false,
            unbounded: false,
        };
        assert_eq!(result.reduced.integrality, [Integrality::Integer]);
        assert_eq!(result.reduced.col_lower, [-6.]);
        assert_eq!(result.reduced.col_upper, [5.]);
        for z in -6..=5 {
            let x = result.postsolve(&[z as f64]);
            for (j, &v) in x.iter().enumerate() {
                assert!(v.fract() == 0. && v >= p.col_lower[j] && v <= p.col_upper[j]);
            }
            assert_eq!(x[0] - x[1] + x[2] - x[3], z as f64);
            assert_eq!(result.project_point(&x), [z as f64]);
        }
    }

    #[test]
    fn original_activity_and_vertex_survive_signed_interval_splits() {
        for scale in [-8., -3., -0.5, 0.25, 1.5, 6.] {
            for j in -8..8 {
                let x = (j as f64, j as f64 + 4.);
                let y = (-2., 5.);
                let (lo, hi) = if scale > 0. {
                    (x.0 + scale * y.0, x.1 + scale * y.1)
                } else {
                    (x.0 + scale * y.1, x.1 + scale * y.0)
                };
                for k in 0..=1024 {
                    let z = lo + (hi - lo) * k as f64 / 1024.;
                    let (u, v) = split(z, scale, x, y);
                    assert!((x.0..=x.1).contains(&u) && (y.0..=y.1).contains(&v));
                    assert!(u == x.0 || u == x.1 || v == y.0 || v == y.1);
                    assert!((u + scale * v - z).abs() < 1e-12);
                }
            }
        }
    }
}
