//! Disjoint binary choice groups and the affine columns they determine.
//! With integral input and unit pivots every table entry is an exact
//! difference of two integers. Other pivots are for primal guidance only.
use super::{Instant, Integrality, LpProblem};
use xepa_core::CsrMatrix;

pub(super) struct Link {
    pub column: usize,
    pub values: Vec<f64>,
}

pub(super) struct Group<'a> {
    // An at-most-one group has a final implicit all-zero option.
    pub optional: bool,
    pub choices: &'a [usize],
    pub links: Vec<Link>,
}

impl Group<'_> {
    pub fn width(&self) -> usize {
        self.choices.len() + usize::from(self.optional)
    }
}

pub(super) fn groups<'a>(
    p: &LpProblem,
    a: &'a CsrMatrix,
    end: Instant,
    unit_only: bool,
) -> Option<Vec<Group<'a>>> {
    let mut owner = vec![usize::MAX; p.num_cols];
    let mut pos = vec![0; p.num_cols];
    let mut groups = Vec::new();
    // Claim mandatory groups first. Packing rows often overlap them.
    for optional in [false, true] {
        for i in 0..p.num_rows {
            if i % 1024 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
                return None;
            }
            let (js, cs) = a.row_slice(i);
            let Some(&rhs) = cs.first() else { continue };
            if rhs == 0.
                || !rhs.is_finite()
                || optional == (p.row_lower[i] == p.row_upper[i])
                || (if rhs > 0. {
                    p.row_upper[i]
                } else {
                    p.row_lower[i]
                }) != rhs
            {
                continue;
            }
            if js.len() < 2
                || cs.iter().any(|&c| c != rhs)
                || js.iter().any(|&j| {
                    owner[j] != usize::MAX
                        || p.integrality[j] == Integrality::Continuous
                        || p.col_lower[j] != 0.
                        || p.col_upper[j] != 1.
                })
            {
                continue;
            }
            for (k, &j) in js.iter().enumerate() {
                owner[j] = groups.len();
                pos[j] = k;
            }
            groups.push(Group {
                optional,
                choices: js,
                links: vec![],
            });
        }
    }
    if groups.is_empty() {
        return None;
    }
    // In a row b*y + sum(c_j*x_j) = d, an absent option has c_j=0.
    // Bound the sum of the expanded tables even on very sparse encodings.
    let mut left = p.a_matrix.nnz().min(2_000_000);
    for i in 0..p.num_rows {
        if i % 1024 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            return None;
        }
        let d = p.row_lower[i];
        if d != p.row_upper[i] || !d.is_finite() {
            continue;
        }
        let (js, cs) = a.row_slice(i);
        let mut outside = js.iter().zip(cs).filter(|&(&j, _)| owner[j] == usize::MAX);
        let Some((&column, &b)) = outside.next() else {
            continue;
        };
        if b == 0. || (unit_only && b.abs() != 1.) || outside.next().is_some() || js.len() < 2 {
            continue;
        }
        let id = owner[if js[0] == column { js[1] } else { js[0] }];
        let group = &mut groups[id];
        let n = group.width();
        if n > left || js.iter().any(|&j| j != column && owner[j] != id) {
            continue;
        }
        let mut values = vec![d / b; n];
        for (&j, &c) in js.iter().zip(cs) {
            if j != column {
                values[pos[j]] = (d - c) / b;
            }
        }
        group.links.push(Link { column, values });
        left -= n;
    }
    groups.retain(|g| !g.links.is_empty());
    groups.sort_unstable_by_key(|g| g.choices.len());
    (!groups.is_empty()).then_some(groups)
}
