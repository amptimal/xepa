//! Fold interchangeable exactly-one rows into a single count row.
//!
//! Each option is identified by its cost and its full column outside
//! the local row. Two rows sharing this multiset can exchange selections
//! without changing any other activity. Counts are integral, so a reverse
//! pass can allocate one option to each row. There is no restriction on
//! the types of the other variables or the number of coupling rows.

use super::*;
use std::collections::BTreeMap;
use xepa_core::execution;

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct OptionKey {
    cost: u64,
    external: Vec<(usize, u64)>,
}

struct Selection {
    row: usize,
    columns: Vec<usize>,
}

type Family = Vec<Selection>;

#[derive(Default)]
pub(super) struct Recovery(Vec<Family>);

impl Recovery {
    pub(super) fn lift(&self, x: &mut [f64]) -> bool {
        for copies in self.0.iter().rev() {
            let mut assigned = 0;
            for (k, &j) in copies[0].columns.iter().enumerate() {
                let value = x[j];
                if !value.is_finite()
                    || value < 0.
                    || value.fract() != 0.
                    || value > copies.len() as f64
                {
                    return false;
                }
                let end = assigned + value as usize;
                if end > copies.len() {
                    return false;
                }
                x[j] = 0.;
                for row in &copies[assigned..end] {
                    x[row.columns[k]] = 1.;
                }
                assigned = end;
            }
            if assigned != copies.len() {
                return false;
            }
        }
        true
    }
}

// Limit both the work to build keys and the temporary allocations.
// Value bits are compared directly, including the objective coefficients.
fn candidates(p: &LpProblem, a: &xepa_core::CsrMatrix, end: Instant) -> Option<Vec<Family>> {
    let mut classes = BTreeMap::<Vec<OptionKey>, Family>::new();
    let mut work = 500_000usize;
    for i in 0..p.num_rows {
        if i % 128 == 0 && (execution::cancelled() || Instant::now() >= end) {
            return None;
        }
        let sign = p.row_lower[i];
        if sign.abs() != 1. || p.row_upper[i] != sign {
            continue;
        }
        let (js, vs) = a.row_slice(i);
        if !(2..=2048).contains(&js.len())
            || !js.windows(2).all(|w| w[0] < w[1])
            || !vs.iter().all(|&v| v == sign)
            || js.iter().any(|&j| {
                p.col_lower[j] != 0.
                    || (p.col_upper[j] != 0.
                        && (p.integrality[j] == Integrality::Continuous || !(p.col_upper[j] >= 1.)))
            })
        {
            continue;
        }
        let mut options = Vec::new();
        for &j in js {
            if p.col_upper[j] == 0. {
                continue;
            }
            let (rows, coeff) = p.a_matrix.col_slice(j);
            work = work.checked_sub(rows.len())?;
            let external = rows
                .iter()
                .zip(coeff)
                .filter_map(|(&r, &v)| (r != i).then_some((r, v.to_bits())))
                .collect();
            options.push((
                OptionKey {
                    cost: p.cost[j].to_bits(),
                    external,
                },
                j,
            ));
        }
        if options.len() < 2 {
            continue;
        }
        options.sort_unstable();
        let (key, cols) = options.into_iter().unzip();
        classes.entry(key).or_default().push(Selection {
            row: i,
            columns: cols,
        });
    }
    // Intersecting families are reconsidered after this pass.
    let mut seen = vec![false; p.num_cols];
    let mut selected = vec![];
    for copies in classes.into_values().filter(|v| v.len() > 1) {
        let mut available = vec![];
        for selection in copies {
            let cols = &selection.columns;
            if cols.iter().any(|&j| seen[j]) {
                continue;
            }
            for &j in cols {
                seen[j] = true;
            }
            available.push(selection);
        }
        if available.len() > 1 {
            selected.push(available);
        }
    }
    (!selected.is_empty()).then_some(selected)
}

pub(super) fn fold(p: &LpProblem, end: Instant) -> Option<(LpProblem, Recovery)> {
    if p.num_cols > 50000
        || p.num_rows > 50000
        || p.a_matrix.nnz() > 500000
        || p.num_integers() < 4
        || Instant::now() >= end
    {
        return None;
    }
    let a = p.a_matrix.to_csr();
    let mut sets = candidates(p, &a, end)?;
    let mut q = p.clone();
    let mut recovery = Recovery::default();
    for pass in 0..4 {
        for copies in sets {
            let count = copies.len() as f64;
            for (k, row) in copies.iter().enumerate() {
                let i = row.row;
                let limit = if k == 0 { count } else { 0. };
                q.row_lower[i] *= limit;
                q.row_upper[i] = q.row_lower[i];
                for &j in &row.columns {
                    q.col_upper[j] = limit;
                    q.integrality[j] = Integrality::Integer;
                }
            }
            recovery.0.push(copies);
        }
        if pass == 3 {
            break;
        }
        let Some(next) = candidates(&q, &a, end) else {
            break;
        };
        sets = next;
    }
    // A partial aggregation introduces large-domain integers. Giving up
    // binary propagation and rounding for a small reduction can dominate
    // the LP savings. Keep the original binary model unless at least a
    // quarter of the columns disappear.
    if p.integrality.iter().enumerate().all(|(j, &kind)| {
        kind != Integrality::Continuous && p.col_lower[j] >= 0. && p.col_upper[j] <= 1.
    }) {
        let removed: usize = recovery
            .0
            .iter()
            .map(|copies| (copies.len() - 1) * copies[0].columns.len())
            .sum();
        if 4 * removed < p.num_cols {
            return None;
        }
    }
    Some((q, recovery))
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    fn matching(n: usize) -> LpProblem {
        let mut cost = vec![];
        let (mut rows, mut cols, mut values) = (vec![], vec![], vec![]);
        for j in 0..n * n {
            let (r, c) = (j / n, j % n);
            let price = if r / 2 == c / 2 { 3.25 } else { 2.5 };
            cost.push(price);
            rows.extend([r, n + c]);
            cols.extend([j, j]);
            values.extend([if r % 2 == 0 { 1. } else { -1. }, 1.]);
        }
        let rhs: Vec<_> = (0..2 * n)
            .map(|i| if i < n && i % 2 == 1 { -1. } else { 1. })
            .collect();
        LpProblem {
            name: String::new(),
            num_rows: 2 * n,
            num_cols: n * n,
            a_matrix: CscMatrix::from_coo(&rows, &cols, &values, 2 * n, n * n),
            sense: ObjSense::Minimize,
            offset: 7.,
            cost,
            col_lower: vec![0.; n * n],
            col_upper: vec![1.; n * n],
            row_lower: rhs.clone(),
            row_upper: rhs,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Binary; n * n],
        }
    }

    #[test]
    fn intersecting_families_lift_to_permutations_with_identical_cost() {
        let p = matching(4);
        let (q, r) = fold(&p, Instant::now() + Duration::from_secs(2)).unwrap();
        let active: Vec<_> = (0..16).filter(|&j| q.col_upper[j] > 0.).collect();
        assert_eq!(active.len(), 4);
        let mut count = 0;
        for mut code in 0..81 {
            let mut x = vec![0.; 16];
            for &j in &active {
                x[j] = (code % 3) as f64;
                code /= 3;
            }
            if !is_integer_feasible(&q, &x) {
                continue;
            }
            let cost = compute_objective(&q, &x);
            assert!(r.lift(&mut x));
            assert!(is_integer_feasible(&p, &x));
            assert_eq!(cost, compute_objective(&p, &x));
            count += 1;
        }
        assert_eq!(count, 3);
        assert!(!r.lift(&mut [0.5; 16]));
    }

    #[test]
    fn distinguish_a_single_bit_of_cost_or_a_changed_row() {
        let mut p = matching(2);
        p.cost[0] = p.cost[0].next_up();
        assert!(fold(&p, Instant::now() + Duration::from_secs(1)).is_none());
        let mut p = matching(2);
        p.a_matrix.values[0] = 2.;
        assert!(fold(&p, Instant::now() + Duration::from_secs(1)).is_none());
        assert!(fold(&matching(2), Instant::now()).is_none());
    }

    #[test]
    fn small_partial_folds_keep_the_binary_formulation() {
        let mut p = matching(8);
        // Leave exactly one pair of interchangeable rows.
        for j in 0..64 {
            p.cost[j] = if j < 16 { j % 8 } else { j } as f64;
        }
        assert!(fold(&p, Instant::now() + Duration::from_secs(1)).is_none());
    }

    #[test]
    fn pricing_and_lifting_work_for_both_senses() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let mut p = matching(16);
            p.sense = sense;
            let r = MipSolver::new(p.clone()).solve();
            assert_eq!(r.status, MipStatus::Optimal);
            let solution = r.solution.unwrap();
            assert!(is_integer_feasible(&p, &solution.x));
            assert_eq!(
                solution.objective,
                if sense == ObjSense::Minimize {
                    47.
                } else {
                    59.
                }
            );
        }
    }
}
