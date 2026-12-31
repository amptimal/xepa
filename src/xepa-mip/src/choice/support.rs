//! Lift implications on mutually exclusive choices.
//!
//! For each row x(P) <= x(N), any selected member of P needs a witness
//! in N. Given an at-most-one set G and a candidate witness set T, take
//! U = G intersect union { P : N subset T }. Then x(U) <= x(T):
//! the left side is at most one, and if one, has a witness in T.
//! The witness sets need not be cliques or form a chain.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Stage {
    Nested,
    Shared,
}

struct Rule {
    triggers: Vec<usize>,
    witnesses: Vec<usize>,
}

pub(super) fn derive(
    p: &LpProblem,
    a: &CsrMatrix,
    membership: &[Vec<usize>],
    stage: Stage,
    end: Instant,
) -> Vec<Cut> {
    let mut by_group = BTreeMap::<usize, Vec<usize>>::new();
    let mut rules = Vec::new();
    let mut budget = 4_000_000usize;
    for i in 0..p.num_rows {
        if i % 128 == 0 && (Instant::now() >= end || execution::cancelled()) {
            return vec![];
        }
        let (js, vs) = a.row_slice(i);
        if (p.row_upper[i] != 0. && p.row_lower[i] != 0.)
            || !(2..=1024).contains(&js.len())
            || !vs.iter().all(|v| v.abs() == 1.)
            || !js.windows(2).all(|w| w[0] < w[1])
            || !js.iter().all(|&j| binary(p, j))
        {
            continue;
        }
        for (side, rhs) in [(1., p.row_upper[i]), (-1., p.row_lower[i])] {
            if rhs != 0. {
                continue;
            }
            let mut triggers = Vec::new();
            let mut witnesses = Vec::new();
            for (&j, &v) in js.iter().zip(vs) {
                if v == side {
                    triggers.push(j);
                } else {
                    witnesses.push(j);
                }
            }
            if triggers.is_empty() || witnesses.is_empty() {
                continue;
            }
            let mut used = false;
            for &g in &membership[triggers[0]] {
                if triggers.iter().all(|&j| membership[j].contains(&g)) {
                    by_group.entry(g).or_default().push(rules.len());
                    used = true;
                }
            }
            if used {
                rules.push(Rule {
                    triggers,
                    witnesses,
                });
            }
        }
    }
    let mut cuts = Vec::new();
    let mut remaining = 100_000usize;
    let mut marked = vec![0usize; p.num_cols];
    let mut generation = 0;
    for ids in by_group.values_mut().filter(|ids| ids.len() > 1) {
        ids.sort_unstable_by_key(|&id| (rules[id].witnesses.len(), &rules[id].witnesses));
        for (k, &id) in ids.iter().enumerate() {
            let target = &rules[id].witnesses;
            if k == 0 || (k + 1 < ids.len() && rules[ids[k + 1]].witnesses == *target) {
                continue;
            }
            if Instant::now() >= end || execution::cancelled() {
                return cuts;
            }
            generation += 1;
            for &j in target {
                marked[j] = generation;
            }
            let mut indices = Vec::new();
            let mut strongest = 0;
            let mut nested = false;
            for &r in &ids[..=k] {
                let rule = &rules[r];
                let work = rule.triggers.len() + rule.witnesses.len();
                if work > budget {
                    return cuts;
                }
                budget -= work;
                if rule.witnesses.iter().all(|&j| marked[j] == generation) {
                    nested |= rule.witnesses.len() < target.len();
                    strongest = strongest.max(rule.triggers.len());
                    indices.extend_from_slice(&rule.triggers);
                }
            }
            if nested != (stage == Stage::Nested) {
                continue;
            }
            indices.sort_unstable();
            indices.dedup();
            if indices.len() <= strongest || indices.iter().any(|&j| marked[j] == generation) {
                continue;
            }
            let mut coefficients = vec![1.; indices.len()];
            indices.extend_from_slice(target);
            if indices.len() > remaining || cuts.len() >= 512 {
                return cuts;
            }
            remaining -= indices.len();
            coefficients.resize(indices.len(), -1.);
            cuts.push(Cut {
                indices,
                coefficients,
                rhs: 0.,
                sense: cuts::CutSense::Le,
                efficacy: 0.,
                cut_type: cuts::CutType::MIR,
                age: 0,
            });
        }
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    // The first two choices require {3} and {3,4}. The last
    // requires {5}, so lifting it into the same cut would be invalid.
    fn example(order: [usize; 6], flip: bool) -> LpProblem {
        let sign = if flip { -1. } else { 1. };
        let cols = [0, 1, 2, 0, 3, 1, 3, 4, 2, 5].map(|j| order[j]);
        let values = [1., 1., 1., 1., -1., 1., -1., -1., 1., -1.].map(|v| sign * v);
        let mut p = LpProblem {
            name: String::new(),
            num_cols: 6,
            num_rows: 4,
            a_matrix: CscMatrix::from_coo(&[0, 0, 0, 1, 1, 2, 2, 2, 3, 3], &cols, &values, 4, 6),
            cost: vec![0.; 6],
            col_lower: vec![0.; 6],
            col_upper: vec![1.; 6],
            row_lower: vec![f64::NEG_INFINITY; 4],
            row_upper: vec![1., 0., 0., 0.],
            integrality: vec![Integrality::Binary; 6],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        if flip {
            p.row_lower = vec![-1., 0., 0., 0.];
            p.row_upper.fill(f64::INFINITY);
        }
        p
    }

    fn lift(p: &LpProblem) -> Vec<Cut> {
        let a = p.a_matrix.to_csr();
        derive(
            p,
            &a,
            &groups(p, &a),
            Stage::Nested,
            Instant::now() + Duration::from_secs(2),
        )
    }

    #[test]
    fn permutation_and_reversal_preserve_the_integer_set_and_cut_a_fractional_point() {
        for order in [[0, 1, 2, 3, 4, 5], [5, 1, 3, 2, 0, 4]] {
            for flip in [true, false] {
                let p = example(order, flip);
                let cuts = lift(&p);
                assert_eq!(cuts.len(), 1);
                let mut x = [0.; 6];
                for j in [0, 1, 3] {
                    x[order[j]] = 0.5;
                }
                assert_eq!(cuts[0].violation(&x), 0.5);
                let q = strengthen(&p, Instant::now() + Duration::from_secs(2)).unwrap();
                assert_eq!(q.num_rows, 5);
                for mask in 0..64 {
                    for (j, &col) in order.iter().enumerate() {
                        x[col] = ((mask >> j) & 1) as f64;
                    }
                    let [a, b, c, d, e, f] = order.map(|j| x[j]);
                    if a + b + c <= 1. && a <= d && b <= d + e && c <= f {
                        assert_eq!(cuts[0].violation(&x), 0.);
                    }
                }
            }
        }
    }

    #[test]
    fn identical_supports_are_separated_on_demand() {
        let mut p = example([0, 1, 2, 3, 4, 5], false);
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 0, 1, 1, 2, 2, 3, 3],
            &[0, 1, 2, 0, 3, 1, 3, 2, 5],
            &[1., 1., 1., 1., -1., 1., -1., 1., -1.],
            4,
            6,
        );
        assert!(lift(&p).is_empty());
        let graph = separation::Graph::build(&p, &p.a_matrix.to_csr());
        let x = [0.5, 0.5, 0., 0.5, 0., 0.];
        let violated = |c: &crate::Cut| c.indices == [0, 1, 3] && c.violation(&x) == 0.5;
        let rows = crate::choice::deferred(
            &p,
            &p.a_matrix.to_csr(),
            Instant::now() + Duration::from_secs(1),
        );
        assert!(rows.iter().any(violated));
        // General 2n complemented-literal cliques in separation::Graph now separate
        // {x0, x1, !x3} directly without requiring diagnostic-only choice::deferred.
        assert!(graph.separate(&x).iter().any(violated));
        assert!(graph.separate(&[1., 0., 0., 1., 0., 0.]).is_empty());
    }

    #[test]
    fn rejects_non_cliques_non_units_and_ineligible_domains() {
        let p = example([0, 1, 2, 3, 4, 5], false);
        let mut q = p.clone();
        q.row_upper[0] = 2.;
        assert!(lift(&q).is_empty());
        let mut q = p.clone();
        q.integrality[0] = Integrality::Continuous;
        assert!(lift(&q).is_empty());
        let mut q = p.clone();
        q.col_lower[4] = -1.;
        assert!(lift(&q).is_empty());
        let mut q = p.clone();
        q.a_matrix.values[1] = 1.0f64.next_down();
        assert!(lift(&q).is_empty());
        let a = p.a_matrix.to_csr();
        assert!(derive(&p, &a, &groups(&p, &a), Stage::Nested, Instant::now()).is_empty());
    }
}
