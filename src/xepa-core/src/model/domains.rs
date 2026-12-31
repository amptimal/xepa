//! Compile disjunctions into the compact LP/MIP representation. Original
//! columns always form a prefix. Only generated columns have zero Q and cost.
use super::SparseHessian;
use crate::{Integrality as LinearKind, LpProblem, matrix::DynamicSparseMatrix};
use std::collections::{BTreeMap, BTreeSet};

/// The compact solver only sees continuous, binary and integer columns.
/// Keep disjunctive domains out of kernels that assume a single interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    Continuous,
    Binary,
    Integer,
    ImpliedInteger,
    /// Zero or a value in the supplied closed interval.
    SemiContinuous,
    /// Zero or an integer in the supplied closed interval.
    SemiInteger,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SosKind {
    One,
    Two,
}

#[derive(Clone, Debug)]
pub struct SpecialOrderedSet {
    pub kind: SosKind,
    /// Column and ordering weight. The weights determine adjacency.
    pub members: Vec<(usize, f64)>,
}

#[derive(Clone, Debug)]
pub struct Indicator {
    pub binary: usize,
    pub active_value: bool,
    pub terms: Vec<(usize, f64)>,
    pub lower: f64,
    pub upper: f64,
}

/// Role of a variable in a temporal commitment/dispatch structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CommitmentRole {
    State,
    Start,
    Stop,
    Dispatch,
    Reserve,
}

/// Chronological identity for a variable in a multi-period commitment model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitmentHint {
    pub unit: u32,
    pub period: u32,
    pub role: CommitmentRole,
    pub bus: u32,
    pub zone: u32,
    /// Optional initial on/off status prior to period 0.
    pub initial_on: Option<bool>,
}

/// Metadata never changes the feasible set. IDs are supplied by the modeler.
#[derive(Clone, Debug, Default)]
pub struct StructureHints {
    /// (unit, bus, zone) indexed by original commitment variable.
    pub commitment: BTreeMap<usize, (u32, u32, u32)>,
    /// Chronological commitment/dispatch metadata indexed by original column.
    pub temporal: BTreeMap<usize, CommitmentHint>,
    /// Oriented (tail row, head row) indexed by original flow variable.
    pub incidence: BTreeMap<usize, (usize, usize)>,
    pub row_blocks: BTreeMap<usize, u32>,
    pub column_blocks: BTreeMap<usize, u32>,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub linear: LpProblem,
    pub quadratic: Option<SparseHessian>,
    /// Overrides indexed by column. Unspecified domains follow the LP.
    pub domains: BTreeMap<usize, Domain>,
    pub sos: Vec<SpecialOrderedSet>,
    pub indicators: Vec<Indicator>,
    pub hints: StructureHints,
}

impl From<LpProblem> for Model {
    fn from(linear: LpProblem) -> Self {
        Self {
            linear,
            quadratic: None,
            domains: BTreeMap::new(),
            sos: Vec::new(),
            indicators: Vec::new(),
            hints: StructureHints::default(),
        }
    }
}

/// Result of exact disjunctive reformulation. Keep the original model
/// available to verify proposals independently of auxiliary tolerances.
pub struct CompiledModel {
    pub linear: LpProblem,
    pub quadratic: Option<SparseHessian>,
    pub original_columns: usize,
    pub hints: StructureHints,
}

struct Builder {
    lp: LpProblem,
    matrix: Option<DynamicSparseMatrix>,
}

impl Builder {
    fn matrix(&mut self) -> Result<&mut DynamicSparseMatrix, String> {
        if self.matrix.is_none() {
            self.matrix = Some(DynamicSparseMatrix::from_csc(&self.lp.a_matrix)?);
        }
        Ok(self.matrix.as_mut().unwrap())
    }

    fn column(&mut self, kind: LinearKind, upper: f64) -> Result<usize, String> {
        let j = self.matrix()?.add_column(&[])?;
        self.lp.num_cols += 1;
        self.lp.integrality.push(kind);
        self.lp.cost.push(0.);
        self.lp.col_lower.push(0.);
        self.lp.col_upper.push(upper);
        if !self.lp.col_names.is_empty() {
            self.lp.col_names.push(format!("aux_{j}"));
        }
        Ok(j)
    }

    fn row(&mut self, terms: &[(usize, f64)], lower: f64, upper: f64) -> Result<(), String> {
        let mut sorted;
        let entries = if terms.windows(2).all(|w| w[0].0 < w[1].0) {
            terms
        } else {
            sorted = terms.to_vec();
            sorted.sort_unstable_by_key(|e| e.0);
            &sorted
        };
        let i = self.matrix()?.add_row(entries)?;
        self.lp.num_rows += 1;
        self.lp.row_lower.push(lower);
        self.lp.row_upper.push(upper);
        if !self.lp.row_names.is_empty() {
            self.lp.row_names.push(format!("aux_row_{i}"));
        }
        Ok(())
    }

    // l sum(z) <= x <= u sum(z). The selectors are mutually exclusive.
    fn link(&mut self, j: usize, selectors: &[usize], lo: f64, hi: f64) -> Result<(), String> {
        if !lo.is_finite() || !hi.is_finite() {
            return Err(format!("column {j} needs finite disjunctive bounds"));
        }
        for (v, lower, upper) in [(lo, 0., f64::INFINITY), (hi, f64::NEG_INFINITY, 0.)] {
            if v == 0. {
                continue;
            }
            let mut terms = vec![(j, 1.)];
            terms.extend(selectors.iter().map(|&k| (k, -v)));
            self.row(&terms, lower, upper)?;
        }
        Ok(())
    }

    fn sos(&mut self, set: &SpecialOrderedSet, n: usize) -> Result<(), String> {
        let mut members = set.members.clone();
        validate_terms(&members, n)?;
        members.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        if members.windows(2).any(|pair| pair[0].1 == pair[1].1) {
            return Err("ambiguous SOS order".into());
        }
        let adjacent = set.kind == SosKind::Two;
        if members.len() <= 1 + usize::from(adjacent) {
            return Ok(());
        }
        if !adjacent
            && members
                .iter()
                .all(|&(j, _)| self.lp.integrality[j] == LinearKind::Binary)
        {
            for (_, v) in &mut members {
                *v = 1.;
            }
            return self.row(&members, f64::NEG_INFINITY, 1.);
        }
        // An SOS2 selector denotes the interval joining two consecutive
        // weights. Endpoints belong to one interval, interior points to two.
        let count = members.len() - usize::from(adjacent);
        let selectors = (0..count)
            .map(|_| self.column(LinearKind::Binary, 1.))
            .collect::<Result<Vec<_>, _>>()?;
        let sum: Vec<_> = selectors.iter().map(|&j| (j, 1.)).collect();
        self.row(&sum, f64::NEG_INFINITY, 1.)?;
        for (i, &(j, _)) in members.iter().enumerate() {
            let start = i.saturating_sub(usize::from(adjacent));
            self.link(
                j,
                &selectors[start..(i + 1).min(count)],
                self.lp.col_lower[j],
                self.lp.col_upper[j],
            )?;
        }
        Ok(())
    }

    fn indicator(&mut self, ind: &Indicator, n: usize) -> Result<(), String> {
        if ind.binary >= n
            || self.lp.integrality[ind.binary] != LinearKind::Binary
            || ind.lower.is_nan()
            || ind.upper.is_nan()
            || ind.lower > ind.upper
            || ind.lower == f64::INFINITY
            || ind.upper == f64::NEG_INFINITY
        {
            return Err("invalid indicator domain or interval".into());
        }
        validate_terms(&ind.terms, n)?;
        for (sign, rhs) in [(1., ind.upper), (-1., -ind.lower)] {
            if !rhs.is_finite() {
                continue;
            }
            let mut terms = Vec::with_capacity(ind.terms.len() + 1);
            let mut excess = -rhs;
            for &(j, a) in &ind.terms {
                if a == 0. {
                    continue;
                }
                let c = sign * a;
                let bound = if j == ind.binary {
                    f64::from(!ind.active_value)
                } else if c > 0. {
                    self.lp.col_upper[j]
                } else {
                    self.lp.col_lower[j]
                };
                // Enclose every product and partial sum outwards. A bound
                // rounded down here would cut off a legal inactive point.
                excess = (excess + (c * bound).next_up()).next_up();
                terms.push((j, c));
            }
            if !excess.is_finite() {
                return Err("indicator requires finite inactive activity".into());
            }
            if excess > 0. {
                // Separate the relaxation slack to avoid rounding rhs+M
                // and to preserve the original active RHS even for huge M.
                let slack = self.column(LinearKind::Continuous, excess)?;
                let (v, limit) = if ind.active_value {
                    (excess, excess)
                } else {
                    (-excess, 0.)
                };
                self.row(&[(slack, 1.), (ind.binary, v)], f64::NEG_INFINITY, limit)?;
                terms.push((slack, -1.));
            }
            self.row(&terms, f64::NEG_INFINITY, rhs)?;
        }
        Ok(())
    }
}

fn validate_terms(terms: &[(usize, f64)], n: usize) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    if terms
        .iter()
        .any(|&(j, v)| j >= n || !v.is_finite() || !seen.insert(j))
    {
        return Err("invalid or duplicate model column".into());
    }
    Ok(())
}

impl Model {
    pub fn compile(&self) -> Result<CompiledModel, String> {
        self.linear.validate()?;
        let (n, m) = (self.linear.num_cols, self.linear.num_rows);
        if self
            .quadratic
            .as_ref()
            .is_some_and(|q| q.diagonal.len() != n)
        {
            return Err("Hessian dimension differs from the original model".into());
        }
        let h = &self.hints;
        if h.commitment
            .keys()
            .chain(h.temporal.keys())
            .chain(h.column_blocks.keys())
            .chain(self.domains.keys())
            .any(|&j| j >= n)
            || h.row_blocks.keys().any(|&i| i >= m)
            || h.incidence
                .iter()
                .any(|(&j, &(i, k))| j >= n || i >= m || k >= m || i == k)
        {
            return Err("model metadata index out of range".into());
        }
        let mut b = Builder {
            lp: self.linear.clone(),
            matrix: None,
        };
        for (&j, &kind) in &self.domains {
            b.lp.integrality[j] = match kind {
                Domain::Binary => LinearKind::Binary,
                Domain::Integer | Domain::ImpliedInteger => LinearKind::Integer,
                Domain::Continuous => LinearKind::Continuous,
                Domain::SemiInteger | Domain::SemiContinuous => {
                    let (lo, hi) = (b.lp.col_lower[j], b.lp.col_upper[j]);
                    if lo > 0. || hi < 0. {
                        let z = b.column(LinearKind::Binary, 1.)?;
                        b.lp.col_lower[j] = lo.min(0.);
                        b.lp.col_upper[j] = hi.max(0.);
                        b.link(j, &[z], lo, hi)?;
                    }
                    if kind == Domain::SemiInteger {
                        LinearKind::Integer
                    } else {
                        LinearKind::Continuous
                    }
                }
            };
        }
        b.lp.intersect_binary_bounds();
        for set in &self.sos {
            b.sos(set, n)?;
        }
        for ind in &self.indicators {
            b.indicator(ind, n)?;
        }
        if let Some(matrix) = b.matrix {
            b.lp.a_matrix = matrix.to_csc();
        }
        b.lp.validate()?;
        let mut quadratic = self.quadratic.clone();
        if let Some(q) = &mut quadratic {
            q.diagonal.resize(b.lp.num_cols, 0.);
        }
        Ok(CompiledModel {
            linear: b.lp,
            quadratic,
            original_columns: n,
            hints: self.hints.clone(),
        })
    }
}

impl Model {
    /// Check the original disjunctions after projecting out the auxiliaries.
    /// This catches a fractional selector leaking through a large coefficient.
    pub fn check_disjunctions(&self, x: &[f64], tolerance: f64) -> Result<(), String> {
        if x.len() != self.linear.num_cols
            || x.iter().any(|v| !v.is_finite())
            || !tolerance.is_finite()
            || tolerance < 0.
        {
            return Err("invalid projected primal or tolerance".into());
        }
        for (&j, &domain) in &self.domains {
            let v = *x.get(j).ok_or("unknown domain column")?;
            if matches!(domain, Domain::SemiContinuous | Domain::SemiInteger)
                && v.abs() <= tolerance
            {
                continue;
            }
            let lo = *self.linear.col_lower.get(j).ok_or("missing lower bound")?;
            let hi = *self.linear.col_upper.get(j).ok_or("missing upper bound")?;
            if v < lo - tolerance
                || v > hi + tolerance
                || (!matches!(domain, Domain::Continuous | Domain::SemiContinuous)
                    && (v - v.round()).abs() > tolerance)
                || (domain == Domain::Binary && (v < -tolerance || v > 1. + tolerance))
            {
                return Err(format!("projected column {j} violates its domain"));
            }
        }
        for set in &self.sos {
            validate_terms(&set.members, x.len())?;
            let mut members = set.members.clone();
            members.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
            let mut active = members
                .iter()
                .enumerate()
                .filter(|(_, (j, _))| x[*j].abs() > tolerance);
            if let (Some((i, _)), Some((k, _))) = (active.next(), active.next())
                && (set.kind == SosKind::One || i + 1 != k || active.next().is_some())
            {
                return Err("projected primal violates SOS".into());
            }
        }
        for ind in &self.indicators {
            let z = *x.get(ind.binary).ok_or("unknown indicator trigger")?;
            if z.abs().min((1. - z).abs()) > tolerance {
                return Err("invalid projected trigger".into());
            }
            if (z > 0.5) == ind.active_value {
                let mut value = 0.;
                for &(j, a) in &ind.terms {
                    value = a.mul_add(*x.get(j).ok_or("unknown indicator term")?, value);
                }
                if !value.is_finite()
                    || value < ind.lower - tolerance
                    || value > ind.upper + tolerance
                {
                    return Err("projected primal violates indicator".into());
                }
            }
        }
        Ok(())
    }
}
