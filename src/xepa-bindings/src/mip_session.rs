//! Incremental MILP model editing and globally valid constraint generation.
//! A checked optimum survives restrictions that keep it feasible. After coefficient
//! changes, recheck primal points and recompute bounds from scratch using price hints.
use super::*;
use std::sync::Arc;
use xepa_core::certificate::dot;
use xepa_core::matrix::DynamicSparseMatrix;
use xepa_mip::heuristics::is_integer_feasible;

#[derive(Clone, Debug)]
pub struct LinearRow {
    /// Sorted, distinct column indices and their finite coefficients.
    pub entries: Vec<(usize, f64)>,
    pub lower: f64,
    pub upper: f64,
}

fn bounds(lo: f64, hi: f64) -> bool {
    lo <= hi && lo < f64::INFINITY && hi > f64::NEG_INFINITY
}

impl LinearRow {
    pub(super) fn validate(&self, n: usize) -> Result<(), String> {
        if !bounds(self.lower, self.upper)
            || self.entries.iter().any(|&(j, v)| j >= n || !v.is_finite())
            || self.entries.windows(2).any(|w| w[0].0 >= w[1].0)
        {
            return Err("invalid row bounds, coefficients or column order".into());
        }
        Ok(())
    }
}

pub struct XepaMipSession {
    snapshot: Arc<XepaModel>,
    hints: Option<StructureHints>,
    #[cfg(feature = "uc")]
    commitment: xepa_uc::CommitmentMemory,
    root: xepa_mip::RootMemory,
    pricing: Option<XepaLpSession>,
    pricing_reuses: usize,
    // Snapshot-only commitment solves never need both mutable sparse views.
    edits: Option<DynamicSparseMatrix>,
    frozen_epoch: u64,
    incumbent: Option<Vec<f64>>,
    // Original-unit objective and bound for this exact incumbent. A
    // restriction preserves the bound, an expansion or cost edit does not.
    certificate: Option<(f64, f64)>,
}

impl XepaMipSession {
    pub fn new(mut model: XepaModel) -> Result<Self, String> {
        model.intersect_binary_bounds();
        model.validate()?;
        if !model.is_mip() {
            return Err("expected integer variables".into());
        }
        Ok(Self {
            snapshot: Arc::new(model),
            hints: None,
            #[cfg(feature = "uc")]
            commitment: Default::default(),
            root: Default::default(),
            pricing: None,
            pricing_reuses: 0,
            edits: None,
            frozen_epoch: 0,
            incumbent: None,
            certificate: None,
        })
    }

    /// Attach or replace modeler-supplied structural metadata (never changes
    /// the feasible set; plugins still verify every structural premise against
    /// the sparse matrix).
    pub fn set_hints(&mut self, hints: StructureHints) {
        self.hints = Some(hints);
    }

    pub fn hints(&self) -> Option<&StructureHints> {
        self.hints.as_ref()
    }

    /// Reconcile a replacement snapshot. A compatible row suffix is applied
    /// incrementally to the existing dynamic matrix; layout changes rebuild
    /// the session while retaining reusable root/plugin memory (never proof
    /// certificates or unchecked incumbents).
    pub fn reload(&mut self, mut next: XepaModel) -> Result<bool, String> {
        next.intersect_binary_bounds();
        next.validate()?;
        self.reload_validated(next)
    }

    fn reload_validated(&mut self, next: XepaModel) -> Result<bool, String> {
        let old = self.model();
        let m = old.num_rows;
        if next.num_rows < m
            || old.integrality != next.integrality
            || old.sense != next.sense
            || old.offset != next.offset
            || old.cost != next.cost
            || old.col_lower != next.col_lower
            || old.col_upper != next.col_upper
            || old.row_lower != next.row_lower[..m]
            || old.row_upper != next.row_upper[..m]
            || !crate::reload::shared_prefix(&old.a_matrix, &next.a_matrix)
        {
            let mut fresh = Self::new(next)?;
            #[cfg(feature = "uc")]
            std::mem::swap(&mut fresh.commitment, &mut self.commitment);
            // The next solve will compare the actual (possibly presolved)
            // matrix before attempting any reuse.
            std::mem::swap(&mut fresh.root, &mut self.root);
            fresh.pricing = self.pricing.take();
            fresh.pricing_reuses = self.pricing_reuses;
            *self = fresh;
            return Ok(false);
        }
        if next.num_rows > m && self.edits.is_some() {
            self.add_csc_rows(
                &crate::reload::suffix(&next.a_matrix, m),
                &next.row_lower[m..],
                &next.row_upper[m..],
            )?;
        }
        // The caller has already supplied a validated full CSC. Retain
        // it as the frozen view rather than transposing the edit log.
        if next.num_rows > m && self.edits.is_none() && self.certificate.is_some() {
            // Verify the restriction on the supplied suffix without
            // constructing mutable copies of the whole original matrix.
            let delta = crate::reload::suffix(&next.a_matrix, m).to_csr();
            if !self.incumbent.as_ref().is_some_and(|x| {
                (0..delta.nrows).all(|k| {
                    let (js, vs) = delta.row_slice(k);
                    let a = dot(0., js.iter().zip(vs).map(|(&j, &v)| (v, x[j])));
                    a.is_finite() && next.row_lower[m + k] <= a && a <= next.row_upper[m + k]
                })
            }) {
                self.certificate = None;
            }
        }
        self.snapshot = Arc::new(next);
        self.frozen_epoch = self.edits.as_ref().map_or(0, DynamicSparseMatrix::epoch);
        Ok(true)
    }

    pub fn root_reuses(&self) -> usize {
        self.root.reuses()
    }
    pub fn root_rebuilds(&self) -> usize {
        self.root.rebuilds()
    }

    /// Number of successful fixed redispatches with a freshly priced bound.
    pub fn redispatches(&self) -> usize {
        #[cfg(feature = "uc")]
        {
            self.commitment.hits()
        }
        #[cfg(not(feature = "uc"))]
        {
            0
        }
    }

    /// Solve with a caller-supplied `DomainPlugin` and optional primal start.
    pub fn solve_with_plugin(
        &mut self,
        o: XepaOptions,
        plugin: &mut dyn DomainPlugin,
        start: Option<&[f64]>,
        callback: Option<&mut dyn FnMut(f64, f64, f64) -> bool>,
    ) -> Result<XepaSolution, String> {
        self.solve_snapshot_with(o, start, callback, Some(plugin), Instant::now())
    }

    /// Solve a commitment round using the optional `xepa-uc` plugin (falling
    /// back to general branch-and-cut when built without the `uc` feature).
    /// An explicit start is a proposal and can be infeasible after edits.
    pub fn solve_commitment(
        &mut self,
        o: XepaOptions,
        start: Option<&[f64]>,
        callback: Option<&mut dyn FnMut(f64, f64, f64) -> bool>,
    ) -> Result<XepaSolution, String> {
        self.solve_snapshot(o, start, callback, Instant::now())
    }

    pub(crate) fn solve_snapshot(
        &mut self,
        o: XepaOptions,
        start: Option<&[f64]>,
        callback: Option<&mut dyn FnMut(f64, f64, f64) -> bool>,
        entered: Instant,
    ) -> Result<XepaSolution, String> {
        self.solve_snapshot_with(o, start, callback, None, entered)
    }

    fn solve_snapshot_with(
        &mut self,
        o: XepaOptions,
        start: Option<&[f64]>,
        callback: Option<&mut dyn FnMut(f64, f64, f64) -> bool>,
        custom_plugin: Option<&mut dyn DomainPlugin>,
        entered: Instant,
    ) -> Result<XepaSolution, String> {
        o.validate()?;
        if start
            .is_some_and(|x| x.len() != self.snapshot.num_cols || x.iter().any(|v| !v.is_finite()))
        {
            return Err("malformed primal start".into());
        }
        if o.seconds == 0. || xepa_core::execution::cancelled() {
            return Ok(XepaSolution::empty(Status::Limit));
        }
        // Charge loading, session updates, and start validation to the same call.
        let limit = Duration::from_secs_f64(o.seconds);
        let remaining = || limit.saturating_sub(entered.elapsed());
        let mut o = o;
        o.seconds = remaining().as_secs_f64();

        // Sparse edits are lazy. Both the early bound and timeout paths must
        // verify points on the same current matrix that the tree will use.
        self.model();

        // Fast dual-bound transfer: if the caller supplied a checked feasible
        // start and a freshly evaluated dual bound on the full current model
        // already closes the gap, finish without opening a tree.
        if let Some(x) = start
            && !remaining().is_zero()
            && !xepa_core::execution::cancelled()
            && xepa_mip::heuristics::valid_incumbent(&self.snapshot, x)
        {
            let objective = xepa_mip::heuristics::compute_objective(&self.snapshot, x);
            let transferred = self.root.transfer_bound(&self.snapshot).or_else(|| {
                #[cfg(feature = "uc")]
                {
                    self.commitment.take_transfer_bound(&self.snapshot)
                }
                #[cfg(not(feature = "uc"))]
                {
                    None
                }
            });
            if let Some(bound) = transferred
                && bound.is_finite()
                && objective.is_finite()
                && bound <= objective
                && (objective - bound <= o.gap * objective.abs() || objective - bound <= 1e-8)
                && !remaining().is_zero()
                && !xepa_core::execution::cancelled()
            {
                let mut result = XepaSolution::empty(Status::Optimal);
                result.x = x.to_vec();
                result.objective = objective;
                result.bound = bound;
                self.incumbent = Some(result.x.clone());
                self.certificate = Some((objective, bound));
                return Ok(result);
            }
        }
        if xepa_core::execution::cancelled() {
            return Ok(XepaSolution::empty(Status::Limit));
        }
        if remaining().is_zero() {
            // A previous certificate may concern a different model.
            // Only keep a point that passes the current matrix checks.
            self.certificate = None;
            let previous = self.incumbent.take();
            for x in [start, previous.as_deref()].into_iter().flatten() {
                if !xepa_mip::heuristics::valid_incumbent(&self.snapshot, x) {
                    continue;
                }
                let objective = xepa_mip::heuristics::compute_objective(&self.snapshot, x);
                if objective.is_finite() {
                    self.incumbent = Some(x.to_vec());
                    return Ok(XepaSolution {
                        x: x.to_vec(),
                        objective,
                        bound: if self.snapshot.sense == ObjSense::Minimize {
                            f64::NEG_INFINITY
                        } else {
                            f64::INFINITY
                        },
                        ..XepaSolution::empty(Status::Feasible)
                    });
                }
            }
            return Ok(XepaSolution::empty(Status::Limit));
        }
        let model = self.snapshot.clone();
        let mut solver = MipSolver::with_shared_config(model, mip_config(o));
        if let Some(x) = self.incumbent.as_ref() {
            solver.set_start(x.clone());
        }
        if let Some(x) = start {
            solver.set_start(x.to_vec());
        }
        let hints = self.hints.as_ref();
        #[cfg(feature = "uc")]
        let commitment = &mut self.commitment;
        let result = solver.with_root_memory(&mut self.root, |s| {
            let left = remaining();
            s.cap_time_limit(left);
            if let Some(plugin) = custom_plugin {
                s.solve_with_plugin(plugin, hints, callback)
            } else {
                #[cfg(feature = "uc")]
                {
                    let mut plugin = xepa_uc::UcPlugin::with_memory(commitment);
                    s.solve_with_plugin(&mut plugin, hints, callback)
                }
                #[cfg(not(feature = "uc"))]
                {
                    match callback {
                        Some(tick) => s.solve_monitored(tick),
                        None => s.solve(),
                    }
                }
            }
        });
        let result = finish_mip(&self.snapshot, result)?;
        self.certificate =
            (result.status == Status::Optimal).then_some((result.objective, result.bound));
        self.incumbent =
            matches!(result.status, Status::Optimal | Status::Feasible).then(|| result.x.clone());
        Ok(result)
    }

    pub fn pricing_reuses(&self) -> usize {
        self.pricing_reuses
    }

    /// Dispatch at the discrete decisions of the last incumbent or start.
    /// The result and its duals belong only to the fixed-schedule LP. A
    /// changed demand or security row can require different dispatch, or
    /// make this schedule infeasible without making the MIP infeasible.
    pub fn price_commitment(&mut self, mut options: XepaOptions) -> Result<XepaSolution, String> {
        options.validate()?;
        let start = Instant::now();
        if options.seconds == 0. || xepa_core::execution::cancelled() {
            return Ok(XepaSolution::empty(Status::Limit));
        }
        self.model();
        let schedule = self
            .incumbent
            .as_deref()
            .ok_or("pricing requires an incumbent or integer start")?;
        let p = self.snapshot.as_ref();
        let mut fixed = p.clone();
        for (j, kind) in fixed.integrality.iter_mut().enumerate() {
            if *kind == Integrality::Continuous {
                continue;
            }
            let v = schedule[j].round();
            if !v.is_finite()
                || (v - schedule[j]).abs() > 1e-6
                || v < p.col_lower[j]
                || v > p.col_upper[j]
            {
                return Err("schedule conflicts with the current integer domain".into());
            }
            fixed.col_lower[j] = v;
            fixed.col_upper[j] = v;
            *kind = Integrality::Continuous;
        }
        let warm = if let Some(lp) = self.pricing.as_mut() {
            lp.reload(fixed)? && lp.0.has_basis()
        } else {
            self.pricing = Some(XepaLpSession::new(fixed)?);
            false
        };
        options.seconds = (options.seconds - start.elapsed().as_secs_f64()).max(0.);
        let lp = self.pricing.as_mut().unwrap();
        let result = lp.solve(options)?;
        if result.status == Status::Optimal {
            if !is_integer_feasible(p, &result.x)
                || !check_solution(lp.model(), &result.x, &result.row_dual)
                    .is_some_and(|v| v.acceptable(options.tolerance))
                || (options.require_basis && result.basis.is_none())
            {
                return Err("fixed schedule failed the original primal or price check".into());
            }
            self.pricing_reuses += usize::from(warm);
        }
        Ok(result)
    }

    /// Current dimensions without freezing the edited sparse matrix.
    pub fn shape(&self) -> (usize, usize) {
        (self.snapshot.num_rows, self.snapshot.num_cols)
    }

    fn editable(&mut self) -> Result<&mut DynamicSparseMatrix, String> {
        if self.edits.is_none() {
            self.edits = Some(DynamicSparseMatrix::from_csc(&self.snapshot.a_matrix)?);
        }
        Ok(self.edits.as_mut().unwrap())
    }

    pub fn model(&mut self) -> &XepaModel {
        if let Some(edits) = &self.edits
            && self.frozen_epoch != edits.epoch()
        {
            Arc::make_mut(&mut self.snapshot).a_matrix = edits.to_csc();
            self.frozen_epoch = edits.epoch();
        }
        &self.snapshot
    }

    pub fn set_start(&mut self, x: Vec<f64>) -> Result<(), String> {
        if !is_integer_feasible(self.model(), &x) {
            return Err("infeasible integer start".into());
        }
        self.certificate = None;
        self.incumbent = Some(x);
        Ok(())
    }

    pub fn change_coeff(&mut self, i: usize, j: usize, v: f64) -> Result<(), String> {
        self.editable()?.change_coeff(i, j, v)?;
        self.certificate = None;
        Ok(())
    }

    pub fn change_bounds(&mut self, j: usize, lo: f64, hi: f64) -> Result<(), String> {
        let p = Arc::make_mut(&mut self.snapshot);
        if j >= p.num_cols
            || !bounds(lo, hi)
            || (p.integrality[j] == Integrality::Binary && (lo < 0. || hi > 1.))
        {
            return Err("invalid column bounds".into());
        }
        if lo < p.col_lower[j]
            || hi > p.col_upper[j]
            || self
                .incumbent
                .as_ref()
                .is_some_and(|x| x[j] < lo || x[j] > hi)
        {
            self.certificate = None;
        }
        p.col_lower[j] = lo;
        p.col_upper[j] = hi;
        Ok(())
    }

    /// A restriction preserves the incumbent certificate only if that
    /// incumbent still satisfies the edited row. Expansions invalidate it.
    pub fn change_row_bounds(&mut self, i: usize, lo: f64, hi: f64) -> Result<(), String> {
        let p = Arc::make_mut(&mut self.snapshot);
        if i >= p.num_rows || !bounds(lo, hi) {
            return Err("invalid row bounds".into());
        }
        if lo == p.row_lower[i] && hi == p.row_upper[i] {
            return Ok(());
        }
        if self.certificate.is_some() && self.edits.is_none() {
            self.edits = Some(DynamicSparseMatrix::from_csc(&p.a_matrix)?);
        }
        if self.certificate.is_some()
            && (lo < p.row_lower[i]
                || hi > p.row_upper[i]
                || !self.incumbent.as_ref().is_some_and(|x| {
                    let a = dot(
                        0.,
                        self.edits.as_ref().unwrap().row(i).map(|(j, v)| (v, x[j])),
                    );
                    a.is_finite() && lo <= a && a <= hi
                }))
        {
            self.certificate = None;
        }
        p.row_lower[i] = lo;
        p.row_upper[i] = hi;
        Ok(())
    }

    /// Deletion expands the feasible set. Keep the point as a possible
    /// start, but never reuse its previous bound.
    pub fn remove_rows(&mut self, rows: &[usize]) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        self.editable()?.remove_rows(rows)?;
        self.certificate = None;
        let p = Arc::make_mut(&mut self.snapshot);
        if p.row_names.len() != p.num_rows {
            p.row_names.clear();
        }
        let mut dst = rows[0];
        let mut deleted = rows.iter().copied().peekable();
        for i in dst..p.num_rows {
            if deleted.next_if_eq(&i).is_some() {
                continue;
            }
            p.row_lower[dst] = p.row_lower[i];
            p.row_upper[dst] = p.row_upper[i];
            if !p.row_names.is_empty() {
                p.row_names.swap(dst, i);
            }
            dst += 1;
        }
        p.num_rows = dst;
        p.row_names.truncate(dst);
        p.row_lower.truncate(dst);
        p.row_upper.truncate(dst);
        Ok(())
    }

    pub fn change_cost(&mut self, j: usize, c: f64) -> Result<(), String> {
        if !c.is_finite() {
            return Err("nonfinite objective".into());
        }
        let old = Arc::make_mut(&mut self.snapshot)
            .cost
            .get_mut(j)
            .ok_or("invalid cost index")?;
        if *old != c {
            self.certificate = None;
            *old = c;
        }
        Ok(())
    }

    /// Append one CSC batch in current column order. Validate the entire
    /// batch before making any edit to the session.
    pub fn add_csc_rows(&mut self, a: &CscMatrix, lo: &[f64], hi: &[f64]) -> Result<(), String> {
        if a.ncols != self.shape().1 || lo.len() != a.nrows || hi.len() != a.nrows {
            return Err("invalid MIP row dimensions".into());
        }
        let delta = DynamicSparseMatrix::from_csc(a)?;
        let rows: Vec<_> = (0..a.nrows)
            .map(|i| LinearRow {
                entries: delta.row(i).collect(),
                lower: lo[i],
                upper: hi[i],
            })
            .collect();
        self.add_rows(&rows)
    }

    pub fn add_rows(&mut self, rows: &[LinearRow]) -> Result<(), String> {
        let p = Arc::make_mut(&mut self.snapshot);
        if rows.len() > u32::MAX as usize - p.num_rows {
            return Err("too many rows".into());
        }
        for row in rows {
            row.validate(p.num_cols)?;
        }
        if rows.is_empty() {
            return Ok(());
        }
        if self.edits.is_none() {
            self.edits = Some(DynamicSparseMatrix::from_csc(&p.a_matrix)?);
        }
        for row in rows {
            if self.certificate.is_some()
                && let Some(x) = self.incumbent.as_ref()
            {
                let value = dot(0., row.entries.iter().map(|&(j, v)| (v, x[j])));
                if !value.is_finite() || value < row.lower || value > row.upper {
                    self.certificate = None;
                }
            }
            let i = self.edits.as_mut().unwrap().add_row(&row.entries)?;
            if !p.row_names.is_empty() {
                p.row_names.push(format!("added_{i}"));
            }
            p.row_lower.push(row.lower);
            p.row_upper.push(row.upper);
            p.num_rows += 1;
        }
        Ok(())
    }

    pub fn solve(&mut self, o: XepaOptions) -> Result<XepaSolution, String> {
        o.validate()?;
        if o.seconds == 0. || xepa_core::execution::cancelled() {
            return Ok(XepaSolution::empty(Status::Limit));
        }
        if let Some((objective, bound)) = self.certificate
            && let Some(x) = self.incumbent.as_ref()
            && bound.is_finite()
            && (objective == bound || (objective - bound).abs() / objective.abs() <= o.gap)
        {
            return Ok(XepaSolution {
                x: x.clone(),
                objective,
                bound,
                ..XepaSolution::empty(Status::Optimal)
            });
        }
        self.model();
        let model = self.snapshot.clone();
        let seed = self
            .incumbent
            .as_deref()
            .filter(|x| is_integer_feasible(&model, x));
        let mut solver = MipSolver::with_shared_config(model, mip_config(o));
        if let Some(x) = seed {
            solver.set_start(x.to_vec());
        }
        let answer = solver.with_root_memory(&mut self.root, MipSolver::solve);
        let result = finish_mip(&self.snapshot, answer)?;
        self.certificate =
            (result.status == Status::Optimal).then_some((result.objective, result.bound));
        if matches!(result.status, Status::Optimal | Status::Feasible) {
            self.incumbent = Some(result.x.clone());
        } else if seed.is_none() {
            self.incumbent = None;
        }
        Ok(result)
    }

    /// Separate a batch of missing constraints after each solve, sharing
    /// one deadline. A rejected incumbent never escapes on timeout. The
    /// caller is responsible for global validity and complete separation.
    pub fn solve_with_separation(
        &mut self,
        mut options: XepaOptions,
        mut separate: impl FnMut(&[f64]) -> Result<Vec<LinearRow>, String>,
    ) -> Result<XepaSolution, String> {
        options.validate()?;
        let start = Instant::now();
        let limit = options.seconds;
        let mut nodes = 0_usize;
        loop {
            options.seconds = limit - start.elapsed().as_secs_f64();
            if options.seconds <= 0. {
                return Ok(XepaSolution {
                    nodes,
                    ..XepaSolution::empty(Status::Limit)
                });
            }
            let mut result = self.solve(options)?;
            nodes = nodes.saturating_add(result.nodes);
            result.nodes = nodes;
            if !matches!(result.status, Status::Optimal | Status::Feasible) {
                return Ok(result);
            }
            let rows = separate(&result.x)?;
            if rows.is_empty() {
                return Ok(result);
            }
            check_separation(&rows, &result.x)?;
            self.add_rows(&rows)?;
            self.incumbent = None;
            self.certificate = None;
        }
    }
}

fn check_separation(rows: &[LinearRow], x: &[f64]) -> Result<(), String> {
    let mut violated = false;
    for row in rows {
        row.validate(x.len())?;
        let activity = dot(0., row.entries.iter().map(|&(j, v)| (v, x[j])));
        if !activity.is_finite() {
            return Err("nonfinite cut activity".into());
        }
        violated |= activity < row.lower - 1e-6 || activity > row.upper + 1e-6;
    }
    if !violated {
        return Err("separator made no progress".into());
    }
    Ok(())
}

/// Synchronous callbacks on the coordinator. Points and objectives are in
/// original model coordinates. A nonempty batch must separate the supplied
/// point. The caller must guarantee global validity of every added row.
pub trait XepaCallback {
    fn on_mip_progress(&mut self, _event: MipProgressEvent) -> CallbackAction {
        CallbackAction::Continue
    }

    /// Check each new best point reported at synchronization and the final
    /// point. Return missing model constraints, or an empty list to accept.
    fn on_mip_incumbent(&mut self, _x: &[f64], _objective: f64) -> Result<Vec<LinearRow>, String> {
        Ok(Vec::new())
    }

    /// Separate globally valid user cuts at an optimal node relaxation.
    fn on_mip_node_lp(&mut self, _x: &[f64]) -> Result<Vec<LinearRow>, String> {
        Ok(Vec::new())
    }
}

struct Observer<'a> {
    callback: &'a mut dyn XepaCallback,
    model: &'a XepaModel,
    start: Instant,
    prior_nodes: usize,
    accepted: Option<f64>,
    accepted_point: Vec<f64>,
    applied: Vec<LinearRow>,
    pending: Result<Vec<LinearRow>, String>,
}

impl Observer<'_> {
    fn separate(&mut self, x: &[f64], batch: Result<Vec<LinearRow>, String>) -> bool {
        self.pending = batch.and_then(|rows| {
            if !rows.is_empty() {
                check_separation(&rows, x)?;
            }
            Ok(rows)
        });
        !matches!(&self.pending, Ok(rows) if rows.is_empty())
    }

    fn reject(&mut self, x: &[f64], objective: f64) -> bool {
        // Installed incumbents strictly improve within this tree.
        if self.accepted == Some(objective) {
            return false;
        }
        let batch = self.callback.on_mip_incumbent(x, objective);
        if self.separate(x, batch) {
            return true;
        }
        self.accepted = Some(objective);
        self.accepted_point.clear();
        self.accepted_point.extend_from_slice(x);
        false
    }
}

impl xepa_mip::TreeObserver for Observer<'_> {
    fn progress(&mut self, mut event: MipProgressEvent, best: Option<&[f64]>) -> CallbackAction {
        if best.is_some_and(|x| self.reject(x, event.incumbent)) {
            return CallbackAction::Interrupt;
        }
        event.nodes = event.nodes.saturating_add(self.prior_nodes);
        event.seconds = self.start.elapsed().as_secs_f64();
        let action = self.callback.on_mip_progress(event);
        if let CallbackAction::InjectIncumbent(x) = &action
            && !is_integer_feasible(self.model, x)
        {
            self.pending = Err("invalid callback incumbent".into());
            return CallbackAction::Interrupt;
        }
        action
    }

    fn separates_rows(&self) -> bool {
        true
    }

    fn accept_incumbent(&mut self, x: &[f64], cost: f64) -> bool {
        !self.reject(x, cost)
    }

    fn take_rows(&mut self) -> Vec<xepa_mip::cuts::Cut> {
        use xepa_mip::cuts::{Cut, CutSense, CutType};
        let Ok(rows) = &mut self.pending else {
            return Vec::new();
        };
        // Previously pruned nodes may rely on an accepted incumbent. If
        // the caller invalidates it later we need the original tree again.
        if self.accepted.is_some()
            && rows.iter().any(|row| {
                let value = dot(
                    0.,
                    row.entries
                        .iter()
                        .map(|&(j, a)| (a, self.accepted_point[j])),
                );
                !value.is_finite() || value < row.lower - 1e-6 || value > row.upper + 1e-6
            })
        {
            return Vec::new();
        }
        let mut cuts = Vec::with_capacity(rows.len());
        for row in rows.iter() {
            let mut add = |sense, rhs| {
                let (indices, coefficients) = row.entries.iter().copied().unzip();
                cuts.push(Cut {
                    indices,
                    coefficients,
                    sense,
                    rhs,
                    cut_type: CutType::Callback,
                    age: 0,
                    efficacy: 0.,
                });
            };
            if row.lower == row.upper {
                add(CutSense::Eq, row.lower);
            } else {
                if row.lower.is_finite() {
                    add(CutSense::Ge, row.lower);
                }
                if row.upper.is_finite() {
                    add(CutSense::Le, row.upper);
                }
            }
        }
        self.applied.append(rows);
        cuts
    }

    fn stop_at_lp(&mut self, x: &[f64]) -> bool {
        let batch = self.callback.on_mip_node_lp(x);
        self.separate(x, batch)
    }
}

impl XepaMipSession {
    pub fn solve_with_callback(
        &mut self,
        options: XepaOptions,
        callback: &mut dyn XepaCallback,
    ) -> Result<XepaSolution, String> {
        options.validate()?;
        let start = Instant::now();
        let limit = Duration::from_secs_f64(options.seconds);
        let mut nodes = 0usize;
        loop {
            if start.elapsed() >= limit || xepa_core::execution::cancelled() {
                return Ok(XepaSolution {
                    nodes,
                    ..XepaSolution::empty(Status::Limit)
                });
            }
            self.model();
            let mut config = mip_config(options);
            let input = self.snapshot.clone();
            config.time_limit = limit.saturating_sub(start.elapsed());
            let mut solver = MipSolver::with_shared_config(input, config);
            self.certificate = None;
            if let Some(x) = self.incumbent.take() {
                solver.set_start(x);
            }
            let mut observer = Observer {
                callback,
                model: &self.snapshot,
                start,
                prior_nodes: nodes,
                accepted: None,
                accepted_point: Vec::new(),
                applied: Vec::new(),
                pending: Ok(Vec::new()),
            };
            let result =
                solver.with_root_memory(&mut self.root, |s| s.solve_observed(&mut observer));
            nodes = nodes.saturating_add(result.stats.nodes_explored);
            drop(solver);
            if matches!(&observer.pending, Ok(rows) if rows.is_empty())
                && let Some(best) = &result.solution
            {
                observer.reject(&best.x, best.objective);
            }
            let rows = observer.pending?;
            if !observer.applied.is_empty() {
                self.add_rows(&observer.applied)?;
                self.model();
            }
            if !rows.is_empty() {
                self.add_rows(&rows)?;
                continue;
            }
            if xepa_core::execution::cancelled() && result.solution.is_none() {
                return Ok(XepaSolution {
                    nodes,
                    ..XepaSolution::empty(Status::Limit)
                });
            }
            let mut answer = finish_mip(&self.snapshot, result)?;
            answer.nodes = nodes;
            self.certificate =
                (answer.status == Status::Optimal).then_some((answer.objective, answer.bound));
            if matches!(answer.status, Status::Optimal | Status::Feasible) {
                self.incumbent = Some(answer.x.clone());
            }
            return Ok(answer);
        }
    }
}
