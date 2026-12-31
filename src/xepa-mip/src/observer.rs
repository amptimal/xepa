//! Synchronous events emitted by the tree coordinator in original units.
//! Workers never own a reference to the caller or to its row buffers.

#[derive(Clone, Copy, Debug)]
pub struct MipProgressEvent {
    pub seconds: f64,
    pub nodes: usize,
    pub incumbent: f64,
    pub bound: f64,
}

#[derive(Debug, Default)]
pub enum CallbackAction {
    #[default]
    Continue,
    Interrupt,
    /// A proposal in model order. The solver checks feasibility and
    /// recomputes the objective before allowing a cutoff change.
    InjectIncumbent(Vec<f64>),
}

pub trait TreeObserver {
    fn progress(&mut self, event: MipProgressEvent, best: Option<&[f64]>) -> CallbackAction;

    /// Called on an optimal node relaxation, before branch selection.
    /// Return true to stop with this node still open.
    fn stop_at_lp(&mut self, _x: &[f64]) -> bool {
        false
    }

    /// When enabled, no proposed incumbent may prune until accepted.
    fn separates_rows(&self) -> bool {
        false
    }
    fn accept_incumbent(&mut self, _x: &[f64], _objective: f64) -> bool {
        true
    }
    /// Called only after a separator stops a node or rejects a candidate.
    /// Empty means interrupt. Otherwise the coordinator retries in place.
    fn take_rows(&mut self) -> Vec<crate::cuts::Cut> {
        Vec::new()
    }

    /// Autonomous subtree workers cannot synchronously report their LPs.
    fn needs_node_events(&self) -> bool {
        true
    }
}

impl TreeObserver for &mut dyn FnMut(f64, f64, f64) -> bool {
    fn progress(&mut self, e: MipProgressEvent, _: Option<&[f64]>) -> CallbackAction {
        if self(e.seconds, e.incumbent, e.bound) {
            CallbackAction::Interrupt
        } else {
            CallbackAction::Continue
        }
    }

    fn needs_node_events(&self) -> bool {
        false
    }
}

impl crate::MipSolver {
    pub(super) fn inject_rows(&mut self, cb: &mut dyn TreeObserver) -> bool {
        let rows = cb.take_rows();
        if rows.is_empty() {
            return false;
        }
        self.cut_pool.append_mandatory(rows);
        // A restriction excluding a previously accepted cutoff invalidates
        // proofs of nodes closed against it. Require a cold retry in that case.
        self.best_solution
            .as_ref()
            .is_none_or(|s| self.cut_pool.respects_mandatory(&s.x))
    }

    /// None interrupts, false means a new restriction requires reoptimization.
    pub(super) fn screen_candidate(
        &mut self,
        cb: &mut dyn TreeObserver,
        x: Vec<f64>,
        cost: f64,
    ) -> Option<bool> {
        if !self.cut_pool.respects_mandatory(&x) {
            return Some(false);
        }
        if cost >= self.best_objective {
            return Some(true);
        }
        let sign = if self.maximize { -1. } else { 1. };
        if !cb.accept_incumbent(&x, sign * cost) {
            return self.inject_rows(cb).then_some(false);
        }
        self.separate_rows = false;
        self.install_incumbent(x, cost);
        self.separate_rows = true;
        Some(true)
    }
}
