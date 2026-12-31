//! Reconcile a caller's complete LP snapshot with the retained basis.
//! Matrix equality is checked coefficient by coefficient. Dimensions and
//! fingerprints alone cannot justify using a previous relaxation.
use super::*;

pub(super) use xepa_simplex::session::reload::{shared_prefix, suffix};

impl XepaLpSession {
    /// Replace the entire continuous model. Return true for an incremental
    /// update, false for a cold rebuild. Even a compatible edit may require
    /// new factors. Invalid input leaves the previous model unchanged.
    pub fn reload(&mut self, next: XepaModel) -> Result<bool, String> {
        next.validate()?;
        if next.is_mip()
            || next
                .col_lower
                .iter()
                .chain(&next.row_lower)
                .zip(next.col_upper.iter().chain(&next.row_upper))
                .any(|(lo, hi)| lo > hi)
        {
            return Err("expected a continuous model with consistent bounds".into());
        }
        let old = self.model();
        if old.sense != next.sense
            || old.offset != next.offset
            || old.name != next.name
            || old.col_names != next.col_names
            || old.row_names != next.row_names
            || !self.0.reconcile(&next)
        {
            *self = Self::new(next)?;
            return Ok(false);
        }
        Ok(true)
    }
}
