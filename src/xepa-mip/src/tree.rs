//! Persistent node domains. A queued child holds one branch and a shared
//! prefix. Only nodes being processed need a contiguous path for the LP.
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

type Change = (usize, f64, f64);
type Link = Option<Arc<Delta>>;

/// A lower bound over one of the two integer half-spaces in a subtree.
/// Only the descendants of the probed parent can inherit the proof.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProbeBound {
    pub col: usize,
    pub floor: f64,
    pub down: bool,
    pub bound: f64,
}

impl ProbeBound {
    fn complement(self) -> Change {
        if self.down {
            (self.col, self.floor + 1., f64::INFINITY)
        } else {
            (self.col, f64::NEG_INFINITY, self.floor)
        }
    }
}

type Proofs = Option<Arc<[ProbeBound]>>;

struct Delta {
    parent: Link,
    depth: usize,
    len: usize,
    changes: Box<[Change]>,
}

impl Drop for Delta {
    fn drop(&mut self) {
        // A long chain with no live siblings must not recurse on drop.
        let mut link = self.parent.take();
        while let Some(Ok(mut d)) = link.map(Arc::try_unwrap) {
            link = d.parent.take();
        }
    }
}

#[derive(Default, Clone)]
pub struct BoundPath {
    /// Predicted completion objective, inaccessible to proof calculations.
    pub(super) estimate: f64,
    prefix: Link,
    branch: Option<Change>,
    active: OnceLock<Vec<Change>>,
    proofs: Proofs,
}

impl std::fmt::Debug for BoundPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.deref().fmt(f)
    }
}

impl From<Vec<Change>> for BoundPath {
    fn from(bounds: Vec<Change>) -> Self {
        Self {
            active: OnceLock::from(bounds),
            ..Default::default()
        }
    }
}

impl FromIterator<Change> for BoundPath {
    fn from_iter<T: IntoIterator<Item = Change>>(iter: T) -> Self {
        Self::from(iter.into_iter().collect::<Vec<_>>())
    }
}

impl Deref for BoundPath {
    type Target = [Change];

    fn deref(&self) -> &[Change] {
        self.active.get_or_init(|| Cursor::default().expand(self))
    }
}

pub(super) struct Children(Link, Proofs);

impl Children {
    pub(super) fn child(&self, branch: Change) -> BoundPath {
        BoundPath {
            estimate: f64::NEG_INFINITY,
            prefix: self.0.clone(),
            branch: Some(branch),
            active: OnceLock::new(),
            proofs: self.1.clone(),
        }
    }
}

impl BoundPath {
    /// Split certificates are immutable and shared by siblings. Allocate
    /// a replacement only on a new useful proof or a cutoff deduction.
    pub(super) fn remember(&mut self, mut extra: Vec<ProbeBound>) {
        if extra.is_empty() {
            return;
        }
        extra.extend_from_slice(self.proofs.as_deref().unwrap_or_default());
        extra.sort_unstable_by(|a, b| b.bound.total_cmp(&a.bound));
        // Keep the best bound on each distinct side, strongest first.
        let mut n = 0;
        for i in 0..extra.len() {
            let b = extra[i];
            if !extra[..n]
                .iter()
                .any(|a| a.col == b.col && a.down == b.down && a.floor == b.floor)
            {
                extra[n] = b;
                n += 1;
                if n == 32 {
                    break;
                }
            }
        }
        extra.truncate(n);
        self.proofs = Some(extra.into());
    }

    pub(super) fn apply_cutoff(
        &mut self,
        cutoff: f64,
        mut prune: impl FnMut(f64) -> bool,
    ) -> usize {
        let Some(list) = self.proofs.as_ref() else {
            return 0;
        };
        if list[0].bound < cutoff {
            return 0;
        }
        let list = self.proofs.take().unwrap();
        let mut count = 0;
        let mut remaining = Vec::new();
        for &b in list.iter() {
            if b.bound >= cutoff && prune(b.bound) {
                self.append_to().push(b.complement());
                count += 1;
            } else {
                remaining.push(b);
            }
        }
        if !remaining.is_empty() {
            self.proofs = Some(remaining.into());
        }
        count
    }

    /// A narrower half-space inherits the bound. The converse is false.
    pub(super) fn strengthen(
        &self,
        col: usize,
        floor: f64,
        ceil: f64,
        bounds: &mut [Option<f64>; 2],
    ) {
        let Some(list) = self.proofs.as_ref() else {
            return;
        };
        for b in list.iter().filter(|b| b.col == col) {
            if (b.down && floor <= b.floor) || (!b.down && ceil >= b.floor + 1.) {
                let v = &mut bounds[usize::from(!b.down)];
                *v = Some(v.map_or(b.bound, |old| old.max(b.bound)));
            }
        }
    }

    // The propagation engines only append. Do not expose mutable access
    // to the inherited part outside the search implementation.
    pub(super) fn append_to(&mut self) -> &mut Vec<Change> {
        self.active.get_or_init(|| Cursor::default().expand(self));
        self.active.get_mut().unwrap()
    }

    pub(super) fn children(&self, extra: &[Change]) -> Children {
        let inherited = self.prefix.as_ref().map_or(0, |d| d.len);
        let changes = &self[inherited..];
        if changes.is_empty() && extra.is_empty() {
            return Children(self.prefix.clone(), self.proofs.clone());
        }
        let mut delta = Vec::with_capacity(changes.len() + extra.len());
        delta.extend_from_slice(changes);
        delta.extend_from_slice(extra);
        Children(
            Some(Arc::new(Delta {
                depth: self.prefix.as_ref().map_or(1, |d| d.depth + 1),
                len: inherited + delta.len(),
                parent: self.prefix.clone(),
                changes: delta.into_boxed_slice(),
            })),
            self.proofs.clone(),
        )
    }
}

/// One per serial search or worker. Rewind to the lowest common ancestor,
/// then apply only the blocks on the new side, in chronological order.
#[derive(Default)]
pub(super) struct Cursor {
    at: Link,
    values: Vec<Change>,
}

impl Cursor {
    pub(super) fn activate(&mut self, path: &BoundPath) {
        path.active.get_or_init(|| self.expand(path));
    }

    pub(super) fn reclaim(&mut self, mut path: BoundPath) {
        if let Some(mut v) = path.active.take() {
            v.truncate(path.prefix.as_ref().map_or(0, |d| d.len));
            self.at = path.prefix;
            self.values = v;
        }
    }

    fn expand(&mut self, path: &BoundPath) -> Vec<Change> {
        let mut old = self.at.take();
        let mut target = path.prefix.as_ref();
        let mut apply = Vec::new();
        loop {
            match (&old, target) {
                (None, None) => break,
                (Some(a), Some(b)) if Arc::ptr_eq(a, b) => break,
                (Some(a), b) if a.depth >= b.map_or(0, |v| v.depth) => old = a.parent.clone(),
                (_, Some(b)) => {
                    apply.push(b);
                    target = b.parent.as_ref();
                }
                _ => unreachable!(),
            }
        }
        let mut v = std::mem::take(&mut self.values);
        v.truncate(old.as_ref().map_or(0, |d| d.len));
        for d in apply.into_iter().rev() {
            v.extend_from_slice(&d.changes);
        }
        v.extend(path.branch);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_bounds_are_shared_downwards_and_never_across_cousins() {
        let root = BoundPath::default().children(&[]);
        let mut a = root.child((0, 0., 0.));
        let mut cousin = root.child((0, 1., 1.));
        let proof = |down, bound| ProbeBound {
            col: 1,
            floor: -2.,
            down,
            bound,
        };
        a.remember(vec![proof(true, 8.), proof(false, 4.), proof(true, 9.)]);
        let children = a.children(&[]);
        let mut left = children.child((2, 0., 0.));
        let mut right = children.child((2, 1., 1.));
        for (floor, want) in [
            (-3., [Some(9.), None]),
            (-2., [Some(9.), Some(4.)]),
            (0., [None, Some(4.)]),
        ] {
            let mut bounds = [None; 2];
            left.strengthen(1, floor, floor + 1., &mut bounds);
            assert_eq!(bounds, want);
        }
        assert_eq!(left.apply_cutoff(8., |_| true), 1);
        assert_eq!(left.last(), Some(&(1, -1., f64::INFINITY)));
        assert_eq!(left.apply_cutoff(8., |_| true), 0);
        assert_eq!(right.apply_cutoff(8., |_| true), 1);
        assert_eq!(right.apply_cutoff(4., |_| true), 1);
        assert_eq!(right.last(), Some(&(1, f64::NEG_INFINITY, -2.)));
        assert_eq!(cousin.apply_cutoff(0., |_| true), 0);
    }

    #[test]
    fn jumps_preserve_decision_order_without_sibling_deductions() {
        let root = BoundPath::from(vec![(0, 0., 1.)]);
        let split = root.children(&[(1, 1., 1.)]);
        let mut a = split.child((2, 0., 0.));
        let b = split.child((2, 1., 1.));
        assert!(a.active.get().is_none() && b.active.get().is_none());
        let mut cursor = Cursor::default();
        cursor.activate(&a);
        a.append_to().push((3, 1., 1.));
        let aa = a.children(&[]).child((4, 0., 0.));
        cursor.reclaim(a);
        cursor.activate(&aa);
        assert_eq!(
            &aa[..],
            &[
                (0, 0., 1.),
                (1, 1., 1.),
                (2, 0., 0.),
                (3, 1., 1.),
                (4, 0., 0.)
            ]
        );
        cursor.reclaim(aa);
        cursor.activate(&b);
        assert_eq!(&b[..], &[(0, 0., 1.), (1, 1., 1.), (2, 1., 1.)]);
    }
}
