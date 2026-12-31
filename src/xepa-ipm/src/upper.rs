//! Packed upper-bound state for Newton iterations. Only boxed columns
//! participate in upper complementarity. Slot zero is a shared zero for
//! the unboxed columns, including the free-variable correction paths.

use super::VarKind;

#[repr(u8)]
#[derive(Clone, Copy)]
enum Domain {
    Free,
    NonNeg,
    Boxed,
}

#[derive(Clone, Copy, Default)]
struct Block {
    mask: u64,
    preceding: usize,
}

pub(super) struct Upper {
    tags: Vec<Domain>,
    blocks: Vec<Block>,
    widths: Vec<f64>,
}

impl Upper {
    pub(super) fn new(kinds: &[VarKind]) -> Self {
        let mut blocks = Vec::with_capacity(kinds.len().div_ceil(64));
        let mut tags = Vec::with_capacity(kinds.len());
        let mut widths = Vec::with_capacity(
            1 + kinds
                .iter()
                .filter(|k| matches!(k, VarKind::Boxed(_)))
                .count(),
        );
        widths.push(0.);
        for chunk in kinds.chunks(64) {
            let mut block = Block {
                mask: 0,
                preceding: widths.len(),
            };
            for (k, &kind) in chunk.iter().enumerate() {
                tags.push(match kind {
                    VarKind::Free => Domain::Free,
                    VarKind::NonNeg => Domain::NonNeg,
                    VarKind::Boxed(u) => {
                        block.mask |= 1u64 << k;
                        widths.push(u);
                        Domain::Boxed
                    }
                });
            }
            blocks.push(block);
        }
        Self {
            tags,
            blocks,
            widths,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.tags.len()
    }
    pub(super) fn slots(&self) -> usize {
        self.widths.len()
    }
    #[inline]
    pub(super) fn slot(&self, j: usize) -> usize {
        if !matches!(self.tags[j], Domain::Boxed) {
            return 0;
        }
        let block = self.blocks[j / 64];
        let before = (1u64 << (j % 64)) - 1;
        block.preceding + (block.mask & before).count_ones() as usize
    }
    #[inline]
    pub(super) fn kind(&self, j: usize) -> VarKind {
        match self.tags[j] {
            Domain::Free => VarKind::Free,
            Domain::NonNeg => VarKind::NonNeg,
            Domain::Boxed => VarKind::Boxed(self.widths[self.slot(j)]),
        }
    }
    pub(super) fn pack(&self, values: Vec<f64>) -> Vec<f64> {
        assert_eq!(values.len(), self.len());
        let mut packed = Vec::with_capacity(self.slots());
        packed.push(0.);
        for (&tag, v) in self.tags.iter().zip(values) {
            if matches!(tag, Domain::Boxed) {
                packed.push(v);
            }
        }
        packed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_vectors_follow_domains_across_partial_and_full_words() {
        assert_eq!(std::mem::size_of::<Domain>(), 1);
        for period in [1, 2, 3, 63, 64, 65, 1000] {
            let kinds: Vec<_> = (0..263)
                .map(|j| {
                    if (j + 1) % period == 0 {
                        VarKind::Boxed(j as f64 + 0.5)
                    } else if j % 3 == 0 {
                        VarKind::Free
                    } else {
                        VarKind::NonNeg
                    }
                })
                .collect();
            let plan = Upper::new(&kinds);
            let x = plan.pack((1..=263).map(f64::from).collect());
            assert_eq!(x.len(), 1 + 263 / period);
            for (j, &kind) in kinds.iter().enumerate() {
                assert_eq!(plan.kind(j), kind);
                assert_eq!(
                    x[plan.slot(j)],
                    if matches!(kind, VarKind::Boxed(_)) {
                        (j + 1) as f64
                    } else {
                        0.
                    }
                );
            }
        }
    }
}

/// HSD directions are in full column order. Newton directions only
/// store upper components for columns with finite upper bounds.
pub(super) trait Layout {
    fn len(&self) -> usize;
    fn slot(&self, j: usize) -> usize;
    fn kind(&self, j: usize) -> VarKind;
}
impl Layout for [VarKind] {
    fn len(&self) -> usize {
        self.len()
    }
    fn slot(&self, j: usize) -> usize {
        j
    }
    fn kind(&self, j: usize) -> VarKind {
        self[j]
    }
}
impl Layout for Upper {
    fn len(&self) -> usize {
        self.len()
    }
    fn slot(&self, j: usize) -> usize {
        self.slot(j)
    }
    fn kind(&self, j: usize) -> VarKind {
        self.kind(j)
    }
}
