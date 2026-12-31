//! Storage for the active Markowitz matrix and the two triangular factors.
//! Links into the matrix use (list, position), so growing a list never
//! requires rewriting the links in the other orientation.
use std::ops::{Index, IndexMut};

use crate::constants::SINGULAR_TOL;

#[derive(Clone, Copy)]
struct Block {
    page: usize,
    start: usize,
}

struct Span {
    block: Block,
    len: u32,
    capacity: u32,
}

/// Page zero holds the packed input. Fill grows only affected lists.
/// Keep each list contiguous without copying the whole matrix when a
/// page fills. Retired blocks are reusable by power-of-two size class.
pub(super) struct Arena<T> {
    spans: Vec<Span>,
    pages: Vec<Vec<T>>,
    free: Vec<Vec<Block>>,
}

impl<T: Copy> Arena<T> {
    pub(super) fn packed(lengths: &[usize], data: Vec<T>) -> Self {
        let mut offset = 0;
        let spans = lengths
            .iter()
            .map(|&len| {
                let block = Block {
                    page: 0,
                    start: offset,
                };
                offset += len;
                let len = u32::try_from(len).expect("list exceeds Markowitz index range");
                Span {
                    block,
                    len,
                    capacity: len,
                }
            })
            .collect();
        assert_eq!(offset, data.len());
        Self {
            spans,
            pages: vec![data],
            free: vec![],
        }
    }

    #[inline]
    pub(super) fn push(&mut self, list: usize, item: T) {
        if self.spans[list].len == self.spans[list].capacity {
            self.grow(list, item);
        }
        let s = &mut self.spans[list];
        self.pages[s.block.page][s.block.start + s.len as usize] = item;
        s.len += 1;
    }

    /// Compact dead/eliminated entries in-place within a live span, returning
    /// the new length. Keeps live spans dense without relocating memory.
    #[allow(dead_code)]
    pub(super) fn compact_retain(
        &mut self,
        list: usize,
        mut keep: impl FnMut(&T) -> bool,
    ) -> usize {
        let s = &mut self.spans[list];
        let base = s.block.start;
        let slice = &mut self.pages[s.block.page][base..base + s.len as usize];
        let mut write = 0usize;
        for read in 0..slice.len() {
            if keep(&slice[read]) {
                if write != read {
                    slice[write] = slice[read];
                }
                write += 1;
            }
        }
        s.len = write as u32;
        write
    }

    pub(super) fn retire(&mut self, list: usize) {
        let s = &mut self.spans[list];
        if s.capacity >= 4 {
            let class = s.capacity.ilog2() as usize;
            if class >= self.free.len() {
                self.free.resize_with(class + 1, Vec::new);
            }
            self.free[class].push(s.block);
        }
        s.len = 0;
        s.capacity = 0;
    }

    fn grow(&mut self, list: usize, item: T) {
        let len = self.spans[list].len;
        let capacity = (len + 1).next_power_of_two().max(4);
        let count = capacity as usize;
        let class = capacity.ilog2() as usize;
        let target = if let Some(block) = self.free.get_mut(class).and_then(Vec::pop) {
            block
        } else {
            let last = self.pages.last().unwrap();
            if last.capacity() - last.len() < count {
                self.pages.push(Vec::with_capacity(count.max(32768)));
            }
            let page = self.pages.len() - 1;
            let start = self.pages[page].len();
            self.pages[page].resize(start + count, item);
            Block { page, start }
        };
        let old = self.spans[list].block;
        let from = old.start..old.start + len as usize;
        if old.page == target.page {
            self.pages[old.page].copy_within(from, target.start);
        } else {
            let [src, dst] = self
                .pages
                .get_disjoint_mut([old.page, target.page])
                .unwrap();
            dst[target.start..target.start + len as usize].copy_from_slice(&src[from]);
        }
        self.retire(list);
        self.spans[list] = Span {
            block: target,
            len,
            capacity,
        };
    }
}

impl<T> Index<usize> for Arena<T> {
    type Output = [T];
    #[inline]
    fn index(&self, i: usize) -> &[T] {
        let s = &self.spans[i];
        &self.pages[s.block.page][s.block.start..s.block.start + s.len as usize]
    }
}
impl<T> IndexMut<usize> for Arena<T> {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut [T] {
        let s = &self.spans[i];
        &mut self.pages[s.block.page][s.block.start..s.block.start + s.len as usize]
    }
}

/// Append L columns and U rows in elimination order. Indices refer to
/// original coordinates until the last pivot fixes both permutations.
pub(super) struct Factor {
    ptr: Vec<usize>,
    index: Vec<usize>,
    value: Vec<f64>,
}

impl Factor {
    pub(super) fn new(m: usize) -> Self {
        let mut ptr = Vec::with_capacity(m + 1);
        ptr.push(0);
        Self {
            ptr,
            index: Vec::new(),
            value: Vec::new(),
        }
    }
    pub(super) fn push(&mut self, entries: impl IntoIterator<Item = (usize, f64)>) {
        for (i, v) in entries {
            if v.abs() < SINGULAR_TOL {
                continue;
            }
            self.index.push(i);
            self.value.push(v);
        }
        self.ptr.push(self.index.len());
    }
    pub(super) fn finish(mut self, inverse: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        debug_assert_eq!(self.ptr.len(), inverse.len() + 1);
        for i in &mut self.index {
            *i = inverse[*i];
        }
        debug_assert!(
            self.ptr
                .windows(2)
                .enumerate()
                .all(|(p, w)| self.index[w[0]..w[1]].iter().all(|&i| i > p))
        );
        (self.ptr, self.index, self.value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fill_reuses_released_spans_without_disturbing_other_positions() {
        let lengths: Vec<_> = (0..47).collect();
        let mut lists: Vec<Vec<_>> = lengths.iter().map(|&n| (0..n).collect()).collect();
        let mut a = Arena::packed(&lengths, lists.iter().flatten().copied().collect());
        for k in 0..32000 {
            let i = (k * 11 + k / 53) % lists.len();
            a.push(i, k);
            lists[i].push(k);
            let j = k % lists[i].len();
            a[i][j] ^= 13;
            lists[i][j] ^= 13;
        }
        for (i, list) in lists.iter().enumerate() {
            assert_eq!(&a[i], list);
        }
        // Verify in-place tombstone compaction preserves surviving order.
        let kept = a.compact_retain(5, |&v| v % 2 == 0);
        let expected: Vec<_> = lists[5].iter().copied().filter(|&v| v % 2 == 0).collect();
        assert_eq!(kept, expected.len());
        assert_eq!(&a[5], &expected[..]);
    }
}
