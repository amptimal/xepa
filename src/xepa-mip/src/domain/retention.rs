//! Preserve chronological export cursors when the storage indices change.
//! Propagation watches use dense indices and must be rebuilt on collection.
use std::cmp::Reverse;

#[derive(Clone, Default)]
pub(super) struct Retention {
    records: Vec<Record>,
    inserted: usize,
}
#[derive(Clone)]
struct Record {
    serial: usize,
    hits: u32,
    levels: u8,
    width: u8,
}

impl Retention {
    pub fn count(&self) -> usize {
        self.inserted
    }

    pub fn since(&self, cursor: usize) -> usize {
        self.records.partition_point(|r| r.serial < cursor)
    }

    pub fn push(&mut self, levels: usize, width: usize) {
        self.records.push(Record {
            serial: self.inserted,
            hits: 0,
            levels: levels.min(255) as u8,
            width: width.min(255) as u8,
        });
        self.inserted += 1;
    }

    pub fn hit(&mut self, i: usize) {
        let r = &mut self.records[i];
        r.hits = r.hits.saturating_add(1);
    }

    /// Prefer units, low-LBD glue, productive rows, short reasons and
    /// recent entries in that order. Even an all-glue database must admit
    /// new information. Forgetting a proof only weakens propagation.
    pub fn collect<T>(&mut self, rows: &mut Vec<T>, limit: usize) -> usize {
        if rows.len() < limit {
            return 0;
        }
        debug_assert_eq!(rows.len(), self.records.len());
        let n = rows.len() / 4;
        let mut ids: Vec<_> = (0..rows.len()).collect();
        ids.select_nth_unstable_by_key(n, |&i| {
            let r = &self.records[i];
            (
                r.width == 1,
                r.levels <= 3,
                r.hits,
                Reverse(r.levels),
                Reverse(r.width),
                r.serial,
            )
        });
        let mut remove = vec![false; rows.len()];
        for &i in &ids[..n] {
            remove[i] = true;
        }
        let mut discard = remove.iter();
        rows.retain(|_| !*discard.next().unwrap());
        let mut discard = remove.into_iter();
        self.records.retain_mut(|r| {
            r.hits /= 2;
            !discard.next().unwrap()
        });
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_glue_and_active_rows_without_replaying_exports() {
        let mut r = Retention::default();
        let mut rows: Vec<_> = (0..16).collect();
        for &j in &rows {
            r.push(if j == 0 { 3 } else { 6 }, 6);
        }
        r.hit(1);
        assert_eq!(r.collect(&mut rows, 16), 4);
        assert_eq!(&rows[..3], &[0, 1, 6]);
        assert_eq!(r.count(), 16);
        assert_eq!(&rows[r.since(14)..], &[14, 15]);
        assert_eq!(r.since(16), rows.len());
        assert_eq!(r.since(4), 2);
    }
}
