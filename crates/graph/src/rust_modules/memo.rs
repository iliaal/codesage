//! Results earlier requests of this process computed, kept within a byte limit.

use std::collections::VecDeque;
use std::sync::Mutex;

/// Entries beyond this many leave even when they are small: a lookup compares
/// keys one by one.
const MAX_ENTRIES: usize = 512;

struct Entry<K, V> {
    key: K,
    weight: usize,
    value: V,
}

struct Entries<K, V> {
    /// Least recently used first.
    list: VecDeque<Entry<K, V>>,
    weight: usize,
}

/// A process-wide map from everything a computation reads to its result, so an
/// entry can never be stale, only unused.
pub(super) struct Memo<K, V> {
    entries: Mutex<Entries<K, V>>,
    max_weight: usize,
}

impl<K: PartialEq, V: Clone> Memo<K, V> {
    pub(super) const fn new(max_weight: usize) -> Self {
        Self {
            entries: Mutex::new(Entries {
                list: VecDeque::new(),
                weight: 0,
            }),
            max_weight,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Entries<K, V>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn get(&self, key: &K) -> Option<V> {
        let mut entries = self.lock();
        let index = entries.list.iter().rposition(|entry| entry.key == *key)?;
        let entry = entries.list.remove(index)?;
        let value = entry.value.clone();
        entries.list.push_back(entry);
        Some(value)
    }

    /// Keep `value`, then drop the least recently used entries over the limit.
    /// Two requests may compute the same key at once; the second is not kept.
    pub(super) fn insert(&self, key: K, weight: usize, value: V) {
        let mut entries = self.lock();
        if weight > self.max_weight || entries.list.iter().any(|entry| entry.key == key) {
            return;
        }
        entries.weight += weight;
        entries.list.push_back(Entry { key, weight, value });
        while entries.weight > self.max_weight || entries.list.len() > MAX_ENTRIES {
            let Some(oldest) = entries.list.pop_front() else {
                break;
            };
            entries.weight -= oldest.weight;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_least_recently_used_entries_leave_first() {
        let memo: Memo<u32, &str> = Memo::new(10);
        memo.insert(1, 4, "one");
        memo.insert(2, 4, "two");
        assert_eq!(memo.get(&1), Some("one"));
        memo.insert(3, 4, "three");
        assert_eq!(memo.get(&2), None);
        assert_eq!(memo.get(&1), Some("one"));
        assert_eq!(memo.get(&3), Some("three"));
        assert_eq!(memo.lock().weight, 8);
    }

    #[test]
    fn an_entry_over_the_limit_and_a_repeated_key_change_nothing() {
        let memo: Memo<u32, &str> = Memo::new(10);
        memo.insert(1, 10, "one");
        memo.insert(1, 10, "again");
        memo.insert(2, 11, "large");
        assert_eq!(memo.get(&1), Some("one"));
        assert_eq!(memo.get(&2), None);
        assert_eq!(memo.lock().weight, 10);
        for key in 0..2000 {
            memo.insert(key + 10, 0, "small");
        }
        assert!(memo.lock().list.len() <= MAX_ENTRIES);
    }
}
