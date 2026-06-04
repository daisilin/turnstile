//! Content-addressed image storage shared by all conversations in the proxy.
//!
//! Goals:
//! - One copy of each unique image regardless of how many conversations
//!   reference it (prefix-matched conversations end up sharing the same bytes).
//! - O(1) equality checks during prefix matching: callers compare
//!   [`crate::canonical::ImageRef`] hashes, not the bytes themselves.
//! - Cleared per-group when [`crate::groups`] tells us a group is being deleted.
//!
//! The store is intentionally simple — a `Mutex<HashMap<ImageRef, Entry>>`
//! with refcounting per group. We do not stream bytes off-disk, do not LRU,
//! and do not currently expire entries: rollouts complete and the group is
//! cleared, which drops the entries in one shot.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// 32-byte sha256 of an image's raw bytes. `ImageRef` only carries the hash;
/// the bytes themselves live in the [`ImageStore`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub(crate) struct ImageRef(pub(crate) [u8; 32]);

impl ImageRef {
    pub(crate) fn from_image_bytes(bytes: &[u8]) -> Self {
        let digest = Sha256::digest(bytes);
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        Self(out)
    }

    pub(crate) fn to_hex(self) -> String {
        let mut s = String::with_capacity(64);
        for byte in self.0 {
            s.push_str(&format!("{byte:02x}"));
        }
        s
    }
}

#[derive(Debug)]
struct Entry {
    #[cfg_attr(not(test), allow(dead_code))]
    bytes: Arc<[u8]>,
    /// Map group_id -> refcount. When a group's refcount drops to zero we
    /// remove that group from the map; when the map empties we drop the entry.
    refs_by_group: HashMap<String, usize>,
}

#[derive(Debug, Default)]
pub(crate) struct ImageStore {
    entries: Mutex<HashMap<ImageRef, Entry>>,
}

impl ImageStore {
    /// Test helper for inserting image bytes without group lifecycle tracking.
    #[cfg(test)]
    pub(crate) fn put(&self, bytes: Vec<u8>) -> ImageRef {
        let image_ref = ImageRef::from_image_bytes(&bytes);
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.entry(image_ref).or_insert_with(|| Entry {
            bytes: Arc::from(bytes),
            refs_by_group: HashMap::new(),
        });
        image_ref
    }

    /// Insert image bytes and bump the refcount for `group_id`. The bytes
    /// stay alive at least until [`Self::release_group`] is called for every
    /// group that referenced this content.
    pub(crate) fn put_for_group(&self, group_id: &str, bytes: Vec<u8>) -> ImageRef {
        let image_ref = ImageRef::from_image_bytes(&bytes);
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let entry = entries.entry(image_ref).or_insert_with(|| Entry {
            bytes: Arc::from(bytes),
            refs_by_group: HashMap::new(),
        });
        *entry.refs_by_group.entry(group_id.to_string()).or_insert(0) += 1;
        image_ref
    }

    /// Read out the bytes for a previously stored ref. Returns `None` if the
    /// ref is unknown — callers should treat that as a hard error since the
    /// hash should have come from a previous `put`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn get(&self, image_ref: &ImageRef) -> Option<Arc<[u8]>> {
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.get(image_ref).map(|entry| Arc::clone(&entry.bytes))
    }

    /// Drop one group's reference to every image. When the last group
    /// referencing an image releases it, the entry is removed and the bytes
    /// are dropped.
    pub(crate) fn release_group(&self, group_id: &str) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.retain(|_, entry| {
            entry.refs_by_group.remove(group_id);
            !entry.refs_by_group.is_empty()
        });
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn put_and_get_round_trips_bytes() {
        let store = ImageStore::default();
        let r = store.put(b"hello".to_vec());
        assert_eq!(store.get(&r).as_deref(), Some(&b"hello"[..]));
    }

    #[test]
    fn put_dedupes_identical_bytes() {
        let store = ImageStore::default();
        let r1 = store.put(b"same".to_vec());
        let r2 = store.put(b"same".to_vec());
        assert_eq!(r1, r2);
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn distinct_bytes_get_distinct_refs() {
        let store = ImageStore::default();
        let r1 = store.put(b"a".to_vec());
        let r2 = store.put(b"b".to_vec());
        assert_ne!(r1, r2);
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn release_group_drops_entries_with_no_remaining_refs() {
        let store = ImageStore::default();
        let r = store.put_for_group("g1", b"img".to_vec());
        assert!(store.get(&r).is_some());
        store.release_group("g1");
        assert!(store.get(&r).is_none());
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn release_group_keeps_entries_referenced_by_other_groups() {
        let store = ImageStore::default();
        let r = store.put_for_group("g1", b"shared".to_vec());
        let r2 = store.put_for_group("g2", b"shared".to_vec());
        assert_eq!(r, r2);
        store.release_group("g1");
        assert!(store.get(&r).is_some(), "g2 still references the entry");
        store.release_group("g2");
        assert!(store.get(&r).is_none());
    }

    #[test]
    fn release_unknown_group_is_a_noop() {
        let store = ImageStore::default();
        let r = store.put_for_group("g1", b"x".to_vec());
        store.release_group("not-a-group");
        assert!(store.get(&r).is_some());
    }
}
