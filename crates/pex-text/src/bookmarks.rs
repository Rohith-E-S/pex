use pex_core::{
    PexError, Result,
    config::{PexConfig, atomic_write},
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bookmark {
    pub source: String,
    pub chapter_index: usize,
    pub sentence_index: usize,
    pub updated_unix_secs: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BookmarkStore {
    bookmarks: Vec<Bookmark>,
}

impl BookmarkStore {
    pub fn path() -> PathBuf {
        PexConfig::data_dir().join("bookmarks.json")
    }
    pub fn load_from(path: &Path) -> Result<Self> {
        let raw = crate::ingest::read_capped_file(path, crate::ingest::MAX_CONFIG_BYTES)?;
        let mut store: Self = serde_json::from_str(&raw)?;
        store.dedup_keep_last();
        Ok(store)
    }
    pub fn load_or_default() -> Result<Self> {
        let path = Self::path();
        match Self::load_from(&path) {
            Ok(store) => Ok(store),
            Err(PexError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e),
        }
    }
    /// Hand-edited or older files may contain duplicate sources; keep only
    /// the last entry per source so `get`/`upsert` first-match semantics
    /// cannot resurrect a stale duplicate forever.
    fn dedup_keep_last(&mut self) {
        let mut seen = std::collections::HashSet::new();
        let mut kept: Vec<Bookmark> = Vec::new();
        for b in self.bookmarks.drain(..).rev() {
            if seen.insert(b.source.clone()) {
                kept.push(b);
            }
        }
        kept.reverse();
        self.bookmarks = kept;
    }
    pub fn save_to(&self, path: &Path) -> Result<()> {
        atomic_write(path, &serde_json::to_vec_pretty(self)?)
    }
    pub fn get(&self, source: &str) -> Option<&Bookmark> {
        self.bookmarks.iter().find(|b| b.source == source)
    }
    pub fn upsert(&mut self, bookmark: Bookmark) {
        if let Some(existing) = self
            .bookmarks
            .iter_mut()
            .find(|b| b.source == bookmark.source)
        {
            *existing = bookmark;
        } else {
            self.bookmarks.push(bookmark);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bookmark_store_persists_and_upserts_by_source() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "pex-bookmarks-{}-{unique}.json",
            std::process::id()
        ));
        let mut store = BookmarkStore::default();
        store.upsert(Bookmark {
            source: "book.epub".into(),
            chapter_index: 1,
            sentence_index: 2,
            updated_unix_secs: 3,
        });
        store.upsert(Bookmark {
            source: "book.epub".into(),
            chapter_index: 4,
            sentence_index: 5,
            updated_unix_secs: 6,
        });
        store.save_to(&path).unwrap();
        let loaded = BookmarkStore::load_from(&path).unwrap();
        assert_eq!(loaded.get("book.epub").unwrap().chapter_index, 4);
        assert_eq!(loaded.get("book.epub").unwrap().sentence_index, 5);
        std::fs::remove_file(path).unwrap();
    }
}
