use pex_core::{Result, config::PexConfig};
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
        let raw = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }
    pub fn load_or_default() -> Result<Self> {
        let path = Self::path();
        if path.exists() {
            Self::load_from(&path)
        } else {
            Ok(Self::default())
        }
    }
    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_vec_pretty(self)?)?;
        Ok(())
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
        let path = std::env::temp_dir().join(format!("pex-bookmarks-{}.json", std::process::id()));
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
