//! Text ingestion, hygiene, and per-application speech rules.

pub mod bookmarks;
pub mod ingest;
pub mod rules;
pub mod sandbox;

pub use bookmarks::{Bookmark, BookmarkStore};
pub use ingest::{Chapter, Document};
pub use rules::{AppRule, PreparedSpeech, PronunciationRule, RulesConfig, prepare_speech};
pub use sandbox::{HookOutcome, SpeakHookContext};
