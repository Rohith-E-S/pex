//! Text ingestion, hygiene, and per-application speech rules.

pub mod bookmarks;
pub mod dictation;
pub mod ingest;
pub mod rules;
pub mod sandbox;
pub mod spoken;

pub use bookmarks::{Bookmark, BookmarkStore};
pub use dictation::{DictationCommand, ProcessedDictation, process_dictation};
pub use ingest::{Chapter, Document};
pub use rules::{AppRule, PreparedSpeech, PronunciationRule, RulesConfig, prepare_speech};
pub use sandbox::{HookOutcome, SpeakHookContext};
pub use spoken::{format_agent_reply, format_agent_reply_with_prefix};
