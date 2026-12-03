pub mod catalog;
pub mod chunking;
pub mod config;
pub mod download;
pub mod hardware;
pub mod ipc;
pub mod jobs;
pub mod lifecycle;
pub mod voices;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PexError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error("hardware budget insufficient: need {needed_mb} MB, available {available_mb} MB")]
    InsufficientMemory { needed_mb: u64, available_mb: u64 },
    #[error("unknown model id: {0}")]
    UnknownModel(String),
    #[error("model not installed locally: {0}")]
    ModelNotInstalled(String),
    #[error("worker error: {0}")]
    Worker(String),
    #[error("audio error: {0}")]
    Audio(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("cancelled")]
    Cancelled,
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, PexError>;
