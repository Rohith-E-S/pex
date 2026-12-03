//! Linux desktop integration used by Pex.

pub mod active_window;
pub mod capture;
pub mod mpris;
pub mod portal_shortcuts;

pub use active_window::{ActiveAppInfo, detect_active_app, is_terminal_app_id};
pub use capture::{CaptureSource, CapturedText, capture_selected_text};
