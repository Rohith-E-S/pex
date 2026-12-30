//! Linux desktop integration used by Pex.

pub mod active_window;
pub mod capture;
pub mod inject;
pub mod mpris;
pub mod tray;

pub use active_window::{ActiveAppInfo, detect_active_app, is_terminal_app_id};
pub use capture::{CaptureSource, CapturedText, capture_selected_text};
pub use inject::{
    DEFAULT_OFFER_SETTLE_MS, DEFAULT_RESTORE_SETTLE_MS, DEFAULT_SUBMIT_SETTLE_MS, InjectMethod,
    InjectOptions, InjectOutcome, InjectPreference, InjectionToolStatus, MAX_SETTLE_MS,
    PasteShortcut, available_injection_tools, inject_text, is_electron_like_app,
    prepare_injection_text,
};
