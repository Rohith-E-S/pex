//! Universal cross-app text injection for dictation into TUIs and GUIs.

use std::fmt;
use std::io;
use std::path::PathBuf;
use std::time::Duration;

use pex_core::{PexError, Result};
use tokio::time::sleep;

use crate::active_window::{ActiveAppInfo, detect_active_app};
use crate::capture::{
    ClipboardRead, ClipboardSnapshot, command_exists, command_succeeds, is_wayland,
    read_wayland_clipboard, read_x11_clipboard, write_wayland_clipboard, write_x11_clipboard,
};

/// Default delay (ms) between updating the clipboard and firing the paste chord
/// so the compositor publishes the new selection offer first.
pub const DEFAULT_OFFER_SETTLE_MS: u64 = 30;
/// Default delay (ms) after pasting before restoring the previous clipboard
/// snapshot so slower GUI/Electron apps finish reading the selection.
pub const DEFAULT_RESTORE_SETTLE_MS: u64 = 150;
/// Default delay (ms) before sending `Return` when auto-submit is enabled.
pub const DEFAULT_SUBMIT_SETTLE_MS: u64 = 60;
/// Upper bound (ms) for configurable injection settle timings.
pub const MAX_SETTLE_MS: u64 = 5_000;

const ELECTRON_MIN_OFFER_SETTLE_MS: u64 = 50;
const ELECTRON_MIN_RESTORE_SETTLE_MS: u64 = 220;

const ELECTRON_APP_NAMES: &[&str] = &[
    "t3code",
    "t3-code",
    "antigravity",
    "code",
    "code-oss",
    "vscodium",
    "cursor",
    "windsurf",
    "slack",
    "discord",
    "obsidian",
    "chromium",
    "google-chrome",
    "brave",
    "electron",
];

/// Returns `true` when `app` matches a known Electron/Chromium application ID
/// (case-insensitive, matching exact IDs or the final reverse-DNS component).
pub fn is_electron_like_app(app: Option<&ActiveAppInfo>) -> bool {
    let Some(app) = app else {
        return false;
    };
    let id = app.app_id.to_ascii_lowercase();
    if ELECTRON_APP_NAMES.contains(&id.as_str()) {
        return true;
    }
    if let Some((_, last_component)) = id.rsplit_once('.') {
        return ELECTRON_APP_NAMES.contains(&last_component);
    }
    false
}

fn effective_settle_ms(opts: &InjectOptions, app: Option<&ActiveAppInfo>) -> (u64, u64, u64) {
    let mut offer = opts.offer_settle_ms.min(MAX_SETTLE_MS);
    let mut restore = opts.restore_settle_ms.min(MAX_SETTLE_MS);
    let submit = opts.submit_settle_ms.min(MAX_SETTLE_MS);
    if is_electron_like_app(app) {
        if offer == DEFAULT_OFFER_SETTLE_MS {
            offer = offer.max(ELECTRON_MIN_OFFER_SETTLE_MS);
        }
        if restore == DEFAULT_RESTORE_SETTLE_MS {
            restore = restore.max(ELECTRON_MIN_RESTORE_SETTLE_MS);
        }
    }
    (offer, restore, submit)
}

async fn settle_ms(ms: u64) {
    if ms > 0 {
        sleep(Duration::from_millis(ms)).await;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InjectPreference {
    #[default]
    Auto,
    Wtype,
    Clipboard,
    Ydotool,
    Xdotool,
    ClipboardOnly,
}

impl InjectPreference {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Wtype => "wtype",
            Self::Clipboard => "clipboard",
            Self::Ydotool => "ydotool",
            Self::Xdotool => "xdotool",
            Self::ClipboardOnly => "clipboard_only",
        }
    }
}

impl fmt::Display for InjectPreference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InjectMethod {
    Wtype,
    ClipboardWtype,
    ClipboardYdotool,
    ClipboardXdotool,
    Ydotool,
    Xdotool,
    ClipboardOnly,
}

impl InjectMethod {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Wtype => "wtype",
            Self::ClipboardWtype => "clipboard_wtype",
            Self::ClipboardYdotool => "clipboard_ydotool",
            Self::ClipboardXdotool => "clipboard_xdotool",
            Self::Ydotool => "ydotool",
            Self::Xdotool => "xdotool",
            Self::ClipboardOnly => "clipboard_only",
        }
    }
}

impl fmt::Display for InjectMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PasteShortcut {
    CtrlV,
    CtrlShiftV,
    ShiftInsert,
}

impl PasteShortcut {
    pub fn for_app(app: Option<&ActiveAppInfo>) -> Self {
        if app.is_some_and(|a| a.is_terminal) {
            Self::CtrlShiftV
        } else {
            Self::CtrlV
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::CtrlV => "ctrl+v",
            Self::CtrlShiftV => "ctrl+shift+v",
            Self::ShiftInsert => "shift+insert",
        }
    }
}

impl fmt::Display for PasteShortcut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InjectOptions {
    pub preference: InjectPreference,
    pub shortcut: Option<PasteShortcut>,
    pub submit: bool,
    pub trailing_space: bool,
    pub restore_clipboard: bool,
    pub offer_settle_ms: u64,
    pub restore_settle_ms: u64,
    pub submit_settle_ms: u64,
}

impl Default for InjectOptions {
    fn default() -> Self {
        Self {
            preference: InjectPreference::Auto,
            shortcut: None,
            submit: false,
            trailing_space: true,
            restore_clipboard: true,
            offer_settle_ms: DEFAULT_OFFER_SETTLE_MS,
            restore_settle_ms: DEFAULT_RESTORE_SETTLE_MS,
            submit_settle_ms: DEFAULT_SUBMIT_SETTLE_MS,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InjectOutcome {
    pub method: InjectMethod,
    pub target_app: Option<ActiveAppInfo>,
    pub submitted: bool,
    pub fallback_clipboard_only: bool,
    pub note: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InjectionToolStatus {
    pub wl_copy: bool,
    pub wl_paste: bool,
    pub wtype: bool,
    pub ydotool: bool,
    pub ydotoold_running: bool,
    pub xdotool: bool,
    pub xclip: bool,
    pub xsel: bool,
}

impl InjectionToolStatus {
    fn has_x11_clipboard(&self) -> bool {
        self.xclip || self.xsel
    }
}

fn is_unix_socket(path: &std::path::Path) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        meta.file_type().is_socket()
    }
    #[cfg(not(unix))]
    {
        meta.file_type().is_file()
    }
}

fn ydotoold_socket_running() -> bool {
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(3);
    if let Some(explicit) = std::env::var_os("YDOTOOL_SOCKET")
        && !explicit.is_empty()
    {
        candidates.push(PathBuf::from(explicit));
    }
    if let Some(runtime_dir) = std::env::var_os("XDG_RUNTIME_DIR")
        && !runtime_dir.is_empty()
    {
        candidates.push(PathBuf::from(runtime_dir).join(".ydotool_socket"));
    }
    candidates.push(PathBuf::from("/tmp/.ydotool_socket"));
    candidates.iter().any(|path| is_unix_socket(path))
}

/// Probe which clipboard and synthetic-input binaries (and `ydotoold`) exist.
pub fn available_injection_tools() -> InjectionToolStatus {
    InjectionToolStatus {
        wl_copy: command_exists("wl-copy"),
        wl_paste: command_exists("wl-paste"),
        wtype: command_exists("wtype"),
        ydotool: command_exists("ydotool"),
        ydotoold_running: ydotoold_socket_running(),
        xdotool: command_exists("xdotool"),
        xclip: command_exists("xclip"),
        xsel: command_exists("xsel"),
    }
}

/// Trim trailing CR/LF characters and optionally append a single space when
/// `text` is non-empty and does not already end in whitespace.
pub fn prepare_injection_text(text: &str, trailing_space: bool) -> String {
    let trimmed = text.trim_end_matches(['\r', '\n']);
    let mut out = trimmed.to_owned();
    if trailing_space && !out.is_empty() && !out.ends_with(char::is_whitespace) {
        out.push(' ');
    }
    out
}

fn wtype_paste_args(shortcut: PasteShortcut) -> &'static [&'static str] {
    match shortcut {
        PasteShortcut::CtrlV => &["-M", "ctrl", "-k", "v", "-m", "ctrl"],
        PasteShortcut::CtrlShiftV => &[
            "-M", "ctrl", "-M", "shift", "-k", "v", "-m", "shift", "-m", "ctrl",
        ],
        PasteShortcut::ShiftInsert => &["-M", "shift", "-k", "Insert", "-m", "shift"],
    }
}

fn wtype_type_args(text: &str) -> [&str; 2] {
    ["--", text]
}

fn wtype_return_args() -> &'static [&'static str] {
    &["-k", "Return"]
}

// Linux evdev keycodes: KEY_LEFTCTRL=29, KEY_LEFTSHIFT=42, KEY_V=47, KEY_INSERT=110, KEY_ENTER=28.
fn ydotool_paste_args(shortcut: PasteShortcut) -> &'static [&'static str] {
    match shortcut {
        PasteShortcut::CtrlV => &["key", "29:1", "47:1", "47:0", "29:0"],
        PasteShortcut::CtrlShiftV => &["key", "29:1", "42:1", "47:1", "47:0", "42:0", "29:0"],
        PasteShortcut::ShiftInsert => &["key", "42:1", "110:1", "110:0", "42:0"],
    }
}

fn ydotool_type_args(text: &str) -> [&str; 3] {
    ["type", "--", text]
}

fn ydotool_return_args() -> &'static [&'static str] {
    &["key", "28:1", "28:0"]
}

fn xdotool_paste_args(shortcut: PasteShortcut) -> &'static [&'static str] {
    match shortcut {
        PasteShortcut::CtrlV => &["key", "--clearmodifiers", "ctrl+v"],
        PasteShortcut::CtrlShiftV => &["key", "--clearmodifiers", "ctrl+shift+v"],
        PasteShortcut::ShiftInsert => &["key", "--clearmodifiers", "shift+Insert"],
    }
}

fn xdotool_type_args(text: &str) -> [&str; 4] {
    ["type", "--clearmodifiers", "--", text]
}

fn xdotool_return_args() -> &'static [&'static str] {
    &["key", "--clearmodifiers", "Return"]
}

fn text_snapshot(text: &str) -> ClipboardSnapshot {
    ClipboardSnapshot {
        bytes: text.as_bytes().to_vec(),
        mime: Some("text/plain;charset=utf-8".to_owned()),
    }
}

fn io_err(kind: io::ErrorKind, message: impl Into<String>) -> PexError {
    PexError::Io(io::Error::new(kind, message.into()))
}

#[derive(Clone, Copy)]
enum ClipboardBackend {
    Wayland,
    X11,
}

impl ClipboardBackend {
    async fn read(self) -> ClipboardRead {
        match self {
            Self::Wayland => read_wayland_clipboard().await,
            Self::X11 => read_x11_clipboard().await,
        }
    }

    async fn write(self, snapshot: &ClipboardSnapshot) -> bool {
        match self {
            Self::Wayland => write_wayland_clipboard(snapshot).await,
            Self::X11 => write_x11_clipboard(snapshot).await,
        }
    }
}

#[derive(Clone, Copy)]
enum KeyInjector {
    Wtype,
    Ydotool,
    Xdotool,
}

impl KeyInjector {
    async fn send_paste(self, shortcut: PasteShortcut) -> bool {
        match self {
            Self::Wtype => command_succeeds("wtype", wtype_paste_args(shortcut)).await,
            Self::Ydotool => command_succeeds("ydotool", ydotool_paste_args(shortcut)).await,
            Self::Xdotool => command_succeeds("xdotool", xdotool_paste_args(shortcut)).await,
        }
    }

    async fn send_text(self, text: &str) -> bool {
        match self {
            Self::Wtype => {
                let args = wtype_type_args(text);
                command_succeeds("wtype", &args).await
            }
            Self::Ydotool => {
                let args = ydotool_type_args(text);
                command_succeeds("ydotool", &args).await
            }
            Self::Xdotool => {
                let args = xdotool_type_args(text);
                command_succeeds("xdotool", &args).await
            }
        }
    }

    async fn send_return(self) -> bool {
        match self {
            Self::Wtype => command_succeeds("wtype", wtype_return_args()).await,
            Self::Ydotool => command_succeeds("ydotool", ydotool_return_args()).await,
            Self::Xdotool => command_succeeds("xdotool", xdotool_return_args()).await,
        }
    }

    fn clipboard_method(self) -> InjectMethod {
        match self {
            Self::Wtype => InjectMethod::ClipboardWtype,
            Self::Ydotool => InjectMethod::ClipboardYdotool,
            Self::Xdotool => InjectMethod::ClipboardXdotool,
        }
    }

    fn direct_method(self) -> InjectMethod {
        match self {
            Self::Wtype => InjectMethod::Wtype,
            Self::Ydotool => InjectMethod::Ydotool,
            Self::Xdotool => InjectMethod::Xdotool,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Wtype => "wtype",
            Self::Ydotool => "ydotool",
            Self::Xdotool => "xdotool",
        }
    }
}

async fn backup_clipboard(
    backend: ClipboardBackend,
    restore: bool,
) -> (Option<ClipboardSnapshot>, Option<String>) {
    if !restore {
        return (None, None);
    }
    match backend.read().await {
        ClipboardRead::Data(snap) => (Some(snap), None),
        ClipboardRead::Empty => (
            Some(ClipboardSnapshot {
                bytes: Vec::new(),
                mime: None,
            }),
            None,
        ),
        ClipboardRead::Unavailable => (
            None,
            Some("previous clipboard could not be backed up and was not restored".into()),
        ),
    }
}

async fn try_clipboard_paste(
    text: &str,
    backend: ClipboardBackend,
    injectors: &[KeyInjector],
    shortcut: PasteShortcut,
    opts: &InjectOptions,
    target_app: &Option<ActiveAppInfo>,
) -> Option<InjectOutcome> {
    let (offer_ms, restore_ms, submit_ms) = effective_settle_ms(opts, target_app.as_ref());
    let (backup, mut note) = backup_clipboard(backend, opts.restore_clipboard).await;
    if !backend.write(&text_snapshot(text)).await {
        return None;
    }
    settle_ms(offer_ms).await;

    for &injector in injectors {
        if injector.send_paste(shortcut).await {
            settle_ms(restore_ms).await;
            if let Some(orig) = backup
                && !backend.write(&orig).await
            {
                let msg = "failed to restore previous clipboard contents";
                note = Some(match note {
                    Some(prev) => format!("{prev}; {msg}"),
                    None => msg.to_owned(),
                });
            }
            let submitted = if opts.submit {
                settle_ms(submit_ms).await;
                injector.send_return().await
            } else {
                false
            };
            return Some(InjectOutcome {
                method: injector.clipboard_method(),
                target_app: target_app.clone(),
                submitted,
                fallback_clipboard_only: false,
                note,
            });
        }
    }

    // Leave dictated text on the clipboard so the user can paste manually.
    let note = if injectors.is_empty() {
        "no key injector available; text left on clipboard".to_owned()
    } else {
        let injector_names = injectors
            .iter()
            .map(|i| i.name())
            .collect::<Vec<_>>()
            .join("/");
        format!("paste chord via {injector_names} failed; text left on clipboard")
    };
    Some(InjectOutcome {
        method: InjectMethod::ClipboardOnly,
        target_app: target_app.clone(),
        submitted: false,
        fallback_clipboard_only: true,
        note: Some(note),
    })
}

async fn try_direct_type(
    text: &str,
    injector: KeyInjector,
    opts: &InjectOptions,
    target_app: &Option<ActiveAppInfo>,
) -> Option<InjectOutcome> {
    if !injector.send_text(text).await {
        return None;
    }
    let (_, _, submit_ms) = effective_settle_ms(opts, target_app.as_ref());
    let submitted = if opts.submit {
        settle_ms(submit_ms).await;
        injector.send_return().await
    } else {
        false
    };
    Some(InjectOutcome {
        method: injector.direct_method(),
        target_app: target_app.clone(),
        submitted,
        fallback_clipboard_only: false,
        note: None,
    })
}

async fn clipboard_only(
    text: &str,
    backend: ClipboardBackend,
    fallback: bool,
    note: Option<String>,
    target_app: Option<ActiveAppInfo>,
) -> Result<InjectOutcome> {
    if !backend.write(&text_snapshot(text)).await {
        return Err(io_err(
            io::ErrorKind::NotFound,
            "failed to write text to clipboard",
        ));
    }
    Ok(InjectOutcome {
        method: InjectMethod::ClipboardOnly,
        target_app,
        submitted: false,
        fallback_clipboard_only: fallback,
        note,
    })
}

/// Inject `text` into the currently focused desktop window (TUI or GUI).
pub async fn inject_text(text: &str, opts: &InjectOptions) -> Result<InjectOutcome> {
    let prepared = prepare_injection_text(text, opts.trailing_space);
    let target_app = detect_active_app().await;
    if prepared.is_empty() {
        return Ok(InjectOutcome {
            method: InjectMethod::ClipboardOnly,
            target_app,
            submitted: false,
            fallback_clipboard_only: false,
            note: Some("nothing to inject".into()),
        });
    }

    let shortcut = opts
        .shortcut
        .unwrap_or_else(|| PasteShortcut::for_app(target_app.as_ref()));
    let tools = available_injection_tools();
    let wayland = is_wayland();

    match opts.preference {
        InjectPreference::ClipboardOnly => {
            let backend = if wayland {
                ClipboardBackend::Wayland
            } else {
                ClipboardBackend::X11
            };
            clipboard_only(&prepared, backend, false, None, target_app).await
        }
        InjectPreference::Wtype => {
            if !tools.wtype {
                return Err(io_err(
                    io::ErrorKind::NotFound,
                    "wtype is not installed on PATH",
                ));
            }
            try_direct_type(&prepared, KeyInjector::Wtype, opts, &target_app)
                .await
                .ok_or_else(|| io_err(io::ErrorKind::Other, "wtype text injection failed"))
        }
        InjectPreference::Clipboard => {
            if wayland {
                let mut injectors = Vec::new();
                if tools.wtype {
                    injectors.push(KeyInjector::Wtype);
                }
                if tools.ydotool && tools.ydotoold_running {
                    injectors.push(KeyInjector::Ydotool);
                }
                if tools.wl_copy
                    && let Some(outcome) = try_clipboard_paste(
                        &prepared,
                        ClipboardBackend::Wayland,
                        &injectors,
                        shortcut,
                        opts,
                        &target_app,
                    )
                    .await
                {
                    return Ok(outcome);
                }
                Err(io_err(
                    io::ErrorKind::NotFound,
                    "no Wayland clipboard helper (wl-copy) available for clipboard injection",
                ))
            } else {
                let injectors = if tools.xdotool {
                    vec![KeyInjector::Xdotool]
                } else {
                    Vec::new()
                };
                if tools.has_x11_clipboard()
                    && let Some(outcome) = try_clipboard_paste(
                        &prepared,
                        ClipboardBackend::X11,
                        &injectors,
                        shortcut,
                        opts,
                        &target_app,
                    )
                    .await
                {
                    return Ok(outcome);
                }
                Err(io_err(
                    io::ErrorKind::NotFound,
                    "no X11 clipboard helper (xclip/xsel) available for clipboard injection",
                ))
            }
        }
        InjectPreference::Ydotool => {
            if tools.ydotool && tools.ydotoold_running {
                if wayland
                    && tools.wl_copy
                    && let Some(outcome) = try_clipboard_paste(
                        &prepared,
                        ClipboardBackend::Wayland,
                        &[KeyInjector::Ydotool],
                        shortcut,
                        opts,
                        &target_app,
                    )
                    .await
                {
                    return Ok(outcome);
                }
                if let Some(outcome) =
                    try_direct_type(&prepared, KeyInjector::Ydotool, opts, &target_app).await
                {
                    return Ok(outcome);
                }
            }
            if wayland && tools.wl_copy {
                let note = if !tools.ydotool {
                    "ydotool not installed; text copied to clipboard"
                } else {
                    "ydotoold daemon socket not running; text copied to clipboard"
                };
                return clipboard_only(
                    &prepared,
                    ClipboardBackend::Wayland,
                    true,
                    Some(note.into()),
                    target_app,
                )
                .await;
            }
            Err(io_err(
                io::ErrorKind::NotFound,
                "ydotool is unavailable (check installation and ydotoold socket)",
            ))
        }
        InjectPreference::Xdotool => {
            if tools.xdotool
                && tools.has_x11_clipboard()
                && let Some(outcome) = try_clipboard_paste(
                    &prepared,
                    ClipboardBackend::X11,
                    &[KeyInjector::Xdotool],
                    shortcut,
                    opts,
                    &target_app,
                )
                .await
            {
                return Ok(outcome);
            }
            if tools.xdotool
                && let Some(outcome) =
                    try_direct_type(&prepared, KeyInjector::Xdotool, opts, &target_app).await
            {
                return Ok(outcome);
            }
            if tools.has_x11_clipboard() {
                return clipboard_only(
                    &prepared,
                    ClipboardBackend::X11,
                    true,
                    Some("xdotool unavailable; text copied to clipboard".into()),
                    target_app,
                )
                .await;
            }
            Err(io_err(
                io::ErrorKind::NotFound,
                "xdotool and X11 clipboard helpers (xclip/xsel) are unavailable",
            ))
        }
        InjectPreference::Auto => {
            if wayland {
                let mut injectors = Vec::new();
                if tools.wtype {
                    injectors.push(KeyInjector::Wtype);
                }
                if tools.ydotool && tools.ydotoold_running {
                    injectors.push(KeyInjector::Ydotool);
                }
                if tools.wl_copy
                    && !injectors.is_empty()
                    && let Some(outcome) = try_clipboard_paste(
                        &prepared,
                        ClipboardBackend::Wayland,
                        &injectors,
                        shortcut,
                        opts,
                        &target_app,
                    )
                    .await
                {
                    return Ok(outcome);
                }
                if tools.wtype
                    && let Some(outcome) =
                        try_direct_type(&prepared, KeyInjector::Wtype, opts, &target_app).await
                {
                    return Ok(outcome);
                }
                if tools.ydotool
                    && tools.ydotoold_running
                    && let Some(outcome) =
                        try_direct_type(&prepared, KeyInjector::Ydotool, opts, &target_app).await
                {
                    return Ok(outcome);
                }
                if tools.wl_copy {
                    return clipboard_only(
                        &prepared,
                        ClipboardBackend::Wayland,
                        true,
                        Some("no Wayland key injector (wtype/ydotool) available; text copied to clipboard".into()),
                        target_app,
                    )
                    .await;
                }
                Err(io_err(
                    io::ErrorKind::NotFound,
                    "no Wayland text injection tool found (expected wl-copy, wtype, or ydotool with ydotoold)",
                ))
            } else {
                if tools.has_x11_clipboard()
                    && tools.xdotool
                    && let Some(outcome) = try_clipboard_paste(
                        &prepared,
                        ClipboardBackend::X11,
                        &[KeyInjector::Xdotool],
                        shortcut,
                        opts,
                        &target_app,
                    )
                    .await
                {
                    return Ok(outcome);
                }
                if tools.xdotool
                    && let Some(outcome) =
                        try_direct_type(&prepared, KeyInjector::Xdotool, opts, &target_app).await
                {
                    return Ok(outcome);
                }
                if tools.has_x11_clipboard() {
                    return clipboard_only(
                        &prepared,
                        ClipboardBackend::X11,
                        true,
                        Some("xdotool unavailable; text copied to clipboard".into()),
                        target_app,
                    )
                    .await;
                }
                Err(io_err(
                    io::ErrorKind::NotFound,
                    "no X11 text injection tool found (expected xdotool and xclip/xsel)",
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app(app_id: &str) -> ActiveAppInfo {
        ActiveAppInfo {
            app_id: app_id.to_owned(),
            title: String::new(),
            is_terminal: crate::active_window::is_terminal_app_id(app_id),
        }
    }

    #[test]
    fn prepares_injection_text_consistently() {
        assert_eq!(
            prepare_injection_text("hello world\r\n", true),
            "hello world "
        );
        assert_eq!(
            prepare_injection_text("hello world\n", false),
            "hello world"
        );
        assert_eq!(
            prepare_injection_text("already spaced ", true),
            "already spaced "
        );
        assert_eq!(
            prepare_injection_text("line1\nline2\n", true),
            "line1\nline2 "
        );
        assert_eq!(prepare_injection_text("\r\n", true), "");
        assert_eq!(prepare_injection_text("", false), "");
    }

    #[test]
    fn selects_paste_shortcut_for_terminals_and_guis() {
        for term in [
            "kitty",
            "com.mitchellh.ghostty",
            "foot",
            "Alacritty",
            "org.wezfurlong.wezterm",
        ] {
            let info = app(term);
            assert!(info.is_terminal, "{term}");
            assert_eq!(
                PasteShortcut::for_app(Some(&info)),
                PasteShortcut::CtrlShiftV,
                "{term}"
            );
        }
        for gui in ["t3-code", "antigravity", "firefox", "chromium"] {
            let info = app(gui);
            assert!(!info.is_terminal, "{gui}");
            assert_eq!(
                PasteShortcut::for_app(Some(&info)),
                PasteShortcut::CtrlV,
                "{gui}"
            );
        }
        assert_eq!(PasteShortcut::for_app(None), PasteShortcut::CtrlV);
    }

    #[test]
    fn builds_safe_paste_and_direct_type_args() {
        assert_eq!(
            wtype_paste_args(PasteShortcut::CtrlV),
            &["-M", "ctrl", "-k", "v", "-m", "ctrl"]
        );
        assert_eq!(
            wtype_paste_args(PasteShortcut::CtrlShiftV),
            &[
                "-M", "ctrl", "-M", "shift", "-k", "v", "-m", "shift", "-m", "ctrl"
            ]
        );
        assert_eq!(
            wtype_paste_args(PasteShortcut::ShiftInsert),
            &["-M", "shift", "-k", "Insert", "-m", "shift"]
        );
        assert_eq!(wtype_type_args("--flag"), ["--", "--flag"]);
        assert_eq!(wtype_return_args(), &["-k", "Return"]);

        assert_eq!(
            ydotool_paste_args(PasteShortcut::CtrlV),
            &["key", "29:1", "47:1", "47:0", "29:0"]
        );
        assert_eq!(
            ydotool_paste_args(PasteShortcut::CtrlShiftV),
            &["key", "29:1", "42:1", "47:1", "47:0", "42:0", "29:0"]
        );
        assert_eq!(
            ydotool_paste_args(PasteShortcut::ShiftInsert),
            &["key", "42:1", "110:1", "110:0", "42:0"]
        );
        assert_eq!(ydotool_type_args("-n"), ["type", "--", "-n"]);
        assert_eq!(ydotool_return_args(), &["key", "28:1", "28:0"]);

        assert_eq!(
            xdotool_paste_args(PasteShortcut::CtrlV),
            &["key", "--clearmodifiers", "ctrl+v"]
        );
        assert_eq!(
            xdotool_paste_args(PasteShortcut::CtrlShiftV),
            &["key", "--clearmodifiers", "ctrl+shift+v"]
        );
        assert_eq!(
            xdotool_paste_args(PasteShortcut::ShiftInsert),
            &["key", "--clearmodifiers", "shift+Insert"]
        );
        assert_eq!(
            xdotool_type_args("--eval"),
            ["type", "--clearmodifiers", "--", "--eval"]
        );
        assert_eq!(
            xdotool_return_args(),
            &["key", "--clearmodifiers", "Return"]
        );
    }

    #[test]
    fn preference_defaults_and_display_strings() {
        let opts = InjectOptions::default();
        assert_eq!(opts.preference, InjectPreference::Auto);
        assert_eq!(opts.shortcut, None);
        assert!(!opts.submit);
        assert!(opts.trailing_space);
        assert!(opts.restore_clipboard);
        assert_eq!(opts.offer_settle_ms, DEFAULT_OFFER_SETTLE_MS);
        assert_eq!(opts.restore_settle_ms, DEFAULT_RESTORE_SETTLE_MS);
        assert_eq!(opts.submit_settle_ms, DEFAULT_SUBMIT_SETTLE_MS);

        assert_eq!(InjectPreference::ClipboardOnly.as_str(), "clipboard_only");
        assert_eq!(InjectMethod::ClipboardWtype.as_str(), "clipboard_wtype");
        assert_eq!(PasteShortcut::ShiftInsert.as_str(), "shift+insert");
    }

    #[test]
    fn recognizes_electron_like_apps_case_insensitively() {
        for id in [
            "t3code",
            "t3-code",
            "antigravity",
            "code",
            "code-oss",
            "vscodium",
            "cursor",
            "windsurf",
            "slack",
            "discord",
            "obsidian",
            "chromium",
            "google-chrome",
            "brave",
            "electron",
            "org.chromium.Chromium",
            "com.visualstudio.Code",
            "md.obsidian.Obsidian",
        ] {
            let info = app(id);
            assert!(is_electron_like_app(Some(&info)), "{id}");
            assert!(
                is_electron_like_app(Some(&app(&id.to_uppercase()))),
                "{id} uppercase"
            );
        }
        for other in ["kitty", "foot", "firefox", "org.mozilla.firefox"] {
            let info = app(other);
            assert!(!is_electron_like_app(Some(&info)), "{other}");
        }
        assert!(!is_electron_like_app(None));
    }

    #[test]
    fn computes_effective_settle_timings_with_electron_floors_and_clamps() {
        let defaults = InjectOptions::default();
        assert_eq!(
            effective_settle_ms(&defaults, None),
            (
                DEFAULT_OFFER_SETTLE_MS,
                DEFAULT_RESTORE_SETTLE_MS,
                DEFAULT_SUBMIT_SETTLE_MS,
            )
        );
        let firefox = app("firefox");
        assert_eq!(
            effective_settle_ms(&defaults, Some(&firefox)),
            (
                DEFAULT_OFFER_SETTLE_MS,
                DEFAULT_RESTORE_SETTLE_MS,
                DEFAULT_SUBMIT_SETTLE_MS,
            )
        );

        let t3 = app("t3-code");
        assert_eq!(effective_settle_ms(&defaults, Some(&t3)), (50, 220, 60));
        let antigravity = app("antigravity");
        assert_eq!(
            effective_settle_ms(&defaults, Some(&antigravity)),
            (50, 220, 60)
        );

        // Explicit custom overrides win even below Electron default floors.
        let custom_low = InjectOptions {
            offer_settle_ms: 20,
            restore_settle_ms: 100,
            submit_settle_ms: 40,
            ..InjectOptions::default()
        };
        assert_eq!(effective_settle_ms(&custom_low, Some(&t3)), (20, 100, 40));

        // Explicit zero is respected.
        let zero = InjectOptions {
            offer_settle_ms: 0,
            restore_settle_ms: 0,
            submit_settle_ms: 0,
            ..InjectOptions::default()
        };
        assert_eq!(effective_settle_ms(&zero, Some(&t3)), (0, 0, 0));

        // Explicit values above floor are preserved, and huge values clamp.
        let custom_high = InjectOptions {
            offer_settle_ms: 80,
            restore_settle_ms: 400,
            submit_settle_ms: 9_999,
            ..InjectOptions::default()
        };
        assert_eq!(
            effective_settle_ms(&custom_high, Some(&t3)),
            (80, 400, MAX_SETTLE_MS)
        );
        let clamped_all = InjectOptions {
            offer_settle_ms: MAX_SETTLE_MS + 1,
            restore_settle_ms: MAX_SETTLE_MS + 100,
            submit_settle_ms: u64::MAX,
            ..InjectOptions::default()
        };
        assert_eq!(
            effective_settle_ms(&clamped_all, None),
            (MAX_SETTLE_MS, MAX_SETTLE_MS, MAX_SETTLE_MS)
        );
    }

    #[tokio::test]
    async fn empty_text_is_a_noop_without_fallback_flag() {
        let outcome = inject_text("\r\n", &InjectOptions::default())
            .await
            .unwrap();
        assert_eq!(outcome.method, InjectMethod::ClipboardOnly);
        assert!(!outcome.submitted);
        assert!(!outcome.fallback_clipboard_only);
        assert_eq!(outcome.note.as_deref(), Some("nothing to inject"));
    }
}
