use std::collections::{HashSet, VecDeque};
use std::process::Stdio;

use pex_core::Result;
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::Command,
    time::{Duration, Instant, sleep, timeout},
};
use zbus::{
    Connection,
    proxy::{Builder as ProxyBuilder, CacheProperties},
};

use crate::{ActiveAppInfo, active_window::detect_active_app};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureSource {
    AtSpi2,
    PrimarySelection,
    ClipboardFallback,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedText {
    pub text: String,
    pub source: CaptureSource,
    pub app: Option<ActiveAppInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ClipboardSnapshot {
    pub(crate) bytes: Vec<u8>,
    pub(crate) mime: Option<String>,
}

const COMMAND_TIMEOUT: Duration = Duration::from_secs(3);
const ATSPI_TIMEOUT: Duration = Duration::from_secs(3);
/// Cap on selection/clipboard payloads read into memory.
const MAX_CAPTURE_BYTES: usize = 4 * 1024 * 1024;
/// Budget for the AT-SPI tree walk (browser AX trees can reach 10^5 nodes).
const ATSPI_MAX_NODES: usize = 5_000;
const ATSPI_MAX_DEPTH: usize = 32;
/// AT-SPI2 state bit indices in the first u32 of the GetState() bitfield.
const ATSPI_STATE_ACTIVE_BIT: u32 = 1;
const ATSPI_STATE_FOCUSED_BIT: u32 = 12;

pub(crate) fn is_wayland() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
        || std::env::var("XDG_SESSION_TYPE")
            .map(|v| v.eq_ignore_ascii_case("wayland"))
            .unwrap_or(false)
}

/// Returns `true` if `program` resolves to an executable regular file on `PATH`
/// (or directly when `program` contains a path separator).
pub(crate) fn command_exists(program: &str) -> bool {
    use std::path::Path;
    let candidate = Path::new(program);
    if candidate.components().count() > 1 {
        return is_executable_file(candidate);
    }
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_var).any(|dir| is_executable_file(&dir.join(program)))
}

fn is_executable_file(path: &std::path::Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (meta.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn has_atspi_state(states: &[u32], bit: u32) -> bool {
    let word = (bit / 32) as usize;
    let shift = bit % 32;
    states
        .get(word)
        .is_some_and(|flags| (flags & (1u32 << shift)) != 0)
}

async fn read_stream_capped<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = reader.read(&mut chunk).await.ok()?;
        if n == 0 {
            return Some(buf);
        }
        if buf.len().saturating_add(n) > max_bytes {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

async fn command_output_bytes(program: &str, args: &[&str]) -> Option<Vec<u8>> {
    let mut command = Command::new(program);
    // kill_on_drop: dropping the timed-out future must kill the child,
    // not orphan a hung helper (tokio defaults kill_on_drop to false).
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let mut child = command.spawn().ok()?;
    let stdout = child.stdout.take()?;
    let read_fut = read_stream_capped(stdout, MAX_CAPTURE_BYTES);
    let bytes = timeout(COMMAND_TIMEOUT, read_fut).await.ok()??;
    let status = timeout(COMMAND_TIMEOUT, child.wait()).await.ok()?.ok()?;
    if !status.success() {
        return None;
    }
    Some(bytes)
}

async fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let bytes = command_output_bytes(program, args).await?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

pub(crate) async fn command_succeeds(program: &str, args: &[&str]) -> bool {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    matches!(
        timeout(COMMAND_TIMEOUT, command.status()).await,
        Ok(Ok(status)) if status.success()
    )
}

async fn primary_selection() -> Option<String> {
    if is_wayland() {
        command_output("wl-paste", &["--primary", "--no-newline"]).await
    } else if std::env::var_os("DISPLAY").is_some() {
        if let Some(text) = command_output("xclip", &["-o", "-selection", "primary"]).await {
            Some(text)
        } else {
            command_output("xsel", &["-op"]).await
        }
    } else {
        None
    }
}

fn pick_preferred_mime(listing: &str) -> Option<String> {
    let types: Vec<&str> = listing
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('-'))
        .collect();
    if types.is_empty() {
        return None;
    }
    for preferred in [
        "text/plain;charset=utf-8",
        "text/plain",
        "UTF8_STRING",
        "STRING",
        "image/png",
        "image/jpeg",
    ] {
        if let Some(found) = types.iter().find(|t| t.eq_ignore_ascii_case(preferred)) {
            return Some((*found).to_owned());
        }
    }
    Some(types[0].to_owned())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ClipboardRead {
    Data(ClipboardSnapshot),
    Empty,
    Unavailable,
}

async fn command_output_bytes_checked(program: &str, args: &[&str]) -> ClipboardRead {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let Ok(mut child) = command.spawn() else {
        return ClipboardRead::Unavailable;
    };
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        return ClipboardRead::Unavailable;
    };
    let stdout_fut = read_stream_capped(stdout, MAX_CAPTURE_BYTES);
    let stderr_fut = read_stream_capped(stderr, 4096);
    let Ok((stdout_res, stderr_res)) = timeout(COMMAND_TIMEOUT, async {
        tokio::join!(stdout_fut, stderr_fut)
    })
    .await
    else {
        return ClipboardRead::Unavailable;
    };
    let Some(bytes) = stdout_res else {
        return ClipboardRead::Unavailable;
    };
    let Ok(Ok(status)) = timeout(COMMAND_TIMEOUT, child.wait()).await else {
        return ClipboardRead::Unavailable;
    };
    if status.success() {
        return ClipboardRead::Data(ClipboardSnapshot { bytes, mime: None });
    }
    let err_text = stderr_res
        .map(|b| String::from_utf8_lossy(&b).to_ascii_lowercase())
        .unwrap_or_default();
    if err_text.contains("nothing is copied")
        || err_text.contains("target string not available")
        || err_text.contains("no selection")
        || err_text.contains("not available")
    {
        ClipboardRead::Empty
    } else {
        ClipboardRead::Unavailable
    }
}

pub(crate) async fn read_wayland_clipboard() -> ClipboardRead {
    let mime = command_output("wl-paste", &["--list-types"])
        .await
        .and_then(|list| pick_preferred_mime(&list));
    if let Some(ref m) = mime {
        match command_output_bytes_checked("wl-paste", &["--type", m.as_str()]).await {
            ClipboardRead::Data(mut snap) => {
                snap.mime = Some(m.clone());
                ClipboardRead::Data(snap)
            }
            other => other,
        }
    } else {
        command_output_bytes_checked("wl-paste", &[]).await
    }
}

pub(crate) async fn read_x11_clipboard() -> ClipboardRead {
    if std::env::var_os("DISPLAY").is_none() {
        return ClipboardRead::Unavailable;
    }
    match command_output_bytes_checked("xclip", &["-o", "-selection", "clipboard"]).await {
        ClipboardRead::Unavailable => command_output_bytes_checked("xsel", &["-ob"]).await,
        other => other,
    }
}

/// Exact clipboard snapshot (bytes + MIME type when available) so the fallback
/// restores trailing newlines and non-UTF-8 payloads without mangling them.
pub(crate) async fn clipboard_read_snapshot() -> ClipboardRead {
    if is_wayland() {
        read_wayland_clipboard().await
    } else {
        read_x11_clipboard().await
    }
}

async fn write_to_clipboard_cmd(program: &str, args: &[&str], bytes: &[u8]) -> bool {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(_) => return false,
    };
    let Some(mut stdin) = child.stdin.take() else {
        return false;
    };
    let written = timeout(COMMAND_TIMEOUT, stdin.write_all(bytes)).await;
    if !matches!(written, Ok(Ok(()))) {
        return false;
    }
    drop(stdin);
    matches!(
        timeout(COMMAND_TIMEOUT, child.wait()).await,
        Ok(Ok(status)) if status.success()
    )
}

pub(crate) async fn write_wayland_clipboard(snapshot: &ClipboardSnapshot) -> bool {
    if snapshot.bytes.is_empty() {
        return command_succeeds("wl-copy", &["--clear"]).await;
    }
    if let Some(ref mime) = snapshot.mime {
        write_to_clipboard_cmd("wl-copy", &["--type", mime.as_str()], &snapshot.bytes).await
    } else {
        write_to_clipboard_cmd("wl-copy", &[], &snapshot.bytes).await
    }
}

pub(crate) async fn write_x11_clipboard(snapshot: &ClipboardSnapshot) -> bool {
    if std::env::var_os("DISPLAY").is_none() {
        return false;
    }
    if write_to_clipboard_cmd("xclip", &["-selection", "clipboard", "-i"], &snapshot.bytes).await {
        return true;
    }
    write_to_clipboard_cmd("xsel", &["-ib"], &snapshot.bytes).await
}

pub(crate) async fn clipboard_write_snapshot(snapshot: &ClipboardSnapshot) -> bool {
    if is_wayland() {
        write_wayland_clipboard(snapshot).await
    } else {
        write_x11_clipboard(snapshot).await
    }
}

async fn send_copy_shortcut() -> bool {
    if is_wayland() {
        if command_succeeds("wtype", &["-M", "ctrl", "-k", "c", "-m", "ctrl"]).await {
            return true;
        }
        // GNOME/KDE Wayland compositors do not implement virtual-keyboard-v1
        // required by wtype; fall back to uinput-based helpers when installed.
        if command_succeeds("ydotool", &["key", "29:1", "46:1", "46:0", "29:0"]).await {
            return true;
        }
        let mut dotool = Command::new("dotool");
        dotool
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if let Ok(mut child) = dotool.spawn()
            && let Some(mut stdin) = child.stdin.take()
            && matches!(
                timeout(COMMAND_TIMEOUT, stdin.write_all(b"key ctrl+c\n")).await,
                Ok(Ok(()))
            )
        {
            drop(stdin);
            return matches!(
                timeout(COMMAND_TIMEOUT, child.wait()).await,
                Ok(Ok(status)) if status.success()
            );
        }
        false
    } else if std::env::var_os("DISPLAY").is_some() {
        command_succeeds("xdotool", &["key", "--clearmodifiers", "ctrl+c"]).await
    } else {
        false
    }
}

// AT-SPI2 state FOCUSED is bit 12 in the GetState() u32 bitfield; selected text
// is exposed by the Text interface on that accessible.
async fn atspi_selected_text() -> Option<String> {
    let session = Connection::session().await.ok()?;
    let registry = ProxyBuilder::<zbus::Proxy<'_>>::new(&session)
        .destination("org.a11y.Bus")
        .ok()?
        .path("/org/a11y/bus")
        .ok()?
        .interface("org.a11y.Bus")
        .ok()?
        .cache_properties(CacheProperties::No)
        .build()
        .await
        .ok()?;
    let address: String = registry.call("GetAddress", &()).await.ok()?;
    let a11y = zbus::connection::Builder::address(address.as_str())
        .ok()?
        .build()
        .await
        .ok()?;
    let root = (
        "org.a11y.atspi.Registry".to_owned(),
        "/org/a11y/atspi/accessible/root".to_owned(),
    );
    let mut seen = HashSet::from([root.clone()]);
    let mut queue = VecDeque::from([(root.0, root.1, 0usize)]);
    let mut visited = 0usize;
    while let Some((bus, path, depth)) = queue.pop_front() {
        visited += 1;
        if visited > ATSPI_MAX_NODES {
            break;
        }
        if depth > ATSPI_MAX_DEPTH {
            continue;
        }
        let Some(accessible) = ProxyBuilder::<zbus::Proxy<'_>>::new(&a11y)
            .destination(bus.as_str())
            .ok()
            .and_then(|b| b.path(path.as_str()).ok())
            .and_then(|b| b.interface("org.a11y.atspi.Accessible").ok())
            .map(|b| b.cache_properties(CacheProperties::No))
        else {
            continue;
        };
        let Ok(accessible) = accessible.build().await else {
            continue;
        };
        let states = accessible
            .call::<_, _, Vec<u32>>("GetState", &())
            .await
            .unwrap_or_default();
        if has_atspi_state(&states, ATSPI_STATE_FOCUSED_BIT)
            && let Ok(text_builder) = ProxyBuilder::<zbus::Proxy<'_>>::new(&a11y)
                .destination(bus.as_str())
                .and_then(|b| b.path(path.as_str()))
                .and_then(|b| b.interface("org.a11y.atspi.Text"))
            && let Ok(text) = text_builder
                .cache_properties(CacheProperties::No)
                .build()
                .await
            && let Ok(count) = text.call::<_, _, i32>("GetNSelections", &()).await
            && count > 0
            && let Ok((start, end)) = text.call::<_, _, (i32, i32)>("GetSelection", &0i32).await
            && start >= 0
            && end > start
            && let Ok(selected) = text.call::<_, _, String>("GetText", &(start, end)).await
            && !selected.trim().is_empty()
        {
            return Some(selected);
        }
        if let Ok(children) = accessible
            .call::<_, _, Vec<(String, zbus::zvariant::OwnedObjectPath)>>("GetChildren", &())
            .await
        {
            // Prioritize active windows (depth == 2 with ACTIVE state) so large
            // unfocused browser tabs don't exhaust ATSPI_MAX_NODES first.
            let active_parent = depth == 2 && has_atspi_state(&states, ATSPI_STATE_ACTIVE_BIT);
            if active_parent {
                for (child_bus, child) in children.into_iter().rev() {
                    let key = (child_bus, child.to_string());
                    if seen.insert(key.clone()) {
                        queue.push_front((key.0, key.1, depth + 1));
                    }
                }
            } else {
                for (child_bus, child) in children {
                    let key = (child_bus, child.to_string());
                    if seen.insert(key.clone()) {
                        queue.push_back((key.0, key.1, depth + 1));
                    }
                }
            }
        }
    }
    None
}

/// Capture selected text, preferring AT-SPI and the primary selection over clipboard emulation.
pub async fn capture_selected_text() -> Result<Option<CapturedText>> {
    let app = detect_active_app().await;
    let atspi = timeout(ATSPI_TIMEOUT, atspi_selected_text())
        .await
        .ok()
        .flatten();
    if let Some(text) = atspi.filter(|s| !s.trim().is_empty()) {
        return Ok(Some(CapturedText {
            text,
            source: CaptureSource::AtSpi2,
            app,
        }));
    }
    if let Some(text) = primary_selection().await.filter(|s| !s.trim().is_empty()) {
        return Ok(Some(CapturedText {
            text,
            source: CaptureSource::PrimarySelection,
            app,
        }));
    }

    // Ctrl+C in a terminal sends SIGINT to the foreground process. Focus
    // may have moved during the probing above, so re-detect immediately
    // before emulating the shortcut, and fail closed when the focused app
    // is unknown or is a terminal.
    let fresh_app = detect_active_app().await;
    let app = match &fresh_app {
        Some(app) if !app.is_terminal => fresh_app,
        _ => return Ok(None),
    };
    let original = match clipboard_read_snapshot().await {
        ClipboardRead::Data(snap) => snap,
        ClipboardRead::Empty => ClipboardSnapshot {
            bytes: Vec::new(),
            mime: None,
        },
        ClipboardRead::Unavailable => {
            // Cannot safely back up the current clipboard (read failed or exceeded
            // MAX_CAPTURE_BYTES), so refuse to clobber it with Ctrl+C.
            return Ok(None);
        }
    };
    if !send_copy_shortcut().await {
        return Ok(None);
    }
    // Poll briefly for the copy to land instead of assuming a fixed delay:
    // stop as soon as the clipboard differs from what was there before Ctrl+C.
    let deadline = Instant::now() + Duration::from_secs(1);
    let mut copied;
    loop {
        sleep(Duration::from_millis(40)).await;
        let current = match clipboard_read_snapshot().await {
            ClipboardRead::Data(snap) => Some(snap),
            ClipboardRead::Empty | ClipboardRead::Unavailable => None,
        };
        let changed = current
            .as_ref()
            .is_some_and(|snap| snap.bytes != original.bytes);
        copied = current;
        if changed || Instant::now() >= deadline {
            break;
        }
    }
    let restored = clipboard_write_snapshot(&original).await;
    if !restored {
        eprintln!("pex-platform: failed to restore clipboard after fallback copy");
    }
    if let Some(snap) = copied.filter(|s| s.bytes != original.bytes)
        && let Ok(text) = String::from_utf8(snap.bytes)
        && !text.trim().is_empty()
        && restored
    {
        return Ok(Some(CapturedText {
            text,
            source: CaptureSource::ClipboardFallback,
            app,
        }));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_source_priority_is_strict() {
        fn choose(atspi: bool, primary: bool, fallback: bool) -> Option<CaptureSource> {
            if atspi {
                Some(CaptureSource::AtSpi2)
            } else if primary {
                Some(CaptureSource::PrimarySelection)
            } else if fallback {
                Some(CaptureSource::ClipboardFallback)
            } else {
                None
            }
        }
        assert_eq!(choose(true, true, true), Some(CaptureSource::AtSpi2));
        assert_eq!(
            choose(false, true, true),
            Some(CaptureSource::PrimarySelection)
        );
        assert_eq!(
            choose(false, false, true),
            Some(CaptureSource::ClipboardFallback)
        );
        assert_eq!(choose(false, false, false), None);
    }

    #[test]
    fn atspi_state_uses_bitmask_not_element_membership() {
        assert!(!has_atspi_state(&[12], ATSPI_STATE_FOCUSED_BIT));
        assert!(has_atspi_state(&[1 << 12], ATSPI_STATE_FOCUSED_BIT));
        assert!(has_atspi_state(&[(1 << 12) | 1], ATSPI_STATE_FOCUSED_BIT));
        assert!(has_atspi_state(&[1 << 1], ATSPI_STATE_ACTIVE_BIT));
        assert!(!has_atspi_state(&[], ATSPI_STATE_FOCUSED_BIT));
    }

    #[test]
    fn picks_preferred_clipboard_mime_type() {
        assert_eq!(
            pick_preferred_mime("text/html\ntext/plain;charset=utf-8\nUTF8_STRING\n"),
            Some("text/plain;charset=utf-8".to_owned())
        );
        assert_eq!(
            pick_preferred_mime("application/x-custom\nimage/png\n"),
            Some("image/png".to_owned())
        );
        assert_eq!(pick_preferred_mime("  \n"), None);
        assert_eq!(pick_preferred_mime("--clear\n"), None);
        assert_eq!(
            pick_preferred_mime("--type\ntext/plain\n"),
            Some("text/plain".to_owned())
        );
    }

    #[tokio::test]
    async fn read_stream_capped_rejects_oversized_payload() {
        assert_eq!(
            read_stream_capped(&b"hello"[..], 5).await,
            Some(b"hello".to_vec())
        );
        assert_eq!(read_stream_capped(&b"hello!"[..], 5).await, None);
    }
}
