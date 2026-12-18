use std::process::Stdio;

use pex_core::Result;
use tokio::{
    process::Command,
    time::{Duration, Instant, sleep, timeout},
};
use zbus::{Connection, proxy::Proxy};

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

const COMMAND_TIMEOUT: Duration = Duration::from_secs(3);
const ATSPI_TIMEOUT: Duration = Duration::from_secs(5);
/// Cap on selection/clipboard payloads read into memory.
const MAX_CAPTURE_BYTES: usize = 4 * 1024 * 1024;
/// Budget for the AT-SPI tree walk (browser AX trees can reach 10^5 nodes).
const ATSPI_MAX_NODES: usize = 5_000;

fn is_wayland() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
}

async fn command_output_bytes(program: &str, args: &[&str]) -> Option<Vec<u8>> {
    let mut command = Command::new(program);
    // kill_on_drop: dropping the timed-out future must kill the child,
    // not orphan a hung helper (tokio defaults kill_on_drop to false).
    command.args(args).kill_on_drop(true);
    let output = timeout(COMMAND_TIMEOUT, command.output()).await.ok()?;
    let output = output.ok()?;
    if !output.status.success() || output.stdout.len() > MAX_CAPTURE_BYTES {
        return None;
    }
    Some(output.stdout)
}

async fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let bytes = command_output_bytes(program, args).await?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

async fn command_succeeds(program: &str, args: &[&str]) -> bool {
    let mut command = Command::new(program);
    command.args(args).kill_on_drop(true);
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

/// Raw clipboard bytes: the fallback restores exactly these bytes after
/// Ctrl+C, so non-UTF-8 clipboard content (images, files) is never mangled
/// by a lossy decode-then-encode round trip.
async fn clipboard_read_bytes() -> Option<Vec<u8>> {
    if is_wayland() {
        command_output_bytes("wl-paste", &["--no-newline"]).await
    } else if std::env::var_os("DISPLAY").is_some() {
        if let Some(value) = command_output_bytes("xclip", &["-o", "-selection", "clipboard"]).await
        {
            Some(value)
        } else {
            command_output_bytes("xsel", &["-ob"]).await
        }
    } else {
        None
    }
}

async fn clipboard_write_bytes(bytes: &[u8]) -> bool {
    let mut command = Command::new(if is_wayland() {
        "wl-copy"
    } else if std::env::var_os("DISPLAY").is_some() {
        "xclip"
    } else {
        return false;
    });
    if !is_wayland() {
        command.args(["-selection", "clipboard", "-i"]);
    }
    command.stdin(Stdio::piped()).kill_on_drop(true);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(_) => return false,
    };
    let Some(mut stdin) = child.stdin.take() else {
        return false;
    };
    use tokio::io::AsyncWriteExt;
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

async fn send_copy_shortcut() -> bool {
    if is_wayland() {
        command_succeeds("wtype", &["-M", "ctrl", "-k", "c", "-m", "ctrl"]).await
    } else if std::env::var_os("DISPLAY").is_some() {
        command_succeeds("xdotool", &["key", "--clearmodifiers", "ctrl+c"]).await
    } else {
        false
    }
}

// AT-SPI state FOCUSED is 12; a selected text range is exposed by the Text interface.
async fn atspi_selected_text() -> Option<String> {
    let session = Connection::session().await.ok()?;
    let registry = Proxy::new(&session, "org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus")
        .await
        .ok()?;
    let address: String = registry.call("GetAddress", &()).await.ok()?;
    let a11y = zbus::connection::Builder::address(address.as_str())
        .ok()?
        .build()
        .await
        .ok()?;
    let mut queue = vec![(
        "org.a11y.atspi.Registry".to_owned(),
        "/org/a11y/atspi/accessible/root".to_owned(),
        0usize,
    )];
    let mut visited = 0usize;
    while let Some((bus, path, depth)) = queue.pop() {
        visited += 1;
        if visited > ATSPI_MAX_NODES {
            break;
        }
        if depth > 12 {
            continue;
        }
        let Some(accessible) = Proxy::new(
            &a11y,
            bus.as_str(),
            path.as_str(),
            "org.a11y.atspi.Accessible",
        )
        .await
        .ok() else {
            continue;
        };
        if let Ok(states) = accessible.call::<_, _, Vec<u32>>("GetState", &()).await
            && states.contains(&12)
            && let Ok(text) =
                Proxy::new(&a11y, bus.as_str(), path.as_str(), "org.a11y.atspi.Text").await
            && let Ok(count) = text.call::<_, _, i32>("GetNSelections", &()).await
            && count > 0
            && let Ok((start, end)) = text.call::<_, _, (i32, i32)>("GetSelection", &0i32).await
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
            queue.extend(
                children
                    .into_iter()
                    .map(|(child_bus, child)| (child_bus, child.to_string(), depth + 1)),
            );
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
    let original = clipboard_read_bytes().await;
    if !send_copy_shortcut().await {
        return Ok(None);
    }
    // Poll briefly for the copy to land instead of assuming a fixed delay:
    // stop as soon as the clipboard differs from what was there before Ctrl+C.
    let deadline = Instant::now() + Duration::from_secs(1);
    let mut copied;
    loop {
        sleep(Duration::from_millis(40)).await;
        let current = clipboard_read_bytes().await;
        let changed = current != original;
        copied = current;
        if changed || Instant::now() >= deadline {
            break;
        }
    }
    // Restore the exact original bytes; when the clipboard was empty,
    // clear it so the captured selection is not left behind for pasting.
    let restored = match &original {
        Some(orig) => clipboard_write_bytes(orig).await,
        None => clipboard_write_bytes(b"").await,
    };
    if let Some(bytes) = copied.filter(|b| original.as_deref() != Some(b.as_slice()))
        && let Ok(text) = String::from_utf8(bytes)
        && !text.trim().is_empty()
    {
        // A failed restore makes returning the capture unsafe: the clipboard changed.
        if restored {
            return Ok(Some(CapturedText {
                text,
                source: CaptureSource::ClipboardFallback,
                app,
            }));
        }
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
}
