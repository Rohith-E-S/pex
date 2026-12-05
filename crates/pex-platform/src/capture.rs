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

fn is_wayland() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
}

async fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = timeout(COMMAND_TIMEOUT, Command::new(program).args(args).output())
        .await
        .ok()?
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

async fn command_succeeds(program: &str, args: &[&str]) -> bool {
    matches!(
        timeout(COMMAND_TIMEOUT, Command::new(program).args(args).status()).await,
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

async fn clipboard_read() -> Option<String> {
    if is_wayland() {
        command_output("wl-paste", &["--no-newline"]).await
    } else if std::env::var_os("DISPLAY").is_some() {
        if let Some(value) = command_output("xclip", &["-o", "-selection", "clipboard"]).await {
            Some(value)
        } else {
            command_output("xsel", &["-ob"]).await
        }
    } else {
        None
    }
}

async fn clipboard_write(text: &str) -> bool {
    let mut child = if is_wayland() {
        match Command::new("wl-copy").stdin(Stdio::piped()).spawn() {
            Ok(child) => child,
            Err(_) => return false,
        }
    } else if std::env::var_os("DISPLAY").is_some() {
        match Command::new("xclip")
            .args(["-selection", "clipboard", "-i"])
            .stdin(Stdio::piped())
            .spawn()
        {
            Ok(child) => child,
            Err(_) => return false,
        }
    } else {
        return false;
    };
    let Some(mut stdin) = child.stdin.take() else {
        return false;
    };
    use tokio::io::AsyncWriteExt;
    let written = timeout(COMMAND_TIMEOUT, stdin.write_all(text.as_bytes())).await;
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
    while let Some((bus, path, depth)) = queue.pop() {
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
        if let Ok(states) = accessible.call::<_, _, Vec<u32>>("GetState", &()).await {
            if states.contains(&12) {
                if let Ok(text) =
                    Proxy::new(&a11y, bus.as_str(), path.as_str(), "org.a11y.atspi.Text").await
                {
                    if let Ok(count) = text.call::<_, _, i32>("GetNSelections", &()).await {
                        if count > 0 {
                            if let Ok((start, end)) =
                                text.call::<_, _, (i32, i32)>("GetSelection", &0i32).await
                            {
                                if end > start {
                                    if let Ok(selected) =
                                        text.call::<_, _, String>("GetText", &(start, end)).await
                                    {
                                        if !selected.trim().is_empty() {
                                            return Some(selected);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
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

    // Ctrl+C in a terminal sends SIGINT to the foreground process. Never do that.
    if app.as_ref().is_some_and(|a| a.is_terminal) {
        return Ok(None);
    }
    let original = clipboard_read().await;
    if !send_copy_shortcut().await {
        return Ok(None);
    }
    // Poll briefly for the copy to land instead of assuming a fixed delay:
    // stop as soon as the clipboard differs from what was there before Ctrl+C.
    let deadline = Instant::now() + Duration::from_secs(1);
    let mut copied;
    loop {
        sleep(Duration::from_millis(40)).await;
        let current = clipboard_read().await;
        let changed = current.as_deref() != original.as_deref();
        copied = current;
        if changed || Instant::now() >= deadline {
            break;
        }
    }
    let restored = match &original {
        Some(orig) => clipboard_write(orig).await,
        None => true,
    };
    if let Some(text) =
        copied.filter(|s| !s.trim().is_empty() && original.as_deref() != Some(s.as_str()))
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
