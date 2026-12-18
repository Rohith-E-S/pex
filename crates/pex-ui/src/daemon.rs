//! Blocking client for the Pex daemon socket, plus daemon auto-start.

use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use pex_core::ipc::{DaemonRequest, DaemonResponse, read_json_frame_sync, write_json_frame_sync};

/// Send one length-prefixed request and read the reply. Runs off the UI thread.
pub fn send_sync_request(socket: &Path, req: &DaemonRequest) -> Result<DaemonResponse, String> {
    let mut stream =
        UnixStream::connect(socket).map_err(|e| format!("connecting to daemon: {e}"))?;
    // Reads may wait on a worker stop (UnloadModel takes ~2-3s), so allow 10s;
    // writes only carry a small request frame, so 5s is ample.
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| format!("setting daemon read timeout: {e}"))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| format!("setting daemon write timeout: {e}"))?;
    write_json_frame_sync(&mut stream, req).map_err(|e| format!("writing daemon request: {e}"))?;
    match read_json_frame_sync(&mut stream) {
        Ok(Some(response)) => Ok(response),
        Ok(None) => Err("daemon closed the connection without a response".into()),
        Err(e) => Err(format!("reading daemon response: {e}")),
    }
}

/// The shared speed steps every surface cycles through, slowest first.
pub(crate) const SPEED_STEPS: [f32; 5] = [0.8, 1.0, 1.25, 1.5, 2.0];

/// Display label for a speed: `1.0x` for whole values, `1.25x` otherwise.
pub(crate) fn speed_label(speed: f32) -> String {
    if (speed - speed.round()).abs() < 0.001 {
        format!("{speed:.1}x")
    } else {
        format!("{speed}x")
    }
}

/// Next step above `current` in [`SPEED_STEPS`], wrapping to the slowest.
/// Non-finite/non-positive currents (e.g. a zero-value status) count as 1.0.
pub(crate) fn next_speed(current: f32) -> f32 {
    let current = if current.is_finite() && current > 0.0 {
        current
    } else {
        1.0
    };
    SPEED_STEPS
        .iter()
        .copied()
        .find(|speed| *speed > current + 0.001)
        .unwrap_or(SPEED_STEPS[0])
}

/// Persist `speed` as `default_speed` in config.toml so it survives daemon
/// restarts and is shared by every surface (the daemon seeds its runtime
/// speed from this value on startup).
pub(crate) fn persist_default_speed(speed: f32) -> Result<(), String> {
    let mut config = pex_core::config::PexConfig::load_or_default().map_err(|e| e.to_string())?;
    config.default_speed = speed;
    config
        .save_to(&pex_core::config::PexConfig::config_path())
        .map_err(|e| e.to_string())
}

/// Locate the `pex` CLI next to this binary, or on `PATH`.
/// A candidate must be a regular file AND executable: `is_file()` alone
/// would "find" a non-executable name collision that then fails at spawn.
pub fn find_pex_binary() -> Option<PathBuf> {
    fn is_executable_file(path: &Path) -> bool {
        if !path.is_file() {
            return false;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::metadata(path).is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
        }
        #[cfg(not(unix))]
        {
            true
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|parent| parent.join("pex")))
        .filter(|path| is_executable_file(path))
        .or_else(|| {
            std::env::split_paths(&std::env::var_os("PATH")?)
                .map(|dir| dir.join("pex"))
                .find(|path| is_executable_file(path))
        })
}

/// Spawn `pex daemon` when nothing is listening on the socket yet.
pub fn start_daemon_if_needed(socket: &Path) {
    if UnixStream::connect(socket).is_ok() {
        return;
    }
    let Some(pex) = find_pex_binary() else {
        return;
    };
    let mut command = std::process::Command::new(pex);
    command
        .arg("daemon")
        .arg("--socket")
        .arg(socket)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let Ok(mut child) = command.spawn() else {
        return;
    };
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while std::time::Instant::now() < deadline {
        if UnixStream::connect(socket).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}
