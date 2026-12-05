//! Blocking client for the Pex daemon socket, plus daemon auto-start.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use pex_core::ipc::{DaemonRequest, DaemonResponse};

/// Largest response frame accepted from the daemon, mirroring `pex-core`'s
/// `MAX_FRAME_BYTES`: a corrupt length prefix must not trigger a huge allocation.
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Send one length-prefixed request and read the reply. Runs off the UI thread.
pub fn send_sync_request(socket: &Path, req: &DaemonRequest) -> Result<DaemonResponse, String> {
    let mut stream = UnixStream::connect(socket).map_err(|e| e.to_string())?;
    // Reads may wait on a worker stop (UnloadModel takes ~2-3s), so allow 10s;
    // writes only carry a small request frame, so 5s is ample.
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| e.to_string())?;
    let payload = serde_json::to_vec(req).map_err(|e| e.to_string())?;
    let len = u32::try_from(payload.len()).map_err(|_| "frame too large".to_string())?;
    stream
        .write_all(&len.to_le_bytes())
        .map_err(|e| e.to_string())?;
    stream.write_all(&payload).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;

    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
    let resp_len = u32::from_le_bytes(len_buf) as usize;
    if resp_len > MAX_FRAME_BYTES {
        return Err(format!("frame exceeds {MAX_FRAME_BYTES} bytes"));
    }
    let mut resp_buf = vec![0u8; resp_len];
    stream
        .read_exact(&mut resp_buf)
        .map_err(|e| e.to_string())?;
    serde_json::from_slice(&resp_buf).map_err(|e| e.to_string())
}

/// Locate the `pex` CLI next to this binary, or on `PATH`.
pub fn find_pex_binary() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|parent| parent.join("pex")))
        .filter(|path| path.is_file())
        .or_else(|| {
            std::env::split_paths(&std::env::var_os("PATH")?)
                .map(|dir| dir.join("pex"))
                .find(|path| path.is_file())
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
