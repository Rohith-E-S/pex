//! MPRIS2 player endpoint forwarding desktop media keys to the Pex daemon.

use std::{
    path::Path,
    time::{Duration, Instant},
};

use pex_core::{
    config::PexConfig,
    ipc::{DaemonRequest, DaemonResponse, read_json_frame, write_json_frame},
};
use tokio::{net::UnixStream, sync::Mutex, time::timeout};
use zbus::{Connection, fdo};

/// Media-key calls must not hang on a stalled daemon for the D-Bus
/// caller's full timeout.
const DAEMON_CALL_TIMEOUT: Duration = Duration::from_secs(1);
/// Panels poll PlaybackStatus constantly; cache briefly instead of opening
/// a fresh daemon connection for every property Get.
const STATUS_CACHE_TTL: Duration = Duration::from_millis(500);

/// Map a daemon `playback_state` string to an MPRIS `PlaybackStatus` value.
fn map_playback_status(playback_state: &str) -> &'static str {
    if playback_state.eq_ignore_ascii_case("playing") {
        "Playing"
    } else if playback_state.eq_ignore_ascii_case("paused") {
        "Paused"
    } else {
        "Stopped"
    }
}

struct Player {
    socket: std::path::PathBuf,
    status_cache: Mutex<Option<(Instant, &'static str)>>,
}

impl Player {
    /// One connect/write/read round trip to the daemon, bounded by
    /// [`DAEMON_CALL_TIMEOUT`]. Returns `None` only on a clean EOF before
    /// any response frame.
    async fn call_daemon(
        &self,
        request: DaemonRequest,
    ) -> Result<Option<DaemonResponse>, fdo::Error> {
        let exchange = async {
            let mut stream = UnixStream::connect(&self.socket).await?;
            write_json_frame(&mut stream, &request).await?;
            read_json_frame(&mut stream).await
        };
        match timeout(DAEMON_CALL_TIMEOUT, exchange).await {
            Ok(result) => result.map_err(|e| fdo::Error::IOError(e.to_string())),
            Err(_) => Err(fdo::Error::Failed("daemon timed out".into())),
        }
    }

    async fn forward(&self, request: DaemonRequest) -> fdo::Result<()> {
        match self.call_daemon(request).await? {
            Some(DaemonResponse::Ok { .. }) => Ok(()),
            Some(DaemonResponse::Error { message }) => Err(fdo::Error::Failed(message)),
            Some(_) => Err(fdo::Error::Failed("unexpected daemon response".into())),
            None => Err(fdo::Error::Failed(
                "daemon closed the media-key request".into(),
            )),
        }
    }
}

#[zbus::interface(name = "org.mpris.MediaPlayer2.Player")]
impl Player {
    async fn play(&self) -> fdo::Result<()> {
        self.forward(DaemonRequest::Resume).await
    }
    async fn pause(&self) -> fdo::Result<()> {
        self.forward(DaemonRequest::Pause).await
    }
    async fn play_pause(&self) -> fdo::Result<()> {
        // Two round trips (status, then pause/resume): another client could
        // change state in between and invert the toggle. Acceptable for a
        // media key, but noted here; a daemon-side atomic toggle would be
        // preferable if a third seems likely on this path.
        let request = match self.call_daemon(DaemonRequest::Status).await? {
            Some(DaemonResponse::Status(status))
                if status.playback_state.eq_ignore_ascii_case("playing") =>
            {
                DaemonRequest::Pause
            }
            Some(DaemonResponse::Status(_)) => DaemonRequest::Resume,
            Some(DaemonResponse::Error { message }) => return Err(fdo::Error::Failed(message)),
            _ => return Err(fdo::Error::Failed("invalid daemon status response".into())),
        };
        self.forward(request).await
    }
    async fn stop(&self) -> fdo::Result<()> {
        self.forward(DaemonRequest::Stop).await
    }
    async fn next(&self) -> fdo::Result<()> {
        self.forward(DaemonRequest::NextSentence).await
    }
    async fn previous(&self) -> fdo::Result<()> {
        self.forward(DaemonRequest::PrevSentence).await
    }

    #[zbus(property)]
    async fn playback_status(&self) -> &'static str {
        if let Some((at, cached)) = *self.status_cache.lock().await
            && at.elapsed() < STATUS_CACHE_TTL
        {
            return cached;
        }
        // Any failure to reach or parse the daemon reports Stopped rather than erroring.
        let mapped = match self.call_daemon(DaemonRequest::Status).await {
            Ok(Some(DaemonResponse::Status(status))) => map_playback_status(&status.playback_state),
            _ => "Stopped",
        };
        *self.status_cache.lock().await = Some((Instant::now(), mapped));
        mapped
    }

    #[zbus(property)]
    fn can_play(&self) -> bool {
        true
    }
    #[zbus(property)]
    fn can_pause(&self) -> bool {
        true
    }
    #[zbus(property)]
    fn can_seek(&self) -> bool {
        false
    }
    #[zbus(property)]
    fn metadata(&self) -> std::collections::HashMap<String, zbus::zvariant::Value<'_>> {
        std::collections::HashMap::new()
    }
}

struct MprisRoot;

#[zbus::interface(name = "org.mpris.MediaPlayer2")]
impl MprisRoot {
    fn raise(&self) {}
    fn quit(&self) {}

    #[zbus(property)]
    fn can_quit(&self) -> bool {
        false
    }
    #[zbus(property)]
    fn can_raise(&self) -> bool {
        false
    }
    #[zbus(property)]
    fn has_track_list(&self) -> bool {
        false
    }
    #[zbus(property)]
    fn identity(&self) -> &'static str {
        "Pex"
    }
    #[zbus(property)]
    fn desktop_entry(&self) -> &'static str {
        "pex"
    }
    #[zbus(property)]
    fn supported_uri_schemes(&self) -> Vec<String> {
        Vec::new()
    }
    #[zbus(property)]
    fn supported_mime_types(&self) -> Vec<String> {
        Vec::new()
    }
}

/// Own the standard Pex MPRIS name and serve it until the caller cancels this future.
pub async fn serve_mpris() -> zbus::Result<()> {
    serve_mpris_at(PexConfig::socket_path()).await
}

/// Variant that accepts an explicit daemon socket path, useful for embedding and tests.
pub async fn serve_mpris_at(socket: impl AsRef<Path>) -> zbus::Result<()> {
    let connection = Connection::session().await?;
    // Register objects BEFORE requesting the bus name: once the name is
    // owned, method calls can arrive immediately, and zbus warns that
    // calls landing before registration are lost.
    connection
        .object_server()
        .at(
            "/org/mpris/MediaPlayer2",
            Player {
                socket: socket.as_ref().to_owned(),
                status_cache: Mutex::new(None),
            },
        )
        .await?;
    connection
        .object_server()
        .at("/org/mpris/MediaPlayer2", MprisRoot)
        .await?;
    connection
        .request_name("org.mpris.MediaPlayer2.pex")
        .await?;
    std::future::pending::<()>().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_status_maps_daemon_states() {
        assert_eq!(map_playback_status("playing"), "Playing");
        assert_eq!(map_playback_status("Playing"), "Playing");
        assert_eq!(map_playback_status("paused"), "Paused");
        assert_eq!(map_playback_status("idle"), "Stopped");
        assert_eq!(map_playback_status("anything-else"), "Stopped");
    }
}
