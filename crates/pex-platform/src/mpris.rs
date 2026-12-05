//! MPRIS2 player endpoint forwarding desktop media keys to the Pex daemon.

use std::path::Path;

use pex_core::{
    config::PexConfig,
    ipc::{DaemonRequest, DaemonResponse, read_json_frame, write_json_frame},
};
use tokio::net::UnixStream;
use zbus::{Connection, fdo};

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
}

impl Player {
    async fn forward(&self, request: DaemonRequest) -> fdo::Result<()> {
        let mut stream = UnixStream::connect(&self.socket)
            .await
            .map_err(|e| fdo::Error::IOError(e.to_string()))?;
        write_json_frame(&mut stream, &request)
            .await
            .map_err(|e| fdo::Error::IOError(e.to_string()))?;
        let response: Option<DaemonResponse> = read_json_frame(&mut stream)
            .await
            .map_err(|e| fdo::Error::IOError(e.to_string()))?;
        match response {
            Some(DaemonResponse::Error { message }) => Err(fdo::Error::Failed(message)),
            Some(_) => Ok(()),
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
        let mut stream = UnixStream::connect(&self.socket)
            .await
            .map_err(|e| fdo::Error::IOError(e.to_string()))?;
        write_json_frame(&mut stream, &DaemonRequest::Status)
            .await
            .map_err(|e| fdo::Error::IOError(e.to_string()))?;
        let response: Option<DaemonResponse> = read_json_frame(&mut stream)
            .await
            .map_err(|e| fdo::Error::IOError(e.to_string()))?;
        let request = match response {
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
        // Any failure to reach or parse the daemon reports Stopped rather than erroring.
        let response = async {
            let mut stream = UnixStream::connect(&self.socket).await.ok()?;
            write_json_frame(&mut stream, &DaemonRequest::Status)
                .await
                .ok()?;
            let response: Option<DaemonResponse> = read_json_frame(&mut stream).await.ok()?;
            response
        }
        .await;
        match response {
            Some(DaemonResponse::Status(status)) => map_playback_status(&status.playback_state),
            _ => "Stopped",
        }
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
    fn identity(&self) -> &str {
        "Pex"
    }
    #[zbus(property)]
    fn desktop_entry(&self) -> &str {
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
    connection
        .request_name("org.mpris.MediaPlayer2.pex")
        .await?;
    connection
        .object_server()
        .at(
            "/org/mpris/MediaPlayer2",
            Player {
                socket: socket.as_ref().to_owned(),
            },
        )
        .await?;
    connection
        .object_server()
        .at("/org/mpris/MediaPlayer2", MprisRoot)
        .await?;
    std::future::pending::<()>().await;
    #[allow(unreachable_code)]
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
