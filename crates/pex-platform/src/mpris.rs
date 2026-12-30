//! MPRIS2 player endpoint forwarding desktop media keys to the Pex daemon.

use std::{
    collections::HashMap,
    path::Path,
    time::{Duration, Instant},
};

use pex_core::ipc::{
    DaemonPhase, DaemonRequest, DaemonResponse, DaemonStatus, read_json_frame, write_json_frame,
};
use tokio::{net::UnixStream, sync::Mutex, time::timeout};
use zbus::{
    Connection, fdo,
    object_server::SignalEmitter,
    zvariant::{OwnedObjectPath, Value},
};

/// Media-key calls must not hang on a stalled daemon for the D-Bus
/// caller's full timeout.
const DAEMON_CALL_TIMEOUT: Duration = Duration::from_secs(1);
/// Panels poll PlaybackStatus constantly; cache briefly instead of opening
/// a fresh daemon connection for every property Get.
const STATUS_CACHE_TTL: Duration = Duration::from_millis(500);
const OBJECT_PATH: &str = "/org/mpris/MediaPlayer2";
const MIN_RATE: f64 = 0.5;
const MAX_RATE: f64 = 3.0;

/// Map daemon phase + playback_state to an MPRIS `PlaybackStatus` value.
fn map_playback_status(phase: &DaemonPhase, playback_state: &str) -> &'static str {
    match phase {
        DaemonPhase::Paused => "Paused",
        DaemonPhase::Playing
        | DaemonPhase::Synthesizing
        | DaemonPhase::LoadingModel
        | DaemonPhase::Capturing => "Playing",
        DaemonPhase::Idle | DaemonPhase::Error(_) => {
            if playback_state.eq_ignore_ascii_case("playing") {
                "Playing"
            } else if playback_state.eq_ignore_ascii_case("paused") {
                "Paused"
            } else {
                "Stopped"
            }
        }
    }
}

fn build_metadata(title: &str) -> HashMap<String, Value<'static>> {
    let mut map = HashMap::new();
    if let Ok(path) = OwnedObjectPath::try_from("/org/mpris/MediaPlayer2/pex/current") {
        map.insert("mpris:trackid".to_owned(), Value::from(path));
    }
    let clean = title.trim();
    map.insert(
        "xesam:title".to_owned(),
        Value::from(if clean.is_empty() {
            "Pex".to_owned()
        } else {
            clean.to_owned()
        }),
    );
    map
}

#[derive(Clone)]
struct CachedStatus {
    at: Instant,
    playback_status: &'static str,
    title: String,
    rate: f64,
}

struct Player {
    socket: std::path::PathBuf,
    status_cache: Mutex<Option<CachedStatus>>,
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

    async fn invalidate_and_notify(&self, emitter: &SignalEmitter<'_>) {
        *self.status_cache.lock().await = None;
        let _ = self.playback_status_changed(emitter).await;
        let _ = self.metadata_changed(emitter).await;
        let _ = self.rate_changed(emitter).await;
    }

    async fn forward(
        &self,
        request: DaemonRequest,
        emitter: &SignalEmitter<'_>,
    ) -> fdo::Result<()> {
        let response = match self.call_daemon(request).await {
            Ok(response) => response,
            Err(err) => {
                self.invalidate_and_notify(emitter).await;
                return Err(err);
            }
        };
        let result = match response {
            Some(DaemonResponse::Ok { .. }) => Ok(()),
            Some(DaemonResponse::Error { message }) => Err(fdo::Error::Failed(message)),
            Some(_) => Err(fdo::Error::Failed("unexpected daemon response".into())),
            None => Err(fdo::Error::Failed(
                "daemon closed the media-key request".into(),
            )),
        };
        self.invalidate_and_notify(emitter).await;
        result
    }

    fn cache_from_status(status: &DaemonStatus) -> CachedStatus {
        let rate = if status.speed.is_finite() && status.speed > 0.0 {
            f64::from(status.speed).clamp(MIN_RATE, MAX_RATE)
        } else {
            1.0
        };
        CachedStatus {
            at: Instant::now(),
            playback_status: map_playback_status(&status.phase, &status.playback_state),
            title: status.preview_text.clone().unwrap_or_default(),
            rate,
        }
    }

    async fn fetch_cached_status(&self) -> CachedStatus {
        if let Some(cached) = self.status_cache.lock().await.clone()
            && cached.at.elapsed() < STATUS_CACHE_TTL
        {
            return cached;
        }
        // Any failure to reach or parse the daemon reports Stopped rather than erroring.
        let fresh = match self.call_daemon(DaemonRequest::Status).await {
            Ok(Some(DaemonResponse::Status(status))) => Self::cache_from_status(&status),
            _ => CachedStatus {
                at: Instant::now(),
                playback_status: "Stopped",
                title: String::new(),
                rate: 1.0,
            },
        };
        *self.status_cache.lock().await = Some(fresh.clone());
        fresh
    }
}

#[zbus::interface(name = "org.mpris.MediaPlayer2.Player")]
impl Player {
    async fn play(&self, #[zbus(signal_emitter)] emitter: SignalEmitter<'_>) -> fdo::Result<()> {
        self.forward(DaemonRequest::Resume, &emitter).await
    }
    async fn pause(&self, #[zbus(signal_emitter)] emitter: SignalEmitter<'_>) -> fdo::Result<()> {
        self.forward(DaemonRequest::Pause, &emitter).await
    }
    async fn play_pause(
        &self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> fdo::Result<()> {
        let request = match self.call_daemon(DaemonRequest::Status).await? {
            Some(DaemonResponse::Status(status))
                if map_playback_status(&status.phase, &status.playback_state) == "Playing" =>
            {
                DaemonRequest::Pause
            }
            Some(DaemonResponse::Status(_)) => DaemonRequest::Resume,
            Some(DaemonResponse::Error { message }) => return Err(fdo::Error::Failed(message)),
            _ => return Err(fdo::Error::Failed("invalid daemon status response".into())),
        };
        self.forward(request, &emitter).await
    }
    async fn stop(&self, #[zbus(signal_emitter)] emitter: SignalEmitter<'_>) -> fdo::Result<()> {
        self.forward(DaemonRequest::Stop, &emitter).await
    }
    async fn next(&self, #[zbus(signal_emitter)] emitter: SignalEmitter<'_>) -> fdo::Result<()> {
        self.forward(DaemonRequest::NextSentence, &emitter).await
    }
    async fn previous(
        &self,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> fdo::Result<()> {
        self.forward(DaemonRequest::PrevSentence, &emitter).await
    }

    #[zbus(property)]
    async fn playback_status(&self) -> &'static str {
        self.fetch_cached_status().await.playback_status
    }

    #[zbus(property)]
    async fn rate(&self) -> f64 {
        self.fetch_cached_status().await.rate
    }

    #[zbus(property)]
    fn minimum_rate(&self) -> f64 {
        MIN_RATE
    }

    #[zbus(property)]
    fn maximum_rate(&self) -> f64 {
        MAX_RATE
    }

    #[zbus(property)]
    fn position(&self) -> i64 {
        0
    }

    #[zbus(property)]
    fn can_control(&self) -> bool {
        true
    }
    #[zbus(property)]
    fn can_go_next(&self) -> bool {
        true
    }
    #[zbus(property)]
    fn can_go_previous(&self) -> bool {
        true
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
    async fn metadata(&self) -> HashMap<String, Value<'static>> {
        let cached = self.fetch_cached_status().await;
        build_metadata(&cached.title)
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

/// Serve the Pex MPRIS endpoint on the session bus for an explicit daemon socket.
/// Falls back to an instance-scoped bus name if the default name is already owned.
pub async fn serve_mpris_at(socket: impl AsRef<Path>) -> zbus::Result<()> {
    let connection = Connection::session().await?;
    // Register objects BEFORE requesting the bus name: once the name is
    // owned, method calls can arrive immediately, and zbus warns that
    // calls landing before registration are lost.
    connection
        .object_server()
        .at(
            OBJECT_PATH,
            Player {
                socket: socket.as_ref().to_owned(),
                status_cache: Mutex::new(None),
            },
        )
        .await?;
    connection
        .object_server()
        .at(OBJECT_PATH, MprisRoot)
        .await?;
    if connection
        .request_name("org.mpris.MediaPlayer2.pex")
        .await
        .is_err()
    {
        let fallback = format!("org.mpris.MediaPlayer2.pex.instance{}", std::process::id());
        connection.request_name(fallback).await?;
    }
    std::future::pending::<()>().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_status_maps_daemon_phase_and_state() {
        assert_eq!(
            map_playback_status(&DaemonPhase::Playing, "idle"),
            "Playing"
        );
        assert_eq!(
            map_playback_status(&DaemonPhase::Synthesizing, "idle"),
            "Playing"
        );
        assert_eq!(map_playback_status(&DaemonPhase::Paused, "idle"), "Paused");
        assert_eq!(
            map_playback_status(&DaemonPhase::Idle, "playing"),
            "Playing"
        );
        assert_eq!(map_playback_status(&DaemonPhase::Idle, "paused"), "Paused");
        assert_eq!(map_playback_status(&DaemonPhase::Idle, "idle"), "Stopped");
        assert_eq!(
            map_playback_status(&DaemonPhase::Error("boom".into()), "idle"),
            "Stopped"
        );
    }

    #[test]
    fn metadata_contains_trackid_and_title() {
        let meta = build_metadata("Hello world");
        assert!(meta.contains_key("mpris:trackid"));
        assert_eq!(
            meta.get("xesam:title"),
            Some(&Value::from("Hello world".to_owned()))
        );
        let fallback = build_metadata("   ");
        assert_eq!(
            fallback.get("xesam:title"),
            Some(&Value::from("Pex".to_owned()))
        );
    }

    #[test]
    fn cache_from_status_clamps_rate_within_mpris_bounds() {
        let status = DaemonStatus {
            speed: 99.0,
            ..DaemonStatus::default()
        };
        assert_eq!(Player::cache_from_status(&status).rate, MAX_RATE);
        let slow = DaemonStatus {
            speed: 0.01,
            ..DaemonStatus::default()
        };
        assert_eq!(Player::cache_from_status(&slow).rate, MIN_RATE);
        let nan = DaemonStatus {
            speed: f32::NAN,
            ..DaemonStatus::default()
        };
        assert_eq!(Player::cache_from_status(&nan).rate, 1.0);
    }
}
