//! System tray presence (StatusNotifierItem + DBusMenu) for the Pex daemon.
//!
//! `pex mcp` and the CLI speak through the daemon, so the tray lives in the
//! daemon's lifetime: one icon per daemon, always visible while it runs, dim
//! when idle and bright while speech is present. The icon is best-effort on
//! the session bus — headless daemons simply skip it.

use std::{
    collections::HashMap,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    time::Duration,
};

use pex_core::ipc::{DaemonRequest, DaemonResponse, read_json_frame, write_json_frame};
use tokio::{net::UnixStream, time::timeout};
use zbus::{
    Connection, fdo,
    object_server::SignalEmitter,
    zvariant::{OwnedObjectPath, OwnedValue, Structure, Value},
};

const SNI_PATH: &str = "/StatusNotifierItem";
const MENU_PATH: &str = "/MenuBar";
const DAEMON_CALL_TIMEOUT: Duration = Duration::from_secs(2);
const POLL_INTERVAL: Duration = Duration::from_millis(500);
const WATCHER_RETRY_TICKS: u32 = 10;
const ICON_SIZE: i32 = 22;

type IconPixmap = (i32, i32, Vec<u8>);
type ToolTip = (String, Vec<IconPixmap>, String, String);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum TrayState {
    #[default]
    Idle,
    Playing,
    Paused,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct TrayView {
    speaking: bool,
    paused: bool,
    listening: bool,
    mic_muted: bool,
    state: TrayState,
}

impl TrayView {
    fn from_status(status: &pex_core::ipc::DaemonStatus) -> Self {
        let error = matches!(status.phase, pex_core::ipc::DaemonPhase::Error(_));
        let paused = status.phase == pex_core::ipc::DaemonPhase::Paused
            || status.playback_state.eq_ignore_ascii_case("paused");
        let listening = status.voice_state == pex_core::ipc::VoiceSessionState::Listening;
        let phase_active = matches!(
            status.phase,
            pex_core::ipc::DaemonPhase::Capturing
                | pex_core::ipc::DaemonPhase::LoadingModel
                | pex_core::ipc::DaemonPhase::Synthesizing
                | pex_core::ipc::DaemonPhase::Playing
                | pex_core::ipc::DaemonPhase::Paused
        );
        let playback_active = status.playback_state.eq_ignore_ascii_case("playing")
            || status.playback_state.eq_ignore_ascii_case("paused");
        let speaking = paused || phase_active || playback_active;
        let state = if error {
            TrayState::Error
        } else if paused {
            TrayState::Paused
        } else if speaking || listening {
            TrayState::Playing
        } else {
            TrayState::Idle
        };
        Self {
            speaking,
            paused,
            listening,
            mic_muted: status.mic_muted,
            state,
        }
    }
}

struct TrayShared {
    socket: std::path::PathBuf,
    view: Mutex<TrayView>,
    menu_revision: AtomicU32,
}

impl TrayShared {
    fn snapshot(&self) -> TrayView {
        *self
            .view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn set_view(&self, view: TrayView) -> bool {
        let mut guard = self
            .view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard == view {
            return false;
        }
        *guard = view;
        self.menu_revision.fetch_add(1, Ordering::SeqCst);
        true
    }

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
            None => Err(fdo::Error::Failed("daemon closed the tray request".into())),
        }
    }

    async fn toggle_pause(&self) -> fdo::Result<()> {
        let request = if self.snapshot().paused {
            DaemonRequest::Resume
        } else {
            DaemonRequest::Pause
        };
        self.forward(request).await
    }

    async fn stop(&self) -> fdo::Result<()> {
        self.forward(DaemonRequest::Stop).await
    }
}

fn own<T>(value: T) -> OwnedValue
where
    T: Into<Value<'static>> + zbus::zvariant::DynamicType,
{
    OwnedValue::try_from(value.into()).expect("tray property value converts to OwnedValue")
}

/// Generate a small ARGB32 waveform icon colored by daemon state.
fn icon_pixmaps(state: TrayState) -> Vec<IconPixmap> {
    let size = ICON_SIZE;
    let mut pixels = vec![0u8; (size * size * 4) as usize];
    let (alpha, r, g, b) = match state {
        TrayState::Playing => (0xffu8, 0x30u8, 0xd1u8, 0x58u8), // green
        TrayState::Paused => (0xffu8, 0xffu8, 0xd6u8, 0x0au8),  // amber
        TrayState::Error => (0xffu8, 0xffu8, 0x45u8, 0x3au8),   // red
        TrayState::Idle => (0x99u8, 0x8au8, 0x8fu8, 0x8cu8),    // dim gray
    };
    let heights = [8, 13, 18, 13, 8];
    for (index, height) in heights.into_iter().enumerate() {
        let x = 2 + index as i32 * 4;
        let y0 = (size - height) / 2;
        for y in y0..y0 + height {
            for dx in 0..2 {
                let px = x + dx;
                if px >= size {
                    continue;
                }
                let offset = ((y * size + px) * 4) as usize;
                // StatusNotifierItem icon pixmaps are ARGB32 in network byte order.
                pixels[offset] = alpha;
                pixels[offset + 1] = r;
                pixels[offset + 2] = g;
                pixels[offset + 3] = b;
            }
        }
    }
    vec![(size, size, pixels)]
}

/// Menu item ids. `1` and `2` are transport, `3`–`5` open surfaces, `6`–`7` control voice mode.
const MENU_IDS: [i32; 7] = [1, 2, 3, 4, 5, 6, 7];

fn menu_props(view: TrayView, id: i32) -> HashMap<String, OwnedValue> {
    let mut props = HashMap::new();
    let (label, enabled) = match id {
        1 => (if view.paused { "Resume" } else { "Pause" }, view.speaking),
        2 => ("Stop", view.speaking),
        3 => ("Open Studio", true),
        4 => ("Read Selection", true),
        5 => ("Show Mini-Player", true),
        6 => (
            if view.mic_muted {
                "Unmute Mic"
            } else {
                "Mute Mic"
            },
            true,
        ),
        7 => ("Voice Toggle", true),
        _ => return props,
    };
    props.insert("label".into(), own(label));
    props.insert("enabled".into(), own(enabled));
    props.insert("visible".into(), own(true));
    props
}

fn filter_props(
    mut props: HashMap<String, OwnedValue>,
    property_names: &[String],
) -> HashMap<String, OwnedValue> {
    if !property_names.is_empty() {
        props.retain(|key, _| property_names.iter().any(|name| name == key));
    }
    props
}

type MenuNode = (i32, HashMap<String, OwnedValue>, Vec<OwnedValue>);

fn menu_node(value: (i32, HashMap<String, OwnedValue>, Vec<OwnedValue>)) -> OwnedValue {
    OwnedValue::try_from(Structure::from(value)).expect("menu node converts to variant")
}

fn root_props() -> HashMap<String, OwnedValue> {
    let mut root = HashMap::new();
    root.insert("children-display".into(), own("submenu"));
    root
}

fn menu_layout(view: TrayView, property_names: &[String]) -> MenuNode {
    let children = MENU_IDS
        .into_iter()
        .map(|id| {
            menu_node((
                id,
                filter_props(menu_props(view, id), property_names),
                Vec::<OwnedValue>::new(),
            ))
        })
        .collect();
    (0, filter_props(root_props(), property_names), children)
}

fn tooltip(view: TrayView) -> ToolTip {
    let state = if view.mic_muted && !view.speaking && !view.listening {
        "Muted"
    } else if view.listening {
        "Listening"
    } else {
        match view.state {
            TrayState::Paused => "Paused",
            TrayState::Playing => "Playing",
            TrayState::Error => "Error",
            TrayState::Idle => "Idle",
        }
    };
    (
        String::new(),
        icon_pixmaps(view.state),
        "Pex".into(),
        state.into(),
    )
}

struct TrayItem {
    shared: Arc<TrayShared>,
}

#[zbus::interface(name = "org.kde.StatusNotifierItem")]
impl TrayItem {
    #[zbus(property)]
    fn category(&self) -> String {
        "ApplicationStatus".into()
    }

    #[zbus(property)]
    fn id(&self) -> String {
        "pex".into()
    }

    #[zbus(property)]
    fn title(&self) -> String {
        "Pex".into()
    }

    #[zbus(property)]
    fn status(&self) -> String {
        "Active".into()
    }

    #[zbus(property)]
    fn window_id(&self) -> i32 {
        0
    }

    #[zbus(property)]
    fn icon_name(&self) -> String {
        String::new()
    }

    #[zbus(property)]
    fn icon_pixmap(&self) -> Vec<IconPixmap> {
        icon_pixmaps(self.shared.snapshot().state)
    }

    #[zbus(property)]
    fn overlay_icon_name(&self) -> String {
        String::new()
    }

    #[zbus(property)]
    fn overlay_icon_pixmap(&self) -> Vec<IconPixmap> {
        Vec::new()
    }

    #[zbus(property)]
    fn attention_icon_name(&self) -> String {
        String::new()
    }

    #[zbus(property)]
    fn attention_icon_pixmap(&self) -> Vec<IconPixmap> {
        Vec::new()
    }

    #[zbus(property)]
    fn attention_movie_name(&self) -> String {
        String::new()
    }

    #[zbus(property)]
    fn tool_tip(&self) -> ToolTip {
        tooltip(self.shared.snapshot())
    }

    #[zbus(property)]
    fn item_is_menu(&self) -> bool {
        false
    }

    #[zbus(property)]
    fn menu(&self) -> OwnedObjectPath {
        OwnedObjectPath::try_from(MENU_PATH).expect("static menu path is valid")
    }

    async fn activate(&self, _x: i32, _y: i32) -> fdo::Result<()> {
        if self.shared.snapshot().speaking {
            self.shared.toggle_pause().await?;
        }
        Ok(())
    }

    async fn secondary_activate(&self, _x: i32, _y: i32) -> fdo::Result<()> {
        Ok(())
    }

    async fn context_menu(&self, _x: i32, _y: i32) -> fdo::Result<()> {
        Ok(())
    }

    async fn scroll(&self, _delta: i32, _orientation: String) -> fdo::Result<()> {
        Ok(())
    }

    #[zbus(signal)]
    async fn new_icon(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_status(emitter: &SignalEmitter<'_>, status: &str) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_tool_tip(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;
}

/// Launch another Pex surface (Studio, mini-player, read-selection) from the
/// daemon process: the `pex` binary beside this executable, else on PATH.
/// Reaps the child asynchronously so repeated menu clicks never leak zombies.
fn spawn_pex(args: &[&std::ffi::OsStr]) -> fdo::Result<()> {
    use std::process::Stdio;
    let exe = std::env::current_exe()
        .ok()
        .and_then(|path| {
            let candidate = path.parent()?.join("pex");
            candidate.is_file().then_some(candidate)
        })
        .unwrap_or_else(|| std::path::PathBuf::from("pex"));
    let mut command = tokio::process::Command::new(&exe);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    command.process_group(0);
    let mut child = command
        .spawn()
        .map_err(|error| fdo::Error::Failed(format!("could not launch pex: {error}")))?;
    tokio::spawn(async move {
        let _ = child.wait().await;
    });
    Ok(())
}

struct TrayMenu {
    shared: Arc<TrayShared>,
}

#[zbus::interface(name = "com.canonical.dbusmenu")]
impl TrayMenu {
    #[zbus(property)]
    fn version(&self) -> u32 {
        3
    }

    #[zbus(property)]
    fn text_direction(&self) -> String {
        "ltr".into()
    }

    #[zbus(property)]
    fn status(&self) -> String {
        "normal".into()
    }

    #[zbus(property)]
    fn icon_theme_path(&self) -> Vec<String> {
        Vec::new()
    }

    #[zbus(out_args("revision", "layout"))]
    fn get_layout(
        &self,
        parent_id: i32,
        recursion_depth: i32,
        property_names: Vec<String>,
    ) -> fdo::Result<(u32, MenuNode)> {
        let view = self.shared.snapshot();
        let revision = self.shared.menu_revision.load(Ordering::SeqCst);
        if parent_id == 0 {
            if recursion_depth == 0 {
                Ok((
                    revision,
                    (0, filter_props(root_props(), &property_names), Vec::new()),
                ))
            } else {
                Ok((revision, menu_layout(view, &property_names)))
            }
        } else if MENU_IDS.contains(&parent_id) {
            Ok((
                revision,
                (
                    parent_id,
                    filter_props(menu_props(view, parent_id), &property_names),
                    Vec::new(),
                ),
            ))
        } else {
            Ok((revision, (parent_id, HashMap::new(), Vec::new())))
        }
    }

    fn about_to_show(&self, _id: i32) -> fdo::Result<bool> {
        Ok(false)
    }

    #[zbus(out_args("properties"))]
    fn get_group_properties(
        &self,
        ids: Vec<i32>,
        property_names: Vec<String>,
    ) -> Vec<(i32, HashMap<String, OwnedValue>)> {
        let view = self.shared.snapshot();
        let ids = if ids.is_empty() {
            let mut all = vec![0];
            all.extend(MENU_IDS);
            all
        } else {
            ids
        };
        ids.into_iter()
            .map(|id| {
                let props = if id == 0 {
                    root_props()
                } else {
                    menu_props(view, id)
                };
                (id, filter_props(props, &property_names))
            })
            .collect()
    }

    fn get_property(&self, id: i32, name: String) -> fdo::Result<OwnedValue> {
        let view = self.shared.snapshot();
        let mut props = if id == 0 {
            root_props()
        } else {
            menu_props(view, id)
        };
        props
            .remove(&name)
            .ok_or_else(|| fdo::Error::InvalidArgs(format!("no property {name} on item {id}")))
    }

    fn event(
        &self,
        id: i32,
        event_id: String,
        _data: OwnedValue,
        _timestamp: u32,
    ) -> fdo::Result<()> {
        if event_id != "clicked" {
            return Ok(());
        }
        match id {
            1 => {
                let shared = Arc::clone(&self.shared);
                tokio::spawn(async move {
                    if let Err(error) = shared.toggle_pause().await {
                        eprintln!("pex-tray: pause/resume failed: {error}");
                    }
                });
            }
            2 => {
                let shared = Arc::clone(&self.shared);
                tokio::spawn(async move {
                    if let Err(error) = shared.stop().await {
                        eprintln!("pex-tray: stop failed: {error}");
                    }
                });
            }
            3..=5 => {
                let shared = Arc::clone(&self.shared);
                tokio::spawn(async move {
                    use std::ffi::OsStr;
                    let socket = shared.socket.as_os_str();
                    let args: Vec<&OsStr> = match id {
                        3 => vec![
                            OsStr::new("ui"),
                            OsStr::new("--studio"),
                            OsStr::new("--socket"),
                            socket,
                        ],
                        4 => vec![
                            OsStr::new("trigger"),
                            OsStr::new("read-selection"),
                            OsStr::new("--no-ui"),
                            OsStr::new("--socket"),
                            socket,
                        ],
                        _ => vec![OsStr::new("ui"), OsStr::new("--socket"), socket],
                    };
                    if let Err(error) = spawn_pex(&args) {
                        eprintln!("pex-tray: action {id} failed: {error}");
                    }
                });
            }
            6 => {
                let shared = Arc::clone(&self.shared);
                tokio::spawn(async move {
                    let muted = !shared.snapshot().mic_muted;
                    if let Err(error) = shared.forward(DaemonRequest::SetMicMuted { muted }).await {
                        eprintln!("pex-tray: mute toggle failed: {error}");
                    }
                });
            }
            7 => {
                let shared = Arc::clone(&self.shared);
                tokio::spawn(async move {
                    use std::ffi::OsStr;
                    let args = [
                        OsStr::new("trigger"),
                        OsStr::new("voice-toggle"),
                        OsStr::new("--socket"),
                        shared.socket.as_os_str(),
                    ];
                    if let Err(error) = spawn_pex(&args) {
                        eprintln!("pex-tray: voice toggle failed: {error}");
                    }
                });
            }
            _ => {}
        }
        Ok(())
    }

    #[zbus(signal)]
    async fn layout_updated(
        emitter: &SignalEmitter<'_>,
        revision: u32,
        parent: i32,
    ) -> zbus::Result<()>;
}

async fn watcher_owner(connection: &Connection) -> Option<String> {
    let dbus = zbus::Proxy::new(
        connection,
        "org.freedesktop.DBus",
        "/org/freedesktop/DBus",
        "org.freedesktop.DBus",
    )
    .await
    .ok()?;
    dbus.call::<_, _, String>("GetNameOwner", &("org.kde.StatusNotifierWatcher",))
        .await
        .ok()
}

async fn ensure_registered(
    connection: &Connection,
    service_name: &str,
    registered_owner: &mut Option<String>,
) {
    let Some(owner) = watcher_owner(connection).await else {
        *registered_owner = None;
        return;
    };
    if registered_owner.as_deref() == Some(owner.as_str()) {
        return;
    }
    let Ok(watcher) = zbus::Proxy::new(
        connection,
        "org.kde.StatusNotifierWatcher",
        "/StatusNotifierWatcher",
        "org.kde.StatusNotifierWatcher",
    )
    .await
    else {
        return;
    };
    if watcher
        .call_method("RegisterStatusNotifierItem", &(service_name,))
        .await
        .is_ok()
    {
        *registered_owner = Some(owner);
    }
}

async fn emit_state_signals(connection: &Connection, revision: u32) {
    if let Ok(iface) = connection
        .object_server()
        .interface::<_, TrayItem>(SNI_PATH)
        .await
    {
        let _ = TrayItem::new_icon(iface.signal_emitter()).await;
        let _ = TrayItem::new_tool_tip(iface.signal_emitter()).await;
        let _ = TrayItem::new_status(iface.signal_emitter(), "Active").await;
    }
    if let Ok(iface) = connection
        .object_server()
        .interface::<_, TrayMenu>(MENU_PATH)
        .await
    {
        let _ = TrayMenu::layout_updated(iface.signal_emitter(), revision, 0).await;
    }
}

/// Serve the Pex tray item on the session bus for a daemon socket.
/// Runs until the future is cancelled (daemon shutdown).
pub async fn serve_tray_at(socket: impl AsRef<Path>) -> zbus::Result<()> {
    let connection = Connection::session().await?;
    let shared = Arc::new(TrayShared {
        socket: socket.as_ref().to_owned(),
        view: Mutex::new(TrayView::default()),
        menu_revision: AtomicU32::new(1),
    });
    // Register objects before requesting the bus name so incoming calls find them.
    connection
        .object_server()
        .at(
            SNI_PATH,
            TrayItem {
                shared: Arc::clone(&shared),
            },
        )
        .await?;
    connection
        .object_server()
        .at(
            MENU_PATH,
            TrayMenu {
                shared: Arc::clone(&shared),
            },
        )
        .await?;
    let service_name = format!("org.kde.StatusNotifierItem-{}-1", std::process::id());
    connection.request_name(service_name.clone()).await?;

    let mut registered_owner = None;
    let mut tick = 0u32;
    loop {
        if let Ok(Some(DaemonResponse::Status(status))) =
            shared.call_daemon(DaemonRequest::Status).await
        {
            let view = TrayView::from_status(&status);
            if shared.set_view(view) {
                let revision = shared.menu_revision.load(Ordering::SeqCst);
                emit_state_signals(&connection, revision).await;
            }
        }
        if tick.is_multiple_of(WATCHER_RETRY_TICKS) {
            ensure_registered(&connection, &service_name, &mut registered_owner).await;
        }
        tick = tick.wrapping_add(1);
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// Exposed for the tray protocol constants and state transitions in tests.
#[cfg(test)]
mod tests {
    use super::*;
    use pex_core::ipc::{DaemonPhase, DaemonStatus};

    fn status(phase: DaemonPhase, playback_state: &str) -> DaemonStatus {
        DaemonStatus {
            playback_state: playback_state.into(),
            phase,
            ..DaemonStatus::default()
        }
    }

    #[test]
    fn view_maps_idle_playing_and_paused_states() {
        let idle = TrayView::from_status(&status(DaemonPhase::Idle, "idle"));
        assert!(!idle.speaking);
        assert!(!idle.paused);

        let playing = TrayView::from_status(&status(DaemonPhase::Playing, "playing"));
        assert!(playing.speaking);
        assert!(!playing.paused);

        let paused = TrayView::from_status(&status(DaemonPhase::Paused, "paused"));
        assert!(paused.speaking);
        assert!(paused.paused);

        let capturing = TrayView::from_status(&status(DaemonPhase::Capturing, "idle"));
        assert!(capturing.speaking);

        let mut listening_status = status(DaemonPhase::Idle, "idle");
        listening_status.voice_state = pex_core::ipc::VoiceSessionState::Listening;
        let listening = TrayView::from_status(&listening_status);
        assert!(listening.listening);
        assert_eq!(listening.state, TrayState::Playing);
        assert_eq!(tooltip(listening).3, "Listening");

        let mut muted_status = status(DaemonPhase::Idle, "idle");
        muted_status.mic_muted = true;
        let muted = TrayView::from_status(&muted_status);
        assert!(muted.mic_muted);
        assert_eq!(tooltip(muted).3, "Muted");
        assert_eq!(menu_props(muted, 6)["label"], own("Unmute Mic"));
        assert_eq!(menu_props(idle, 6)["label"], own("Mute Mic"));
        assert_eq!(menu_props(idle, 7)["label"], own("Voice Toggle"));
    }

    #[test]
    fn menu_label_switches_between_pause_and_resume() {
        let playing = menu_layout(
            TrayView {
                speaking: true,
                paused: false,
                state: TrayState::Playing,
                ..TrayView::default()
            },
            &[],
        );
        let pause_node = &playing.2[0];
        let Value::Structure(pause_struct) = &**pause_node else {
            panic!("menu child must be a struct variant");
        };
        assert_eq!(pause_struct.fields()[0], Value::I32(1));

        let paused = menu_layout(
            TrayView {
                speaking: true,
                paused: true,
                state: TrayState::Paused,
                ..TrayView::default()
            },
            &[],
        );
        let props = menu_props(
            TrayView {
                speaking: true,
                paused: true,
                state: TrayState::Paused,
                ..TrayView::default()
            },
            1,
        );
        assert_eq!(props["label"], own("Resume"));
        assert_eq!(
            menu_props(
                TrayView {
                    speaking: true,
                    paused: false,
                    state: TrayState::Playing,
                    ..TrayView::default()
                },
                1
            )["label"],
            own("Pause")
        );
        assert_eq!(paused.2.len(), MENU_IDS.len());
    }

    #[test]
    fn state_icons_are_distinct_and_sized() {
        assert_ne!(
            icon_pixmaps(TrayState::Idle),
            icon_pixmaps(TrayState::Playing)
        );
        assert_ne!(
            icon_pixmaps(TrayState::Playing),
            icon_pixmaps(TrayState::Paused)
        );
        assert_ne!(
            icon_pixmaps(TrayState::Playing),
            icon_pixmaps(TrayState::Error)
        );
        assert_eq!(icon_pixmaps(TrayState::Playing)[0].0, ICON_SIZE);
        assert_eq!(
            icon_pixmaps(TrayState::Playing)[0].2.len(),
            (ICON_SIZE * ICON_SIZE * 4) as usize
        );
    }

    /// Runs under `dbus-run-session`; skips cleanly when no session bus exists.
    #[tokio::test]
    async fn tray_registers_on_session_bus_and_click_sends_pause() {
        if zbus::Connection::session().await.is_err() {
            return;
        }
        use pex_core::ipc::{DaemonPhase, DaemonStatus};
        use std::sync::atomic::AtomicUsize;
        use tokio::net::UnixListener;

        let socket = std::env::temp_dir().join(format!(
            "pex-tray-test-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let listener = UnixListener::bind(&socket).unwrap();
        let pauses = Arc::new(AtomicUsize::new(0));
        let daemon_pauses = Arc::clone(&pauses);
        let daemon_task = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let Some(request) = read_json_frame::<_, DaemonRequest>(&mut stream)
                    .await
                    .ok()
                    .flatten()
                else {
                    continue;
                };
                let response = match request {
                    DaemonRequest::Status => DaemonResponse::Status(Box::new(DaemonStatus {
                        phase: DaemonPhase::Playing,
                        playback_state: "playing".into(),
                        ..Default::default()
                    })),
                    DaemonRequest::Pause => {
                        daemon_pauses.fetch_add(1, Ordering::SeqCst);
                        DaemonResponse::Ok {
                            message: "paused".into(),
                        }
                    }
                    other => DaemonResponse::Error {
                        message: format!("unexpected request: {other:?}"),
                    },
                };
                let _ = write_json_frame(&mut stream, &response).await;
            }
        });

        let tray_socket = socket.clone();
        let tray_task = tokio::spawn(async move {
            let _ = serve_tray_at(tray_socket).await;
        });

        let client = zbus::Connection::session().await.unwrap();
        let service = format!("org.kde.StatusNotifierItem-{}-1", std::process::id());

        // Wait for the tray name to appear on the bus.
        let dbus = zbus::Proxy::new(
            &client,
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
        )
        .await
        .unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        loop {
            if dbus
                .call::<_, _, String>("GetNameOwner", &(service.as_str(),))
                .await
                .is_ok()
            {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "tray name never appeared"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        let props = zbus::Proxy::new(
            &client,
            service.as_str(),
            "/StatusNotifierItem",
            "org.freedesktop.DBus.Properties",
        )
        .await
        .unwrap();
        let title: OwnedValue = props
            .call("Get", &("org.kde.StatusNotifierItem", "Title"))
            .await
            .unwrap();
        assert_eq!(String::try_from(title).unwrap(), "Pex");

        let menu = zbus::Proxy::new(
            &client,
            service.as_str(),
            "/MenuBar",
            "com.canonical.dbusmenu",
        )
        .await
        .unwrap();
        let (_revision, layout): (u32, MenuNode) = menu
            .call("GetLayout", &(0i32, -1i32, Vec::<String>::new()))
            .await
            .unwrap();
        assert_eq!(layout.0, 0);
        assert_eq!(layout.2.len(), MENU_IDS.len());

        let (_revision, root_only): (u32, MenuNode) = menu
            .call("GetLayout", &(0i32, 0i32, Vec::<String>::new()))
            .await
            .unwrap();
        assert_eq!(root_only.0, 0);
        assert!(root_only.2.is_empty());

        let display_prop: OwnedValue = menu
            .call("GetProperty", &(0i32, "children-display"))
            .await
            .unwrap();
        assert_eq!(String::try_from(display_prop).unwrap(), "submenu");

        // Left-click Activate should send Pause once the poller sees Playing.
        let item = zbus::Proxy::new(
            &client,
            service.as_str(),
            "/StatusNotifierItem",
            "org.kde.StatusNotifierItem",
        )
        .await
        .unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while pauses.load(Ordering::SeqCst) == 0 {
            item.call_method("Activate", &(0i32, 0i32)).await.unwrap();
            if pauses.load(Ordering::SeqCst) > 0 {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "Activate never sent Pause"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let pauses_before = pauses.load(Ordering::SeqCst);
        menu.call_method("Event", &(1i32, "clicked", own(""), 0u32))
            .await
            .unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while pauses.load(Ordering::SeqCst) == pauses_before {
            assert!(
                tokio::time::Instant::now() < deadline,
                "menu Event never sent Pause"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        tray_task.abort();
        daemon_task.abort();
        let _ = std::fs::remove_file(socket);
    }
}
