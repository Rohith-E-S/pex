//! Best-effort detection of the XDG GlobalShortcuts portal.

use zbus::{Connection, proxy::Proxy};

/// Returns `Ok(false)` when the portal is absent, disabled, or does not implement
/// GlobalShortcuts. Compositor key bindings remain the primary integration path.
pub async fn global_shortcuts_available() -> bool {
    let Ok(connection) = Connection::session().await else {
        return false;
    };
    let Ok(proxy) = Proxy::new(
        &connection,
        "org.freedesktop.portal.Desktop",
        "/org/freedesktop/portal/desktop",
        "org.freedesktop.DBus.Introspectable",
    )
    .await
    else {
        return false;
    };
    let Ok(xml): Result<String, _> = proxy.call("Introspect", &()).await else {
        return false;
    };
    xml.contains("org.freedesktop.portal.GlobalShortcuts")
}

/// A typed result for callers that want to treat lack of support explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortalShortcutsSupport {
    Supported,
    NotSupported,
}

pub async fn probe_global_shortcuts() -> PortalShortcutsSupport {
    if global_shortcuts_available().await {
        PortalShortcutsSupport::Supported
    } else {
        PortalShortcutsSupport::NotSupported
    }
}
