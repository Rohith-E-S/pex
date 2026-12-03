use serde_json::Value;
use tokio::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveAppInfo {
    pub app_id: String,
    pub title: String,
    pub is_terminal: bool,
}

pub fn is_terminal_app_id(app_id: &str) -> bool {
    let id = app_id.to_ascii_lowercase();
    [
        "kitty",
        "alacritty",
        "foot",
        "com.mitchellh.ghostty",
        "ghostty",
        "org.wezfurlong.wezterm",
        "wezterm",
        "gnome-terminal",
        "org.gnome.terminal",
        "org.kde.konsole",
        "konsole",
        "xterm",
        "urxvt",
        "st",
    ]
    .contains(&id.as_str())
}

pub(crate) fn parse_hyprland(json: &str) -> Option<ActiveAppInfo> {
    let value: Value = serde_json::from_str(json).ok()?;
    app_info(
        value.get("class")?.as_str()?,
        value
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or_default(),
    )
}

pub(crate) fn parse_sway(json: &str) -> Option<ActiveAppInfo> {
    fn focused(node: &Value) -> Option<&Value> {
        if node.get("focused").and_then(Value::as_bool) == Some(true) {
            return Some(node);
        }
        node.get("nodes")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .chain(
                node.get("floating_nodes")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten(),
            )
            .find_map(focused)
    }
    let value: Value = serde_json::from_str(json).ok()?;
    let node = focused(&value)?;
    let app_id = node
        .get("app_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| node.get("window_properties")?.get("class")?.as_str())?;
    app_info(
        app_id,
        node.get("name").and_then(Value::as_str).unwrap_or_default(),
    )
}

fn app_info(app_id: &str, title: &str) -> Option<ActiveAppInfo> {
    if app_id.is_empty() {
        return None;
    }
    Some(ActiveAppInfo {
        app_id: app_id.to_owned(),
        title: title.to_owned(),
        is_terminal: is_terminal_app_id(app_id),
    })
}

async fn output(program: &str, args: &[&str]) -> Option<String> {
    let result = Command::new(program).args(args).output().await.ok()?;
    if !result.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&result.stdout).trim().to_owned())
}

/// Detect the currently focused application using the available desktop backend.
pub async fn detect_active_app() -> Option<ActiveAppInfo> {
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Some(raw) = output("hyprctl", &["activewindow", "-j"]).await {
            if let Some(app) = parse_hyprland(&raw) {
                return Some(app);
            }
        }
    }
    if std::env::var_os("SWAYSOCK").is_some() {
        if let Some(raw) = output("swaymsg", &["-t", "get_tree"]).await {
            if let Some(app) = parse_sway(&raw) {
                return Some(app);
            }
        }
    }
    if std::env::var_os("NIRI_SOCKET").is_some() {
        if let Some(raw) = output("niri", &["msg", "-j", "focused-window"]).await {
            if let Ok(value) = serde_json::from_str::<Value>(&raw) {
                let id = value
                    .get("app_id")
                    .or_else(|| value.get("app-id"))
                    .and_then(Value::as_str);
                let title = value
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if let Some(info) = id.and_then(|id| app_info(id, title)) {
                    return Some(info);
                }
            }
        }
    }
    if std::env::var_os("DISPLAY").is_some() {
        let id = output("xdotool", &["getactivewindow"]).await?;
        let class = output("xdotool", &["getwindowclassname", &id]).await?;
        let title = output("xdotool", &["getwindowname", &id])
            .await
            .unwrap_or_default();
        return app_info(&class, &title);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_terminal_ids_case_insensitively() {
        for id in [
            "kitty",
            "alacritty",
            "foot",
            "com.mitchellh.ghostty",
            "ghostty",
            "org.wezfurlong.wezterm",
            "wezterm",
            "gnome-terminal",
            "org.gnome.terminal",
            "org.kde.konsole",
            "konsole",
            "xterm",
            "urxvt",
            "st",
        ] {
            assert!(is_terminal_app_id(&id.to_uppercase()), "{id}");
        }
        assert!(!is_terminal_app_id("firefox"));
    }

    #[test]
    fn parses_hyprland_window_json() {
        let info = parse_hyprland(r#"{"class":"kitty","title":"shell"}"#).unwrap();
        assert_eq!(info.app_id, "kitty");
        assert_eq!(info.title, "shell");
        assert!(info.is_terminal);
    }

    #[test]
    fn parses_focused_sway_node_json() {
        let info = parse_sway(
            r#"{"nodes":[{"nodes":[{"focused":true,"app_id":"firefox","name":"Docs"}]}]}"#,
        )
        .unwrap();
        assert_eq!(info.app_id, "firefox");
        assert_eq!(info.title, "Docs");
        assert!(!info.is_terminal);
    }
}
