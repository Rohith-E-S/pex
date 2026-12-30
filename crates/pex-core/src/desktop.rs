//! Desktop launcher (`pex.desktop`) install shared by `pex setup` and Studio.
//!
//! One implementation so both surfaces write the same entry: the resolved
//! executable is used for both `Exec=` and `TryExec=`, so a `pex` binary that
//! is not on `PATH` still yields a launcher the desktop environment shows and
//! can run.

use crate::{Result, config::PexConfig};

/// Quote an `Exec=` token per the desktop-entry spec when the path needs it
/// (whitespace or shell-reserved characters).
pub fn desktop_exec_token(exe: &str) -> String {
    let escaped = exe.replace('%', "%%");
    if !escaped.chars().any(|c| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\''
                    | '\\'
                    | '>'
                    | '<'
                    | '~'
                    | '|'
                    | '&'
                    | ';'
                    | '$'
                    | '*'
                    | '?'
                    | '#'
                    | '('
                    | ')'
                    | '`'
            )
    }) {
        return escaped;
    }
    let mut quoted = String::with_capacity(escaped.len() + 2);
    quoted.push('"');
    for c in escaped.chars() {
        if matches!(c, '"' | '\\' | '$' | '`') {
            quoted.push('\\');
        }
        quoted.push(c);
    }
    quoted.push('"');
    quoted
}

/// The desktop entry contents for a resolved `pex` executable path.
pub fn desktop_entry(pex_exe: &std::path::Path) -> String {
    let exe = pex_exe.display().to_string();
    let token = desktop_exec_token(&exe);
    // Per the Desktop Entry spec, TryExec is a literal path (no Exec= quoting).
    format!(
        "[Desktop Entry]\n\
Type=Application\n\
Name=Pex\n\
GenericName=Local Voice Assistant\n\
Comment=Local-first TTS, STT, and selection reader\n\
Exec={token} ui\n\
TryExec={exe}\n\
Icon=pex\n\
Terminal=false\n\
Categories=AudioVideo;\n\
Keywords=tts;stt;speech;voice;read;aloud;\n\
Actions=ReadSelection;OpenStudio;StopPlayback;\n\
\n\
[Desktop Action ReadSelection]\n\
Name=Read Selection\n\
Exec={token} trigger read-selection\n\
\n\
[Desktop Action OpenStudio]\n\
Name=Open Studio\n\
Exec={token} ui --studio\n\
\n\
[Desktop Action StopPlayback]\n\
Name=Stop Playback\n\
Exec={token} stop\n"
    )
}

/// Install the launcher into `$XDG_DATA_HOME/applications` and return its path.
///
/// Never falls back to `.`: writing `./applications` into the cwd would
/// silently install the launcher wherever the caller happened to run.
pub fn install_desktop_launcher(pex_exe: &std::path::Path) -> Result<std::path::PathBuf> {
    let exe_str = pex_exe.to_string_lossy();
    if exe_str.chars().any(|c| matches!(c, '\n' | '\r' | '\0')) {
        return Err(crate::PexError::Config(
            "executable path must not contain control newlines or NUL bytes".into(),
        ));
    }
    let apps_dir = PexConfig::desktop_applications_dir()?;
    std::fs::create_dir_all(&apps_dir)?;
    let desktop_path = apps_dir.join("pex.desktop");
    let entry = desktop_entry(pex_exe);
    crate::config::atomic_write(&desktop_path, entry.as_bytes())?;
    Ok(desktop_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_exec_token_quotes_only_when_needed() {
        assert_eq!(desktop_exec_token("/usr/bin/pex"), "/usr/bin/pex");
        assert_eq!(desktop_exec_token("/home/a b/pex"), "\"/home/a b/pex\"");
        assert_eq!(desktop_exec_token("/home/$x/pex"), "\"/home/\\$x/pex\"");
        assert_eq!(desktop_exec_token("/home/a%b/pex"), "/home/a%%b/pex");
        assert_eq!(desktop_exec_token("/home/a&b/pex"), "\"/home/a&b/pex\"");
        assert_eq!(desktop_exec_token("/home/a(1)/pex"), "\"/home/a(1)/pex\"");
        assert_eq!(desktop_exec_token("/home/a'b/pex"), "\"/home/a'b/pex\"");
    }

    #[test]
    fn install_desktop_launcher_rejects_newline_injection() {
        let err = install_desktop_launcher(std::path::Path::new("/tmp/pex\nExec=/bin/sh"))
            .expect_err("newline in path must be rejected");
        assert!(err.to_string().contains("control newlines"), "{err}");
    }

    #[test]
    fn desktop_entry_uses_the_resolved_binary_for_exec_and_try_exec() {
        let entry = desktop_entry(std::path::Path::new("/opt/my pex/pex"));
        assert!(entry.contains("Exec=\"/opt/my pex/pex\" ui\n"));
        assert!(entry.contains("TryExec=/opt/my pex/pex\n"));
        assert!(entry.contains("Exec=\"/opt/my pex/pex\" trigger read-selection"));
        assert!(!entry.contains("TryExec=pex\n"));
    }
}
