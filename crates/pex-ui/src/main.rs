//! Pex desktop surfaces: the bottom-edge mini-player and Pex Studio.
//!
//! Entry point only: parse arguments, then hand off to the matching runner.
//! - `player` — ambient overlay mini-player
//! - `studio` — full reader / rules / voices / models window
//! - `daemon`, `capture`, `export` — shared plumbing behind both

mod capture;
mod daemon;
mod export;
mod player;
mod studio;
mod theme;

use std::path::PathBuf;

use pex_core::config::PexConfig;

#[derive(Debug)]
struct ParsedArgs {
    socket: PathBuf,
    loading: Option<String>,
    passthrough: Vec<String>,
    headless: bool,
    studio: bool,
}

/// Rune flags that take a following value (paths/output names).
const RUNE_VALUE_FLAGS: &[&str] = &[
    "--snap",
    "--tree",
    "--scene",
    "--script",
    "--trace",
    "--strip",
    "--video",
    "--html",
    "--desktop",
];

/// Parse pex-ui's own flags out of `args` (excluding argv[0]); everything
/// else starting with `-` is passed through to the Rune test harness.
///
/// Value flags never swallow a following flag-like token: `--snap --studio`
/// is an error, not "--studio becomes snap's value". `--flag=value` forms
/// are supported for pex-ui's own flags.
fn parse_pex_args<I>(args: I) -> Result<ParsedArgs, String>
where
    I: IntoIterator<Item = String>,
{
    let mut socket = PexConfig::socket_path();
    let mut loading = None;
    let mut passthrough = Vec::new();
    let mut headless = false;
    let mut studio = false;

    let mut iter = args.into_iter().peekable();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--studio" => studio = true,
            "--socket" => {
                socket = PathBuf::from(take_flag_value(&mut iter, "--socket")?);
            }
            "--loading" => {
                loading = Some(take_flag_value(&mut iter, "--loading")?);
            }
            flag if RUNE_VALUE_FLAGS.contains(&flag) => {
                headless = true;
                passthrough.push(flag.to_string());
                // Consume the value only when the next token is not another
                // flag; a missing value is left for Rune to report.
                if iter.peek().is_some_and(|next| !next.starts_with('-')) {
                    passthrough.push(iter.next().expect("peeked value exists"));
                }
            }
            flag if flag
                .split_once('=')
                .is_some_and(|(name, _)| RUNE_VALUE_FLAGS.contains(&name)) =>
            {
                headless = true;
                passthrough.push(flag.to_string());
            }
            other if other.starts_with("--socket=") => {
                let value = other.strip_prefix("--socket=").unwrap_or_default();
                if value.is_empty() {
                    return Err("missing value for --socket".into());
                }
                socket = PathBuf::from(value);
            }
            other if other.starts_with("--loading=") => {
                let value = other.strip_prefix("--loading=").unwrap_or_default();
                if value.is_empty() {
                    return Err("missing value for --loading".into());
                }
                loading = Some(value.to_string());
            }
            other if other.starts_with('-') => passthrough.push(other.to_string()),
            _ => {}
        }
    }
    Ok(ParsedArgs {
        socket,
        loading,
        passthrough,
        headless,
        studio,
    })
}

fn take_flag_value(
    iter: &mut std::iter::Peekable<impl Iterator<Item = String>>,
    flag: &str,
) -> Result<String, String> {
    match iter.peek() {
        Some(next) if !next.starts_with('-') => Ok(iter.next().expect("peeked value exists")),
        _ => Err(format!("missing value for {flag}")),
    }
}

fn main() {
    let parsed = match parse_pex_args(std::env::args().skip(1)) {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("pex-ui: {error}");
            std::process::exit(2);
        }
    };
    let ParsedArgs {
        socket,
        loading: loading_model,
        passthrough: rune_args,
        headless,
        studio,
    } = parsed;

    let mut args = vec!["pex-ui".to_string()];
    args.extend(rune_args);

    if headless && studio {
        studio::run::run_headless(socket, args);
    } else if headless {
        player::run::run_headless(socket, loading_model, args);
    } else if studio {
        studio::run::run(socket, args);
    } else {
        player::run::run_overlay(socket, loading_model, args);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Single crate-wide lock serializing every test that reads/writes the
    /// configured `config.toml` file, preventing cross-module races between
    /// `player`, `studio`, and `studio::models`.
    pub(crate) static CONFIG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    pub(crate) struct ConfigGuard {
        path: std::path::PathBuf,
        previous: Option<Vec<u8>>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl ConfigGuard {
        pub(crate) fn new() -> Self {
            let lock = CONFIG_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let path = PexConfig::config_path();
            let previous = std::fs::read(&path).ok();
            Self {
                path,
                previous,
                _lock: lock,
            }
        }
    }

    impl Drop for ConfigGuard {
        fn drop(&mut self) {
            match &self.previous {
                Some(bytes) => {
                    if let Some(parent) = self.path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let _ = std::fs::write(&self.path, bytes);
                }
                None => {
                    let _ = std::fs::remove_file(&self.path);
                }
            }
        }
    }

    fn parse(args: &[&str]) -> Result<ParsedArgs, String> {
        parse_pex_args(args.iter().map(|s| s.to_string()))
    }

    #[test]
    fn value_flags_do_not_swallow_following_flags() {
        // --studio must not be swallowed as --snap's value; the valueless
        // --snap is passed through for Rune to report itself.
        let parsed = parse(&["--snap", "--studio"]).unwrap();
        assert!(parsed.headless && parsed.studio);
        assert_eq!(parsed.passthrough, ["--snap"]);
        let parsed = parse(&["--snap", "out.png", "--studio"]).unwrap();
        assert!(parsed.headless && parsed.studio);
        assert_eq!(parsed.passthrough, ["--snap", "out.png"]);
    }

    #[test]
    fn socket_and_loading_require_values_and_support_equals_forms() {
        assert!(parse(&["--socket"]).unwrap_err().contains("--socket"));
        assert!(parse(&["--loading"]).unwrap_err().contains("--loading"));
        assert!(parse(&["--socket="]).unwrap_err().contains("--socket"));
        let parsed = parse(&["--socket=/tmp/a.sock", "--loading=fp16"]).unwrap();
        assert_eq!(parsed.socket, PathBuf::from("/tmp/a.sock"));
        assert_eq!(parsed.loading.as_deref(), Some("fp16"));
        let parsed = parse(&["--socket", "/tmp/b.sock"]).unwrap();
        assert_eq!(parsed.socket, PathBuf::from("/tmp/b.sock"));
    }

    #[test]
    fn unknown_flags_pass_through_to_rune() {
        let parsed = parse(&["--studio", "--some-rune-flag", "x"]).unwrap();
        assert!(parsed.studio);
        assert_eq!(parsed.passthrough, ["--some-rune-flag"]);
    }
}
