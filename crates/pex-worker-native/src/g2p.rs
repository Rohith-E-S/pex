use crate::tokenizer::phonemize_english_ipa;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

const G2P_READY_TIMEOUT: Duration = Duration::from_secs(15);
const G2P_QUERY_TIMEOUT: Duration = Duration::from_secs(10);

const MISAKI_HELPER_SCRIPT: &str = r#"
import json, sys
import espeakng_loader, phonemizer
from phonemizer.backend.espeak.wrapper import EspeakWrapper
from misaki import en, espeak

sys.stdin.reconfigure(encoding="utf-8", errors="replace")
sys.stdout.reconfigure(encoding="utf-8", errors="strict")

EspeakWrapper.set_library(espeakng_loader.get_library_path())
EspeakWrapper.set_data_path(espeakng_loader.get_data_path())

us_g2p = en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False))
gb_g2p = None
piper_backends = {}

def get_gb():
    global gb_g2p
    if gb_g2p is None:
        gb_g2p = en.G2P(trf=False, british=True, fallback=espeak.EspeakFallback(british=True))
    return gb_g2p

def get_piper(lang):
    lang = (lang or "en-us").strip() or "en-us"
    if lang not in piper_backends:
        piper_backends[lang] = phonemizer.backend.EspeakBackend(
            language=lang, preserve_punctuation=True, with_stress=True
        )
    return piper_backends[lang]

print(json.dumps({"ready": True}), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        engine = req.get("engine", "kokoro")
        voice = req.get("voice", "")
        language = req.get("language") or "en-us"
        text = req.get("text", "")
        if engine == "piper":
            ps = get_piper(language).phonemize([text])
            ipa = ps[0].strip() if ps else ""
        else:
            g2p = get_gb() if voice.startswith(("bf_", "bm_")) else us_g2p
            ipa, _ = g2p(text)
            ipa = ipa or ""
        print(json.dumps({"ipa": ipa}, ensure_ascii=False), flush=True)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
"#;

#[derive(Debug)]
struct G2pProcess {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
}

impl Drop for G2pProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug)]
pub struct PendingG2p {
    child: Option<Child>,
}

impl Drop for PendingG2p {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[derive(Debug)]
pub struct G2pBridge {
    process: Option<G2pProcess>,
    respawn_failures: u8,
}

fn read_line_with_timeout(
    reader: BufReader<ChildStdout>,
    timeout: Duration,
) -> Option<(BufReader<ChildStdout>, String)> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut r = reader;
        let mut line = String::new();
        let res = r.read_line(&mut line).ok().map(|n| (r, n, line));
        let _ = tx.send(res);
    });
    let (r, n, line) = rx.recv_timeout(timeout).ok()??;
    if n == 0 {
        return None;
    }
    Some((r, line))
}

impl G2pBridge {
    pub fn start_spawning() -> Option<PendingG2p> {
        let python = find_g2p_python()?;
        let mut cmd = Command::new(&python);
        cmd.arg("-u")
            .arg("-c")
            .arg(MISAKI_HELPER_SCRIPT)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        cmd.spawn()
            .ok()
            .map(|child| PendingG2p { child: Some(child) })
    }

    pub fn finish_spawning(pending: Option<PendingG2p>) -> Self {
        let Some(mut pending) = pending else {
            return Self {
                process: None,
                respawn_failures: 0,
            };
        };
        let Some(mut child) = pending.child.take() else {
            return Self {
                process: None,
                respawn_failures: 0,
            };
        };
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Self {
                process: None,
                respawn_failures: 1,
            };
        };
        let reader = BufReader::new(stdout);
        let Some((reader, ready_line)) = read_line_with_timeout(reader, G2P_READY_TIMEOUT) else {
            tracing::warn!("G2P helper timed out or exited before ready");
            let _ = child.kill();
            let _ = child.wait();
            return Self {
                process: None,
                respawn_failures: 1,
            };
        };
        let is_ready = serde_json::from_str::<serde_json::Value>(&ready_line)
            .ok()
            .and_then(|v| v.get("ready").and_then(serde_json::Value::as_bool))
            == Some(true);
        if !is_ready {
            tracing::warn!(
                "G2P helper sent unexpected ready line: {}",
                ready_line.trim()
            );
            let _ = child.kill();
            let _ = child.wait();
            return Self {
                process: None,
                respawn_failures: 1,
            };
        }
        Self {
            process: Some(G2pProcess {
                child,
                stdin: BufWriter::new(stdin),
                stdout: Some(reader),
            }),
            respawn_failures: 0,
        }
    }

    pub fn phonemize(
        &mut self,
        kokoro_mode: bool,
        voice: &str,
        piper_language: Option<&str>,
        text: &str,
    ) -> String {
        let normalized = normalize_whitespace(text);
        if normalized.is_empty() {
            return String::new();
        }
        if let Some(ipa) = self.query_misaki(kokoro_mode, voice, piper_language, &normalized)
            && !ipa.trim().is_empty()
        {
            return ipa;
        }
        if let Some(ipa) = query_system_espeak(kokoro_mode, voice, piper_language, &normalized)
            && !ipa.trim().is_empty()
        {
            return ipa;
        }
        phonemize_english_ipa(&normalized, kokoro_mode)
    }

    fn query_misaki(
        &mut self,
        kokoro_mode: bool,
        voice: &str,
        piper_language: Option<&str>,
        text: &str,
    ) -> Option<String> {
        // Attempt a bounded number of respawns if a previous helper crashed or timed out.
        if self.process.is_none() {
            if self.respawn_failures >= 2 {
                return None;
            }
            let prev_failures = self.respawn_failures;
            let pending = Self::start_spawning()?;
            let mut next = Self::finish_spawning(Some(pending));
            // Keep prior failure count until a query actually succeeds so a helper
            // that prints "ready" and then crashes on every query cannot loop forever.
            next.respawn_failures = if next.process.is_some() {
                prev_failures
            } else {
                prev_failures.saturating_add(1)
            };
            *self = next;
        }
        let mut proc = self.process.take()?;
        let engine = if kokoro_mode { "kokoro" } else { "piper" };
        let req = serde_json::json!({
            "engine": engine,
            "voice": voice,
            "language": piper_language.unwrap_or("en-us"),
            "text": text,
        });
        if writeln!(proc.stdin, "{req}").is_err() || proc.stdin.flush().is_err() {
            self.respawn_failures = self.respawn_failures.saturating_add(1);
            drop(proc);
            return None;
        }
        let stdout = proc.stdout.take()?;
        let Some((stdout, line)) = read_line_with_timeout(stdout, G2P_QUERY_TIMEOUT) else {
            tracing::warn!("G2P helper timed out or died during phonemize");
            self.respawn_failures = self.respawn_failures.saturating_add(1);
            drop(proc);
            return None;
        };
        proc.stdout = Some(stdout);
        self.process = Some(proc);
        let parsed: serde_json::Value = serde_json::from_str(&line).ok()?;
        if let Some(err) = parsed.get("error").and_then(serde_json::Value::as_str) {
            tracing::warn!("G2P helper error: {err}");
            return None;
        }
        let ipa = parsed
            .get("ipa")
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned)?;
        self.respawn_failures = 0;
        Some(ipa)
    }
}

fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn find_g2p_python() -> Option<PathBuf> {
    g2p_python_candidates()
        .into_iter()
        .find(|candidate| candidate.is_file())
}

fn g2p_python_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(path) = std::env::var_os("PEX_G2P_PYTHON") {
        candidates.push(PathBuf::from(path));
    }
    candidates.push(pex_core::config::PexConfig::venvs_dir().join("g2p-venv/bin/python"));
    if let Some(data_dir) = pex_core::config::PexConfig::models_dir()
        .parent()
        .map(|p| p.to_path_buf())
    {
        candidates.push(data_dir.join("g2p-venv/bin/python"));
    }
    candidates
}

fn query_system_espeak(
    kokoro_mode: bool,
    voice: &str,
    piper_language: Option<&str>,
    text: &str,
) -> Option<String> {
    let lang = if !kokoro_mode {
        piper_language.unwrap_or("en-us")
    } else if voice.starts_with("bf_") || voice.starts_with("bm_") {
        "en-gb"
    } else {
        "en-us"
    };
    if lang.is_empty() || lang.starts_with('-') || lang.contains('\0') {
        return None;
    }
    let mut child = Command::new("espeak-ng")
        .args(["-q", "-v", lang, "--ipa"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdin = child.stdin.take()?;
    let mut stdout = child.stdout.take()?;
    let text_bytes = text.as_bytes().to_vec();
    let deadline = Instant::now() + G2P_QUERY_TIMEOUT;
    let out_bytes = std::thread::scope(|scope| {
        let writer = scope.spawn(move || {
            let _ = stdin.write_all(&text_bytes);
        });
        let reader = scope.spawn(move || {
            let mut buf = Vec::new();
            let _ = stdout.read_to_end(&mut buf);
            buf
        });
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break Some(st),
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
            }
        };
        let _ = writer.join();
        let bytes = reader.join().ok()?;
        if status.is_some_and(|s| s.success()) {
            Some(bytes)
        } else {
            None
        }
    })?;
    let raw = String::from_utf8_lossy(&out_bytes)
        .replace('\n', " ")
        .trim()
        .to_string();
    if kokoro_mode {
        Some(espeak_ipa_to_kokoro(&raw))
    } else {
        Some(raw)
    }
}

fn espeak_ipa_to_kokoro(ipa: &str) -> String {
    ipa.replace("d\u{0361}ʒ", "ʤ")
        .replace("t\u{0361}ʃ", "ʧ")
        .replace("aɪ", "I")
        .replace("aʊ", "W")
        .replace("eɪ", "A")
        .replace("oʊ", "O")
        .replace("əʊ", "Q")
        .replace("ɔɪ", "Y")
        .replace("dʒ", "ʤ")
        .replace("tʃ", "ʧ")
        .replace('ɝ', "ɜɹ")
        .replace('g', "ɡ")
        .replace('ɾ', "T")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_espeak_diphthongs_to_kokoro_shorthands() {
        assert_eq!(espeak_ipa_to_kokoro("haɪ tʃeɪndʒ"), "hI ʧAnʤ");
        assert_eq!(
            espeak_ipa_to_kokoro("ɡoʊ əʊ d\u{0361}ʒ t\u{0361}ʃ gɝ"),
            "ɡO Q ʤ ʧ ɡɜɹ"
        );
    }

    #[test]
    fn g2p_candidates_include_venvs_and_legacy_paths() {
        let candidates = g2p_python_candidates();
        let venvs_candidate = pex_core::config::PexConfig::venvs_dir().join("g2p-venv/bin/python");
        assert!(
            candidates.contains(&venvs_candidate),
            "missing venvs_dir candidate: {candidates:?}"
        );
        let legacy_candidate = pex_core::config::PexConfig::data_dir().join("g2p-venv/bin/python");
        assert!(
            candidates.contains(&legacy_candidate),
            "missing legacy candidate: {candidates:?}"
        );
    }
}
