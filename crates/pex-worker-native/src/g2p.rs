use crate::tokenizer::phonemize_english_ipa;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const MISAKI_HELPER_SCRIPT: &str = r#"
import json, sys
import espeakng_loader, phonemizer
from phonemizer.backend.espeak.wrapper import EspeakWrapper
from misaki import en, espeak

EspeakWrapper.set_library(espeakng_loader.get_library_path())
EspeakWrapper.set_data_path(espeakng_loader.get_data_path())

us_g2p = en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False))
gb_g2p = None
piper_us = None

def get_gb():
    global gb_g2p
    if gb_g2p is None:
        gb_g2p = en.G2P(trf=False, british=True, fallback=espeak.EspeakFallback(british=True))
    return gb_g2p

def get_piper():
    global piper_us
    if piper_us is None:
        piper_us = phonemizer.backend.EspeakBackend(
            language="en-us", preserve_punctuation=True, with_stress=True
        )
    return piper_us

print(json.dumps({"ready": True}), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        engine = req.get("engine", "kokoro")
        voice = req.get("voice", "")
        text = req.get("text", "")
        if engine == "piper":
            ps = get_piper().phonemize([text])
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
    stdout: BufReader<ChildStdout>,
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
            // Helper import failures must be diagnosable, not silently
            // swallowed: inherit goes worker stderr -> daemon stderr/log.
            .stderr(Stdio::inherit());
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            // SAFETY: prctl(PR_SET_PDEATHSIG) is async-signal-safe in pre_exec.
            unsafe {
                cmd.pre_exec(|| {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                    Ok(())
                });
            }
        }
        cmd.spawn()
            .ok()
            .map(|child| PendingG2p { child: Some(child) })
    }

    pub fn finish_spawning(pending: Option<PendingG2p>) -> Self {
        let Some(mut pending) = pending else {
            return Self { process: None };
        };
        let Some(mut child) = pending.child.take() else {
            return Self { process: None };
        };
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Self { process: None };
        };
        let mut reader = BufReader::new(stdout);
        let mut ready_line = String::new();
        if reader.read_line(&mut ready_line).is_err() || !ready_line.contains("\"ready\"") {
            let _ = child.kill();
            let _ = child.wait();
            return Self { process: None };
        }
        Self {
            process: Some(G2pProcess {
                child,
                stdin: BufWriter::new(stdin),
                stdout: reader,
            }),
        }
    }

    pub fn phonemize(&mut self, kokoro_mode: bool, voice: &str, text: &str) -> String {
        let normalized = normalize_whitespace(text);
        if normalized.is_empty() {
            return String::new();
        }
        if let Some(ipa) = self.query_misaki(kokoro_mode, voice, &normalized)
            && !ipa.trim().is_empty()
        {
            return ipa;
        }
        if let Some(ipa) = query_system_espeak(kokoro_mode, voice, &normalized)
            && !ipa.trim().is_empty()
        {
            return ipa;
        }
        phonemize_english_ipa(&normalized, kokoro_mode)
    }

    fn query_misaki(&mut self, kokoro_mode: bool, voice: &str, text: &str) -> Option<String> {
        let proc = self.process.as_mut()?;
        let engine = if kokoro_mode { "kokoro" } else { "piper" };
        let req = serde_json::json!({
            "engine": engine,
            "voice": voice,
            "text": text,
        });
        if writeln!(proc.stdin, "{req}").is_err() || proc.stdin.flush().is_err() {
            self.process = None;
            return None;
        }
        let mut line = String::new();
        if proc.stdout.read_line(&mut line).is_err() || line.is_empty() {
            self.process = None;
            return None;
        }
        let parsed: serde_json::Value = serde_json::from_str(&line).ok()?;
        parsed
            .get("ipa")
            .and_then(serde_json::Value::as_str)
            .map(ToOwned::to_owned)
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

/// Ordered search list for the g2p venv interpreter: explicit
/// `PEX_G2P_PYTHON` override, then the provisioned venv under
/// `venvs_dir()/g2p-venv`, then the legacy `data_dir()/g2p-venv` location.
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

fn query_system_espeak(kokoro_mode: bool, voice: &str, text: &str) -> Option<String> {
    let lang = if voice.starts_with("bf_") || voice.starts_with("bm_") {
        "en-gb"
    } else {
        "en-us"
    };
    // Text goes on stdin, never argv: chunk text starting with `-` would
    // otherwise be parsed as a flag by espeak-ng.
    let mut child = Command::new("espeak-ng")
        .args(["-q", "-v", lang, "--ipa"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    {
        use std::io::Write as _;
        let mut stdin = child.stdin.take()?;
        stdin.write_all(text.as_bytes()).ok()?;
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&out.stdout)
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
    ipa.replace("aɪ", "I")
        .replace("aʊ", "W")
        .replace("eɪ", "A")
        .replace("oʊ", "O")
        .replace("ɔɪ", "Y")
        .replace("dʒ", "ʤ")
        .replace("tʃ", "ʧ")
        .replace("ɾ", "T")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_espeak_diphthongs_to_kokoro_shorthands() {
        assert_eq!(espeak_ipa_to_kokoro("haɪ tʃeɪndʒ"), "hI ʧAnʤ");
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
