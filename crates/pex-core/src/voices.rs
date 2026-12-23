use crate::catalog::EngineKind;
use crate::config::{MAX_CONFIG_BYTES, PexConfig, atomic_write, read_capped_string};
use crate::{PexError, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub id: String,
    pub name: String,
    pub engine: EngineKind,
    pub reference_audio: PathBuf,
    pub reference_text: Option<String>,
    pub created_unix_secs: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VoiceStore {
    #[serde(default)]
    pub voices: Vec<VoiceProfile>,
}

impl VoiceStore {
    pub fn path() -> PathBuf {
        PexConfig::voices_dir().join("voices.json")
    }

    pub fn load_or_default() -> Result<Self> {
        match Self::load_from(&Self::path()) {
            Ok(store) => Ok(store),
            Err(PexError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e),
        }
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let raw = read_capped_string(path, MAX_CONFIG_BYTES)?;
        serde_json::from_str(&raw).map_err(|e| PexError::Config(e.to_string()))
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        let raw = serde_json::to_string_pretty(self)?;
        atomic_write(path, raw.as_bytes())
    }

    pub fn get(&self, name_or_id: &str) -> Option<&VoiceProfile> {
        self.voices
            .iter()
            .find(|v| v.id == name_or_id || v.name.eq_ignore_ascii_case(name_or_id))
    }

    pub fn upsert(&mut self, profile: VoiceProfile) {
        if let Some(existing) = self
            .voices
            .iter_mut()
            .find(|v| v.id == profile.id || v.name.eq_ignore_ascii_case(&profile.name))
        {
            *existing = profile;
        } else {
            self.voices.push(profile);
        }
    }

    pub fn remove(&mut self, name_or_id: &str) -> bool {
        let before = self.voices.len();
        self.voices
            .retain(|v| v.id != name_or_id && !v.name.eq_ignore_ascii_case(name_or_id));
        self.voices.len() != before
    }
}

const REFERENCE_AUDIO_EXTS: &[&str] = &["wav", "mp3", "flac", "ogg", "m4a"];

pub fn voice_slug(name: &str) -> String {
    let mut slug = String::with_capacity(name.len());
    let mut prev_dash = true;
    for c in name.to_ascii_lowercase().chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c);
            prev_dash = false;
        } else if !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
    }
    slug.trim_end_matches('-').to_string()
}

/// Validate a cloned-voice submission and construct a [`VoiceProfile`].
/// Shared between `pex voices add` and Studio so both enforce identical rules.
pub fn build_cloned_profile(
    store: &VoiceStore,
    name: &str,
    reference_audio: &Path,
    transcript: Option<String>,
    engine: EngineKind,
    created_unix_secs: u64,
) -> Result<VoiceProfile> {
    if engine.worker_slug().is_none() {
        return Err(PexError::Config(format!(
            "engine '{engine}' does not support voice cloning"
        )));
    }
    let name = name.trim();
    if name.is_empty() {
        return Err(PexError::Config("voice name must not be empty".into()));
    }
    if reference_audio.as_os_str().is_empty() || !reference_audio.is_file() {
        return Err(PexError::Config(format!(
            "reference audio not found: {}",
            reference_audio.display()
        )));
    }
    let ext_ok = reference_audio
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| REFERENCE_AUDIO_EXTS.contains(&e.to_ascii_lowercase().as_str()));
    if !ext_ok {
        return Err(PexError::Config(format!(
            "reference audio must be a .wav, .mp3, .flac, .ogg, or .m4a file: {}",
            reference_audio.display()
        )));
    }
    if std::fs::metadata(reference_audio).is_ok_and(|m| m.len() == 0) {
        return Err(PexError::Config(format!(
            "reference audio is empty: {}",
            reference_audio.display()
        )));
    }
    let id = voice_slug(name);
    if id.is_empty() {
        return Err(PexError::Config(format!(
            "voice name must contain at least one letter or digit: {name:?}"
        )));
    }
    if let Some(existing) = store.get(&id).or_else(|| store.get(name)) {
        return Err(PexError::Config(format!(
            "a voice named '{}' already exists (id: {}); remove it first",
            existing.name, existing.id
        )));
    }
    Ok(VoiceProfile {
        id,
        name: name.to_string(),
        engine,
        reference_audio: reference_audio
            .canonicalize()
            .unwrap_or_else(|_| reference_audio.to_path_buf()),
        reference_text: transcript.and_then(|t| {
            let trimmed = t.trim().to_string();
            (!trimmed.is_empty()).then_some(trimmed)
        }),
        created_unix_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_store_persists_and_resolves_profiles() {
        let dir = std::env::temp_dir().join(format!("pex-voices-{}", std::process::id()));
        let path = dir.join("voices.json");
        let mut store = VoiceStore::default();
        store.upsert(VoiceProfile {
            id: "clone-narrator".into(),
            name: "Narrator".into(),
            engine: EngineKind::F5Tts,
            reference_audio: PathBuf::from("/tmp/ref.wav"),
            reference_text: Some("Sample reference line.".into()),
            created_unix_secs: 100,
        });
        store.save_to(&path).unwrap();
        let loaded = VoiceStore::load_from(&path).unwrap();
        assert_eq!(loaded.get("narrator").unwrap().id, "clone-narrator");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn build_cloned_profile_validates_audio_slug_and_duplicates() {
        let dir = std::env::temp_dir().join(format!("pex-voices-validate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("sample.wav");
        let empty = dir.join("empty.wav");
        let txt = dir.join("sample.txt");
        std::fs::write(&wav, b"RIFFdata").unwrap();
        std::fs::write(&empty, b"").unwrap();
        std::fs::write(&txt, b"hi").unwrap();

        let mut store = VoiceStore::default();
        assert!(build_cloned_profile(&store, "  ", &wav, None, EngineKind::F5Tts, 1).is_err());
        assert!(build_cloned_profile(&store, "!!!", &wav, None, EngineKind::F5Tts, 1).is_err());
        assert!(build_cloned_profile(&store, "A", &empty, None, EngineKind::F5Tts, 1).is_err());
        assert!(build_cloned_profile(&store, "A", &txt, None, EngineKind::F5Tts, 1).is_err());
        assert!(
            build_cloned_profile(
                &store,
                "A",
                &dir.join("missing.wav"),
                None,
                EngineKind::F5Tts,
                1
            )
            .is_err()
        );

        let profile = build_cloned_profile(
            &store,
            "My Narrator!",
            &wav,
            Some("  hello  ".into()),
            EngineKind::F5Tts,
            42,
        )
        .unwrap();
        assert_eq!(profile.id, "my-narrator");
        assert_eq!(profile.reference_text.as_deref(), Some("hello"));
        store.upsert(profile);
        assert!(
            build_cloned_profile(&store, "My Narrator", &wav, None, EngineKind::F5Tts, 43).is_err()
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
