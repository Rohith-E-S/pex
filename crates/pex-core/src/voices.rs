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
}
