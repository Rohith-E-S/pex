//! Voice Activity Detection (VAD) state machine with pre-roll, hangover, and
//! playback-reference echo suppression for hands-free voice mode.

use std::collections::VecDeque;

/// Tuning parameters for utterance segmentation and barge-in detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadConfig {
    /// Expected mono input sample rate (Hz).
    pub sample_rate: u32,
    /// Analysis frame length in milliseconds (32 ms -> 512 samples @ 16 kHz).
    pub frame_ms: u32,
    /// Minimum RMS energy for a frame to count as candidate speech.
    pub energy_threshold: f32,
    /// Consecutive speech frames required to confirm SpeechStart.
    pub start_frames: usize,
    /// Trailing silence tolerated before emitting SpeechEnd.
    pub hangover_ms: u32,
    /// Audio kept immediately prior to SpeechStart so initial consonants aren't clipped.
    pub pre_roll_ms: u32,
    /// Minimum utterance duration emitted on SpeechEnd (drops clicks/pops).
    pub min_utterance_ms: u32,
    /// Maximum utterance duration before forcing SpeechEnd.
    pub max_utterance_secs: u32,
    /// Required ratio of mic RMS to playback reference RMS while TTS is active
    /// to suppress speaker echo from triggering self-interruption.
    pub echo_ratio_threshold: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            frame_ms: 32,
            energy_threshold: 0.015,
            start_frames: 3,
            hangover_ms: 600,
            pre_roll_ms: 300,
            min_utterance_ms: 160,
            max_utterance_secs: 30,
            echo_ratio_threshold: 1.8,
        }
    }
}

impl VadConfig {
    pub fn frame_samples(&self) -> usize {
        ((self.sample_rate as usize) * (self.frame_ms as usize) / 1000).max(64)
    }

    pub fn hangover_frames(&self) -> usize {
        (self.hangover_ms as usize).div_ceil(self.frame_ms.max(1) as usize)
    }

    pub fn pre_roll_frames(&self) -> usize {
        (self.pre_roll_ms as usize).div_ceil(self.frame_ms.max(1) as usize)
    }

    pub fn min_utterance_samples(&self) -> usize {
        (self.sample_rate as usize) * (self.min_utterance_ms as usize) / 1000
    }

    pub fn max_utterance_samples(&self) -> usize {
        (self.sample_rate as usize) * (self.max_utterance_secs as usize)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum VadEvent {
    Silence,
    SpeechStart,
    SpeechActive,
    SpeechEnd(Vec<f32>),
    SpeechCanceled,
}

pub trait VoiceActivityDetector: Send {
    fn process_frame(&mut self, frame: &[f32], playback_rms: f32) -> VadEvent;
    fn flush(&mut self) -> Option<Vec<f32>>;
    fn reset(&mut self);
}

/// Zero-dependency RMS energy VAD with echo-suppression gating against
/// [`crate::RefRingBuffer`], pre-roll buffering, and hangover timing.
pub struct EnergyVad {
    config: VadConfig,
    pre_roll: VecDeque<Vec<f32>>,
    utterance: Vec<f32>,
    in_speech: bool,
    consecutive_speech: usize,
    consecutive_silence: usize,
}

impl EnergyVad {
    pub fn new(config: VadConfig) -> Self {
        Self {
            config,
            pre_roll: VecDeque::new(),
            utterance: Vec::new(),
            in_speech: false,
            consecutive_speech: 0,
            consecutive_silence: 0,
        }
    }

    pub fn config(&self) -> &VadConfig {
        &self.config
    }

    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    pub fn set_energy_threshold(&mut self, threshold: f32) {
        self.config.energy_threshold = if threshold.is_finite() {
            threshold.max(0.001)
        } else {
            0.001
        };
    }

    fn frame_is_speech(&self, frame: &[f32], playback_rms: f32) -> bool {
        if frame.is_empty() {
            return false;
        }
        let rms = frame_rms(frame);
        let threshold = if playback_rms > 0.002 {
            self.config
                .energy_threshold
                .max(playback_rms * self.config.echo_ratio_threshold)
        } else {
            self.config.energy_threshold
        };
        rms >= threshold
    }

    fn push_pre_roll(&mut self, frame: &[f32]) {
        let cap = self.config.pre_roll_frames().max(1);
        if self.pre_roll.len() >= cap {
            self.pre_roll.pop_front();
        }
        self.pre_roll.push_back(frame.to_vec());
    }

    fn finish_utterance(&mut self) -> VadEvent {
        self.in_speech = false;
        self.consecutive_speech = 0;
        self.consecutive_silence = 0;
        let audio = std::mem::take(&mut self.utterance);
        if audio.len() >= self.config.min_utterance_samples() {
            VadEvent::SpeechEnd(audio)
        } else {
            VadEvent::SpeechCanceled
        }
    }
}

impl EnergyVad {
    /// Segment a frame using an external speech-activity decision (e.g. Silero VAD)
    /// while preserving the unmodified raw PCM inside the buffered utterance.
    pub fn process_frame_with_activity(&mut self, frame: &[f32], active: bool) -> VadEvent {
        if !self.in_speech {
            self.push_pre_roll(frame);
            if active {
                self.consecutive_speech += 1;
                if self.consecutive_speech >= self.config.start_frames.max(1) {
                    self.in_speech = true;
                    self.consecutive_silence = 0;
                    self.utterance.clear();
                    for buffered in self.pre_roll.drain(..) {
                        self.utterance.extend_from_slice(&buffered);
                    }
                    return VadEvent::SpeechStart;
                }
            } else {
                self.consecutive_speech = 0;
            }
            return VadEvent::Silence;
        }

        self.utterance.extend_from_slice(frame);
        if self.utterance.len() >= self.config.max_utterance_samples() {
            return self.finish_utterance();
        }
        if active {
            self.consecutive_silence = 0;
            VadEvent::SpeechActive
        } else {
            self.consecutive_silence += 1;
            if self.consecutive_silence >= self.config.hangover_frames().max(1) {
                self.finish_utterance()
            } else {
                VadEvent::SpeechActive
            }
        }
    }
}

impl VoiceActivityDetector for EnergyVad {
    fn process_frame(&mut self, frame: &[f32], playback_rms: f32) -> VadEvent {
        let active = self.frame_is_speech(frame, playback_rms);
        self.process_frame_with_activity(frame, active)
    }

    fn flush(&mut self) -> Option<Vec<f32>> {
        if !self.in_speech {
            return None;
        }
        match self.finish_utterance() {
            VadEvent::SpeechEnd(audio) => Some(audio),
            _ => None,
        }
    }

    fn reset(&mut self) {
        self.pre_roll.clear();
        self.utterance.clear();
        self.in_speech = false;
        self.consecutive_speech = 0;
        self.consecutive_silence = 0;
    }
}

pub fn frame_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for &s in samples {
        if s.is_finite() {
            sum_sq += (s as f64) * (s as f64);
        }
    }
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Detects a dead/muted microphone emitting only exact digital silence
/// (`max_abs < 1e-5`, ~-100 dBFS) for `timeout_ms` continuously.
#[derive(Debug, Clone)]
pub struct DeadInputDetector {
    timeout_ms: u64,
    silent_ms: u64,
    triggered: bool,
}

impl DeadInputDetector {
    const SILENCE_PEAK: f32 = 1e-5;

    pub fn new(timeout_ms: u64) -> Self {
        Self {
            timeout_ms,
            silent_ms: 0,
            triggered: false,
        }
    }

    pub fn reset(&mut self) {
        self.silent_ms = 0;
        self.triggered = false;
    }

    /// Feed one mono frame of duration `frame_ms`. Returns `true` once when
    /// continuous exact digital silence reaches `timeout_ms`.
    pub fn process_frame(&mut self, frame: &[f32], frame_ms: u32) -> bool {
        if self.timeout_ms == 0 || self.triggered {
            return false;
        }
        let has_signal = frame
            .iter()
            .any(|&s| s.is_finite() && s.abs() >= Self::SILENCE_PEAK);
        if has_signal {
            self.silent_ms = 0;
            return false;
        }
        self.silent_ms = self.silent_ms.saturating_add(u64::from(frame_ms));
        if self.silent_ms >= self.timeout_ms {
            self.triggered = true;
            return true;
        }
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BargeInAction {
    None,
    Duck,
    Unduck,
    Interrupt,
}

/// Duck-then-interrupt barge-in tracker: brief coughs/clicks duck playback
/// momentarily and smoothly unduck, while sustained speech past `confirm_ms`
/// fires full `Interrupt`.
#[derive(Debug, Clone)]
pub struct BargeInTracker {
    confirm_ms: u32,
    ducked: bool,
    speech_ms: u32,
    interrupted: bool,
}

impl BargeInTracker {
    pub fn new(confirm_ms: u32) -> Self {
        Self {
            confirm_ms: confirm_ms.max(1),
            ducked: false,
            speech_ms: 0,
            interrupted: false,
        }
    }

    pub fn reset(&mut self) {
        self.ducked = false;
        self.speech_ms = 0;
        self.interrupted = false;
    }

    pub fn on_frame(&mut self, is_speech: bool, frame_ms: u32) -> BargeInAction {
        if self.interrupted {
            return BargeInAction::None;
        }
        if is_speech {
            self.speech_ms = self.speech_ms.saturating_add(frame_ms);
            if !self.ducked {
                self.ducked = true;
                if self.speech_ms >= self.confirm_ms {
                    self.interrupted = true;
                    return BargeInAction::Interrupt;
                }
                return BargeInAction::Duck;
            }
            if self.speech_ms >= self.confirm_ms {
                self.interrupted = true;
                return BargeInAction::Interrupt;
            }
            BargeInAction::None
        } else {
            self.speech_ms = 0;
            if self.ducked {
                self.ducked = false;
                BargeInAction::Unduck
            } else {
                BargeInAction::None
            }
        }
    }
}

/// Tracks ambient noise floor and speaker-echo false triggers during playback.
///
/// Raises the effective detection threshold smoothly when background noise or
/// playback leakage increases, and nudges the user toward push-to-talk after
/// repeated brief false barge-in triggers on open speakers.
#[derive(Debug, Clone)]
pub struct AdaptiveEchoGuard {
    base_threshold: f32,
    echo_ratio: f32,
    noise_floor_rms: f32,
    echo_false_triggers: u32,
    max_false_triggers_before_hint: u32,
    hint_emitted: bool,
}

impl AdaptiveEchoGuard {
    pub fn new(base_threshold: f32, echo_ratio: f32) -> Self {
        Self {
            base_threshold: if base_threshold.is_finite() {
                base_threshold.max(0.001)
            } else {
                0.001
            },
            echo_ratio: if echo_ratio.is_finite() {
                echo_ratio.max(1.0)
            } else {
                1.0
            },
            noise_floor_rms: 0.0,
            echo_false_triggers: 0,
            max_false_triggers_before_hint: 3,
            hint_emitted: false,
        }
    }

    pub fn noise_floor_rms(&self) -> f32 {
        self.noise_floor_rms
    }

    pub fn echo_false_triggers(&self) -> u32 {
        self.echo_false_triggers
    }

    /// Update the noise floor estimate from a quiet non-playback frame.
    pub fn observe_ambient(&mut self, mic_rms: f32, playback_rms: f32) {
        if !mic_rms.is_finite()
            || mic_rms < 0.0
            || !playback_rms.is_finite()
            || playback_rms > 0.002
        {
            return;
        }
        // Only adapt on relatively calm frames so loud speech doesn't skew the floor.
        if mic_rms < self.base_threshold * 1.5 {
            let alpha = 0.05;
            self.noise_floor_rms = self.noise_floor_rms * (1.0 - alpha) + mic_rms * alpha;
        }
    }

    /// Effective RMS threshold combining base threshold, adaptive noise floor,
    /// and playback-reference echo scaling (boosted slightly after repeated
    /// echo false triggers).
    pub fn effective_threshold(&self, playback_rms: f32) -> f32 {
        let floor_gate = self.base_threshold.max(self.noise_floor_rms * 2.5);
        if playback_rms > 0.002 {
            let penalty = 1.0 + (self.echo_false_triggers.min(5) as f32) * 0.15;
            floor_gate.max(playback_rms * self.echo_ratio * penalty)
        } else {
            floor_gate
        }
    }

    /// Record a brief duck-then-unduck cycle while TTS was playing.
    /// Returns a one-time user hint if repeated echo triggers suggest PTT.
    pub fn record_false_barge_in(&mut self) -> Option<&'static str> {
        self.echo_false_triggers = self.echo_false_triggers.saturating_add(1);
        if !self.hint_emitted && self.echo_false_triggers >= self.max_false_triggers_before_hint {
            self.hint_emitted = true;
            return Some(
                "Repeated speaker echo detected during playback — try push-to-talk (`pex config set voice_mode push_to_talk`) or headphones",
            );
        }
        None
    }

    pub fn reset(&mut self) {
        self.echo_false_triggers = 0;
        self.hint_emitted = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(amp: f32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| amp * (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin())
            .collect()
    }

    #[test]
    fn segments_utterance_with_pre_roll_and_hangover() {
        let cfg = VadConfig {
            frame_ms: 20,
            start_frames: 2,
            hangover_ms: 60,
            pre_roll_ms: 40,
            min_utterance_ms: 40,
            ..VadConfig::default()
        };
        let n = cfg.frame_samples();
        let mut vad = EnergyVad::new(cfg);
        assert_eq!(vad.process_frame(&vec![0.0; n], 0.0), VadEvent::Silence);
        assert_eq!(vad.process_frame(&tone(0.2, n), 0.0), VadEvent::Silence);
        assert_eq!(vad.process_frame(&tone(0.2, n), 0.0), VadEvent::SpeechStart);
        assert_eq!(
            vad.process_frame(&tone(0.2, n), 0.0),
            VadEvent::SpeechActive
        );
        assert_eq!(
            vad.process_frame(&vec![0.0; n], 0.0),
            VadEvent::SpeechActive
        );
        assert_eq!(
            vad.process_frame(&vec![0.0; n], 0.0),
            VadEvent::SpeechActive
        );
        match vad.process_frame(&vec![0.0; n], 0.0) {
            VadEvent::SpeechEnd(audio) => {
                // Pre-roll (2) + active (1) + hangover (3) = 6 frames.
                assert_eq!(audio.len(), 6 * n);
            }
            other => panic!("expected SpeechEnd, got {other:?}"),
        }
    }

    #[test]
    fn suppresses_speaker_echo_during_playback() {
        let cfg = VadConfig {
            start_frames: 2,
            echo_ratio_threshold: 2.0,
            energy_threshold: 0.01,
            ..VadConfig::default()
        };
        let n = cfg.frame_samples();
        let mut vad = EnergyVad::new(cfg);
        // Mic sees RMS ~0.07 while speaker plays RMS 0.1 -> suppressed (< 0.2).
        for _ in 0..5 {
            assert_eq!(vad.process_frame(&tone(0.1, n), 0.1), VadEvent::Silence);
        }
        // User speaks louder (RMS ~0.35 > 0.2) -> barge-in triggers.
        assert_eq!(vad.process_frame(&tone(0.5, n), 0.1), VadEvent::Silence);
        assert_eq!(vad.process_frame(&tone(0.5, n), 0.1), VadEvent::SpeechStart);
    }

    #[test]
    fn dead_input_detector_fires_once_after_continuous_digital_silence() {
        let mut det = DeadInputDetector::new(100);
        let silence = vec![0.0f32; 320];
        let noise = vec![0.001f32; 320];
        assert!(!det.process_frame(&silence, 40));
        assert!(!det.process_frame(&silence, 40));
        // Real noise resets the timer.
        assert!(!det.process_frame(&noise, 40));
        assert!(!det.process_frame(&silence, 40));
        assert!(!det.process_frame(&silence, 40));
        assert!(det.process_frame(&silence, 40));
        // Fires only once until reset.
        assert!(!det.process_frame(&silence, 40));
        det.reset();
        assert!(!det.process_frame(&silence, 40));
    }

    #[test]
    fn barge_in_tracker_ducks_brief_noise_and_interrupts_sustained_speech() {
        let mut t = BargeInTracker::new(90);
        assert_eq!(t.on_frame(false, 32), BargeInAction::None);
        // Brief noise: duck, then unduck.
        assert_eq!(t.on_frame(true, 32), BargeInAction::Duck);
        assert_eq!(t.on_frame(true, 32), BargeInAction::None);
        assert_eq!(t.on_frame(false, 32), BargeInAction::Unduck);
        // Sustained speech: duck -> confirm -> interrupt.
        assert_eq!(t.on_frame(true, 32), BargeInAction::Duck);
        assert_eq!(t.on_frame(true, 32), BargeInAction::None);
        assert_eq!(t.on_frame(true, 32), BargeInAction::Interrupt);
        assert_eq!(t.on_frame(true, 32), BargeInAction::None);
    }

    #[test]
    fn adaptive_echo_guard_raises_threshold_and_suggests_ptt() {
        let mut guard = AdaptiveEchoGuard::new(0.015, 1.8);
        let initial_playback_gate = guard.effective_threshold(0.1);
        for _ in 0..40 {
            guard.observe_ambient(0.012, 0.0);
        }
        assert!(guard.noise_floor_rms() > 0.008);
        assert!(guard.record_false_barge_in().is_none());
        assert!(guard.record_false_barge_in().is_none());
        let hint = guard.record_false_barge_in();
        assert!(hint.is_some_and(|m| m.contains("push_to_talk")));
        assert!(guard.record_false_barge_in().is_none());
        assert!(guard.effective_threshold(0.1) > initial_playback_gate);
        guard.reset();
        assert_eq!(guard.echo_false_triggers(), 0);
    }

    #[test]
    fn adaptive_echo_guard_ignores_nan_and_negative_inputs() {
        let mut guard = AdaptiveEchoGuard::new(f32::INFINITY, f32::INFINITY);
        assert_eq!(guard.effective_threshold(0.0), 0.001);
        assert_eq!(guard.effective_threshold(0.1), 0.1);
        guard.observe_ambient(0.01, f32::NAN);
        guard.observe_ambient(-0.5, 0.0);
        guard.observe_ambient(f32::NAN, 0.0);
        assert_eq!(guard.noise_floor_rms(), 0.0);
    }
}
