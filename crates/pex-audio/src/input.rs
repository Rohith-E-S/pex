//! Lock-free microphone capture ring buffer and `cpal` input stream wrapper.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
};

use cpal::{
    SampleFormat, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use pex_core::{PexError, Result};

use crate::resample_mono;

/// Target sample rate expected by Silero VAD, Whisper, and Moonshine.
pub const INPUT_TARGET_SAMPLE_RATE: u32 = 16_000;
const DEFAULT_RING_CAPACITY: usize = 65_536;

/// Lock-free single-producer / single-consumer ring buffer for mic capture.
/// The real-time `cpal` callback only writes atomics and never locks/allocates.
pub struct AudioInputRing {
    slots: Box<[AtomicU32]>,
    write_pos: AtomicUsize,
    read_pos: AtomicUsize,
    dropped_samples: AtomicUsize,
}

impl AudioInputRing {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(256);
        let slots = (0..cap).map(|_| AtomicU32::new(0.0f32.to_bits())).collect();
        Self {
            slots,
            write_pos: AtomicUsize::new(0),
            read_pos: AtomicUsize::new(0),
            dropped_samples: AtomicUsize::new(0),
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Wait-free push called from the real-time capture callback.
    /// Overwrites oldest unread data on overflow; `drain` records exact drops.
    /// Only the producer writes `slots` and `write_pos`, avoiding races on `read_pos`.
    pub fn push_mono(&self, sample: f32) {
        let clean = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let cap = self.slots.len();
        let w = self.write_pos.load(Ordering::Relaxed);
        self.slots[w % cap].store(clean.to_bits(), Ordering::Relaxed);
        self.write_pos.store(w.wrapping_add(1), Ordering::Release);
    }

    pub fn push_slice(&self, samples: &[f32]) {
        for &s in samples {
            self.push_mono(s);
        }
    }

    pub fn available(&self) -> usize {
        // Load `read_pos` before `write_pos` so a concurrent `drain` cannot
        // push `read_pos` past a previously loaded `write_pos` and wrap.
        let r = self.read_pos.load(Ordering::Acquire);
        let w = self.write_pos.load(Ordering::Acquire);
        w.wrapping_sub(r).min(self.slots.len())
    }

    pub fn dropped_samples(&self) -> usize {
        let recorded = self.dropped_samples.load(Ordering::Acquire);
        let r = self.read_pos.load(Ordering::Acquire);
        let w = self.write_pos.load(Ordering::Acquire);
        let pending_overflow = w.wrapping_sub(r).saturating_sub(self.slots.len());
        recorded.saturating_add(pending_overflow)
    }

    /// Drain all currently buffered mono samples.
    pub fn drain(&self) -> Vec<f32> {
        let cap = self.slots.len();
        let r = self.read_pos.load(Ordering::Relaxed);
        let w = self.write_pos.load(Ordering::Acquire);
        let pending = w.wrapping_sub(r);
        let dropped = pending.saturating_sub(cap);
        let count = pending.min(cap);
        let start = if dropped > 0 { w.wrapping_sub(cap) } else { r };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let bits = self.slots[start.wrapping_add(i) % cap].load(Ordering::Relaxed);
            out.push(f32::from_bits(bits));
        }
        // Advance `read_pos` before recording `dropped_samples` so a concurrent
        // reader never double-counts the overflow from this drain.
        self.read_pos.store(w, Ordering::Release);
        if dropped > 0 {
            self.dropped_samples.fetch_add(dropped, Ordering::Release);
        }
        out
    }

    /// RMS level over the last `window` captured samples (for live UI meters).
    pub fn recent_rms(&self, window: usize) -> f32 {
        let n = window.min(self.slots.len());
        if n == 0 {
            return 0.0;
        }
        let end = self.write_pos.load(Ordering::Acquire);
        let mut sum_sq = 0.0f64;
        for i in 0..n {
            let bits =
                self.slots[end.wrapping_sub(i + 1) % self.slots.len()].load(Ordering::Relaxed);
            let s = f32::from_bits(bits);
            if s.is_finite() {
                sum_sq += (s as f64) * (s as f64);
            }
        }
        (sum_sq / n as f64).sqrt() as f32
    }
}

/// Live microphone capture stream feeding a wait-free [`AudioInputRing`].
/// Resampling to 16 kHz mono runs off the audio thread in `drain_16k_mono`.
pub struct AudioInput {
    ring: Arc<AudioInputRing>,
    sample_rate: Arc<AtomicU32>,
    errored: Arc<AtomicBool>,
    stream: Mutex<Option<Stream>>,
}

// `cpal::Stream` is !Send on some platforms, but Pex targets Linux where
// ALSA/PipeWire streams are managed behind a Mutex and dropped on the owner
// thread or cleanly closed.
unsafe impl Send for AudioInput {}
unsafe impl Sync for AudioInput {}

impl AudioInput {
    /// Open the default capture device and begin buffering mono audio.
    pub fn open_default() -> Result<Self> {
        let ring = Arc::new(AudioInputRing::new(DEFAULT_RING_CAPACITY));
        let sample_rate = Arc::new(AtomicU32::new(INPUT_TARGET_SAMPLE_RATE));
        let errored = Arc::new(AtomicBool::new(false));
        let (stream, rate) = build_input_stream(Arc::clone(&ring), Arc::clone(&errored))?;
        sample_rate.store(rate, Ordering::Release);
        Ok(Self {
            ring,
            sample_rate,
            errored,
            stream: Mutex::new(Some(stream)),
        })
    }

    pub fn ring(&self) -> Arc<AudioInputRing> {
        Arc::clone(&self.ring)
    }

    pub fn device_sample_rate(&self) -> u32 {
        self.sample_rate.load(Ordering::Acquire)
    }

    pub fn recent_rms(&self, window: usize) -> f32 {
        self.ring.recent_rms(window)
    }

    pub fn stream_errored(&self) -> bool {
        self.errored.load(Ordering::Acquire)
    }

    /// Re-open the default input device if the previous stream errored (e.g., hot-plug).
    pub fn recover_if_needed(&self) -> Result<bool> {
        if !self.stream_errored() {
            return Ok(false);
        }
        let mut guard = self
            .stream
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = None;
        // Clear `errored` before starting the new stream so an immediate error
        // from the new stream is not overwritten back to false.
        self.errored.store(false, Ordering::SeqCst);
        let (stream, rate) =
            match build_input_stream(Arc::clone(&self.ring), Arc::clone(&self.errored)) {
                Ok(pair) => pair,
                Err(err) => {
                    self.errored.store(true, Ordering::SeqCst);
                    return Err(err);
                }
            };
        self.sample_rate.store(rate, Ordering::Release);
        *guard = Some(stream);
        Ok(true)
    }

    /// Drain buffered audio and resample to 16 kHz mono outside the RT callback.
    pub fn drain_16k_mono(&self) -> Vec<f32> {
        let raw = self.ring.drain();
        if raw.is_empty() {
            return raw;
        }
        let from_rate = self.device_sample_rate();
        if from_rate == INPUT_TARGET_SAMPLE_RATE || from_rate == 0 {
            raw
        } else {
            resample_mono(&raw, from_rate, INPUT_TARGET_SAMPLE_RATE)
        }
    }

    pub fn stop(&self) {
        let mut guard = self
            .stream
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = None;
    }
}

fn build_input_stream(
    ring: Arc<AudioInputRing>,
    errored: Arc<AtomicBool>,
) -> Result<(Stream, u32)> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| PexError::Audio("no default microphone input device found".into()))?;
    let default_cfg = device
        .default_input_config()
        .map_err(|e| PexError::Audio(format!("cannot read default input config: {e}")))?;
    let channels = default_cfg.channels().max(1) as usize;
    let rate = default_cfg.sample_rate().0.max(8_000);
    let stream_cfg: StreamConfig = default_cfg.clone().into();
    let err_flag = Arc::clone(&errored);
    let err_fn = move |err| {
        tracing::warn!("microphone input stream error: {err}");
        err_flag.store(true, Ordering::Release);
    };
    let stream = match default_cfg.sample_format() {
        SampleFormat::F32 => {
            let ring = Arc::clone(&ring);
            device
                .build_input_stream(
                    &stream_cfg,
                    move |data: &[f32], _| push_downmixed_f32(&ring, data, channels),
                    err_fn,
                    None,
                )
                .map_err(|e| PexError::Audio(format!("failed to open f32 mic stream: {e}")))?
        }
        SampleFormat::I16 => {
            let ring = Arc::clone(&ring);
            device
                .build_input_stream(
                    &stream_cfg,
                    move |data: &[i16], _| {
                        for frame in data.chunks(channels) {
                            let sum: f32 = frame.iter().map(|&s| s as f32 / 32768.0).sum();
                            ring.push_mono(sum / frame.len().max(1) as f32);
                        }
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| PexError::Audio(format!("failed to open i16 mic stream: {e}")))?
        }
        SampleFormat::I32 => {
            let ring = Arc::clone(&ring);
            device
                .build_input_stream(
                    &stream_cfg,
                    move |data: &[i32], _| {
                        for frame in data.chunks(channels) {
                            let sum: f64 = frame.iter().map(|&s| s as f64 / 2_147_483_648.0).sum();
                            ring.push_mono((sum / frame.len().max(1) as f64) as f32);
                        }
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| PexError::Audio(format!("failed to open i32 mic stream: {e}")))?
        }
        SampleFormat::U16 => {
            let ring = Arc::clone(&ring);
            device
                .build_input_stream(
                    &stream_cfg,
                    move |data: &[u16], _| {
                        for frame in data.chunks(channels) {
                            let sum: f32 =
                                frame.iter().map(|&s| (s as f32 - 32768.0) / 32768.0).sum();
                            ring.push_mono(sum / frame.len().max(1) as f32);
                        }
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| PexError::Audio(format!("failed to open u16 mic stream: {e}")))?
        }
        other => {
            return Err(PexError::Audio(format!(
                "unsupported microphone sample format: {other:?}"
            )));
        }
    };
    stream
        .play()
        .map_err(|e| PexError::Audio(format!("failed to start microphone stream: {e}")))?;
    Ok((stream, rate))
}

fn push_downmixed_f32(ring: &AudioInputRing, data: &[f32], channels: usize) {
    if channels <= 1 {
        ring.push_slice(data);
        return;
    }
    for frame in data.chunks(channels) {
        let sum: f32 = frame.iter().copied().sum();
        ring.push_mono(sum / frame.len().max(1) as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_ring_round_trips_and_tracks_overflow() {
        let ring = AudioInputRing::new(256);
        let samples: Vec<f32> = (0..100).map(|i| (i as f32 / 100.0) - 0.5).collect();
        ring.push_slice(&samples);
        assert_eq!(ring.available(), 100);
        assert_eq!(ring.dropped_samples(), 0);
        let drained = ring.drain();
        assert_eq!(drained, samples);
        assert_eq!(ring.available(), 0);

        let loud = vec![0.5f32; 300];
        ring.push_slice(&loud);
        assert_eq!(ring.dropped_samples(), 44);
        assert_eq!(ring.drain().len(), 256);
        assert_eq!(ring.dropped_samples(), 44);
    }

    #[test]
    fn input_ring_overflow_preserves_newest_samples_in_order() {
        let ring = AudioInputRing::new(256);
        let samples: Vec<f32> = (0..300).map(|i| i as f32 / 300.0).collect();
        ring.push_slice(&samples);
        assert_eq!(ring.available(), 256);
        assert_eq!(ring.dropped_samples(), 44);
        let drained = ring.drain();
        assert_eq!(drained, samples[44..]);
        assert_eq!(ring.available(), 0);
        assert_eq!(ring.dropped_samples(), 44);
    }

    #[test]
    fn input_ring_reports_rms_and_sanitizes_non_finite() {
        let ring = AudioInputRing::new(256);
        ring.push_slice(&[f32::NAN, f32::INFINITY, 2.0, -2.0]);
        let drained = ring.drain();
        assert_eq!(drained, vec![0.0, 0.0, 1.0, -1.0]);
        ring.push_slice(&[0.5; 64]);
        assert!((ring.recent_rms(64) - 0.5).abs() < 1e-4);
    }
}
