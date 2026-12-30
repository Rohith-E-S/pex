//! Subtle synthesized audio earcon cues for voice mode state transitions.

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::Duration;

use cpal::{
    SampleFormat,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

/// Distinct low-volume audio cues played for voice workflow transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Earcon {
    ListenStart,
    ListenStop,
    Injected,
    Error,
    AgentDone,
}

struct ToneSegment {
    freq_hz: f32,
    duration_ms: u32,
    amplitude: f32,
}

fn cue_segments(cue: Earcon) -> &'static [ToneSegment] {
    match cue {
        // Gentle rising two-note blip (C5 -> E5, ~108 ms).
        Earcon::ListenStart => &[
            ToneSegment {
                freq_hz: 523.25,
                duration_ms: 45,
                amplitude: 0.095,
            },
            ToneSegment {
                freq_hz: 0.0,
                duration_ms: 8,
                amplitude: 0.0,
            },
            ToneSegment {
                freq_hz: 659.25,
                duration_ms: 55,
                amplitude: 0.10,
            },
        ],
        // Gentle falling two-note blip (E5 -> B4, ~98 ms).
        Earcon::ListenStop => &[
            ToneSegment {
                freq_hz: 659.25,
                duration_ms: 40,
                amplitude: 0.09,
            },
            ToneSegment {
                freq_hz: 0.0,
                duration_ms: 8,
                amplitude: 0.0,
            },
            ToneSegment {
                freq_hz: 493.88,
                duration_ms: 50,
                amplitude: 0.085,
            },
        ],
        // Crisp soft confirmation tick-chime (G5, 55 ms).
        Earcon::Injected => &[ToneSegment {
            freq_hz: 783.99,
            duration_ms: 55,
            amplitude: 0.08,
        }],
        // Low muted two-note alert (C4 -> A3, ~162 ms).
        Earcon::Error => &[
            ToneSegment {
                freq_hz: 261.63,
                duration_ms: 70,
                amplitude: 0.11,
            },
            ToneSegment {
                freq_hz: 0.0,
                duration_ms: 12,
                amplitude: 0.0,
            },
            ToneSegment {
                freq_hz: 220.0,
                duration_ms: 80,
                amplitude: 0.105,
            },
        ],
        // Warm fifth chime (D5 -> A5, ~170 ms).
        Earcon::AgentDone => &[
            ToneSegment {
                freq_hz: 587.33,
                duration_ms: 65,
                amplitude: 0.09,
            },
            ToneSegment {
                freq_hz: 0.0,
                duration_ms: 10,
                amplitude: 0.0,
            },
            ToneSegment {
                freq_hz: 880.0,
                duration_ms: 95,
                amplitude: 0.10,
            },
        ],
    }
}

/// Render a mono earcon waveform at `sample_rate` Hz.
///
/// Returns an empty vector when `sample_rate == 0`. Every tone segment uses a
/// raised-cosine attack/release envelope so endpoints are strictly zero and
/// peak amplitude stays within `[-0.12, 0.12]`.
pub fn earcon_samples(cue: Earcon, sample_rate: u32) -> Vec<f32> {
    if sample_rate == 0 {
        return Vec::new();
    }
    let segments = cue_segments(cue);
    let total_samples: usize = segments
        .iter()
        .map(|s| ((u64::from(sample_rate) * u64::from(s.duration_ms)) / 1000) as usize)
        .sum();
    let mut out = Vec::with_capacity(total_samples);
    let sr = sample_rate as f32;
    let pi = std::f32::consts::PI;

    for seg in segments {
        let len = ((u64::from(sample_rate) * u64::from(seg.duration_ms)) / 1000) as usize;
        if len == 0 {
            continue;
        }
        if seg.freq_hz <= 0.0 || seg.amplitude <= 0.0 {
            out.resize(out.len() + len, 0.0);
            continue;
        }
        let fade_len = (len / 4).max(1).min(((sr * 0.008) as usize).max(1));
        let amp = seg.amplitude.clamp(0.0, 0.12);
        for i in 0..len {
            let env = if len == 1 {
                0.0
            } else if i < fade_len {
                0.5 * (1.0 - (pi * i as f32 / fade_len as f32).cos())
            } else if i >= len - fade_len {
                let tail = len - 1 - i;
                0.5 * (1.0 - (pi * tail as f32 / fade_len as f32).cos())
            } else {
                1.0
            };
            let phase = std::f32::consts::TAU * seg.freq_hz * i as f32 / sr;
            let sample = (phase.sin() * amp * env).clamp(-0.12, 0.12);
            out.push(if sample.is_finite() { sample } else { 0.0 });
        }
    }
    out
}

fn fill_earcon<T: Copy>(
    out: &mut [T],
    channels: usize,
    samples: &[f32],
    cursor: &AtomicUsize,
    convert: impl Fn(f32) -> T,
) {
    let ch = channels.max(1);
    let zero = convert(0.0);
    let mut pos = cursor.load(Ordering::Relaxed);
    for frame in out.chunks_mut(ch) {
        let val = if pos < samples.len() {
            let s = samples[pos];
            pos += 1;
            convert(if s.is_finite() {
                s.clamp(-0.12, 0.12)
            } else {
                0.0
            })
        } else {
            zero
        };
        // Route mono strictly to front L/R; keep surround/LFE silent.
        for (idx, slot) in frame.iter_mut().enumerate() {
            *slot = if idx < 2 { val } else { zero };
        }
    }
    cursor.store(pos, Ordering::Relaxed);
}

static EARCON_ACTIVE: AtomicBool = AtomicBool::new(false);

struct EarconGuard(&'static AtomicBool);

impl EarconGuard {
    fn try_acquire(flag: &'static AtomicBool) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self(flag))
    }
}

impl Drop for EarconGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Play an earcon on a short-lived background thread.
///
/// Best-effort: silently returns on headless systems, when no audio output
/// device is available, or while another earcon is already playing.
pub fn play_earcon(cue: Earcon) {
    let Some(guard) = EarconGuard::try_acquire(&EARCON_ACTIVE) else {
        return;
    };
    let spawned = std::thread::Builder::new()
        .name("pex-earcon".into())
        .spawn(move || {
            let _guard = guard;
            let host = cpal::default_host();
            let Some(device) = host.default_output_device() else {
                return;
            };
            let Ok(default_cfg) = device.default_output_config() else {
                return;
            };
            let rate = default_cfg.sample_rate().0;
            let samples = Arc::new(earcon_samples(cue, rate));
            if samples.is_empty() || rate == 0 {
                return;
            }
            let channels = default_cfg.channels().max(1) as usize;
            let format = default_cfg.sample_format();
            let config = default_cfg.into();
            let cursor = Arc::new(AtomicUsize::new(0));
            let err_fn = |err| {
                tracing::debug!("earcon stream error: {err}");
            };
            let duration_ms = ((samples.len() as u64 * 1000) / u64::from(rate)).saturating_add(60);
            let stream = match format {
                SampleFormat::F32 => {
                    let s = Arc::clone(&samples);
                    let c = Arc::clone(&cursor);
                    device.build_output_stream(
                        &config,
                        move |out: &mut [f32], _| fill_earcon(out, channels, &s, &c, |x| x),
                        err_fn,
                        None,
                    )
                }
                SampleFormat::I16 => {
                    let s = Arc::clone(&samples);
                    let c = Arc::clone(&cursor);
                    device.build_output_stream(
                        &config,
                        move |out: &mut [i16], _| {
                            fill_earcon(out, channels, &s, &c, |x| {
                                (x * i16::MAX as f32).round() as i16
                            })
                        },
                        err_fn,
                        None,
                    )
                }
                SampleFormat::I32 => {
                    let s = Arc::clone(&samples);
                    let c = Arc::clone(&cursor);
                    device.build_output_stream(
                        &config,
                        move |out: &mut [i32], _| {
                            fill_earcon(out, channels, &s, &c, |x| {
                                (x as f64 * i32::MAX as f64).round() as i32
                            })
                        },
                        err_fn,
                        None,
                    )
                }
                SampleFormat::U16 => {
                    let s = Arc::clone(&samples);
                    let c = Arc::clone(&cursor);
                    device.build_output_stream(
                        &config,
                        move |out: &mut [u16], _| {
                            fill_earcon(out, channels, &s, &c, |x| {
                                ((x + 1.0) * 0.5 * u16::MAX as f32).round() as u16
                            })
                        },
                        err_fn,
                        None,
                    )
                }
                _ => return,
            };
            let Ok(stream) = stream else {
                return;
            };
            if stream.play().is_ok() {
                std::thread::sleep(Duration::from_millis(duration_ms));
            }
            drop(stream);
        });
    if let Err(err) = spawned {
        tracing::debug!("could not spawn earcon thread: {err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_CUES: [Earcon; 5] = [
        Earcon::ListenStart,
        Earcon::ListenStop,
        Earcon::Injected,
        Earcon::Error,
        Earcon::AgentDone,
    ];

    #[test]
    fn zero_sample_rate_returns_empty_for_all_cues() {
        for cue in ALL_CUES {
            assert!(earcon_samples(cue, 0).is_empty(), "{cue:?}");
        }
    }

    #[test]
    fn all_cues_have_bounded_duration_amplitude_and_smooth_endpoints() {
        let rate = 24_000u32;
        for cue in ALL_CUES {
            let samples = earcon_samples(cue, rate);
            let duration_ms = samples.len() as f32 * 1000.0 / rate as f32;
            assert!(
                (40.0..=180.0).contains(&duration_ms),
                "{cue:?} duration_ms={duration_ms}"
            );
            assert!(
                samples.iter().all(|s| s.is_finite() && s.abs() <= 0.12),
                "{cue:?} had out-of-range sample"
            );
            let peak = samples.iter().fold(0.0f32, |acc, s| acc.max(s.abs()));
            assert!((0.05..=0.12).contains(&peak), "{cue:?} peak={peak}");
            assert_eq!(samples[0], 0.0, "{cue:?} start click");
            assert_eq!(*samples.last().unwrap(), 0.0, "{cue:?} end click");
            // Adjacent sample delta stays smooth (no step discontinuities).
            for pair in samples.windows(2) {
                assert!(
                    (pair[1] - pair[0]).abs() < 0.05,
                    "{cue:?} discontinuity: {} -> {}",
                    pair[0],
                    pair[1]
                );
            }
        }
    }

    #[test]
    fn distinct_cues_produce_distinct_waveforms() {
        let rendered: Vec<Vec<f32>> = ALL_CUES
            .iter()
            .map(|&cue| earcon_samples(cue, 16_000))
            .collect();
        for i in 0..rendered.len() {
            for j in (i + 1)..rendered.len() {
                assert_ne!(
                    rendered[i], rendered[j],
                    "{:?} == {:?}",
                    ALL_CUES[i], ALL_CUES[j]
                );
            }
        }
    }

    #[test]
    fn earcon_guard_blocks_overlap_and_resets_on_drop_or_panic() {
        static TEST_FLAG: AtomicBool = AtomicBool::new(false);
        let guard = EarconGuard::try_acquire(&TEST_FLAG).expect("first acquire succeeds");
        assert!(TEST_FLAG.load(Ordering::Acquire));
        assert!(EarconGuard::try_acquire(&TEST_FLAG).is_none());
        drop(guard);
        assert!(!TEST_FLAG.load(Ordering::Acquire));

        let panicked = std::panic::catch_unwind(|| {
            let _guard = EarconGuard::try_acquire(&TEST_FLAG).expect("re-acquire succeeds");
            panic!("simulated audio panic");
        });
        assert!(panicked.is_err());
        assert!(!TEST_FLAG.load(Ordering::Acquire));
        assert!(EarconGuard::try_acquire(&TEST_FLAG).is_some());
    }
}
