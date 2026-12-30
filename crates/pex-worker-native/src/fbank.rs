//! Pure-Rust log-mel filterbank, LFR stacking, Whisper mel spectrogram,
//! and CTC greedy decoding helpers for Wave 1C native ONNX STT engines.
//!
//! Intentionally zero external dependencies (radix-2 Cooley-Tukey FFT +
//! triangular mel bank) so `pex-worker-native` stays lean and self-contained.

use std::f32::consts::PI;
use std::path::Path;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_MELS: usize = 80;
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP: usize = 160;
pub const WHISPER_N_FRAMES: usize = 3000; // 30 s @ 100 fps
pub const KALDI_FFT_SIZE: usize = 512;
pub const KALDI_WIN_LEN: usize = 400; // 25 ms @ 16 kHz
pub const KALDI_HOP: usize = 160; // 10 ms @ 16 kHz

/// Sanitize non-finite samples and clamp to `[-1.0, 1.0]`.
pub fn sanitize_pcm(samples: &[f32]) -> Vec<f32> {
    samples
        .iter()
        .map(|&s| {
            if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

/// In-place iterative radix-2 Cooley-Tukey FFT (`re.len()` must be a power of 2).
fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let angle = -2.0 * PI / len as f32;
        let (w_sin, w_cos) = angle.sin_cos();
        let mut start = 0;
        while start < n {
            let (mut wr, mut wi) = (1.0f32, 0.0f32);
            for k in 0..half {
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let tr = wr * re[v_idx] - wi * im[v_idx];
                let ti = wr * im[v_idx] + wi * re[v_idx];
                re[v_idx] = re[u_idx] - tr;
                im[v_idx] = im[u_idx] - ti;
                re[u_idx] += tr;
                im[u_idx] += ti;
                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
            start += len;
        }
        len <<= 1;
    }
}

fn hz_to_mel_htk(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz_htk(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

/// Build an `[n_mels][n_bins]` triangular HTK mel filterbank.
fn build_mel_filterbank(
    n_mels: usize,
    n_fft: usize,
    sample_rate: usize,
    low_hz: f32,
    high_hz: f32,
) -> Vec<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    let mel_low = hz_to_mel_htk(low_hz);
    let mel_high = hz_to_mel_htk(high_hz);
    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = mel_low + (mel_high - mel_low) * i as f32 / (n_mels + 1) as f32;
        mel_pts.push(mel_to_hz_htk(m));
    }

    let mut bank = vec![vec![0.0f32; n_bins]; n_mels];
    let bin_hz = sample_rate as f32 / n_fft as f32;
    for m in 0..n_mels {
        let left = mel_pts[m];
        let center = mel_pts[m + 1];
        let right = mel_pts[m + 2];
        for (k, weight) in bank[m].iter_mut().enumerate() {
            let freq = k as f32 * bin_hz;
            if freq >= left && freq <= center && center > left {
                *weight = (freq - left) / (center - left);
            } else if freq > center && freq <= right && right > center {
                *weight = (right - freq) / (right - center);
            }
        }
    }
    bank
}

/// Compute Kaldi-compatible 80-bin log-mel fbank features (`[n_frames, 80]`, row-major)
/// with pre-emphasis (0.97), Povey window, and per-utterance mean normalization.
pub fn compute_fbank_80(samples: &[f32]) -> (Vec<f32>, usize) {
    let clean = sanitize_pcm(samples);
    if clean.len() < KALDI_WIN_LEN {
        return (vec![0.0f32; N_MELS], 1);
    }

    let n_frames = (clean.len() - KALDI_WIN_LEN) / KALDI_HOP + 1;
    let window: Vec<f32> = (0..KALDI_WIN_LEN)
        .map(|i| {
            (0.5 - 0.5 * (2.0 * PI * i as f32 / (KALDI_WIN_LEN - 1) as f32).cos())
                .max(0.0)
                .powf(0.85)
        })
        .collect();
    let bank = build_mel_filterbank(N_MELS, KALDI_FFT_SIZE, SAMPLE_RATE, 20.0, 7600.0);
    let n_bins = KALDI_FFT_SIZE / 2 + 1;

    let mut feats = vec![0.0f32; n_frames * N_MELS];
    let mut re = vec![0.0f32; KALDI_FFT_SIZE];
    let mut im = vec![0.0f32; KALDI_FFT_SIZE];
    let mut power = vec![0.0f32; n_bins];

    for f in 0..n_frames {
        let start = f * KALDI_HOP;
        re.fill(0.0);
        im.fill(0.0);
        let mut prev = clean[start];
        for i in 0..KALDI_WIN_LEN {
            let s = clean[start + i];
            let pre = if i == 0 {
                s - 0.97 * s
            } else {
                s - 0.97 * prev
            };
            prev = s;
            re[i] = pre * window[i];
        }
        fft_radix2(&mut re, &mut im);
        for k in 0..n_bins {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        let row = &mut feats[f * N_MELS..(f + 1) * N_MELS];
        for (m, filter) in bank.iter().enumerate() {
            let mut energy = 0.0f32;
            for (k, &w) in filter.iter().enumerate() {
                if w > 0.0 {
                    energy += w * power[k];
                }
            }
            row[m] = energy.max(1.192_092_9e-7).ln();
        }
    }

    // Per-utterance mean normalization (CMN).
    for m in 0..N_MELS {
        let mean: f32 = (0..n_frames).map(|f| feats[f * N_MELS + m]).sum::<f32>() / n_frames as f32;
        for f in 0..n_frames {
            feats[f * N_MELS + m] -= mean;
        }
    }
    (feats, n_frames)
}

/// Apply Low Frame Rate (LFR) stacking (`m` frames stacked, stride `n`) as used
/// by FunASR / SenseVoice / Paraformer (`m = 7, n = 6 -> 560` dims).
pub fn apply_lfr(
    feats: &[f32],
    n_frames: usize,
    n_mels: usize,
    m: usize,
    n: usize,
) -> (Vec<f32>, usize) {
    if n_frames == 0 || m == 0 || n == 0 {
        return (Vec::new(), 0);
    }
    let out_frames = n_frames.div_ceil(n);
    let out_dim = m * n_mels;
    let left_pad = (m - 1) / 2;
    let mut out = Vec::with_capacity(out_frames * out_dim);
    for i in 0..out_frames {
        let center = i * n;
        for j in 0..m {
            let idx = (center + j).saturating_sub(left_pad).min(n_frames - 1);
            out.extend_from_slice(&feats[idx * n_mels..(idx + 1) * n_mels]);
        }
    }
    (out, out_frames)
}

/// Compute Whisper-compatible 80-bin log-mel spectrogram shaped `[80, 3000]`
/// (channel-major, matching `input_features [1, 80, 3000]`).
pub fn compute_whisper_mel_80(samples: &[f32]) -> Vec<f32> {
    let mut clean = sanitize_pcm(samples);
    let max_samples = WHISPER_N_FRAMES * WHISPER_HOP;
    if clean.len() > max_samples {
        clean.truncate(max_samples);
    } else if clean.len() < max_samples {
        clean.resize(max_samples, 0.0);
    }

    // Pad with n_fft / 2 on each side (center=True reflection/zero pad).
    let pad = WHISPER_N_FFT / 2;
    let mut padded = vec![0.0f32; clean.len() + 2 * pad];
    padded[pad..pad + clean.len()].copy_from_slice(&clean);

    // Zero-padded 512-pt FFT for 400-sample Hann window (exact bin scaling approximated via 512-pt bank).
    let n_fft = KALDI_FFT_SIZE;
    let n_bins = n_fft / 2 + 1;
    let window: Vec<f32> = (0..WHISPER_N_FFT)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / WHISPER_N_FFT as f32).cos()))
        .collect();
    let bank = build_mel_filterbank(N_MELS, n_fft, SAMPLE_RATE, 0.0, (SAMPLE_RATE / 2) as f32);

    let mut mel = vec![0.0f32; N_MELS * WHISPER_N_FRAMES];
    let mut re = vec![0.0f32; n_fft];
    let mut im = vec![0.0f32; n_fft];
    let mut power = vec![0.0f32; n_bins];
    let mut global_max = f32::NEG_INFINITY;

    for f in 0..WHISPER_N_FRAMES {
        let start = f * WHISPER_HOP;
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..WHISPER_N_FFT {
            if let Some(&s) = padded.get(start + i) {
                re[i] = s * window[i];
            }
        }
        fft_radix2(&mut re, &mut im);
        for k in 0..n_bins {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        for (m, filter) in bank.iter().enumerate() {
            let mut energy = 0.0f32;
            for (k, &w) in filter.iter().enumerate() {
                if w > 0.0 {
                    energy += w * power[k];
                }
            }
            let val = energy.max(1e-10).log10();
            if val > global_max {
                global_max = val;
            }
            mel[m * WHISPER_N_FRAMES + f] = val;
        }
    }

    let floor = global_max - 8.0;
    for v in &mut mel {
        *v = ((*v).max(floor) + 4.0) / 4.0;
    }
    mel
}

/// Parse sherpa-onnx `tokens.txt` (`<token> <id>` per line) into a dense vec.
pub fn load_tokens_txt(path: &Path) -> Result<Vec<String>, String> {
    const MAX_TOKEN_ID: usize = 2_000_000;
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read tokens file {}: {e}", path.display()))?;
    let mut pairs: Vec<(usize, String)> = Vec::new();
    let mut max_id = 0usize;
    for line in raw.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        let Some((tok, id_str)) = line.rsplit_once(char::is_whitespace) else {
            continue;
        };
        let Ok(id) = id_str.trim().parse::<usize>() else {
            continue;
        };
        if id > MAX_TOKEN_ID {
            return Err(format!(
                "Token id {id} exceeds limit ({MAX_TOKEN_ID}) in {}",
                path.display()
            ));
        }
        max_id = max_id.max(id);
        pairs.push((id, tok.to_string()));
    }
    if pairs.is_empty() {
        return Err(format!("No tokens parsed from {}", path.display()));
    }
    let len = max_id
        .checked_add(1)
        .ok_or_else(|| format!("Token table size overflow in {}", path.display()))?;
    let mut tokens = vec![String::new(); len];
    for (id, tok) in pairs {
        tokens[id] = tok;
    }
    Ok(tokens)
}

/// Greedy CTC decoder: collapses repeated IDs, drops `blank_id` and SenseVoice
/// metadata tokens (`<|...|>`), and normalizes SentencePiece `▁` markers.
pub fn ctc_greedy_decode(
    logits: &[f32],
    n_frames: usize,
    vocab_size: usize,
    tokens: &[String],
    blank_id: usize,
) -> String {
    let Some(expected) = n_frames.checked_mul(vocab_size) else {
        return String::new();
    };
    if n_frames == 0 || vocab_size == 0 || logits.len() < expected {
        return String::new();
    }
    let mut out = String::new();
    let mut prev: Option<usize> = None;
    for f in 0..n_frames {
        let row = &logits[f * vocab_size..(f + 1) * vocab_size];
        let mut best_id: Option<usize> = None;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in row.iter().enumerate() {
            if v.is_finite() && (best_id.is_none() || v > best_val) {
                best_val = v;
                best_id = Some(idx);
            }
        }
        let Some(best_id) = best_id else {
            prev = None;
            continue;
        };
        if prev != Some(best_id)
            && best_id != blank_id
            && let Some(tok) = tokens.get(best_id)
        {
            let t = tok.trim();
            if !t.is_empty() && !(t.starts_with("<|") && t.ends_with("|>")) && t != "<unk>" {
                out.push_str(&tok.replace('▁', " "));
            }
        }
        prev = Some(best_id);
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fbank_and_lfr_shapes_are_finite_and_exact() {
        let pcm: Vec<f32> = (0..16_000)
            .map(|i| 0.2 * (2.0 * PI * 440.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let (feats, n_frames) = compute_fbank_80(&pcm);
        assert_eq!(n_frames, (16_000 - KALDI_WIN_LEN) / KALDI_HOP + 1);
        assert_eq!(feats.len(), n_frames * N_MELS);
        assert!(feats.iter().all(|v| v.is_finite()));

        let (lfr, lfr_frames) = apply_lfr(&feats, n_frames, N_MELS, 7, 6);
        assert_eq!(lfr_frames, (n_frames as f32 / 6.0).ceil() as usize);
        assert_eq!(lfr.len(), lfr_frames * 7 * N_MELS);
    }

    #[test]
    fn whisper_mel_has_exact_80_by_3000_shape() {
        let pcm = vec![0.1f32; 8_000];
        let mel = compute_whisper_mel_80(&pcm);
        assert_eq!(mel.len(), N_MELS * WHISPER_N_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn ctc_greedy_decode_collapses_repeats_and_drops_blanks_and_tags() {
        let tokens = vec![
            "<blk>".into(),
            "<|en|>".into(),
            "▁hello".into(),
            "▁world".into(),
        ];
        // Frames: blank, tag, hello, hello, blank, world
        let logits = vec![
            10.0, 0.0, 0.0, 0.0, // blank
            0.0, 10.0, 0.0, 0.0, // <|en|>
            0.0, 0.0, 10.0, 0.0, // ▁hello
            0.0, 0.0, 10.0, 0.0, // ▁hello (repeat)
            10.0, 0.0, 0.0, 0.0, // blank
            0.0, 0.0, 0.0, 10.0, // ▁world
        ];
        let text = ctc_greedy_decode(&logits, 6, 4, &tokens, 0);
        assert_eq!(text, "hello world");
    }

    #[test]
    fn load_tokens_txt_parses_sparse_and_ordered_lines() {
        let path = std::env::temp_dir().join(format!("pex-tokens-test-{}.txt", std::process::id()));
        std::fs::write(&path, "<blk> 0\n▁hi 2\n▁you 1\n").unwrap();
        let tokens = load_tokens_txt(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(tokens, vec!["<blk>", "▁you", "▁hi"]);
    }

    #[test]
    fn load_tokens_txt_rejects_huge_token_ids() {
        let path =
            std::env::temp_dir().join(format!("pex-tokens-huge-test-{}.txt", std::process::id()));
        std::fs::write(&path, "oops 18446744073709551615\n").unwrap();
        let res = load_tokens_txt(&path);
        let _ = std::fs::remove_file(&path);
        assert!(res.is_err());
    }

    #[test]
    fn ctc_greedy_decode_handles_all_nan_frame_and_non_zero_blank() {
        let tokens = vec!["▁word".into(), "<blk>".into(), "▁ok".into()];
        let logits = vec![
            f32::NAN,
            f32::NAN,
            f32::NAN, // all-NaN frame must not emit token 0
            0.0,
            0.0,
            5.0, // ▁ok
        ];
        assert_eq!(ctc_greedy_decode(&logits, 2, 3, &tokens, 1), "ok");
        assert_eq!(ctc_greedy_decode(&logits, usize::MAX, 3, &tokens, 1), "");
    }
}
