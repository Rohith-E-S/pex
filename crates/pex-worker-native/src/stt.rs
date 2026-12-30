//! Native ONNX speech-to-text (Moonshine) and VAD (Silero v5) inference.
//!
//! Model contracts follow `peteonrails/voxtype`:
//! - Moonshine runs encoder (`[1, N]` f32 @ 16 kHz) + merged KV-cache decoder
//!   with `DECODER_START_TOKEN_ID = 1`, `EOS_TOKEN_ID = 2`, saving step-0
//!   encoder cross-attention KV because cached steps emit empty encoder KV.
//! - AMD MIGraphX 7.2 cannot compile Moonshine's `If` op, so Moonshine stays
//!   on the CPU execution provider unless CUDA/ROCm is explicitly safe.
//! - Silero VAD v5 takes 512-sample chunks @ 16 kHz prepended with 64 context
//!   samples plus recurrent `state [2, 1, 128]` and `sr`.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor};
use tokenizers::Tokenizer;

const DECODER_START_TOKEN_ID: i64 = 1;
const EOS_TOKEN_ID: i64 = 2;
const MAX_TOKENS_PER_SECOND: f32 = 8.0;
const ABSOLUTE_MAX_TOKENS: usize = 512;

/// Native ONNX Moonshine encoder-decoder STT engine.
#[derive(Debug)]
pub struct MoonshineStt {
    encoder: Session,
    decoder: Session,
    tokenizer: Tokenizer,
    encoder_output_name: String,
    decoder_kv_inputs: Vec<String>,
    encoder_kv_inputs: Vec<String>,
    decoder_kv_outputs: Vec<String>,
    encoder_kv_outputs: Vec<String>,
    num_heads: usize,
    head_dim: usize,
    pub backend_label: String,
}

impl MoonshineStt {
    pub fn load(
        environment: &Environment,
        model_id: &str,
        dir: &Path,
        threads: usize,
    ) -> Result<Self, String> {
        let (encoder_path, decoder_path) = resolve_moonshine_files(dir)?;
        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            return Err(format!(
                "Moonshine tokenizer.json missing in {}",
                dir.display()
            ));
        }

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| format!("Failed to load tokenizer {}: {e}", tokenizer_path.display()))?;

        let encoder = build_cpu_session(environment, &encoder_path, threads)?;
        let decoder = build_cpu_session(environment, &decoder_path, threads)?;

        let encoder_output_name = encoder
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "last_hidden_state".to_string());

        let mut kv_inputs: Vec<String> = decoder
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .filter(|n| n.starts_with("past_key_values"))
            .collect();
        kv_inputs.sort();

        let mut kv_outputs: Vec<String> = decoder
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .filter(|n| n.starts_with("present"))
            .collect();
        kv_outputs.sort();

        let decoder_kv_inputs: Vec<String> = kv_inputs
            .iter()
            .filter(|n| n.contains(".decoder."))
            .cloned()
            .collect();
        let encoder_kv_inputs: Vec<String> = kv_inputs
            .iter()
            .filter(|n| n.contains(".encoder."))
            .cloned()
            .collect();
        let decoder_kv_outputs: Vec<String> = kv_outputs
            .iter()
            .filter(|n| n.contains(".decoder."))
            .cloned()
            .collect();
        let encoder_kv_outputs: Vec<String> = kv_outputs
            .iter()
            .filter(|n| n.contains(".encoder."))
            .cloned()
            .collect();

        if decoder_kv_inputs.is_empty() || decoder_kv_outputs.is_empty() {
            return Err(format!(
                "Moonshine decoder {} does not expose expected merged KV-cache slots",
                decoder_path.display()
            ));
        }

        let (num_heads, head_dim) = detect_kv_dims(&decoder, model_id);
        Ok(Self {
            encoder,
            decoder,
            tokenizer,
            encoder_output_name,
            decoder_kv_inputs,
            encoder_kv_inputs,
            decoder_kv_outputs,
            encoder_kv_outputs,
            num_heads,
            head_dim,
            backend_label: "onnx-cpu (moonshine)".to_string(),
        })
    }

    /// Transcribe mono 16 kHz f32 PCM samples with cooperative cancellation.
    pub fn transcribe(&mut self, samples: &[f32], cancel: &AtomicBool) -> Result<String, String> {
        if samples.is_empty() {
            return Err("Empty audio buffer".to_string());
        }
        if cancel.load(Ordering::Acquire) {
            return Err("transcription cancelled".to_string());
        }

        // Sanitize non-finite samples so a single NaN cannot poison the encoder.
        let clean: Vec<f32> = samples
            .iter()
            .map(|&s| {
                if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        let duration_secs = clean.len() as f32 / 16_000.0;

        let input_tensor = Tensor::<f32>::from_array(([1usize, clean.len()], clean))
            .map_err(|e| format!("Failed to build Moonshine encoder input tensor: {e}"))?;

        let mut encoder_outputs = self
            .encoder
            .run(ort::inputs![input_tensor])
            .map_err(|e| format!("Moonshine encoder inference failed: {e}"))?;

        let encoder_hidden = encoder_outputs
            .remove(&self.encoder_output_name)
            .ok_or_else(|| "Moonshine encoder produced no output".to_string())?;
        drop(encoder_outputs);

        let max_tokens =
            ((duration_secs * MAX_TOKENS_PER_SECOND) as usize).clamp(16, ABSOLUTE_MAX_TOKENS);
        let mut generated: Vec<i64> = vec![DECODER_START_TOKEN_ID];
        let mut decoder_kv_cache: Vec<DynValue> = Vec::new();
        let mut encoder_kv_cache: Vec<DynValue> = Vec::new();
        let dummy_size = self.num_heads * self.head_dim;

        for step in 0..max_tokens {
            if cancel.load(Ordering::Acquire) {
                return Err("transcription cancelled".to_string());
            }

            let input_ids = if step == 0 {
                Tensor::<i64>::from_array(([1usize, generated.len()], generated.clone()))
            } else {
                let last = *generated.last().unwrap_or(&DECODER_START_TOKEN_ID);
                Tensor::<i64>::from_array(([1usize, 1usize], vec![last]))
            }
            .map_err(|e| format!("Failed to build input_ids tensor: {e}"))?;

            let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(3 + self.decoder_kv_inputs.len() + self.encoder_kv_inputs.len());
            inputs.push((Cow::Borrowed("input_ids"), input_ids.into()));
            inputs.push((
                Cow::Borrowed("encoder_hidden_states"),
                SessionInputValue::from(&encoder_hidden),
            ));

            if step == 0 {
                for kv_name in &self.decoder_kv_inputs {
                    let dummy = Tensor::<f32>::from_array((
                        [1usize, self.num_heads, 1usize, self.head_dim],
                        vec![0.0f32; dummy_size],
                    ))
                    .map_err(|e| format!("Failed to build dummy decoder KV tensor: {e}"))?;
                    inputs.push((Cow::Borrowed(kv_name.as_str()), dummy.into()));
                }
                for kv_name in &self.encoder_kv_inputs {
                    let dummy = Tensor::<f32>::from_array((
                        [1usize, self.num_heads, 1usize, self.head_dim],
                        vec![0.0f32; dummy_size],
                    ))
                    .map_err(|e| format!("Failed to build dummy encoder KV tensor: {e}"))?;
                    inputs.push((Cow::Borrowed(kv_name.as_str()), dummy.into()));
                }
            } else {
                for (i, kv_name) in self.decoder_kv_inputs.iter().enumerate() {
                    inputs.push((
                        Cow::Borrowed(kv_name.as_str()),
                        SessionInputValue::from(&decoder_kv_cache[i]),
                    ));
                }
                for (i, kv_name) in self.encoder_kv_inputs.iter().enumerate() {
                    inputs.push((
                        Cow::Borrowed(kv_name.as_str()),
                        SessionInputValue::from(&encoder_kv_cache[i]),
                    ));
                }
            }

            let use_cache = Tensor::<bool>::from_array(([1usize], vec![step > 0]))
                .map_err(|e| format!("Failed to build use_cache_branch tensor: {e}"))?;
            inputs.push((Cow::Borrowed("use_cache_branch"), use_cache.into()));

            let mut outputs = self
                .decoder
                .run(inputs)
                .map_err(|e| format!("Moonshine decoder failed at step {step}: {e}"))?;

            let next_token = {
                let logits_val = outputs
                    .get("logits")
                    .ok_or_else(|| "Moonshine decoder produced no 'logits' output".to_string())?;
                let (shape, data) = logits_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Failed to extract Moonshine logits: {e}"))?;
                let slice = last_logits_slice(shape, data, "Moonshine")?;
                argmax(slice).ok_or_else(|| "Empty logits vector".to_string())?
            };

            if next_token == EOS_TOKEN_ID {
                break;
            }
            generated.push(next_token);

            if is_stuck_repeating(&generated[1..]) {
                break;
            }

            let mut next_decoder_kv = Vec::with_capacity(self.decoder_kv_outputs.len());
            for name in &self.decoder_kv_outputs {
                if let Some(val) = outputs.remove(name.as_str()) {
                    next_decoder_kv.push(val);
                }
            }
            if next_decoder_kv.len() != self.decoder_kv_inputs.len() {
                return Err(format!(
                    "Moonshine decoder KV output count mismatch: got {}, expected {}",
                    next_decoder_kv.len(),
                    self.decoder_kv_inputs.len()
                ));
            }
            decoder_kv_cache = next_decoder_kv;

            if step == 0 {
                let mut enc_kv = Vec::with_capacity(self.encoder_kv_outputs.len());
                for name in &self.encoder_kv_outputs {
                    if let Some(val) = outputs.remove(name.as_str()) {
                        enc_kv.push(val);
                    }
                }
                if enc_kv.len() != self.encoder_kv_inputs.len() {
                    return Err(format!(
                        "Moonshine encoder KV output count mismatch: got {}, expected {}",
                        enc_kv.len(),
                        self.encoder_kv_inputs.len()
                    ));
                }
                encoder_kv_cache = enc_kv;
            }
        }

        let token_ids: Vec<u32> = generated.iter().skip(1).map(|&id| id as u32).collect();
        let text = self
            .tokenizer
            .decode(&token_ids, true)
            .map_err(|e| format!("Moonshine tokenizer decode failed: {e}"))?;
        Ok(text.trim().to_string())
    }
}

/// Native ONNX Silero VAD v5 engine (512 samples @ 16 kHz per frame).
#[derive(Debug)]
pub struct SileroVadOnnx {
    session: Session,
    state: Vec<f32>,
    context: Vec<f32>,
    pub backend_label: String,
}

impl SileroVadOnnx {
    pub const CHUNK_SAMPLES: usize = 512;
    const CONTEXT_SAMPLES: usize = 64;
    const STATE_SIZE: usize = 2 * 128;

    pub fn load(
        environment: &Environment,
        model_path: &Path,
        threads: usize,
    ) -> Result<Self, String> {
        let session = build_cpu_session(environment, model_path, threads.clamp(1, 2))?;
        Ok(Self {
            session,
            state: vec![0.0; Self::STATE_SIZE],
            context: vec![0.0; Self::CONTEXT_SAMPLES],
            backend_label: "onnx-cpu (silero-vad-v5)".to_string(),
        })
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }

    /// Return speech probability in `[0.0, 1.0]` for one 512-sample 16 kHz frame.
    #[allow(dead_code)]
    pub fn score_chunk(&mut self, chunk: &[f32]) -> Result<f32, String> {
        if chunk.len() != Self::CHUNK_SAMPLES {
            return Err(format!(
                "Silero VAD v5 expects {} samples per chunk, got {}",
                Self::CHUNK_SAMPLES,
                chunk.len()
            ));
        }
        let mut frame = Vec::with_capacity(Self::CONTEXT_SAMPLES + Self::CHUNK_SAMPLES);
        frame.extend_from_slice(&self.context);
        frame.extend(chunk.iter().map(|&s| {
            if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        }));
        self.context
            .copy_from_slice(&frame[frame.len() - Self::CONTEXT_SAMPLES..]);

        let input_tensor = Tensor::<f32>::from_array(([1usize, frame.len()], frame))
            .map_err(|e| format!("Failed to build Silero input tensor: {e}"))?;
        let state_tensor =
            Tensor::<f32>::from_array(([2usize, 1usize, 128usize], self.state.clone()))
                .map_err(|e| format!("Failed to build Silero state tensor: {e}"))?;
        let sr_tensor = Tensor::<i64>::from_array(([1usize], vec![16_000i64]))
            .map_err(|e| format!("Failed to build Silero sr tensor: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![
                "input" => input_tensor,
                "state" => state_tensor,
                "sr" => sr_tensor,
            ])
            .map_err(|e| format!("Silero VAD inference failed: {e}"))?;

        let raw_prob = match outputs.get("output") {
            Some(v) => v,
            None => return Err("Silero VAD missing 'output' tensor".to_string()),
        }
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("Failed to extract Silero probability: {e}"))?
        .1
        .first()
        .copied()
        .unwrap_or(0.0);
        let prob = if raw_prob.is_finite() {
            raw_prob.clamp(0.0, 1.0)
        } else {
            0.0
        };

        if let Some(next_state) = outputs.get("stateN") {
            let data = next_state
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Failed to extract Silero stateN: {e}"))?
                .1;
            if data.len() == self.state.len() && data.iter().all(|v| v.is_finite()) {
                self.state.copy_from_slice(data);
            }
        }
        Ok(prob)
    }
}

fn resolve_moonshine_files(dir: &Path) -> Result<(PathBuf, PathBuf), String> {
    let enc_q = dir.join("encoder_model_quantized.onnx");
    let dec_q = dir.join("decoder_model_merged_quantized.onnx");
    if enc_q.is_file() && dec_q.is_file() {
        return Ok((enc_q, dec_q));
    }
    let enc = dir.join("encoder_model.onnx");
    let dec = dir.join("decoder_model_merged.onnx");
    if enc.is_file() && dec.is_file() {
        return Ok((enc, dec));
    }
    Err(format!(
        "Moonshine model files missing in {} (expected encoder_model[_quantized].onnx + decoder_model_merged[_quantized].onnx)",
        dir.display()
    ))
}

fn build_cpu_session(
    environment: &Environment,
    model_path: &Path,
    threads: usize,
) -> Result<Session, String> {
    Session::builder(environment)
        .map_err(|e| format!("Cannot create ONNX session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("Cannot set ONNX optimization level: {e}"))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| format!("Cannot set ONNX intra threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("Cannot set ONNX inter threads: {e}"))?
        .commit_from_file(model_path)
        .map_err(|e| format!("Cannot load ONNX model {}: {e}", model_path.display()))
}

fn detect_kv_dims(decoder: &Session, model_id: &str) -> (usize, usize) {
    for input in decoder.inputs() {
        if input.name().starts_with("past_key_values")
            && let Some(shape) = input.dtype().tensor_shape()
            && shape.len() == 4
            && shape[1] > 0
            && shape[3] > 0
        {
            return (shape[1] as usize, shape[3] as usize);
        }
    }
    if model_id.contains("tiny") {
        (6, 44)
    } else {
        (8, 52)
    }
}

fn last_logits_slice<'a>(shape: &[i64], data: &'a [f32], model: &str) -> Result<&'a [f32], String> {
    match shape.len() {
        3 => {
            let seq_len = usize::try_from(shape[1])
                .map_err(|_| format!("Invalid {model} logits seq_len: {shape:?}"))?;
            let vocab = usize::try_from(shape[2])
                .map_err(|_| format!("Invalid {model} logits vocab: {shape:?}"))?;
            let last = seq_len
                .checked_sub(1)
                .ok_or_else(|| format!("{model} logits seq_len is zero"))?;
            let offset = last
                .checked_mul(vocab)
                .ok_or_else(|| format!("{model} logits offset overflow"))?;
            let end = offset
                .checked_add(vocab)
                .ok_or_else(|| format!("{model} logits end overflow"))?;
            data.get(offset..end)
                .ok_or_else(|| format!("{model} logits slice out of bounds"))
        }
        2 => {
            let vocab = usize::try_from(shape[1])
                .map_err(|_| format!("Invalid {model} logits vocab: {shape:?}"))?;
            data.get(..vocab)
                .ok_or_else(|| format!("{model} logits slice out of bounds"))
        }
        _ => Err(format!("Unexpected {model} logits shape: {shape:?}")),
    }
}

fn argmax(logits: &[f32]) -> Option<i64> {
    let mut best: Option<(usize, f32)> = None;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && best.is_none_or(|(_, bv)| v > bv) {
            best = Some((idx, v));
        }
    }
    best.map(|(idx, _)| idx as i64)
}

/// Detect degenerate greedy repetition loops (same token 4x or 2-3 token cycle 3x).
fn is_stuck_repeating(tokens: &[i64]) -> bool {
    let n = tokens.len();
    if n >= 4
        && tokens[n - 1] == tokens[n - 2]
        && tokens[n - 2] == tokens[n - 3]
        && tokens[n - 3] == tokens[n - 4]
    {
        return true;
    }
    for period in 2..=3 {
        if n >= period * 3
            && tokens[n - period..n] == tokens[n - 2 * period..n - period]
            && tokens[n - period..n] == tokens[n - 3 * period..n - 2 * period]
        {
            return true;
        }
    }
    false
}

/// Native ONNX Parakeet TDT STT engine (built-in punctuation & capitalization).
#[cfg(feature = "parakeet")]
pub struct ParakeetStt {
    model: parakeet_rs::ParakeetTDT,
    pub backend_label: String,
}

#[cfg(feature = "parakeet")]
impl std::fmt::Debug for ParakeetStt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParakeetStt")
            .field("backend_label", &self.backend_label)
            .finish()
    }
}

#[cfg(feature = "parakeet")]
fn parakeet_cpu_config(environment: &Environment, threads: usize) -> parakeet_rs::ExecutionConfig {
    let mut cfg = parakeet_rs::ExecutionConfig::new()
        .with_execution_provider(parakeet_rs::ExecutionProvider::Cpu)
        .with_intra_threads(threads.max(1))
        .with_inter_threads(1);
    cfg.environment = Some(environment.clone());
    cfg
}

#[cfg(feature = "parakeet")]
impl ParakeetStt {
    pub fn load(environment: &Environment, dir: &Path, threads: usize) -> Result<Self, String> {
        let cfg = parakeet_cpu_config(environment, threads);
        let model = parakeet_rs::ParakeetTDT::from_pretrained(dir, Some(cfg))
            .map_err(|e| format!("Failed to load Parakeet TDT from {}: {e}", dir.display()))?;
        Ok(Self {
            model,
            backend_label: "onnx-cpu (parakeet-tdt)".to_string(),
        })
    }

    pub fn transcribe(&mut self, samples: &[f32]) -> Result<String, String> {
        use parakeet_rs::Transcriber as _;
        if samples.is_empty() {
            return Err("Empty audio buffer".to_string());
        }
        let clean: Vec<f32> = samples
            .iter()
            .map(|&s| {
                if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        let res = self
            .model
            .transcribe_samples(clean, 16_000, 1, None)
            .map_err(|e| format!("Parakeet transcription failed: {e}"))?;
        Ok(res.text.trim().to_string())
    }
}

/// Native ONNX Cohere Transcribe STT engine (14 languages, punctuated).
#[cfg(feature = "parakeet")]
pub struct CohereStt {
    model: parakeet_rs::CohereASR,
    pub backend_label: String,
}

#[cfg(feature = "parakeet")]
impl std::fmt::Debug for CohereStt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CohereStt")
            .field("backend_label", &self.backend_label)
            .finish()
    }
}

#[cfg(feature = "parakeet")]
impl CohereStt {
    pub fn load(environment: &Environment, dir: &Path, threads: usize) -> Result<Self, String> {
        let cfg = parakeet_cpu_config(environment, threads);
        let model = parakeet_rs::CohereASR::from_pretrained(dir, Some(cfg)).map_err(|e| {
            format!(
                "Failed to load Cohere Transcribe from {}: {e}",
                dir.display()
            )
        })?;
        Ok(Self {
            model,
            backend_label: "onnx-cpu (cohere-transcribe)".to_string(),
        })
    }

    pub fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
    ) -> Result<String, String> {
        if samples.is_empty() {
            return Err("Empty audio buffer".to_string());
        }
        let clean: Vec<f32> = samples
            .iter()
            .map(|&s| {
                if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        let res = self
            .model
            .transcribe(&clean, language, parakeet_rs::TranscriptMode::Clean, None)
            .map_err(|e| format!("Cohere transcription failed: {e}"))?;
        Ok(res.text.trim().to_string())
    }
}

/// Native ONNX CTC speech-to-text backend covering sherpa-onnx exported
/// SenseVoice, Paraformer, Dolphin, and Omnilingual models.
#[derive(Debug)]
pub struct SherpaCtcStt {
    session: Session,
    tokens: Vec<String>,
    input_name: String,
    length_input_name: Option<String>,
    language_input_name: Option<String>,
    textnorm_input_name: Option<String>,
    output_name: String,
    use_lfr: bool,
    blank_id: usize,
    pub backend_label: String,
}

impl SherpaCtcStt {
    pub fn load(
        environment: &Environment,
        model_id: &str,
        dir: &Path,
        threads: usize,
        use_lfr: bool,
    ) -> Result<Self, String> {
        let model_path = ["model.int8.onnx", "model.onnx"]
            .into_iter()
            .map(|f| dir.join(f))
            .find(|p| p.is_file())
            .ok_or_else(|| {
                format!(
                    "CTC model file missing in {} (expected model.int8.onnx or model.onnx)",
                    dir.display()
                )
            })?;
        let tokens_path = dir.join("tokens.txt");
        if !tokens_path.is_file() {
            return Err(format!("tokens.txt missing in {}", dir.display()));
        }
        let tokens = crate::fbank::load_tokens_txt(&tokens_path)?;
        let blank_id = tokens
            .iter()
            .position(|t| t == "<blk>" || t == "<blank>" || t == "<pad>")
            .unwrap_or(0);
        let session = build_cpu_session(environment, &model_path, threads)?;

        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let input_name = input_names
            .iter()
            .find(|n| matches!(n.as_str(), "x" | "speech" | "audio_signal"))
            .or_else(|| input_names.first())
            .cloned()
            .ok_or_else(|| format!("Model '{model_id}' exposes no ONNX inputs"))?;
        let length_input_name = input_names
            .iter()
            .find(|n| matches!(n.as_str(), "x_length" | "speech_lengths" | "length"))
            .cloned();
        let language_input_name = input_names
            .iter()
            .find(|n| n.as_str() == "language")
            .cloned();
        let textnorm_input_name = input_names
            .iter()
            .find(|n| n.as_str() == "textnorm")
            .cloned();
        let output_name = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .ok_or_else(|| format!("Model '{model_id}' exposes no ONNX outputs"))?;

        Ok(Self {
            session,
            tokens,
            input_name,
            length_input_name,
            language_input_name,
            textnorm_input_name,
            output_name,
            use_lfr,
            blank_id,
            backend_label: format!("onnx-cpu ({model_id})"),
        })
    }

    pub fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        cancel: &AtomicBool,
    ) -> Result<String, String> {
        if samples.is_empty() {
            return Err("Empty audio buffer".to_string());
        }
        if cancel.load(Ordering::Acquire) {
            return Err("transcription cancelled".to_string());
        }
        let (raw_feats, raw_frames) = crate::fbank::compute_fbank_80(samples);
        let (feats, n_frames, feat_dim) = if self.use_lfr {
            let (lfr, lfr_frames) =
                crate::fbank::apply_lfr(&raw_feats, raw_frames, crate::fbank::N_MELS, 7, 6);
            (lfr, lfr_frames, 7 * crate::fbank::N_MELS)
        } else {
            (raw_feats, raw_frames, crate::fbank::N_MELS)
        };
        if cancel.load(Ordering::Acquire) {
            return Err("transcription cancelled".to_string());
        }
        let x = Tensor::<f32>::from_array(([1usize, n_frames, feat_dim], feats))
            .map_err(|e| format!("Failed to build CTC feature tensor: {e}"))?;
        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            vec![(Cow::Borrowed(self.input_name.as_str()), x.into())];
        if let Some(len_name) = &self.length_input_name {
            let n_frames_i32 = i32::try_from(n_frames)
                .map_err(|_| format!("CTC frame count exceeds i32::MAX: {n_frames}"))?;
            let len_t = Tensor::<i32>::from_array(([1usize], vec![n_frames_i32]))
                .map_err(|e| format!("Failed to build CTC length tensor: {e}"))?;
            inputs.push((Cow::Borrowed(len_name.as_str()), len_t.into()));
        }
        if let Some(lang_name) = &self.language_input_name {
            // SenseVoice language IDs: 0=auto, 3=zh, 4=en, 7=yue, 11=ja, 12=ko
            let lang_id: i32 = match language.unwrap_or("auto") {
                "zh" => 3,
                "en" => 4,
                "yue" => 7,
                "ja" => 11,
                "ko" => 12,
                _ => 0,
            };
            let lang_t = Tensor::<i32>::from_array(([1usize], vec![lang_id]))
                .map_err(|e| format!("Failed to build SenseVoice language tensor: {e}"))?;
            inputs.push((Cow::Borrowed(lang_name.as_str()), lang_t.into()));
        }
        if let Some(norm_name) = &self.textnorm_input_name {
            // SenseVoice: 14 = with ITN/punctuation, 15 = without ITN.
            let norm_t = Tensor::<i32>::from_array(([1usize], vec![14i32]))
                .map_err(|e| format!("Failed to build SenseVoice textnorm tensor: {e}"))?;
            inputs.push((Cow::Borrowed(norm_name.as_str()), norm_t.into()));
        }

        let outputs = self
            .session
            .run(inputs)
            .map_err(|e| format!("CTC inference failed ({}): {e}", self.backend_label))?;
        let logits_val = outputs
            .get(self.output_name.as_str())
            .ok_or_else(|| format!("CTC output '{}' missing", self.output_name))?;
        let (shape, data) = logits_val
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Failed to extract CTC logits: {e}"))?;
        let (out_frames, vocab_size) = match shape.len() {
            3 => (
                usize::try_from(shape[1])
                    .map_err(|_| format!("Invalid CTC logits shape: {shape:?}"))?,
                usize::try_from(shape[2])
                    .map_err(|_| format!("Invalid CTC logits shape: {shape:?}"))?,
            ),
            2 => (
                usize::try_from(shape[0])
                    .map_err(|_| format!("Invalid CTC logits shape: {shape:?}"))?,
                usize::try_from(shape[1])
                    .map_err(|_| format!("Invalid CTC logits shape: {shape:?}"))?,
            ),
            _ => return Err(format!("Unexpected CTC logits shape: {shape:?}")),
        };
        Ok(crate::fbank::ctc_greedy_decode(
            data,
            out_frames,
            vocab_size,
            &self.tokens,
            self.blank_id,
        ))
    }
}

/// Native ONNX Whisper encoder-decoder STT engine (`whisper-*-en-onnx`).
#[derive(Debug)]
pub struct WhisperOnnxStt {
    encoder: Session,
    decoder: Session,
    tokenizer: Tokenizer,
    encoder_output_name: String,
    decoder_kv_inputs: Vec<String>,
    encoder_kv_inputs: Vec<String>,
    decoder_kv_outputs: Vec<String>,
    encoder_kv_outputs: Vec<String>,
    num_heads: usize,
    head_dim: usize,
    sot_token: i64,
    eos_token: i64,
    no_timestamps_token: i64,
    pub backend_label: String,
}

impl WhisperOnnxStt {
    pub fn load(
        environment: &Environment,
        model_id: &str,
        dir: &Path,
        threads: usize,
    ) -> Result<Self, String> {
        let (encoder_path, decoder_path) = resolve_moonshine_files(dir)?;
        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            return Err(format!(
                "Whisper tokenizer.json missing in {}",
                dir.display()
            ));
        }
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| format!("Failed to load Whisper tokenizer: {e}"))?;
        let encoder = build_cpu_session(environment, &encoder_path, threads)?;
        let decoder = build_cpu_session(environment, &decoder_path, threads)?;
        let encoder_output_name = encoder
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "last_hidden_state".to_string());

        let mut kv_inputs: Vec<String> = decoder
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .filter(|n| n.starts_with("past_key_values"))
            .collect();
        kv_inputs.sort();
        let mut kv_outputs: Vec<String> = decoder
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .filter(|n| n.starts_with("present"))
            .collect();
        kv_outputs.sort();

        let decoder_kv_inputs: Vec<String> = kv_inputs
            .iter()
            .filter(|n| n.contains(".decoder."))
            .cloned()
            .collect();
        let encoder_kv_inputs: Vec<String> = kv_inputs
            .iter()
            .filter(|n| n.contains(".encoder."))
            .cloned()
            .collect();
        let decoder_kv_outputs: Vec<String> = kv_outputs
            .iter()
            .filter(|n| n.contains(".decoder."))
            .cloned()
            .collect();
        let encoder_kv_outputs: Vec<String> = kv_outputs
            .iter()
            .filter(|n| n.contains(".encoder."))
            .cloned()
            .collect();
        if decoder_kv_inputs.is_empty() || decoder_kv_outputs.is_empty() {
            return Err(format!(
                "Whisper decoder {} does not expose expected merged KV-cache slots",
                decoder_path.display()
            ));
        }

        let (num_heads, head_dim) = detect_kv_dims(&decoder, model_id);
        let sot_token = tokenizer
            .token_to_id("<|startoftranscript|>")
            .map(i64::from)
            .unwrap_or(50257);
        let eos_token = tokenizer
            .token_to_id("<|endoftext|>")
            .map(i64::from)
            .unwrap_or(50256);
        let no_timestamps_token = tokenizer
            .token_to_id("<|notimestamps|>")
            .map(i64::from)
            .unwrap_or(50362);

        Ok(Self {
            encoder,
            decoder,
            tokenizer,
            encoder_output_name,
            decoder_kv_inputs,
            encoder_kv_inputs,
            decoder_kv_outputs,
            encoder_kv_outputs,
            num_heads,
            head_dim,
            sot_token,
            eos_token,
            no_timestamps_token,
            backend_label: format!("onnx-cpu ({model_id})"),
        })
    }

    pub fn transcribe(&mut self, samples: &[f32], cancel: &AtomicBool) -> Result<String, String> {
        if samples.is_empty() {
            return Err("Empty audio buffer".to_string());
        }
        if cancel.load(Ordering::Acquire) {
            return Err("transcription cancelled".to_string());
        }
        let mel = crate::fbank::compute_whisper_mel_80(samples);
        let input_features = Tensor::<f32>::from_array((
            [1usize, crate::fbank::N_MELS, crate::fbank::WHISPER_N_FRAMES],
            mel,
        ))
        .map_err(|e| format!("Failed to build Whisper input_features tensor: {e}"))?;
        let mut encoder_outputs = self
            .encoder
            .run(ort::inputs!["input_features" => input_features])
            .map_err(|e| format!("Whisper encoder inference failed: {e}"))?;
        let encoder_hidden = encoder_outputs
            .remove(&self.encoder_output_name)
            .ok_or_else(|| "Whisper encoder produced no output".to_string())?;
        drop(encoder_outputs);

        let mut prompt = vec![self.sot_token, self.no_timestamps_token];
        if let Some(transcribe_id) = self.tokenizer.token_to_id("<|transcribe|>") {
            prompt = vec![
                self.sot_token,
                i64::from(transcribe_id),
                self.no_timestamps_token,
            ];
        }
        let prompt_len = prompt.len();
        let mut generated = prompt;
        let mut decoder_kv_cache: Vec<DynValue> = Vec::new();
        let mut encoder_kv_cache: Vec<DynValue> = Vec::new();
        let dummy_size = self.num_heads * self.head_dim;

        for step in 0..224 {
            if cancel.load(Ordering::Acquire) {
                return Err("transcription cancelled".to_string());
            }
            let input_ids = if step == 0 {
                Tensor::<i64>::from_array(([1usize, generated.len()], generated.clone()))
            } else {
                let last = *generated.last().unwrap_or(&self.sot_token);
                Tensor::<i64>::from_array(([1usize, 1usize], vec![last]))
            }
            .map_err(|e| format!("Failed to build Whisper input_ids tensor: {e}"))?;

            let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(3 + self.decoder_kv_inputs.len() + self.encoder_kv_inputs.len());
            inputs.push((Cow::Borrowed("input_ids"), input_ids.into()));
            inputs.push((
                Cow::Borrowed("encoder_hidden_states"),
                SessionInputValue::from(&encoder_hidden),
            ));

            if step == 0 {
                for kv_name in &self.decoder_kv_inputs {
                    let dummy = Tensor::<f32>::from_array((
                        [1usize, self.num_heads, 1usize, self.head_dim],
                        vec![0.0f32; dummy_size],
                    ))
                    .map_err(|e| format!("Failed to build dummy Whisper decoder KV: {e}"))?;
                    inputs.push((Cow::Borrowed(kv_name.as_str()), dummy.into()));
                }
                for kv_name in &self.encoder_kv_inputs {
                    let dummy = Tensor::<f32>::from_array((
                        [1usize, self.num_heads, 1usize, self.head_dim],
                        vec![0.0f32; dummy_size],
                    ))
                    .map_err(|e| format!("Failed to build dummy Whisper encoder KV: {e}"))?;
                    inputs.push((Cow::Borrowed(kv_name.as_str()), dummy.into()));
                }
            } else {
                for (i, kv_name) in self.decoder_kv_inputs.iter().enumerate() {
                    inputs.push((
                        Cow::Borrowed(kv_name.as_str()),
                        SessionInputValue::from(&decoder_kv_cache[i]),
                    ));
                }
                for (i, kv_name) in self.encoder_kv_inputs.iter().enumerate() {
                    inputs.push((
                        Cow::Borrowed(kv_name.as_str()),
                        SessionInputValue::from(&encoder_kv_cache[i]),
                    ));
                }
            }

            let use_cache = Tensor::<bool>::from_array(([1usize], vec![step > 0]))
                .map_err(|e| format!("Failed to build Whisper use_cache_branch tensor: {e}"))?;
            inputs.push((Cow::Borrowed("use_cache_branch"), use_cache.into()));

            let mut outputs = self
                .decoder
                .run(inputs)
                .map_err(|e| format!("Whisper decoder failed at step {step}: {e}"))?;

            let next_token = {
                let logits_val = outputs
                    .get("logits")
                    .ok_or_else(|| "Whisper decoder produced no 'logits' output".to_string())?;
                let (shape, data) = logits_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Failed to extract Whisper logits: {e}"))?;
                let slice = last_logits_slice(shape, data, "Whisper")?;
                argmax(slice).ok_or_else(|| "Empty Whisper logits vector".to_string())?
            };
            if next_token == self.eos_token {
                break;
            }
            generated.push(next_token);
            if is_stuck_repeating(&generated[prompt_len..]) {
                break;
            }

            let mut next_decoder_kv = Vec::with_capacity(self.decoder_kv_outputs.len());
            for name in &self.decoder_kv_outputs {
                if let Some(val) = outputs.remove(name.as_str()) {
                    next_decoder_kv.push(val);
                }
            }
            if next_decoder_kv.len() != self.decoder_kv_inputs.len() {
                return Err(format!(
                    "Whisper decoder KV output count mismatch: got {}, expected {}",
                    next_decoder_kv.len(),
                    self.decoder_kv_inputs.len()
                ));
            }
            decoder_kv_cache = next_decoder_kv;
            if step == 0 {
                let mut enc_kv = Vec::with_capacity(self.encoder_kv_outputs.len());
                for name in &self.encoder_kv_outputs {
                    if let Some(val) = outputs.remove(name.as_str()) {
                        enc_kv.push(val);
                    }
                }
                if enc_kv.len() != self.encoder_kv_inputs.len() {
                    return Err(format!(
                        "Whisper encoder KV output count mismatch: got {}, expected {}",
                        enc_kv.len(),
                        self.encoder_kv_inputs.len()
                    ));
                }
                encoder_kv_cache = enc_kv;
            }
        }

        let token_ids: Vec<u32> = generated
            .iter()
            .skip(prompt_len)
            .map(|&id| id as u32)
            .collect();
        let text = self
            .tokenizer
            .decode(&token_ids, true)
            .map_err(|e| format!("Whisper tokenizer decode failed: {e}"))?;
        Ok(text.trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_guard_catches_loops_without_false_positives() {
        assert!(!is_stuck_repeating(&[10, 11, 12, 13]));
        assert!(is_stuck_repeating(&[7, 7, 7, 7]));
        assert!(is_stuck_repeating(&[4, 9, 4, 9, 4, 9]));
        assert!(is_stuck_repeating(&[1, 2, 3, 1, 2, 3, 1, 2, 3]));
        assert!(!is_stuck_repeating(&[1, 2, 1, 2, 3]));
    }

    #[test]
    fn argmax_ignores_nans() {
        assert_eq!(argmax(&[f32::NAN, 0.1, 2.5, f32::NEG_INFINITY]), Some(2));
        assert_eq!(argmax(&[f32::NAN, f32::NAN]), None);
    }

    #[test]
    fn last_logits_slice_rejects_invalid_shapes() {
        let data = [1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(
            last_logits_slice(&[1, 2, 2], &data, "test").unwrap(),
            &[3.0, 4.0]
        );
        assert!(last_logits_slice(&[1, 0, 2], &data, "test").is_err());
        assert!(last_logits_slice(&[1, -1, 2], &data, "test").is_err());
        assert!(last_logits_slice(&[1, 2, -2], &data, "test").is_err());
    }
}
