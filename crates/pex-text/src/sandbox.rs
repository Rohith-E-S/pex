//! Restricted QuickJS execution for per-user speech hooks.

use pex_core::{PexError, config::PexConfig};
use rquickjs::{CatchResultExt, Context, Runtime};
use serde::Deserialize;
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

/// Values supplied to an `onBeforeSpeak` hook.
#[derive(Debug, Clone)]
pub struct SpeakHookContext {
    pub app_id: Option<String>,
    pub source: String,
    pub voice: String,
    pub model_id: String,
    pub speed: f32,
}

/// Values returned by an `onBeforeSpeak` hook.
#[derive(Debug, Clone, PartialEq)]
pub struct HookOutcome {
    pub text: String,
    pub voice: Option<String>,
    pub model_id: Option<String>,
    pub speed: Option<f32>,
    pub skip: bool,
}

impl HookOutcome {
    fn passthrough(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            voice: None,
            model_id: None,
            speed: None,
            skip: false,
        }
    }
}

/// Path to the preferred user hook configuration file.
pub fn config_ts_path() -> PathBuf {
    PexConfig::config_dir().join("pex.config.ts")
}

/// Remove the TypeScript syntax commonly used in a small user config file.
/// This intentionally handles only declarations and annotations, not arbitrary TS.
pub fn transpile_ts_config(source: &str) -> String {
    let mut js = source.to_owned();
    for (pattern, replacement) in [
        (r"(?m)^\s*import\s+type\s+[^;\n]+;?\s*", ""),
        (
            r"(?s)\binterface\s+[A-Za-z_$][\w$]*(?:\s+extends\s+[^\{]+)?\s*\{.*?\}\s*",
            "",
        ),
        (
            r"(?m)^\s*type\s+[A-Za-z_$][\w$]*(?:\s*<[^>]*>)?\s*=\s*[^;\n]+;?\s*",
            "",
        ),
        (r"(?m)^\s*export\s+\{[^}]*\};?\s*", ""),
        (r"\bexport\s+default\s+", "globalThis.__pex_config = "),
    ] {
        if let Ok(re) = regex::Regex::new(pattern) {
            js = re.replace_all(&js, replacement).into_owned();
        }
    }

    // Parameter annotations and return annotations with TypeScript types (no lookahead in `regex`).
    let param_re = regex::Regex::new(
        r"([,(]\s*[A-Za-z_$][\w$]*\s*):\s*[A-Za-z_$][\w$<>\[\]\s|]*(?P<end>[,)=])",
    )
    .expect("valid param regex");
    loop {
        let next = param_re.replace_all(&js, "$1$end").into_owned();
        if next == js {
            break;
        }
        js = next;
    }
    let ret_re =
        regex::Regex::new(r"(\))\s*:\s*[A-Za-z_$][\w$<>\[\]\s|]*(\{)").expect("valid return regex");
    js = ret_re.replace_all(&js, "$1 $2").into_owned();
    js
}

/// Execute the hook in an isolated, resource-limited QuickJS runtime.
pub fn run_before_speak_hook(
    script_source: &str,
    text: &str,
    hook_ctx: &SpeakHookContext,
) -> pex_core::Result<HookOutcome> {
    let runtime = Runtime::new().map_err(js_error)?;
    runtime.set_memory_limit(16 * 1024 * 1024);
    runtime.set_max_stack_size(512 * 1024);
    let deadline = Instant::now() + Duration::from_secs(1);
    runtime.set_interrupt_handler(Some(Box::new(move || Instant::now() >= deadline)));

    let context = Context::full(&runtime).map_err(js_error)?;
    let result = context.with(|ctx| {
        let script = format!("{}\n; void 0;", transpile_ts_config(script_source));
        ctx.eval::<(), _>(script)
            .catch(&ctx)
            .map_err(js_error)?;
        let input = serde_json::json!({
            "appId": hook_ctx.app_id,
            "source": hook_ctx.source,
            "voice": hook_ctx.voice,
            "modelId": hook_ctx.model_id,
            "speed": hook_ctx.speed,
        });
        let input_json = serde_json::to_string(&input).map_err(|e| PexError::Config(e.to_string()))?;
        let text_json = serde_json::to_string(text).map_err(|e| PexError::Config(e.to_string()))?;
        let invoke = format!(
            "JSON.stringify((() => {{ const c = globalThis.__pex_config; const h = c && c.onBeforeSpeak || globalThis.onBeforeSpeak; if (typeof h !== 'function') return null; const r = h({text_json}, {input_json}); return r == null ? null : r; }})())"
        );
        let serialized: String = ctx
            .eval(invoke)
            .catch(&ctx)
            .map_err(js_error)?;
        let value: serde_json::Value = serde_json::from_str(&serialized)
            .map_err(|e| PexError::Config(format!("invalid hook result: {e}")))?;
        outcome_from_value(value, text)
    });
    result
}

/// Load and run the user hook if a config file exists, otherwise pass text through.
///
/// Fail-soft: an unreadable, throwing, or timed-out hook must not fail speech,
/// so any hook error is logged and the original text passes through unchanged.
/// [`run_before_speak_hook`] remains strict for callers/tests that want the error.
pub fn maybe_run_before_speak(text: &str, ctx: &SpeakHookContext) -> pex_core::Result<HookOutcome> {
    let ts_path = config_ts_path();
    let path = if ts_path.exists() {
        ts_path
    } else {
        ts_path.with_extension("js")
    };
    Ok(maybe_run_from(&path, text, ctx))
}

/// Run the hook at `path` if present; on any failure, log and pass text through.
pub fn maybe_run_from(path: &Path, text: &str, ctx: &SpeakHookContext) -> HookOutcome {
    if !path.exists() {
        return HookOutcome::passthrough(text);
    }
    let result = std::fs::read_to_string(path)
        .map_err(|e| PexError::Config(e.to_string()))
        .and_then(|source| run_before_speak_hook(&source, text, ctx));
    match result {
        Ok(outcome) => outcome,
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "before-speak hook failed; speaking the original text"
            );
            HookOutcome::passthrough(text)
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct HookObject {
    text: Option<String>,
    voice: Option<String>,
    model_id: Option<String>,
    speed: Option<f32>,
    #[serde(default)]
    skip: bool,
}

fn outcome_from_value(value: serde_json::Value, original: &str) -> pex_core::Result<HookOutcome> {
    match value {
        serde_json::Value::Null => Ok(HookOutcome::passthrough(original)),
        serde_json::Value::String(text) => Ok(HookOutcome {
            text,
            ..HookOutcome::passthrough(original)
        }),
        value @ serde_json::Value::Object(_) => {
            let result: HookObject = serde_json::from_value(value)
                .map_err(|e| PexError::Config(format!("invalid hook object: {e}")))?;
            Ok(HookOutcome {
                text: result.text.unwrap_or_else(|| original.to_owned()),
                voice: result.voice,
                model_id: result.model_id,
                speed: result.speed,
                skip: result.skip,
            })
        }
        _ => Err(PexError::Config(
            "hook must return a string, object, or null".into(),
        )),
    }
}

fn js_error(error: impl std::fmt::Display) -> PexError {
    PexError::Config(format!("QuickJS hook error: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_context() -> SpeakHookContext {
        SpeakHookContext {
            app_id: Some("test.app".into()),
            source: "unit-test".into(),
            voice: "af_heart".into(),
            model_id: "model".into(),
            speed: 1.0,
        }
    }

    #[test]
    fn transpiles_typescript_hook_and_applies_fields() {
        let source = r#"export default { onBeforeSpeak(text: string, ctx: any): object { return { text: text.toUpperCase(), voice: ctx.voice, speed: 1.25 }; } };"#;
        let got = run_before_speak_hook(source, "hello", &test_context()).unwrap();
        assert_eq!(got.text, "HELLO");
        assert_eq!(got.voice.as_deref(), Some("af_heart"));
        assert_eq!(got.speed, Some(1.25));
    }

    #[test]
    fn supports_string_and_skip_object_returns() {
        let string_result = run_before_speak_hook(
            "export default { onBeforeSpeak(text) { return text + '!'; } };",
            "hello",
            &test_context(),
        )
        .unwrap();
        assert_eq!(string_result.text, "hello!");

        let skip_result = run_before_speak_hook(
            "export default { onBeforeSpeak() { return { skip: true }; } };",
            "hello",
            &test_context(),
        )
        .unwrap();
        assert!(skip_result.skip);
        assert_eq!(skip_result.text, "hello");
    }

    #[test]
    fn maybe_run_from_passes_through_when_hook_throws() {
        let path = std::env::temp_dir().join(format!("pex-hook-throw-{}.ts", std::process::id()));
        std::fs::write(
            &path,
            "export default { onBeforeSpeak() { throw new Error('boom'); } };",
        )
        .unwrap();
        let got = maybe_run_from(&path, "hello", &test_context());
        assert_eq!(got.text, "hello");
        assert!(!got.skip);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn maybe_run_from_passes_through_when_hook_unreadable_or_missing() {
        let dir = std::env::temp_dir();
        // A directory cannot be read as the hook source.
        let got = maybe_run_from(&dir, "hello", &test_context());
        assert_eq!(got.text, "hello");
        let missing = dir.join(format!("pex-hook-missing-{}.ts", std::process::id()));
        let got = maybe_run_from(&missing, "hello", &test_context());
        assert_eq!(got.text, "hello");
    }

    #[test]
    fn aborts_infinite_loop() {
        let started = Instant::now();
        let result = run_before_speak_hook(
            "export default { onBeforeSpeak() { while (true) {} } };",
            "hello",
            &test_context(),
        );
        assert!(result.is_err());
        assert!(started.elapsed() < Duration::from_secs(3));
    }
}
