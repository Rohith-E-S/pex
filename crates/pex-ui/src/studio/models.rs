//! Models & Setup tab: hardware guard, speed/offload defaults, model install/default.
//!
//! The tab is hardware aware. [`recommend`] picks the one model this machine should run and its
//! card is pinned above the list; the list itself only shows models that are installed, that the
//! machine can actually run, or the configured default. Everything else — heavy checkpoints and
//! the Python-worker engines — waits behind the "All / Advanced Models" toggle.
//!
//! Nothing in this file loads a model: install, remove, and default changes only touch files, the
//! config, and the job queue, so the daemon's idle-offload lease stays untouched.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Mutex;

use pex_core::catalog::{ModelSpec, RuntimeKind, curated_catalog, find_model};
use pex_core::config::{DictationInjectMode, PexConfig, SpokenMode};
use pex_core::hardware::{HardwareProfile, LoadFitDecision};
#[cfg(test)]
use pex_core::ipc::DaemonRequest;
use rune::{Color, Curve, Easing, El, TextStyle, col, el, row, text};

use crate::theme::StitchTheme;

use super::StudioState;
use super::actions::{
    cancel_remove, confirm_remove, cycle_dictation_inject_mode, cycle_spoken_mode,
    install_launcher, install_model, offload_30, offload_60, offload_120, remove_model,
    save_configs, set_default_model, speed_08, speed_10, speed_15, speed_20, speed_125,
    toggle_agent_announce_prefix, toggle_dictation_auto_submit, toggle_dictation_strip_fillers,
    toggle_dictation_voice_commands, toggle_earcons_enabled,
};
use super::jobs;
use super::widgets::{studio_btn_styled, studio_button, studio_danger_button, studio_white_button};

// ------------------------------------------------------------ cached inputs
//
// The tab rebuilds its whole tree on every frame (and on every hover), so anything that touches
// the filesystem or allocates a catalog belongs in a process-wide cache, not in `view`.

/// Detected with a 60 s TTL: [`HardwareProfile::detect`] forks `nvidia-smi` and scans `/proc`
/// and `/sys` (too heavy per view rebuild), while still reflecting changing free RAM/VRAM.
static HARDWARE_PROFILE: Mutex<Option<(std::time::Instant, HardwareProfile)>> = Mutex::new(None);

/// This machine's hardware profile, refreshed every 60 s.
fn cached_hardware() -> HardwareProfile {
    let mut cache = HARDWARE_PROFILE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((at, profile)) = cache.as_ref()
        && at.elapsed() < std::time::Duration::from_secs(60)
    {
        return profile.clone();
    }
    let fresh = HardwareProfile::detect();
    *cache = Some((std::time::Instant::now(), fresh.clone()));
    fresh
}

/// Ids of models currently installed on disk, cached because `is_installed`
/// stats the filesystem and the view rebuilds on every frame/poll. The job
/// worker invalidates this cache when an install/remove finishes (and any
/// direct filesystem change self-heals via the 5s TTL).
static INSTALLED_MODELS: Mutex<Option<(std::time::Instant, HashSet<String>)>> = Mutex::new(None);

pub(super) fn installed_model_ids() -> HashSet<String> {
    let mut cache = INSTALLED_MODELS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((at, ids)) = cache.as_ref()
        && at.elapsed() < std::time::Duration::from_secs(5)
    {
        return ids.clone();
    }
    let root = PexConfig::models_dir();
    let ids: HashSet<String> = curated_catalog()
        .iter()
        .filter(|model| model.is_installed(&root))
        .map(|model| model.id.clone())
        .collect();
    *cache = Some((std::time::Instant::now(), ids.clone()));
    ids
}

pub(super) fn invalidate_installed_cache() {
    if let Ok(mut cache) = INSTALLED_MODELS.lock() {
        *cache = None;
    }
}

// ------------------------------------------------------- recommendation rules

/// Whether `model` should run on this machine without hitting swap or a hard OOM.
///
/// Delegates to [`HardwareProfile::check_model_fit_with_available`] with the
/// profile's recorded available RAM, so the Models tab and the daemon's
/// admission check share one implementation (and stay hermetically testable).
pub fn fits_machine(profile: &HardwareProfile, model: &ModelSpec, guard_mb: u64) -> bool {
    use pex_core::hardware::LoadFitDecision;
    if model.min_tier > profile.tier {
        return false;
    }
    matches!(
        profile.check_model_fit_with_available(
            model.estimated_ram_mb,
            model.estimated_vram_mb,
            guard_mb,
            profile.available_ram_mb,
        ),
        LoadFitDecision::FitsGpu | LoadFitDecision::FallbackCpu { .. }
    )
}

/// Quality of an engine's output, best last: a Piper voice is intelligible, Kokoro is pleasant.
fn engine_rank(model: &ModelSpec) -> u8 {
    use pex_core::catalog::EngineKind;
    match model.engine {
        EngineKind::Piper => 1,
        EngineKind::Kokoro => 3,
        EngineKind::F5Tts | EngineKind::Chatterbox | EngineKind::Qwen3Tts => 2,
        EngineKind::SileroVad
        | EngineKind::WhisperOnnx
        | EngineKind::MoonshineOnnx
        | EngineKind::ParakeetOnnx
        | EngineKind::SenseVoiceOnnx
        | EngineKind::ParaformerOnnx
        | EngineKind::DolphinOnnx
        | EngineKind::OmnilingualOnnx
        | EngineKind::CohereOnnx => 0,
    }
}

/// How good a candidate is: native runtime first (no Python worker), then engine, then the
/// strongest tier it needs, and finally the smaller checkpoint, which is the faster one.
fn rank(model: &ModelSpec) -> (u8, u8, u8, std::cmp::Reverse<u64>) {
    let native = u8::from(model.runtime == RuntimeKind::NativeOnnx);
    let tier = model.min_tier as u8;
    (
        native,
        engine_rank(model),
        tier,
        std::cmp::Reverse(model.estimated_ram_mb),
    )
}

fn best<'a>(models: impl Iterator<Item = &'a ModelSpec>) -> Option<&'a ModelSpec> {
    models.max_by_key(|model| rank(model))
}

/// The single model the Models tab pins at the top: "Recommended for this machine".
///
/// 1. The configured default, when it is installed and this machine can run it.
/// 2. Otherwise anything already installed that fits — the user asked for it once.
/// 3. Otherwise the best native model this hardware tier supports, so the tab always has an
///    actionable entry point.
pub fn recommend(
    profile: &HardwareProfile,
    catalog: &[ModelSpec],
    default_model: &str,
    guard_mb: u64,
    is_installed: impl Fn(&ModelSpec) -> bool,
) -> Option<ModelSpec> {
    if let Some(spec) = catalog
        .iter()
        .find(|model| model.kind == pex_core::catalog::ModelKind::Tts && model.id == default_model)
        && is_installed(spec)
        && fits_machine(profile, spec, guard_mb)
    {
        return Some(spec.clone());
    }
    let fitted = |model: &&ModelSpec| {
        model.kind == pex_core::catalog::ModelKind::Tts && fits_machine(profile, model, guard_mb)
    };
    if let Some(spec) = best(
        catalog
            .iter()
            .filter(|model| is_installed(model))
            .filter(fitted),
    ) {
        return Some(spec.clone());
    }
    best(
        catalog
            .iter()
            .filter(|model| model.runtime == RuntimeKind::NativeOnnx)
            .filter(fitted),
    )
    .cloned()
}

/// Whether the model list shows `model` without opening "All / Advanced Models".
pub fn visible_by_default(
    profile: &HardwareProfile,
    model: &ModelSpec,
    default_model: &str,
    guard_mb: u64,
    is_installed: impl Fn(&ModelSpec) -> bool,
) -> bool {
    is_installed(model)
        || model.id == default_model
        || (model.runtime == RuntimeKind::NativeOnnx && fits_machine(profile, model, guard_mb))
}

/// The models the list renders, minus the one already pinned as the recommendation.
pub fn visible_models(
    profile: &HardwareProfile,
    catalog: &[ModelSpec],
    default_model: &str,
    guard_mb: u64,
    recommended: Option<&ModelSpec>,
    show_all: bool,
    is_installed: impl Fn(&ModelSpec) -> bool,
) -> Vec<ModelSpec> {
    catalog
        .iter()
        .filter(|model| recommended.is_none_or(|pick| pick.id != model.id))
        .filter(|model| {
            show_all || visible_by_default(profile, model, default_model, guard_mb, &is_installed)
        })
        .cloned()
        .collect()
}

// ---------------------------------------------------------------- callbacks

fn toggle_all_models(state: &mut StudioState, _: &mut rune::Tx) {
    state.show_all_models = !state.show_all_models;
}

/// Stop the running download or export. These are LOCAL jobs (`pull-*` /
/// `export-*`): cancelling the local token is the whole operation. Sending
/// their ids to the daemon as `CancelJob` only produced a confusing
/// unknown-job error back from a daemon that never registered them.
fn cancel_active_job(state: &mut StudioState, _: &mut rune::Tx) {
    let job_id = jobs::request_cancel_active_job()
        .or_else(|| jobs::current_progress().map(|progress| progress.job_id));
    match job_id {
        Some(job_id) => {
            state.message = format!("Cancelling {job_id}...");
        }
        None => state.message = "Nothing to cancel".to_string(),
    }
}

// ------------------------------------------------------------------- pieces

fn guard_percent(hardware: &HardwareProfile, floor_mb: u64) -> f32 {
    if hardware.available_ram_mb == 0 {
        return 0.0;
    }
    ((floor_mb as f32 / hardware.available_ram_mb as f32) * 100.0).min(100.0)
}

/// `RAM 700 MB` or `RAM 380 MB · VRAM 1.2 GB`.
fn estimate_label(model: &ModelSpec) -> String {
    match model.estimated_vram_mb {
        Some(vram) => format!("RAM {} MB · VRAM {} MB", model.estimated_ram_mb, vram),
        None => format!("RAM {} MB", model.estimated_ram_mb),
    }
}

/// What [`HardwareProfile::check_model_fit_with_available`] says about the recommendation, in a few words.
fn fit_note(hardware: &HardwareProfile, model: &ModelSpec, guard_mb: u64) -> String {
    match hardware.check_model_fit_with_available(
        model.estimated_ram_mb,
        model.estimated_vram_mb,
        guard_mb,
        hardware.available_ram_mb,
    ) {
        LoadFitDecision::FitsGpu => "fits in GPU memory".to_string(),
        LoadFitDecision::FallbackCpu { .. } => "runs on CPU".to_string(),
        LoadFitDecision::InsufficientMemory { needed_mb, .. } => {
            format!("needs {needed_mb} MB free")
        }
    }
}

/// One-line progress for the job Studio is running: percent, bytes, speed, ETA, and Cancel.
fn progress_card(progress: &jobs::JobProgress, st: &StitchTheme) -> El {
    let fill = (progress.percent / 100.0).clamp(0.0, 1.0);
    col()
        .key("job-progress-card")
        .w_full()
        .gap(7.0)
        .px(14.0)
        .py(10.0)
        .radius(10.0)
        .fill(st.card)
        .border(1.0, st.green_border)
        .child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(
                    text(progress.label.clone())
                        .key("job-progress-label")
                        .grow(1.0)
                        .truncate()
                        .font(TextStyle::new(12.0, 600.0))
                        .color(st.text),
                )
                .child(
                    text(format!("{:.0}%", progress.percent))
                        .key("job-progress-percent")
                        .font(TextStyle::new(12.0, 700.0))
                        .color(st.green),
                )
                .child(studio_danger_button(
                    "cancel-active-job",
                    "Cancel",
                    cancel_active_job,
                )),
        )
        .child(
            row()
                .w_full()
                .h(5.0)
                .radius(9999.0)
                .clip_rounded(9999.0)
                .fill(st.card_nested)
                .child(
                    el().key("job-progress-fill")
                        .w_frac(fill)
                        .h_full()
                        .radius(9999.0)
                        .fill(st.green)
                        .frame_motion(Curve::tween(0.24, Easing::EASE_OUT)),
                ),
        )
        .child(
            text(progress.detail())
                .key("job-progress-detail")
                .truncate()
                .font(TextStyle::new(11.0, 400.0))
                .color(st.text_muted),
        )
}

/// The pinned "Recommended for this machine" card, with its one-click action.
fn recommended_card(
    model: &ModelSpec,
    installed: bool,
    is_default: bool,
    note: &str,
    st: &StitchTheme,
) -> El {
    let id = model.id.clone();
    let state = match (installed, is_default) {
        (true, true) => "Installed · Default",
        (true, false) => "Installed",
        (false, _) => "Not installed",
    };
    let action = if installed {
        let use_id = id.clone();
        studio_button(
            &format!("default-{id}"),
            if is_default { "✓ Active" } else { "Use" },
            is_default,
            move |s: &mut StudioState, _: &mut rune::Tx| set_default_model(s, &use_id),
        )
    } else {
        let download_id = id.clone();
        studio_button(
            &format!("install-{id}"),
            "Download",
            false,
            move |s: &mut StudioState, _: &mut rune::Tx| install_model(s, &download_id),
        )
    };
    row()
        .key("recommended-model-card")
        .w_full()
        .center_y()
        .gap(10.0)
        .px(14.0)
        .py(10.0)
        .radius(12.0)
        .fill(st.green_tint)
        .border(1.0, st.green_border)
        .child(
            col()
                .grow(1.0)
                .gap(2.0)
                .child(
                    row()
                        .center_y()
                        .gap(6.0)
                        .child(el().w(6.0).h(6.0).radius(9999.0).fill(st.green))
                        .child(
                            text("Recommended for this machine")
                                .key("recommended-model-label")
                                .font(TextStyle::new(11.0, 600.0))
                                .color(st.green),
                        ),
                )
                .child(
                    text(model.display_name.clone())
                        .key("recommended-model-name")
                        .truncate()
                        .font(TextStyle::new(14.0, 700.0))
                        .color(st.text),
                )
                .child(
                    text(format!("{state} · {} · {note}", estimate_label(model)))
                        .key("recommended-model-meta")
                        .truncate()
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                ),
        )
        .child(action)
}

fn model_row(s: &StudioState, st: &StitchTheme, model: &ModelSpec, models_root: &Path) -> El {
    let installed = model.is_installed(models_root);
    let is_default = s.config.default_model == model.id;
    let badge = match (installed, is_default) {
        (true, true) => "Installed · Default",
        (true, false) => "Installed",
        (false, true) => "Not Installed · configured default",
        (false, false) => "Not Installed",
    };
    let id = model.id.clone();
    let mut row_el = row().w_full().center_y().gap(8.0).child(
        col()
            .grow(1.0)
            .gap(2.0)
            .child(
                text(model.display_name.clone())
                    .font(TextStyle::new(13.0, 600.0))
                    .color(st.text),
            )
            .child(
                text(format!("{badge} · {}", estimate_label(model)))
                    .font(TextStyle::new(11.0, 400.0))
                    .color(st.text_muted),
            ),
    );
    if installed {
        let default_id = id.clone();
        row_el = row_el.child(studio_button(
            &format!("default-{}", id),
            if is_default { "Default" } else { "Set Default" },
            is_default,
            move |s: &mut StudioState, _: &mut rune::Tx| set_default_model(s, &default_id),
        ));
        if s.confirm_remove.as_deref() == Some(id.as_str()) {
            let remove_id = id.clone();
            row_el = row_el
                .child(studio_danger_button(
                    &format!("confirm-remove-{}", id),
                    "Confirm delete",
                    move |s: &mut StudioState, _: &mut rune::Tx| remove_model(s, &remove_id),
                ))
                .child(studio_btn_styled(
                    &format!("cancel-remove-{}", id),
                    "Cancel",
                    st.btn_bg,
                    st.border,
                    st.text_muted,
                    9999.0,
                    cancel_remove,
                ));
        } else {
            let ask_id = id.clone();
            row_el = row_el.child(studio_btn_styled(
                &format!("remove-{}", id),
                "Remove",
                st.btn_bg,
                st.border,
                st.text_muted,
                9999.0,
                move |s: &mut StudioState, _: &mut rune::Tx| confirm_remove(s, &ask_id),
            ));
        }
    } else {
        let install_id = id.clone();
        row_el = row_el.child(studio_button(
            &format!("install-{}", id),
            "Install",
            false,
            move |s: &mut StudioState, _: &mut rune::Tx| install_model(s, &install_id),
        ));
    }
    row_el
        .px(14.0)
        .py(10.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
}

fn speed_card(s: &StudioState, st: &StitchTheme) -> El {
    let mut pills = row().gap(4.0);
    for (speed, label) in [
        (0.8_f32, "0.8x"),
        (1.0, "1.0x"),
        (1.25, "1.25x"),
        (1.5, "1.5x"),
        (2.0, "2.0x"),
    ] {
        let key = format!("speed-{}", label.replace('.', "-"));
        let callback = if speed == 0.8 {
            speed_08
        } else if speed == 1.0 {
            speed_10
        } else if speed == 1.25 {
            speed_125
        } else if speed == 1.5 {
            speed_15
        } else {
            speed_20
        };
        // Highlight the daemon's actual speed, not the config on disk.
        let active = (s.status.speed - speed).abs() < f32::EPSILON;
        pills = pills.child(studio_btn_styled(
            &key,
            label,
            if active {
                st.pill_active
            } else {
                Color::TRANSPARENT
            },
            if active {
                st.pill_border
            } else {
                Color::TRANSPARENT
            },
            if active { st.text } else { st.text_muted },
            9999.0,
            callback,
        ));
    }
    row()
        .grow(1.0)
        .center_y()
        .px(14.0)
        .py(10.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
        .child(
            text("Speed")
                .font(TextStyle::new(12.0, 500.0))
                .color(st.text)
                .grow(1.0),
        )
        .child(
            row()
                .px(4.0)
                .py(3.0)
                .radius(9999.0)
                .fill(st.bg)
                .border(1.0, st.border)
                .child(pills),
        )
}

fn offload_card(s: &StudioState, st: &StitchTheme) -> El {
    let mut pills = row().gap(4.0);
    for seconds in [30_u64, 60, 120] {
        let key = format!("offload-{seconds}");
        let callback = match seconds {
            30 => offload_30,
            60 => offload_60,
            _ => offload_120,
        };
        let active = s.config.idle_unload_secs == seconds;
        pills = pills.child(studio_btn_styled(
            &key,
            &format!("{seconds}s"),
            if active {
                st.pill_active
            } else {
                Color::TRANSPARENT
            },
            if active {
                st.pill_border
            } else {
                Color::TRANSPARENT
            },
            if active { st.text } else { st.text_muted },
            9999.0,
            callback,
        ));
    }
    row()
        .grow(1.0)
        .center_y()
        .px(14.0)
        .py(10.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
        .child(
            text("Idle Offload")
                .font(TextStyle::new(12.0, 500.0))
                .color(st.text)
                .grow(1.0),
        )
        .child(
            row()
                .px(4.0)
                .py(3.0)
                .radius(9999.0)
                .fill(st.bg)
                .border(1.0, st.border)
                .child(pills),
        )
}

fn compact_pill(
    st: &StitchTheme,
    key: &str,
    label_txt: &str,
    active: bool,
    on_click: fn(&mut StudioState, &mut rune::Tx),
) -> El {
    let (bg, border_color, fg) = if active {
        (st.pill_active, st.pill_border, st.text)
    } else {
        (st.btn_bg, st.border, st.text_muted)
    };
    el().key(key)
        .role("button")
        .label(label_txt)
        .hit()
        .px(8.0)
        .py(4.0)
        .radius(9999.0)
        .fill(bg)
        .border(1.0, border_color)
        .on_press_tx(on_click)
        .child(text(label_txt).font(TextStyle::new(11.0, 600.0)).color(fg))
}

fn voice_mode_card(s: &StudioState, st: &StitchTheme) -> El {
    let inject_label = match s.config.dictation_inject_mode {
        DictationInjectMode::Auto => "Inject: Auto",
        DictationInjectMode::Wtype => "Inject: wtype",
        DictationInjectMode::Clipboard => "Inject: Clipboard",
        DictationInjectMode::Ydotool => "Inject: ydotool",
        DictationInjectMode::Xdotool => "Inject: xdotool",
        DictationInjectMode::ClipboardOnly => "Inject: Copy",
    };
    let spoken_label = match s.config.spoken_mode {
        SpokenMode::Full => "Replies: Full",
        SpokenMode::Concise => "Replies: Concise",
        SpokenMode::Summary => "Replies: Summary",
    };
    row()
        .key("voice-mode-settings")
        .w_full()
        .center_y()
        .gap(5.0)
        .px(12.0)
        .py(6.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
        .child(
            text("Voice Mode")
                .font(TextStyle::new(11.5, 500.0))
                .color(st.text)
                .grow(1.0),
        )
        .child(compact_pill(
            st,
            "dictation-inject-mode",
            inject_label,
            false,
            cycle_dictation_inject_mode,
        ))
        .child(compact_pill(
            st,
            "dictation-auto-submit",
            if s.config.dictation_auto_submit {
                "Submit: ON"
            } else {
                "Submit: OFF"
            },
            s.config.dictation_auto_submit,
            toggle_dictation_auto_submit,
        ))
        .child(compact_pill(
            st,
            "earcons-enabled",
            if s.config.earcons_enabled {
                "Earcons: ON"
            } else {
                "Earcons: OFF"
            },
            s.config.earcons_enabled,
            toggle_earcons_enabled,
        ))
        .child(compact_pill(
            st,
            "spoken-mode",
            spoken_label,
            false,
            cycle_spoken_mode,
        ))
        .child(compact_pill(
            st,
            "dictation-voice-commands",
            if s.config.dictation_voice_commands {
                "Commands: ON"
            } else {
                "Commands: OFF"
            },
            s.config.dictation_voice_commands,
            toggle_dictation_voice_commands,
        ))
        .child(compact_pill(
            st,
            "dictation-strip-fillers",
            if s.config.dictation_strip_fillers {
                "Fillers: ON"
            } else {
                "Fillers: OFF"
            },
            s.config.dictation_strip_fillers,
            toggle_dictation_strip_fillers,
        ))
        .child(compact_pill(
            st,
            "agent-announce-prefix",
            if s.config.agent_announce_prefix {
                "Prefix: ON"
            } else {
                "Prefix: OFF"
            },
            s.config.agent_announce_prefix,
            toggle_agent_announce_prefix,
        ))
}

// --------------------------------------------------------------------- view

pub fn view(s: &StudioState, st: &StitchTheme) -> El {
    let hardware = &cached_hardware();
    let guard_mb = s.config.unified_memory_floor_mb;
    let models_root = PexConfig::models_dir();
    let catalog = super::cached_catalog();
    let installed_ids = installed_model_ids();
    let installed = |model: &ModelSpec| installed_ids.contains(&model.id);
    let recommended = recommend(
        hardware,
        catalog,
        &s.config.default_model,
        guard_mb,
        installed,
    );
    let visible = visible_models(
        hardware,
        catalog,
        &s.config.default_model,
        guard_mb,
        recommended.as_ref(),
        s.show_all_models,
        installed,
    );
    let hardware_info = format!(
        "Hardware Tier · {}   ·   Available RAM · {} MB   ·   Unified Memory Guard floor · {} MB",
        hardware.tier, hardware.available_ram_mb, guard_mb
    );

    let mut root = col().w_full().grow(1.0).gap(10.0).child(
        row()
            .w_full()
            .center_y()
            .px(14.0)
            .py(10.0)
            .radius(10.0)
            .fill(st.card)
            .border(1.0, st.border)
            .gap(10.0)
            .child(
                text(hardware_info)
                    .grow(1.0)
                    .truncate()
                    .font(TextStyle::new(12.0, 500.0))
                    .color(st.text),
            )
            .child(
                text(format!("{:.1}% Guard", guard_percent(hardware, guard_mb)))
                    .font(TextStyle::new(11.0, 500.0))
                    .color(st.text_muted),
            ),
    );

    // The job card comes first: a running download or export is the most actionable thing here.
    if let Some(progress) = jobs::current_progress() {
        root = root.child(progress_card(&progress, st));
    }

    if let Some(spec) = find_model(&s.config.default_model)
        && !installed_ids.contains(&spec.id)
    {
        root = root.child(
                row()
                    .w_full()
                    .px(14.0)
                    .py(9.0)
                    .radius(10.0)
                    .fill(st.danger_tint)
                    .border(1.0, st.danger_border)
                    .child(
                        text(format!(
                            "Default model '{}' is not installed — install it below or pick another default.",
                            spec.id
                        ))
                        .font(TextStyle::new(11.0, 500.0))
                        .color(st.danger),
                    ),
            );
    }

    root = root.child(
        row()
            .w_full()
            .gap(10.0)
            .child(speed_card(s, st))
            .child(offload_card(s, st)),
    );
    root = root.child(voice_mode_card(s, st));

    if let Some(model) = &recommended {
        root = root.child(recommended_card(
            model,
            installed(model),
            s.config.default_model == model.id,
            &fit_note(hardware, model, guard_mb),
            st,
        ));
    }

    let mut model_rows = col().w_full().gap(8.0);
    for model in &visible {
        model_rows = model_rows.child(model_row(s, st, model, &models_root));
    }
    if visible.is_empty() {
        model_rows = model_rows.child(
            text("No other model fits this machine. Open All / Advanced Models to see the rest.")
                .key("models-list-empty")
                .font(TextStyle::new(11.0, 400.0))
                .color(st.text_muted),
        );
    }

    root.child(
        row()
            .w_full()
            .center_y()
            .gap(8.0)
            .child(
                text(if s.show_all_models {
                    "All models, including ones this machine cannot run"
                } else {
                    "Models that fit this machine"
                })
                .key("models-list-heading")
                .grow(1.0)
                .truncate()
                .font(TextStyle::new(11.0, 600.0))
                .color(st.text_muted),
            )
            .child(
                text(format!(
                    "{} of {}",
                    visible.len() + usize::from(recommended.is_some()),
                    catalog.len()
                ))
                .key("models-list-count")
                .font(TextStyle::new(11.0, 400.0))
                .color(st.text_muted),
            )
            .child(studio_button(
                "toggle-all-models",
                "All / Advanced Models",
                s.show_all_models,
                toggle_all_models,
            )),
    )
    .child(
        col()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .scroll(rune::ScrollSpec::default())
            .child(model_rows),
    )
    .child(
        row()
            .w_full()
            .center_y()
            .gap(10.0)
            .child(
                row()
                    .grow(1.0)
                    .center_y()
                    .gap(8.0)
                    .child(
                        text("Select text in any app, then run:")
                            .font(TextStyle::new(12.0, 400.0))
                            .color(st.text_muted),
                    )
                    .child(
                        el().px(8.0)
                            .py(3.0)
                            .radius(6.0)
                            .fill(st.card_nested)
                            .border(1.0, st.border)
                            .child(
                                text("pex trigger read-selection")
                                    .font(TextStyle::new(11.0, 500.0))
                                    .color(st.text),
                            ),
                    ),
            )
            .child(studio_button(
                "install-launcher",
                "Install App Launcher",
                false,
                install_launcher,
            ))
            .child(studio_white_button(
                "save-model-settings",
                "Save",
                save_configs,
            )),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use pex_core::catalog::EngineKind;
    use pex_core::hardware::{GpuBackend, HardwareTier};
    use rune::{Env, Runtime};
    use std::cell::{Cell, RefCell};

    fn profile(
        tier: HardwareTier,
        available_ram_mb: u64,
        unified_memory: bool,
        gpu: GpuBackend,
        free_vram_mb: Option<u64>,
    ) -> HardwareProfile {
        HardwareProfile {
            cpu_cores: 8,
            total_ram_mb: available_ram_mb,
            available_ram_mb,
            unified_memory,
            gpu_backend: gpu,
            total_vram_mb: free_vram_mb,
            free_vram_mb,
            tier,
        }
    }

    /// This machine as it is now: a low-RAM CPU-only host.
    fn cpu_host() -> HardwareProfile {
        profile(HardwareTier::Tier0Cpu, 1_500, false, GpuBackend::None, None)
    }

    /// A 16 GB unified-memory laptop with an entry GPU.
    fn unified_laptop() -> HardwareProfile {
        profile(
            HardwareTier::Tier1EntryGpu,
            12_000,
            true,
            GpuBackend::Vulkan,
            Some(12_000),
        )
    }

    /// A workstation with 24 GB of discrete VRAM.
    fn workstation() -> HardwareProfile {
        profile(
            HardwareTier::Tier3WorkstationGpu,
            48_000,
            false,
            GpuBackend::Cuda,
            Some(24_000),
        )
    }

    fn nothing_installed(_: &ModelSpec) -> bool {
        false
    }

    fn catalog() -> Vec<ModelSpec> {
        pex_core::catalog::curated_catalog()
    }

    fn spec(id: &str) -> ModelSpec {
        find_model(id).unwrap_or_else(|| panic!("{id} is missing from the curated catalog"))
    }

    #[test]
    fn recommendation_follows_the_hardware_tier() {
        let catalog = catalog();
        // A CPU host gets the smallest native Kokoro, not the 82M FP32 checkpoint.
        let pick = recommend(&cpu_host(), &catalog, "", 0, nothing_installed).unwrap();
        assert_eq!(pick.id, "kokoro-82m-int8");
        assert_eq!(pick.runtime, RuntimeKind::NativeOnnx);

        // A 16 GB unified laptop can carry the FP16 model, which sounds better.
        let pick = recommend(&unified_laptop(), &catalog, "", 0, nothing_installed).unwrap();
        assert_eq!(pick.id, "kokoro-82m-fp16");
        // A workstation picks the best native checkpoint, never a Python-worker engine.
        let pick = recommend(&workstation(), &catalog, "", 0, nothing_installed).unwrap();
        assert_eq!(pick.runtime, RuntimeKind::NativeOnnx);

        // Every recommendation fits: that is the point of the card.
        for (hardware, pick) in [
            (
                cpu_host(),
                recommend(&cpu_host(), &catalog, "", 0, nothing_installed),
            ),
            (
                unified_laptop(),
                recommend(&unified_laptop(), &catalog, "", 0, nothing_installed),
            ),
            (
                workstation(),
                recommend(&workstation(), &catalog, "", 0, nothing_installed),
            ),
        ] {
            let pick = pick.unwrap();
            assert!(
                fits_machine(&hardware, &pick, 0),
                "{} does not fit {:?}",
                pick.id,
                hardware.tier
            );
        }
    }

    #[test]
    fn recommendation_prefers_the_installed_default_then_installed_models() {
        let catalog = catalog();
        // The configured default wins when it is installed and fits.
        let pick = recommend(&cpu_host(), &catalog, "kokoro-82m-fp32", 0, |model| {
            model.id == "kokoro-82m-fp32"
        })
        .unwrap();
        assert_eq!(pick.id, "kokoro-82m-fp32");

        // A default that is not installed does not win; the installed model does.
        let pick = recommend(&cpu_host(), &catalog, "qwen3-tts-0.6b", 0, |model| {
            model.id == "piper-en-us-lessac"
        })
        .unwrap();
        assert_eq!(pick.id, "piper-en-us-lessac");

        // A default that does not fit (too big for this machine) is skipped as well.
        let pick = recommend(&cpu_host(), &catalog, "f5-tts-fp16", 0, |model| {
            model.id == "f5-tts-fp16"
        })
        .unwrap();
        assert_ne!(pick.id, "f5-tts-fp16");
        assert!(fits_machine(&cpu_host(), &pick, 0));
    }

    #[test]
    fn machine_fit_rejects_heavy_and_python_engines_on_a_small_host() {
        let hardware = cpu_host();
        // Native checkpoint that the tier supports.
        assert!(fits_machine(&hardware, &spec("kokoro-82m-int8"), 0));
        // Needs a stronger tier than a CPU host.
        assert!(!fits_machine(&hardware, &spec("kokoro-82m-fp16"), 0));
        // Python-worker engines on a midrange tier.
        for id in ["f5-tts-fp16", "chatterbox-turbo", "qwen3-tts-0.6b"] {
            let model = spec(id);
            assert!(
                !fits_machine(&hardware, &model, 0) || model.min_tier > HardwareTier::Tier1EntryGpu,
                "{id} must not fit a CPU host"
            );
        }
        // A host without room for the weights and the runtime's reserve fits nothing.
        let tiny = profile(HardwareTier::Tier0Cpu, 400, false, GpuBackend::None, None);
        assert!(!fits_machine(&tiny, &spec("kokoro-82m-int8"), 0));
        // The same host on unified memory keeps the guard floor in the calculation.
        let tiny_unified = profile(
            HardwareTier::Tier0Cpu,
            400,
            true,
            GpuBackend::Vulkan,
            Some(400),
        );
        assert!(!fits_machine(
            &tiny_unified,
            &spec("kokoro-82m-int8"),
            2_560
        ));
    }

    #[test]
    fn the_machine_tier_is_what_hides_a_model_not_just_its_size() {
        let hardware = unified_laptop();
        // The FP16 model needs Tier 1 and 12 GB free: it fits the laptop.
        assert!(fits_machine(&hardware, &spec("kokoro-82m-fp16"), 512));
        // With a 4 GB guard floor the GPU path no longer fits, but the CPU fallback still does.
        assert!(fits_machine(&hardware, &spec("kokoro-82m-fp16"), 4_000));
        // A model above the machine's tier never fits, however much RAM is free.
        let tier2_only = catalog()
            .into_iter()
            .find(|model| {
                model.min_tier == HardwareTier::Tier2MidGpu
                    && model.engine == EngineKind::Chatterbox
            })
            .expect("the catalog has a Tier 2 Chatterbox model");
        assert!(!fits_machine(&cpu_host(), &tier2_only, 0));
    }

    #[test]
    fn default_view_shows_installed_lightweight_and_the_recommendation_only() {
        let catalog = catalog();
        let hardware = cpu_host();
        let recommended = recommend(&hardware, &catalog, "", 0, nothing_installed).unwrap();
        let visible = visible_models(
            &hardware,
            &catalog,
            "kokoro-82m-int8",
            0,
            Some(&recommended),
            false,
            nothing_installed,
        );
        let ids: Vec<&str> = visible.iter().map(|model| model.id.as_str()).collect();
        // The recommendation is pinned above the list, never duplicated in it.
        assert!(!ids.contains(&"kokoro-82m-int8"));
        // What a CPU host can run is visible; the heavy checkpoints and Python workers are not.
        assert!(ids.contains(&"piper-en-us-lessac"), "{ids:?}");
        assert!(!ids.contains(&"kokoro-82m-fp16"), "{ids:?}");
        assert!(!ids.contains(&"f5-tts-fp16"), "{ids:?}");
        assert!(!ids.contains(&"qwen3-tts-0.6b"), "{ids:?}");

        // An installed model always shows up, even when it does not fit.
        let visible = visible_models(
            &hardware,
            &catalog,
            "kokoro-82m-int8",
            0,
            Some(&recommended),
            false,
            |model| model.id == "f5-tts-fp16",
        );
        assert!(
            visible.iter().any(|model| model.id == "f5-tts-fp16"),
            "an installed model must stay visible"
        );

        // The toggle shows the whole catalog, recommendation excluded.
        let all = visible_models(
            &hardware,
            &catalog,
            "kokoro-82m-int8",
            0,
            Some(&recommended),
            true,
            nothing_installed,
        );
        assert_eq!(all.len(), catalog.len() - 1);
    }

    /// A Models tab runtime wired to a channel that records daemon requests.
    fn models_runtime(
        state: StudioState,
    ) -> (
        Runtime<StudioState>,
        std::sync::mpsc::Receiver<DaemonRequest>,
    ) {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let mut rt = Runtime::new(
            StudioState {
                tab: super::super::StudioTab::Models,
                ..state
            },
            super::super::studio_view,
            (860.0, 560.0),
            env,
        );
        rt.update(|s, _| s.action_tx = Some(tx));
        rt.frame(0.0);
        (rt, rx)
    }

    /// The layout rect of `key`, checked to sit inside the 860x560 Studio window.
    fn rect_in_window(rt: &Runtime<StudioState>, key: &str) -> [f32; 4] {
        let [x, y, w, h] = rt
            .presented(key)
            .unwrap_or_else(|| panic!("{key} has no layout"))
            .0;
        assert!(
            x >= -0.5 && y >= -0.5 && x + w <= 860.5 && y + h <= 560.5,
            "{key} escaped the window: {:?}",
            [x, y, w, h]
        );
        [x, y, w, h]
    }

    fn click(rt: &mut Runtime<StudioState>, key: &str) {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("{key} is not on screen"));
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

    #[test]
    fn all_models_toggle_reveals_the_advanced_catalog() {
        let (mut rt, _rx) = models_runtime(StudioState::with_config(PexConfig::default()));
        assert!(
            rt.find("recommended-model-card").is_some(),
            "the recommendation card is pinned above the list"
        );
        // The recommendation and the toggle both fit the window, and the speed/offload cards
        // above them were not pushed off screen by the extra rows.
        for key in [
            "recommended-model-card",
            "toggle-all-models",
            "speed-1-25x",
            "offload-120",
        ] {
            rect_in_window(&rt, key);
        }
        // A heavy, Python-worker model is hidden until the toggle is clicked.
        let advanced = "install-qwen3-tts-0.6b";
        assert!(
            rt.find(advanced).is_none(),
            "{advanced} is shown by default"
        );

        click(&mut rt, "toggle-all-models");
        let show_all = Cell::new(false);
        rt.update(|s, _| show_all.set(s.show_all_models));
        assert!(show_all.get(), "the toggle must set show_all_models");
        assert!(
            rt.find(advanced).is_some(),
            "{advanced} must appear in the full catalog"
        );
        assert!(
            rt.find("install-f5-tts-fp16").is_some(),
            "the Python-worker engines belong in the full catalog"
        );

        click(&mut rt, "toggle-all-models");
        rt.update(|s, _| show_all.set(s.show_all_models));
        assert!(!show_all.get());
        assert!(rt.find(advanced).is_none(), "{advanced} is back to hidden");
        // The recommended card never disappears.
        assert!(rt.find("recommended-model-card").is_some());
    }

    #[test]
    fn running_job_card_shows_percent_speed_eta_and_cancels_the_job() {
        let _progress = jobs::progress_lock();
        jobs::clear_progress();
        jobs::publish_progress(jobs::JobProgress {
            job_id: "pull-kokoro-82m-int8".to_string(),
            label: "Downloading Kokoro 82M (INT8)".to_string(),
            percent: 42.0,
            speed_mb_s: Some(8.4),
            eta_secs: Some(32),
            bytes_done: 42_100_000,
            bytes_total: Some(310_500_000),
        });
        let (mut rt, rx) = models_runtime(StudioState::with_config(PexConfig::default()));

        let percent = text_of(&rt, "job-progress-percent");
        assert_eq!(percent, "42%");
        let detail = text_of(&rt, "job-progress-detail");
        assert!(
            detail.contains("42.1 MB / 310.5 MB")
                && detail.contains("8.4 MB/s")
                && detail.contains("32s left"),
            "progress detail reads {detail:?}"
        );

        rect_in_window(&rt, "job-progress-card");
        rect_in_window(&rt, "cancel-active-job");

        click(&mut rt, "cancel-active-job");
        // Local jobs are cancelled via the local token only: the daemon must
        // NOT receive a CancelJob for an id it never registered.
        assert!(
            rx.try_recv().is_err(),
            "local cancel must not send a daemon CancelJob"
        );

        // The worker clears the progress and asks for one redraw, exactly like the job loop.
        jobs::clear_progress();
        rt.update(|_, _| {});
        // Let the exit animation finish before checking the tree.
        for _ in 0..30 {
            rt.frame(1.0 / 60.0);
        }
        assert!(
            !rt.elements()
                .into_iter()
                .any(|element| !element.exiting
                    && element.key.as_deref() == Some("job-progress-card")),
            "the card disappears once the job is no longer running"
        );
    }

    fn text_of(rt: &Runtime<StudioState>, key: &str) -> String {
        rt.elements()
            .into_iter()
            .find(|element| !element.exiting && element.key.as_deref() == Some(key))
            .and_then(|element| element.text)
            .unwrap_or_default()
    }

    type ConfigGuard = crate::tests::ConfigGuard;

    /// This machine's recommendation, recomputed the way the view does.
    fn machine_pick(rt: &mut Runtime<StudioState>) -> (ModelSpec, bool) {
        let mut pick = None;
        rt.update(|s, _| {
            let root = PexConfig::models_dir();
            let catalog = catalog();
            let hardware = HardwareProfile::detect();
            let installed = |model: &ModelSpec| model.is_installed(&root);
            pick = recommend(
                &hardware,
                &catalog,
                &s.config.default_model,
                s.config.unified_memory_floor_mb,
                installed,
            )
            .map(|model| {
                let is_installed = installed(&model);
                (model, is_installed)
            });
        });
        pick.expect("every machine has a recommended model")
    }

    #[test]
    fn recommended_card_activation_is_one_click() {
        let _config = ConfigGuard::new();
        let (mut rt, _rx) = models_runtime(StudioState::with_config(PexConfig::default()));
        let (pick, is_installed) = machine_pick(&mut rt);

        if is_installed {
            // Make something else the default so the card has work to do.
            rt.update(|s, _| s.config.default_model = "not-the-recommendation".into());
            rt.frame(0.0);
            let key = format!("default-{}", pick.id);
            assert!(
                rt.find(&key).is_some(),
                "an installed recommendation offers Use ({key})"
            );
            click(&mut rt, &key);
            let default = RefCell::new(String::new());
            rt.update(|s, _| *default.borrow_mut() = s.config.default_model.clone());
            assert_eq!(*default.borrow(), pick.id);
        } else {
            // Not installed: the same card offers the download instead.
            let (tx, jobs) = std::sync::mpsc::channel();
            rt.update(|s, _| s.job_tx = Some(tx));
            let key = format!("install-{}", pick.id);
            assert!(
                rt.find(&key).is_some(),
                "an uninstalled recommendation offers Download ({key})"
            );
            click(&mut rt, &key);
            match jobs.try_recv() {
                Ok(super::super::jobs::StudioJob::Install(id)) => assert_eq!(id, pick.id),
                other => panic!("Download must queue an install, got {other:?}"),
            }
        }
    }

    #[test]
    fn voice_mode_settings_cycle_toggle_and_fit_in_window() {
        let _config = ConfigGuard::new();
        let (mut rt, _rx) = models_runtime(StudioState::with_config(PexConfig::default()));
        for key in [
            "voice-mode-settings",
            "dictation-inject-mode",
            "dictation-auto-submit",
            "earcons-enabled",
            "spoken-mode",
            "dictation-voice-commands",
            "dictation-strip-fillers",
            "agent-announce-prefix",
        ] {
            rect_in_window(&rt, key);
        }
        click(&mut rt, "dictation-inject-mode");
        click(&mut rt, "dictation-auto-submit");
        click(&mut rt, "earcons-enabled");
        click(&mut rt, "spoken-mode");
        click(&mut rt, "dictation-voice-commands");
        click(&mut rt, "dictation-strip-fillers");
        click(&mut rt, "agent-announce-prefix");
        assert_eq!(
            rt.state.config.dictation_inject_mode,
            DictationInjectMode::Wtype
        );
        assert!(rt.state.config.dictation_auto_submit);
        assert!(!rt.state.config.earcons_enabled);
        assert_eq!(rt.state.config.spoken_mode, SpokenMode::Concise);
        assert!(!rt.state.config.dictation_voice_commands);
        assert!(!rt.state.config.dictation_strip_fillers);
        assert!(rt.state.config.agent_announce_prefix);
        let saved = PexConfig::load_from(&PexConfig::config_path()).expect("saved voice mode");
        assert_eq!(saved.dictation_inject_mode, DictationInjectMode::Wtype);
        assert!(saved.dictation_auto_submit);
        assert!(!saved.earcons_enabled);
        assert_eq!(saved.spoken_mode, SpokenMode::Concise);
        assert!(!saved.dictation_voice_commands);
        assert!(!saved.dictation_strip_fillers);
        assert!(saved.agent_announce_prefix);
    }
}
