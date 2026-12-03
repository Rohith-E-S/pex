//! Models & Setup tab: hardware guard, speed/offload defaults, model install/default.

use pex_core::catalog::{curated_catalog, find_model};
use pex_core::config::PexConfig;
use pex_core::hardware::HardwareProfile;
use rune::{Color, El, TextStyle, col, el, row, text};

use crate::theme::StitchTheme;

use super::StudioState;
use super::actions::{
    cancel_remove, confirm_remove, install_launcher, install_model, offload_30, offload_60,
    offload_120, remove_model, save_configs, set_default_model, speed_08, speed_10, speed_15,
    speed_20, speed_125,
};
use super::widgets::{studio_btn_styled, studio_button, studio_danger_button, studio_white_button};

pub fn view(s: &StudioState, st: &StitchTheme) -> El {
    let hardware = HardwareProfile::detect();
    let guard_pct = if hardware.available_ram_mb > 0 {
        ((s.config.unified_memory_floor_mb as f32 / hardware.available_ram_mb as f32) * 100.0)
            .min(100.0)
    } else {
        0.0
    };
    let hardware_info = format!(
        "Hardware Tier · {}   ·   Available RAM · {} MB   ·   Unified Memory Guard floor · {} MB",
        hardware.tier, hardware.available_ram_mb, s.config.unified_memory_floor_mb
    );

    let mut speed_pills = row().gap(4.0);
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
        let active = (s.config.default_speed - speed).abs() < f32::EPSILON;
        speed_pills = speed_pills.child(studio_btn_styled(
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
    let speed_card = row()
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
                .child(speed_pills),
        );

    let mut offload_pills = row().gap(4.0);
    for seconds in [30_u64, 60, 120] {
        let key = format!("offload-{seconds}");
        let callback = match seconds {
            30 => offload_30,
            60 => offload_60,
            _ => offload_120,
        };
        let active = s.config.idle_unload_secs == seconds;
        offload_pills = offload_pills.child(studio_btn_styled(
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
    let offload_card = row()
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
                .child(offload_pills),
        );

    let models_root = PexConfig::models_dir();
    let mut model_rows = col().w_full().gap(8.0);
    for model in curated_catalog() {
        let installed = model.is_installed(&models_root);
        let is_default = s.config.default_model == model.id;
        let badge = match (installed, is_default) {
            (true, true) => "Installed · Default",
            (true, false) => "Installed",
            (false, true) => "Not Installed · configured default",
            (false, false) => "Not Installed",
        };
        let estimate = match model.estimated_vram_mb {
            Some(vram) => format!("RAM {} MB · VRAM {} MB", model.estimated_ram_mb, vram),
            None => format!("RAM {} MB", model.estimated_ram_mb),
        };
        let id = model.id.clone();
        let mut model_row = row().w_full().center_y().gap(8.0).child(
            col()
                .grow(1.0)
                .gap(2.0)
                .child(
                    text(model.display_name.clone())
                        .font(TextStyle::new(13.0, 600.0))
                        .color(st.text),
                )
                .child(
                    text(format!("{badge} · {estimate}"))
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                ),
        );
        if installed {
            let default_id = id.clone();
            model_row = model_row.child(studio_button(
                &format!("default-{}", id),
                if is_default { "Default" } else { "Set Default" },
                is_default,
                move |s: &mut StudioState, _: &mut rune::Tx| set_default_model(s, &default_id),
            ));
            if s.confirm_remove.as_deref() == Some(id.as_str()) {
                let remove_id = id.clone();
                model_row = model_row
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
                model_row = model_row.child(studio_btn_styled(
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
            model_row = model_row.child(studio_button(
                &format!("install-{}", id),
                "Install",
                false,
                move |s: &mut StudioState, _: &mut rune::Tx| install_model(s, &install_id),
            ));
        }
        model_rows = model_rows.child(
            model_row
                .px(14.0)
                .py(10.0)
                .radius(12.0)
                .fill(st.card)
                .border(1.0, st.border),
        );
    }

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
                text(format!("{guard_pct:.1}% Guard"))
                    .font(TextStyle::new(11.0, 500.0))
                    .color(st.text_muted),
            ),
    );
    if let Some(spec) = find_model(&s.config.default_model) {
        if !spec.is_installed(&models_root) {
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
    }
    root.child(
        row()
            .w_full()
            .gap(10.0)
            .child(speed_card)
            .child(offload_card),
    )
    .child(
        col()
            .w_full()
            .grow(1.0)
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
