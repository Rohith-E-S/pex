//! Reusable Studio pills, buttons, and cards.

use rune::{Color, El, TextStyle, Tx, col, el, text};

use crate::theme::{StitchTheme, stitch_theme};

use super::StudioState;

pub fn studio_btn_styled(
    key: &str,
    label_txt: &str,
    bg: Color,
    border_color: Color,
    fg: Color,
    radius: f32,
    on_click: impl Fn(&mut StudioState, &mut Tx) + 'static,
) -> El {
    el().key(key)
        .role("button")
        // Accessible name excludes decorative leading glyphs (\u{25B6}/\u{2713}/\u{25CF})
        // that the visual label may carry.
        .label({
            let aria = label_txt.trim_start_matches(['\u{25B6}', '\u{2713}', '\u{25CF}', ' ']);
            if aria.is_empty() { label_txt } else { aria }
        })
        .hit()
        .px(12.0)
        .py(6.0)
        .radius(radius)
        .fill(bg)
        .border(1.0, border_color)
        .on_press_tx(on_click)
        .child(text(label_txt).font(TextStyle::new(12.0, 600.0)).color(fg))
}

pub fn studio_button(
    key: &str,
    label_txt: &str,
    active: bool,
    on_click: impl Fn(&mut StudioState, &mut Tx) + 'static,
) -> El {
    let st = stitch_theme();
    if active {
        studio_btn_styled(
            key,
            label_txt,
            st.pill_active,
            st.pill_border,
            st.text,
            9999.0,
            on_click,
        )
    } else {
        studio_btn_styled(
            key, label_txt, st.btn_bg, st.border, st.text, 9999.0, on_click,
        )
    }
}

pub fn studio_green_button(
    key: &str,
    label_txt: &str,
    on_click: impl Fn(&mut StudioState, &mut Tx) + 'static,
) -> El {
    let st = stitch_theme();
    studio_btn_styled(
        key,
        label_txt,
        st.green_fill,
        st.green_fill,
        st.dark_text,
        9999.0,
        on_click,
    )
}

pub fn studio_white_button(
    key: &str,
    label_txt: &str,
    on_click: impl Fn(&mut StudioState, &mut Tx) + 'static,
) -> El {
    let st = stitch_theme();
    studio_btn_styled(
        key,
        label_txt,
        st.white_pill,
        st.white_pill,
        st.dark_text,
        9999.0,
        on_click,
    )
}

pub fn studio_tab_button(
    key: &str,
    label_txt: &str,
    active: bool,
    on_click: impl Fn(&mut StudioState, &mut Tx) + 'static,
) -> El {
    let st = stitch_theme();
    if active {
        studio_btn_styled(
            key,
            label_txt,
            st.pill_active,
            st.pill_border,
            st.text,
            9999.0,
            on_click,
        )
    } else {
        studio_btn_styled(
            key,
            label_txt,
            Color::TRANSPARENT,
            Color::TRANSPARENT,
            st.text_muted,
            9999.0,
            on_click,
        )
    }
}

pub fn studio_danger_button(
    key: &str,
    label_txt: &str,
    on_click: impl Fn(&mut StudioState, &mut Tx) + 'static,
) -> El {
    let st = stitch_theme();
    studio_btn_styled(
        key,
        label_txt,
        st.danger_tint,
        st.danger_border,
        st.danger,
        9999.0,
        on_click,
    )
}

pub fn studio_card(st: &StitchTheme) -> El {
    col()
        .w_full()
        .px(14.0)
        .py(12.0)
        .gap(10.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
}
