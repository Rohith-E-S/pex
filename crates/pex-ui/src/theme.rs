//! Shared palette for the mini-player and Studio surfaces.
//!
//! The hierarchy is built for a pure-black base with quiet elevation instead of
//! bright chrome:
//!
//! ```text
//! #000000  base        window / reader canvas
//! #0A0A0A  panel       cards and the overlay shell
//! #111111  panel+      nested controls, inputs, inactive pills
//! #1F1F1F  hairline    borders on panels
//! #333333  hairline+   hover / focus / selected borders
//! #F2F2F2  text        primary
//! #8A8A8A  text-dim    secondary / metadata
//! ```
//!
//! One accent (a restrained lime) marks active state, progress, and success.
//! Everything else stays monochrome so the accent keeps its meaning.

use rune::Color;

pub fn hex(rgb: u32, a: f32) -> Color {
    let r = ((rgb >> 16) & 0xff) as f32 / 255.0;
    let g = ((rgb >> 8) & 0xff) as f32 / 255.0;
    let b = (rgb & 0xff) as f32 / 255.0;
    Color::p3a(r, g, b, a)
}

pub struct StitchTheme {
    // Core surface hierarchy.
    pub base: Color,
    pub panel: Color,
    pub panel_raised: Color,
    pub hairline: Color,
    pub hairline_strong: Color,
    pub text: Color,
    pub text_dim: Color,
    pub accent: Color,
    pub accent_muted: Color,

    // Field names kept for the existing player/studio views.
    pub bg: Color,
    pub card: Color,
    pub card_nested: Color,
    pub overlay_bg: Color,
    pub border: Color,
    pub border_subtle: Color,
    pub text_muted: Color,
    pub green: Color,
    pub green_fill: Color,
    pub green_tint: Color,
    pub green_border: Color,
    pub pill_active: Color,
    pub pill_border: Color,
    pub btn_bg: Color,
    pub white_pill: Color,
    pub dark_text: Color,
    pub danger: Color,
    pub danger_tint: Color,
    pub danger_border: Color,
}

pub fn stitch_theme() -> StitchTheme {
    let base = hex(0x000000, 1.0);
    let panel = hex(0x0a0a0a, 1.0);
    let panel_raised = hex(0x111111, 1.0);
    let hairline = hex(0x1f1f1f, 1.0);
    let hairline_strong = hex(0x333333, 1.0);
    let text = hex(0xf2f2f2, 1.0);
    let text_dim = hex(0x8a8a8a, 1.0);
    let accent = hex(0xb8e986, 1.0);

    StitchTheme {
        base,
        panel,
        panel_raised,
        hairline,
        hairline_strong,
        text,
        text_dim,
        accent,
        accent_muted: hex(0xb8e986, 0.14),

        bg: base,
        card: panel,
        card_nested: panel_raised,
        // The overlay floats over arbitrary content, so it keeps an almost-black
        // shell rather than being fully transparent.
        overlay_bg: hex(0x050505, 0.96),
        border: hairline,
        border_subtle: hairline_strong,
        text_muted: text_dim,
        green: accent,
        green_fill: accent,
        green_tint: hex(0xb8e986, 0.16),
        green_border: hex(0xb8e986, 0.38),
        pill_active: panel_raised,
        pill_border: hairline_strong,
        btn_bg: panel_raised,
        white_pill: text,
        dark_text: hex(0x0a0a0a, 1.0),
        danger: hex(0xff7b72, 1.0),
        danger_tint: hex(0xff7b72, 0.12),
        danger_border: hex(0xff7b72, 0.35),
    }
}
