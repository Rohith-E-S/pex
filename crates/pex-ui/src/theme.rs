//! Shared palette for the mini-player and Studio surfaces.

use rune::Color;

pub fn hex(rgb: u32, a: f32) -> Color {
    let r = ((rgb >> 16) & 0xff) as f32 / 255.0;
    let g = ((rgb >> 8) & 0xff) as f32 / 255.0;
    let b = (rgb & 0xff) as f32 / 255.0;
    Color::p3a(r, g, b, a)
}

pub struct StitchTheme {
    pub bg: Color,
    pub card: Color,
    pub card_nested: Color,
    pub overlay_bg: Color,
    pub border: Color,
    pub border_subtle: Color,
    pub text: Color,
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
    StitchTheme {
        bg: hex(0x131313, 1.0),
        card: hex(0x1a1a1a, 1.0),
        card_nested: hex(0x202020, 1.0),
        overlay_bg: hex(0x000000, 0.68),
        border: hex(0x2c2c2e, 1.0),
        border_subtle: hex(0xffffff, 0.16),
        text: hex(0xe5e2e1, 1.0),
        text_muted: hex(0x9a9a9e, 1.0),
        green: hex(0x55ee71, 1.0),
        green_fill: hex(0x30d158, 1.0),
        green_tint: hex(0x30d158, 0.14),
        green_border: hex(0x55ee71, 0.35),
        pill_active: hex(0x2a2a2c, 1.0),
        pill_border: hex(0x3e3e42, 1.0),
        btn_bg: hex(0x262628, 1.0),
        white_pill: hex(0xe5e2e1, 1.0),
        dark_text: hex(0x0d140e, 1.0),
        danger: hex(0xff6b6b, 1.0),
        danger_tint: hex(0xff6b6b, 0.12),
        danger_border: hex(0xff6b6b, 0.35),
    }
}
