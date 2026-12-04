//! Shared palette for the mini-player and Studio surfaces.
//!
//! Pure-black base canvas with a tight set of elevated surfaces (`#0A0A0A`–`#161616`) separated
//! by 1px hairline borders (`#1F1F1F` / `#333333`), plus one clean green accent.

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

/// Accent hue shared by every "green" role so the palette stays one cohesive tone.
const ACCENT: u32 = 0x4ade80;

pub fn stitch_theme() -> StitchTheme {
    StitchTheme {
        // Base canvas: true black.
        bg: hex(0x000000, 1.0),
        // Elevated surfaces, in ascending elevation.
        card: hex(0x0a0a0a, 1.0),
        card_nested: hex(0x111111, 1.0),
        btn_bg: hex(0x111111, 1.0),
        pill_active: hex(0x161616, 1.0),
        // Scrims sit on top of the canvas, so they stay black.
        overlay_bg: hex(0x000000, 0.68),
        // 1px hairlines: `border` is the default, `pill_border` the brighter emphasis step.
        border: hex(0x1f1f1f, 1.0),
        border_subtle: hex(0xffffff, 0.10),
        pill_border: hex(0x333333, 1.0),
        // Type: high-contrast primary, muted secondary.
        text: hex(0xf2f2f2, 1.0),
        text_muted: hex(0x8a8a8a, 1.0),
        // One accent, with fill/tint/border variants of the same tone.
        green: hex(ACCENT, 1.0),
        green_fill: hex(ACCENT, 1.0),
        green_tint: hex(ACCENT, 0.14),
        green_border: hex(ACCENT, 0.35),
        // Text color for content placed on the accent or on a white pill.
        dark_text: hex(0x000000, 1.0),
        white_pill: hex(0xf2f2f2, 1.0),
        // Destructive actions.
        danger: hex(0xff6b6b, 1.0),
        danger_tint: hex(0xff6b6b, 0.12),
        danger_border: hex(0xff6b6b, 0.35),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Perceptual-ish weight of a linear-sRGB color, used to order the elevation ramp.
    fn lum(c: Color) -> f32 {
        0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b
    }

    #[test]
    fn base_canvas_is_pure_black() {
        let t = stitch_theme();
        assert_eq!(t.bg, hex(0x000000, 1.0));
        assert_eq!(t.bg, Color::BLACK);
        // The scrim is black too, only translucent.
        assert_eq!(t.overlay_bg, hex(0x000000, 0.68));
    }

    #[test]
    fn elevated_surfaces_are_distinct_and_above_the_canvas() {
        let t = stitch_theme();
        assert_eq!(t.card, hex(0x0a0a0a, 1.0));
        assert_eq!(t.card_nested, hex(0x111111, 1.0));
        assert_eq!(t.btn_bg, hex(0x111111, 1.0));
        assert_eq!(t.pill_active, hex(0x161616, 1.0));

        assert!(lum(t.bg) < lum(t.card), "card must sit above the canvas");
        assert!(
            lum(t.card) < lum(t.card_nested),
            "nested card must sit above card"
        );
        assert!(
            lum(t.card_nested) <= lum(t.pill_active),
            "pill must not sink below card"
        );
        // Everything elevated stays dark: the palette never leaks into mid-gray surfaces.
        for name in ["card", "card_nested", "btn_bg", "pill_active"] {
            let c = match name {
                "card" => t.card,
                "card_nested" => t.card_nested,
                "btn_bg" => t.btn_bg,
                _ => t.pill_active,
            };
            assert!(
                lum(c) <= lum(hex(0x202020, 1.0)),
                "{name} is too bright for a black theme"
            );
        }
    }

    #[test]
    fn hairline_border_hierarchy() {
        let t = stitch_theme();
        assert_eq!(t.border, hex(0x1f1f1f, 1.0));
        assert_eq!(t.pill_border, hex(0x333333, 1.0));
        // Default hairline is dimmer than the emphasis hairline, and both clear the surfaces.
        assert!(
            lum(t.border) < lum(t.pill_border),
            "border must be dimmer than pill_border"
        );
        assert!(
            lum(t.card) < lum(t.border),
            "hairline must be visible against the card"
        );
        // `border_subtle` is the translucent variant of the same hairline.
        assert_eq!(t.border_subtle.a, 0.10);
        assert_eq!(t.border_subtle.r, hex(0xffffff, 0.10).r);
        assert_eq!(t.border_subtle.g, hex(0xffffff, 0.10).g);
        assert_eq!(t.border_subtle.b, hex(0xffffff, 0.10).b);
    }

    #[test]
    fn text_contrast() {
        let t = stitch_theme();
        assert_eq!(t.text, hex(0xf2f2f2, 1.0));
        assert_eq!(t.text_muted, hex(0x8a8a8a, 1.0));
        assert_eq!(t.white_pill, hex(0xf2f2f2, 1.0));
        assert_eq!(t.dark_text, hex(0x000000, 1.0));

        // Primary reads far brighter than secondary, and both clear the canvas.
        assert!(lum(t.text) > lum(t.text_muted));
        assert!(lum(t.text_muted) > lum(t.card_nested));
        assert!(lum(t.text) > 0.7, "primary text must be near-white");

        // Accent-on-text stays legible both ways.
        assert!(
            lum(t.dark_text) < lum(t.green_fill),
            "dark text must sit darker than the accent"
        );
        assert!(lum(t.text) > lum(t.bg), "text must read against the canvas");
    }

    #[test]
    fn accent_and_danger_are_cohesive_and_visible() {
        let t = stitch_theme();
        assert_eq!(t.green, t.green_fill, "accent roles share one tone");
        assert_eq!(t.green, hex(ACCENT, 1.0));
        assert_eq!(t.green_tint, hex(ACCENT, 0.14));
        assert_eq!(t.green_border, hex(ACCENT, 0.35));

        assert_eq!(t.danger, hex(0xff6b6b, 1.0));
        assert_eq!(t.danger_tint, hex(0xff6b6b, 0.12));
        assert_eq!(t.danger_border, hex(0xff6b6b, 0.35));

        assert!(
            lum(t.green) > lum(t.card),
            "accent must stand out from surfaces"
        );
        assert!(
            lum(t.danger) > lum(t.card),
            "danger must stand out from surfaces"
        );
    }
}
