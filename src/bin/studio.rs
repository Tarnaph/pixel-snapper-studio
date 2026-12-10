#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, TextureHandle, TextureOptions, Vec2};
use image::codecs::jpeg::JpegEncoder;
use image::{imageops::FilterType, DynamicImage, GenericImageView, GrayImage, RgbaImage};
use spritefusion_pixel_snapper::bg_remove::{
    apply_bg_mask, composite_preview_backdrop, default_bg_models_dir, discover_bg_models,
    download_bg_model, predict_bg_mask, BgPreviewBackdrop, BgRefineParams, CuratedBgModel,
    CURATED_BG_MODELS,
};
use spritefusion_pixel_snapper::cmyk::{
    load_dynamic_image_from_path, save_cmyk_tiff_file, ColorSpaceMode, CmykConverter, CmykIntent,
    CmykOptions, CmykProfileSpec,
};
use spritefusion_pixel_snapper::pattern::{
    apply_pattern, apply_pattern_rgba, estimate_pattern_dims, tile_rgba, PatternAxis,
    PatternMethod, PatternParams,
};
use spritefusion_pixel_snapper::photo::{
    despeckle_image, process_photo, unsharp_mask_rgba, upscale_nearest, DitherMode, PhotoOptions,
    UnsharpMaskParams,
};
use spritefusion_pixel_snapper::recolor::{
    apply_recolor_rgba, extract_recolor_groups, RecolorGroup, RecolorParams,
};
use spritefusion_pixel_snapper::svg::{
    count_vector_nodes, image_to_pdf, image_to_svg, render_smooth_vector_png_with_options,
    SvgOptions, SvgStyle,
};
use spritefusion_pixel_snapper::upscale_ai::{
    blend_ai_output_tuned, default_models_dir, discover_onnx_models, download_curated_model,
    find_curated_model_info, upscale_image_onnx_with_cancel, AiBackend, AiToneParams,
    CuratedOnnxModel, CURATED_ONNX_MODELS,
};
use spritefusion_pixel_snapper::vectorize::{
    build_vector_pro_pdf, render_cubic_layers_rgba, vectorize_pro, VectorPreset, VectorProOptions,
    VectorProResult,
};
use spritefusion_pixel_snapper::{parse_palette_hex, snap_dynamic_image, Config};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

mod sanzo_wada;
use sanzo_wada::{expand_sanzo_wada_palette, SANZO_WADA_ALL_HEX, SANZO_WADA_COMBOS};

mod ui_theme {
    use eframe::egui::{self, Color32, FontId, TextStyle};

    pub const SPACE_XS: f32 = 4.0;
    pub const SPACE_SM: f32 = 6.0;
    pub const SPACE_MD: f32 = 8.0;

    pub const RADIUS_SM: f32 = 4.0;
    pub const RADIUS_MD: f32 = 6.0;

    pub const BG_CANVAS: Color32 = Color32::from_rgb(18, 20, 26);
    pub const BG_PANEL: Color32 = Color32::from_rgb(24, 26, 33);
    pub const CARD_BG: Color32 = Color32::from_rgb(30, 33, 42);
    pub const CARD_ACTIVE_BG: Color32 = Color32::from_rgb(32, 42, 60);
    pub const CARD_STROKE: Color32 = Color32::from_rgb(52, 58, 74);
    pub const CARD_INFO_BG: Color32 = Color32::from_rgb(25, 34, 46);
    pub const CARD_INFO_STROKE: Color32 = Color32::from_rgb(54, 102, 138);
    pub const BTN_MUTED_BG: Color32 = Color32::from_rgb(38, 41, 50);
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(175, 180, 192);

    pub const BG_CANVAS_LIGHT: Color32 = Color32::from_rgb(232, 236, 242);
    pub const BG_PANEL_LIGHT: Color32 = Color32::from_rgb(245, 246, 250);
    pub const CARD_BG_LIGHT: Color32 = Color32::from_rgb(255, 255, 255);
    pub const CARD_ACTIVE_BG_LIGHT: Color32 = Color32::from_rgb(232, 242, 255);
    pub const CARD_ACTIVE_STROKE_LIGHT: Color32 = Color32::from_rgb(120, 168, 228);
    pub const CARD_STROKE_LIGHT: Color32 = Color32::from_rgb(212, 218, 228);
    pub const CARD_INFO_BG_LIGHT: Color32 = Color32::from_rgb(236, 244, 253);
    pub const CARD_INFO_STROKE_LIGHT: Color32 = Color32::from_rgb(156, 192, 232);
    pub const BTN_MUTED_BG_LIGHT: Color32 = Color32::from_rgb(226, 230, 238);
    pub const TEXT_MUTED_LIGHT: Color32 = Color32::from_rgb(92, 100, 115);

    pub const ACCENT_TEAL: Color32 = Color32::from_rgb(32, 130, 145);
    pub const ACCENT_BLUE: Color32 = Color32::from_rgb(45, 105, 190);
    pub const ACCENT_PURPLE: Color32 = Color32::from_rgb(115, 70, 175);
    pub const ACCENT_GREEN: Color32 = Color32::from_rgb(42, 135, 85);
    pub const ACCENT_PROOF: Color32 = Color32::from_rgb(145, 68, 168);
    pub const ACCENT_GAMUT: Color32 = Color32::from_rgb(200, 42, 152);
    pub const ACCENT_AMBER: Color32 = Color32::from_rgb(195, 115, 25);
    pub const ACCENT_VECTOR: Color32 = Color32::from_rgb(20, 150, 195);

    pub const STATUS_OK: Color32 = Color32::from_rgb(135, 225, 165);
    pub const STATUS_WARN: Color32 = Color32::from_rgb(245, 195, 95);
    pub const STATUS_ERR: Color32 = Color32::from_rgb(240, 95, 95);

    pub fn is_dark(ui: &egui::Ui) -> bool {
        ui.visuals().dark_mode
    }

    pub fn text_muted(ui: &egui::Ui) -> Color32 {
        if is_dark(ui) { TEXT_MUTED } else { TEXT_MUTED_LIGHT }
    }

    pub fn status_ok(ui: &egui::Ui) -> Color32 {
        if is_dark(ui) { STATUS_OK } else { Color32::from_rgb(22, 128, 66) }
    }

    pub fn status_warn(ui: &egui::Ui) -> Color32 {
        if is_dark(ui) { STATUS_WARN } else { Color32::from_rgb(168, 102, 0) }
    }

    pub fn status_err(ui: &egui::Ui) -> Color32 {
        if is_dark(ui) { STATUS_ERR } else { Color32::from_rgb(192, 42, 42) }
    }

    pub fn accent_link(ui: &egui::Ui) -> Color32 {
        if is_dark(ui) {
            Color32::from_rgb(145, 205, 255)
        } else {
            Color32::from_rgb(24, 96, 188)
        }
    }

    pub fn tab_inactive_bg(ui: &egui::Ui) -> Color32 {
        if is_dark(ui) {
            Color32::from_rgb(38, 40, 48)
        } else {
            BTN_MUTED_BG_LIGHT
        }
    }

    pub fn tab_inactive_text(ui: &egui::Ui) -> Color32 {
        if is_dark(ui) {
            Color32::from_rgb(185, 190, 200)
        } else {
            Color32::from_rgb(48, 54, 66)
        }
    }

    pub fn card_frame(ui: &egui::Ui) -> egui::Frame {
        let (fill, stroke) = if is_dark(ui) {
            (CARD_BG, CARD_STROKE)
        } else {
            (CARD_BG_LIGHT, CARD_STROKE_LIGHT)
        };
        egui::Frame::none()
            .fill(fill)
            .stroke(egui::Stroke::new(1.0, stroke))
            .rounding(RADIUS_MD)
            .inner_margin(SPACE_MD)
    }

    pub fn card_active_frame(ui: &egui::Ui) -> egui::Frame {
        let (fill, stroke) = if is_dark(ui) {
            (CARD_ACTIVE_BG, CARD_INFO_STROKE)
        } else {
            (CARD_ACTIVE_BG_LIGHT, CARD_ACTIVE_STROKE_LIGHT)
        };
        egui::Frame::none()
            .fill(fill)
            .stroke(egui::Stroke::new(1.0, stroke))
            .rounding(RADIUS_MD)
            .inner_margin(SPACE_MD)
    }

    pub fn info_card_frame(ui: &egui::Ui) -> egui::Frame {
        let (fill, stroke) = if is_dark(ui) {
            (CARD_INFO_BG, CARD_INFO_STROKE)
        } else {
            (CARD_INFO_BG_LIGHT, CARD_INFO_STROKE_LIGHT)
        };
        egui::Frame::none()
            .fill(fill)
            .stroke(egui::Stroke::new(1.0, stroke))
            .rounding(RADIUS_MD)
            .inner_margin(egui::Margin::symmetric(SPACE_MD, SPACE_SM))
    }

    pub fn sub_bar_frame(ui: &egui::Ui) -> egui::Frame {
        let (fill, stroke) = if is_dark(ui) {
            (BG_PANEL, CARD_STROKE)
        } else {
            (CARD_BG_LIGHT, CARD_STROKE_LIGHT)
        };
        egui::Frame::none()
            .fill(fill)
            .stroke(egui::Stroke::new(1.0, stroke))
            .rounding(RADIUS_MD)
            .inner_margin(egui::Margin::symmetric(SPACE_MD, SPACE_XS))
    }

    pub fn warn_card_frame(ui: &egui::Ui) -> egui::Frame {
        let (fill, stroke) = if is_dark(ui) {
            (Color32::from_rgb(56, 38, 18), Color32::from_rgb(235, 165, 65))
        } else {
            (Color32::from_rgb(255, 245, 224), Color32::from_rgb(214, 148, 42))
        };
        egui::Frame::none()
            .fill(fill)
            .stroke(egui::Stroke::new(1.0, stroke))
            .rounding(RADIUS_MD)
            .inner_margin(SPACE_MD)
    }

    pub fn err_banner_frame(ui: &egui::Ui) -> egui::Frame {
        let fill = if is_dark(ui) {
            Color32::from_rgb(75, 28, 32)
        } else {
            Color32::from_rgb(253, 232, 234)
        };
        egui::Frame::none()
            .fill(fill)
            .rounding(RADIUS_SM)
            .inner_margin(egui::Margin::symmetric(SPACE_MD, SPACE_XS))
    }

    pub fn toast_frame(ui: &egui::Ui, bg_dark: Color32, bg_light: Color32, border: Color32) -> egui::Frame {
        let fill = if is_dark(ui) { bg_dark } else { bg_light };
        egui::Frame::none()
            .fill(fill)
            .stroke(egui::Stroke::new(1.2, border))
            .rounding(RADIUS_MD)
            .inner_margin(SPACE_MD + SPACE_XS)
    }

    pub fn apply(ctx: &egui::Context) {
        let mut dark = egui::Visuals::dark();
        dark.window_rounding = egui::Rounding::same(RADIUS_MD);
        dark.panel_fill = BG_PANEL;
        dark.window_fill = BG_PANEL;
        dark.extreme_bg_color = BG_CANVAS;
        dark.widgets.inactive.bg_fill = BTN_MUTED_BG;
        dark.widgets.inactive.rounding = egui::Rounding::same(RADIUS_SM);
        dark.widgets.hovered.rounding = egui::Rounding::same(RADIUS_SM);
        dark.widgets.active.rounding = egui::Rounding::same(RADIUS_SM);
        ctx.set_visuals_of(egui::Theme::Dark, dark);

        let mut light = egui::Visuals::light();
        light.window_rounding = egui::Rounding::same(RADIUS_MD);
        light.panel_fill = BG_PANEL_LIGHT;
        light.window_fill = BG_PANEL_LIGHT;
        light.extreme_bg_color = BG_CANVAS_LIGHT;
        light.widgets.inactive.bg_fill = BTN_MUTED_BG_LIGHT;
        light.widgets.inactive.rounding = egui::Rounding::same(RADIUS_SM);
        light.widgets.hovered.rounding = egui::Rounding::same(RADIUS_SM);
        light.widgets.active.rounding = egui::Rounding::same(RADIUS_SM);
        ctx.set_visuals_of(egui::Theme::Light, light);

        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = egui::vec2(SPACE_MD, SPACE_SM);
        style.spacing.button_padding = egui::vec2(SPACE_MD, SPACE_XS);
        style.text_styles.insert(TextStyle::Heading, FontId::proportional(17.0));
        style.text_styles.insert(TextStyle::Body, FontId::proportional(13.5));
        style.text_styles.insert(TextStyle::Button, FontId::proportional(13.0));
        style.text_styles.insert(TextStyle::Small, FontId::proportional(11.5));
        style.text_styles.insert(TextStyle::Monospace, FontId::monospace(12.5));
        ctx.set_style(style);
    }
}

const PRESET_PALETTES: &[(&str, &str)] = &[
    ("Game Boy (4)", "0f380f,306230,8bac0f,9bbc0f"),
    ("Game Boy Pocket (4)", "1f1f1f,595959,a6a6a6,e8e8e8"),
    ("1-Bit P&B (2)", "000000,ffffff"),
    ("1-Bit Sépia (2)", "2b1d12,f3e3c6"),
    ("CGA (4)", "000000,55ffff,ff55ff,ffffff"),
    ("Oil 6 (6)", "fbf5ef,f2d3ab,c69fa5,8b6d9c,494d7e,272744"),
    (
        "Vampiro / Gótico (6)",
        "0b090a,161a1d,660708,a4161a,e5383b,f5f3f4",
    ),
    (
        "SLSO8 (8)",
        "0d2b45,203c56,544e68,8d697a,d08159,ffaa5e,ffd4a3,ffecd6",
    ),
    (
        "Cyberpunk Neon (8)",
        "0d0221,261447,541388,d90368,ff2a6d,05d9e8,d1f7ff,ffd300",
    ),
    (
        "Pastel Pop (8)",
        "2d223c,ff85a1,fbb1bd,ffd6a5,fdffb6,caffbf,9bf6ff,a0c4ff",
    ),
    (
        "Outono / Madeira (8)",
        "22181c,5a2a27,8f3d2e,c85a32,e68a3e,f4b966,f6e2b3,fff8eb",
    ),
    (
        "PICO-8 (16)",
        "000000,1d2b53,7e2553,008751,ab5236,5f574f,c2c3c7,fff1e8,ff004d,ffa300,ffec27,00e436,29adff,83769c,ff77a8,ffccaa",
    ),
    (
        "Sweetie 16 (16)",
        "1a1c2c,5d275d,b13e53,ef7d57,ffcd75,a7f070,38b764,257179,29366f,3b5dc9,41a6f6,73eff7,f4f4f4,94b0c2,566c86,333c57",
    ),
    (
        "Endesga 16 (16)",
        "e4a672,b86f50,743f39,3f2832,9e2835,e53b44,fb922b,ffe762,63c64d,327345,193d3f,4f6781,afbfd2,ffffff,2ce8f5,0484d1",
    ),
    (
        "DB16 (16)",
        "140c1c,442434,30346d,4e4a4e,854c30,346524,d04648,757161,597dce,d27d2c,8595a1,6daa2c,d2aa99,6dc2ca,dad45e,deeed6",
    ),
    (
        "NES Clássico (16)",
        "000000,7c7c7c,bcbcbc,fcfcfc,a80020,e40058,f83800,fca044,ac7c00,f8b800,00a800,00a844,0078f8,3cbcfc,6844fc,d800cc",
    ),
    (
        "Commodore 64 (16)",
        "000000,ffffff,880000,aaffee,cc44cc,00cc55,0000aa,eeee77,dd8855,664400,ff7777,333333,777777,aaff66,0088ff,bbbbbb",
    ),
    (
        "Endesga 32 (32)",
        "be4a2f,d77643,ead4aa,e4a672,b86f50,733e39,3e2731,a22633,e43b44,f77622,feae34,fee761,63c74d,3e8948,265c42,193c3e,124e89,0099db,2ce8f5,ffffff,c0cbdc,8b9bb4,5a6988,3a4466,262b44,181425,ff0044,68386c,b55088,f6757a,e8b796,c28569",
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StudioTab {
    Pattern,
    Recolor,
    Ai,
    Pixel,
    Vector,
    Export,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatternPreviewMode {
    SplitTileAndMosaic,
    MosaicOnly,
    TileOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatternMosaicGrid {
    Auto,
    Grid2x2,
    Grid3x3,
    Strip3x1,
    Strip1x3,
}

impl PatternMosaicGrid {
    fn resolve(self, axis: PatternAxis) -> (u32, u32) {
        match self {
            Self::Auto => match axis {
                PatternAxis::Horizontal => (3, 1),
                PatternAxis::Vertical => (1, 3),
                PatternAxis::Both | PatternAxis::Off => (2, 2),
            },
            Self::Grid2x2 => (2, 2),
            Self::Grid3x3 => (3, 3),
            Self::Strip3x1 => (3, 1),
            Self::Strip1x3 => (1, 3),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportTileRepeat {
    Single1x1,
    Grid2x2,
    Grid3x3,
}

impl ExportTileRepeat {
    fn dims(self) -> (u32, u32) {
        match self {
            Self::Single1x1 => (1, 1),
            Self::Grid2x2 => (2, 2),
            Self::Grid3x3 => (3, 3),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppMode {
    Photo,
    Snapper,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    SideBySide,
    SplitCompare,
    ResultOnly,
    OriginalOnly,
}

#[derive(Debug, Clone, PartialEq)]
struct RenderParams {
    mode: AppMode,
    target_size: u32,
    k_colors: usize,
    unlimited_colors: bool,
    dither: DitherMode,
    dither_strength: f32,
    smooth: f32,
    contrast: f32,
    saturation: f32,
    sharpness: f32,
    despeckle: u32,
    pixel_size_override: f64,
    use_pixel_size_override: bool,
    palette_hex: String,
    use_custom_palette: bool,
    output_style: SvgStyle,
    vector_smooth_passes: u32,
    vector_simplify: f32,
}

impl RenderParams {
    fn svg_options(&self, scale: u32) -> SvgOptions {
        SvgOptions {
            scale: scale.max(1),
            crisp_edges: self.output_style == SvgStyle::Orthogonal,
            style: self.output_style,
            smooth_passes: self.vector_smooth_passes,
            simplify_tolerance: self.vector_simplify as f64,
        }
    }
}

impl Default for RenderParams {
    fn default() -> Self {
        Self {
            mode: AppMode::Photo,
            target_size: 140,
            k_colors: 24,
            unlimited_colors: false,
            dither: DitherMode::Bayer4,
            dither_strength: 0.30,
            smooth: 0.20,
            contrast: 1.08,
            saturation: 1.12,
            sharpness: 0.40,
            despeckle: 0,
            pixel_size_override: 8.0,
            use_pixel_size_override: false,
            palette_hex: String::new(),
            use_custom_palette: false,
            output_style: SvgStyle::Orthogonal,
            vector_smooth_passes: 1,
            vector_simplify: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CropAspect {
    Free,
    Square1x1,
    Portrait3x4,
    Landscape4x3,
    Wide16x9,
}

impl CropAspect {
    fn label(self) -> &'static str {
        match self {
            Self::Free => "Livre",
            Self::Square1x1 => "1:1",
            Self::Portrait3x4 => "3:4",
            Self::Landscape4x3 => "4:3",
            Self::Wide16x9 => "16:9",
        }
    }

    fn ratio(self) -> Option<f32> {
        match self {
            Self::Free => None,
            Self::Square1x1 => Some(1.0),
            Self::Portrait3x4 => Some(3.0 / 4.0),
            Self::Landscape4x3 => Some(4.0 / 3.0),
            Self::Wide16x9 => Some(16.0 / 9.0),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct StudioSnapshot {
    params: RenderParams,
    ai_tone: AiToneParams,
    transform_rot90: u8,
    crop_norm: Option<[f32; 4]>,
    pattern: PatternParams,
    pattern_enabled: bool,
    ai_version_id: Option<u64>,
}

#[derive(Debug, Clone)]
struct HistoryEntry {
    label: String,
    snapshot: StudioSnapshot,
}

#[derive(Clone, Default)]
struct AbVisualCache {
    label: String,
    result_tex: Option<TextureHandle>,
    result_rgba: Option<Arc<RgbaImage>>,
    grid_dims: Option<(u32, u32)>,
    ai_tex: Option<TextureHandle>,
    ai_rgba: Option<Arc<RgbaImage>>,
    ai_scale_factor: u32,
    ai_dims: Option<(u32, u32)>,
    raw_tex: Option<TextureHandle>,
    raw_rgba: Option<Arc<RgbaImage>>,
    raw_dims: Option<(u32, u32)>,
    pattern_tile_tex: Option<TextureHandle>,
    pattern_tile_rgba: Option<Arc<RgbaImage>>,
    pattern_mosaic_tex: Option<TextureHandle>,
    pattern_mosaic_rgba: Option<Arc<RgbaImage>>,
    pattern_dims: Option<(u32, u32)>,
}

impl AbVisualCache {
    fn has_tab_preview(&self, tab: StudioTab) -> bool {
        match tab {
            StudioTab::Pattern => {
                self.pattern_tile_tex.is_some() || self.pattern_mosaic_tex.is_some()
            }
            StudioTab::Recolor => self.raw_tex.is_some(),
            StudioTab::Ai => self.ai_tex.is_some() || self.raw_tex.is_some(),
            StudioTab::Pixel | StudioTab::Export => self.result_tex.is_some(),
            StudioTab::Vector => self.raw_tex.is_some(),
        }
    }
}

#[derive(Clone)]
struct AiStoredVersion {
    id: u64,
    label: String,
    info: String,
    ai_full: Arc<RgbaImage>,
    ai_prev: Arc<RgbaImage>,
    base_prev: Arc<RgbaImage>,
    scale_factor: u32,
    passes: u32,
}

fn describe_snapshot_diff(prev: &StudioSnapshot, next: &StudioSnapshot) -> String {
    if prev.transform_rot90 != next.transform_rot90 {
        return "Girar 90°".to_string();
    }
    if prev.crop_norm != next.crop_norm {
        return if next.crop_norm.is_some() {
            "Recorte aplicado".to_string()
        } else {
            "Recorte limpo".to_string()
        };
    }
    if prev.pattern_enabled != next.pattern_enabled || prev.pattern != next.pattern {
        if !next.pattern_enabled || next.pattern.axis == PatternAxis::Off {
            return "Pattern desligado (Original)".to_string();
        }
        return match next.pattern.axis {
            PatternAxis::Horizontal => "Pattern: Horizontal".to_string(),
            PatternAxis::Vertical => "Pattern: Vertical".to_string(),
            PatternAxis::Both => "Pattern: H + V".to_string(),
            PatternAxis::Off => "Pattern desligado".to_string(),
        };
    }
    if prev.ai_version_id != next.ai_version_id {
        return match next.ai_version_id {
            Some(id) => format!("IA versão #{}", id),
            None => "Sem IA (Original)".to_string(),
        };
    }
    if prev.ai_tone != next.ai_tone {
        if (prev.ai_tone.strength - next.ai_tone.strength).abs() > 1e-4 {
            return format!("Força IA: {:.0}%", next.ai_tone.strength * 100.0);
        }
        if (prev.ai_tone.sharpen - next.ai_tone.sharpen).abs() > 1e-4 {
            return format!("Nitidez IA: {:.2}", next.ai_tone.sharpen);
        }
        return "Ajuste luz/cor IA".to_string();
    }
    let a = &prev.params;
    let b = &next.params;
    if a.output_style != b.output_style {
        return match b.output_style {
            SvgStyle::Orthogonal => "Estilo: Pixel Quadrado".to_string(),
            SvgStyle::SmoothCurves => "Estilo: Curvas Suaves".to_string(),
        };
    }
    if a.vector_simplify != b.vector_simplify {
        return format!("Simplificação nós: {:.2}", b.vector_simplify);
    }
    if a.vector_smooth_passes != b.vector_smooth_passes {
        return format!("Passos curva: {}", b.vector_smooth_passes);
    }
    if a.target_size != b.target_size {
        return format!("Tamanho: {} px", b.target_size);
    }
    if a.k_colors != b.k_colors || a.unlimited_colors != b.unlimited_colors {
        return if b.unlimited_colors {
            "Cores: Originais".to_string()
        } else {
            format!("Cores: {}", b.k_colors)
        };
    }
    if a.use_custom_palette != b.use_custom_palette || a.palette_hex != b.palette_hex {
        return "Paleta alterada".to_string();
    }
    if a.dither != b.dither || (a.dither_strength - b.dither_strength).abs() > 1e-4 {
        return format!("Dither: {}", dither_label(b.dither));
    }
    if a.mode != b.mode {
        return "Modo alterado".to_string();
    }
    if a.despeckle != b.despeckle {
        return format!("Despeckle: {}", b.despeckle);
    }
    "Ajuste detalhes/cor".to_string()
}

#[derive(Debug, Clone)]
struct StudioPreset {
    name: String,
    builtin: bool,
    params: RenderParams,
}

fn builtin_studio_presets() -> Vec<StudioPreset> {
    vec![
        StudioPreset {
            name: "Retrato Suave HD (64c)".to_string(),
            builtin: true,
            params: RenderParams {
                mode: AppMode::Photo,
                target_size: 220,
                k_colors: 64,
                dither: DitherMode::Bayer8,
                dither_strength: 0.22,
                smooth: 0.30,
                contrast: 1.06,
                saturation: 1.08,
                sharpness: 0.45,
                output_style: SvgStyle::SmoothCurves,
                ..Default::default()
            },
        },
        StudioPreset {
            name: "Camiseta Vetor Limpo (32c)".to_string(),
            builtin: true,
            params: RenderParams {
                mode: AppMode::Photo,
                target_size: 260,
                k_colors: 32,
                dither: DitherMode::None,
                dither_strength: 0.0,
                smooth: 0.45,
                contrast: 1.14,
                saturation: 1.18,
                sharpness: 0.50,
                despeckle: 2,
                output_style: SvgStyle::SmoothCurves,
                ..Default::default()
            },
        },
        StudioPreset {
            name: "Pixel Art Retrô (16c Bayer)".to_string(),
            builtin: true,
            params: RenderParams {
                mode: AppMode::Photo,
                target_size: 128,
                k_colors: 16,
                dither: DitherMode::Bayer4,
                dither_strength: 0.40,
                smooth: 0.15,
                contrast: 1.12,
                saturation: 1.15,
                sharpness: 0.45,
                output_style: SvgStyle::Orthogonal,
                ..Default::default()
            },
        },
        StudioPreset {
            name: "HQ / Mangá P&B (1-Bit)".to_string(),
            builtin: true,
            params: RenderParams {
                mode: AppMode::Photo,
                target_size: 220,
                k_colors: 2,
                dither: DitherMode::Bayer4,
                dither_strength: 0.55,
                smooth: 0.20,
                contrast: 1.35,
                saturation: 0.0,
                sharpness: 0.60,
                palette_hex: "0d0d0d,f5f5f5".to_string(),
                use_custom_palette: true,
                output_style: SvgStyle::Orthogonal,
                ..Default::default()
            },
        },
    ]
}

fn studio_data_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let trimmed = local.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("PixelSnapperStudio");
        }
    }
    default_models_dir()
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

fn studio_presets_path() -> PathBuf {
    studio_data_dir().join("studio_presets.tsv")
}

fn studio_settings_path() -> PathBuf {
    studio_data_dir().join("studio_settings.tsv")
}

struct PersistedSettings {
    active_tab: StudioTab,
    selected_model_name: Option<String>,
    ai_tile_size: u32,
    ai_overlap: u32,
    ai_backend: AiBackend,
    ai_model_scales: HashMap<String, Option<u32>>,
    quick_export_dir: Option<PathBuf>,
    quick_export_format: QuickExportFormat,
    export_scale: u32,
    jpeg_quality: u8,
    export_tile_repeat: ExportTileRepeat,
    color_space_mode: ColorSpaceMode,
    cmyk_options: CmykOptions,
    preview_full_res: bool,
    unsharp_radius: f32,
    unsharp_percent: f32,
    unsharp_threshold: u8,
}

impl Default for PersistedSettings {
    fn default() -> Self {
        Self {
            active_tab: StudioTab::Pixel,
            selected_model_name: None,
            ai_tile_size: 256,
            ai_overlap: 16,
            ai_backend: AiBackend::Auto,
            ai_model_scales: HashMap::new(),
            quick_export_dir: None,
            quick_export_format: QuickExportFormat::Png,
            export_scale: 6,
            jpeg_quality: 95,
            export_tile_repeat: ExportTileRepeat::Single1x1,
            color_space_mode: ColorSpaceMode::Rgb,
            cmyk_options: CmykOptions::default(),
            preview_full_res: true,
            unsharp_radius: 2.0,
            unsharp_percent: 140.0,
            unsharp_threshold: 2,
        }
    }
}

fn load_studio_settings() -> PersistedSettings {
    let mut cfg = PersistedSettings::default();
    let Ok(content) = std::fs::read_to_string(studio_settings_path()) else {
        return cfg;
    };
    for line in content.lines() {
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        match key.trim() {
            "active_tab" => {
                cfg.active_tab = match val.trim() {
                    "pattern" => StudioTab::Pattern,
                    "recolor" => StudioTab::Recolor,
                    "ai" => StudioTab::Ai,
                    "vector" => StudioTab::Vector,
                    "export" => StudioTab::Export,
                    _ => StudioTab::Pixel,
                };
            }
            "selected_model_name" => {
                let s = val.trim();
                if !s.is_empty() {
                    cfg.selected_model_name = Some(s.to_string());
                }
            }
            "ai_tile_size" => {
                if let Ok(v) = val.trim().parse::<u32>() {
                    if matches!(v, 128 | 192 | 256 | 384 | 512) {
                        cfg.ai_tile_size = v;
                    }
                }
            }
            "ai_overlap" => {
                if let Ok(v) = val.trim().parse::<u32>() {
                    if v <= 64 {
                        cfg.ai_overlap = v;
                    }
                }
            }
            "ai_backend" => {
                cfg.ai_backend = match val.trim() {
                    "directml" => AiBackend::DirectML,
                    "cpu" => AiBackend::Cpu,
                    _ => AiBackend::Auto,
                };
            }
            "quick_export_dir" => {
                let p = PathBuf::from(val.trim());
                if p.is_dir() {
                    cfg.quick_export_dir = Some(p);
                }
            }
            "quick_export_format" => {
                cfg.quick_export_format = match val.trim() {
                    "jpg" => QuickExportFormat::Jpg,
                    "tiff" => QuickExportFormat::Tiff,
                    _ => QuickExportFormat::Png,
                };
            }
            "export_scale" => {
                if let Ok(v) = val.trim().parse::<u32>() {
                    cfg.export_scale = v.clamp(1, 64);
                }
            }
            "jpeg_quality" => {
                if let Ok(v) = val.trim().parse::<u8>() {
                    cfg.jpeg_quality = v.clamp(70, 100);
                }
            }
            "export_tile_repeat" => {
                cfg.export_tile_repeat = match val.trim() {
                    "2x2" => ExportTileRepeat::Grid2x2,
                    "3x3" => ExportTileRepeat::Grid3x3,
                    _ => ExportTileRepeat::Single1x1,
                };
            }
            "color_space_mode" => {
                cfg.color_space_mode = if val.trim().eq_ignore_ascii_case("cmyk") {
                    ColorSpaceMode::Cmyk
                } else {
                    ColorSpaceMode::Rgb
                };
            }
            "cmyk_profile" => {
                if let Ok(spec) = CmykProfileSpec::parse(val.trim()) {
                    cfg.cmyk_options.profile = spec;
                }
            }
            "cmyk_intent" => {
                if let Ok(intent) = CmykIntent::parse(val.trim()) {
                    cfg.cmyk_options.intent = intent;
                }
            }
            "cmyk_bpc" => {
                cfg.cmyk_options.black_point_compensation = val.trim() != "0";
            }
            "preview_full_res" => {
                cfg.preview_full_res = val.trim() != "0";
            }
            "unsharp_radius" => {
                if let Ok(v) = val.trim().parse::<f32>() {
                    if v.is_finite() {
                        cfg.unsharp_radius = v.clamp(0.5, 5.0);
                    }
                }
            }
            "unsharp_percent" => {
                if let Ok(v) = val.trim().parse::<f32>() {
                    if v.is_finite() {
                        cfg.unsharp_percent = v.clamp(10.0, 300.0);
                    }
                }
            }
            "unsharp_threshold" => {
                if let Ok(v) = val.trim().parse::<u8>() {
                    cfg.unsharp_threshold = v.min(20);
                }
            }
            "cmyk_paper" => {
                if let Ok(cols) = parse_palette_hex(val.trim()) {
                    if let Some(&c) = cols.first() {
                        cfg.cmyk_options.paper_color = c;
                    }
                }
            }
            k if k.starts_with("model_scale:") => {
                let model_key = k.trim_start_matches("model_scale:").trim().to_ascii_lowercase();
                if !model_key.is_empty() {
                    let parsed = match val.trim() {
                        "1" => Some(1),
                        "2" => Some(2),
                        "3" => Some(3),
                        "4" => Some(4),
                        _ => None,
                    };
                    cfg.ai_model_scales.insert(model_key, parsed);
                }
            }
            _ => {}
        }
    }
    cfg
}

fn save_studio_settings(app: &StudioApp) {
    let dir = studio_data_dir();
    let _ = std::fs::create_dir_all(&dir);
    let mut lines = Vec::new();
    lines.push(format!(
        "active_tab={}",
        match app.active_tab {
            StudioTab::Pattern => "pattern",
            StudioTab::Recolor => "recolor",
            StudioTab::Ai => "ai",
            StudioTab::Pixel => "pixel",
            StudioTab::Vector => "vector",
            StudioTab::Export => "export",
        }
    ));
    if let Some(m) = app
        .ai_models
        .get(app.selected_ai_model)
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
    {
        lines.push(format!("selected_model_name={}", m.replace(['\r', '\n'], "")));
    }
    lines.push(format!("ai_tile_size={}", app.ai_tile_size));
    lines.push(format!("ai_overlap={}", app.ai_overlap));
    lines.push(format!(
        "ai_backend={}",
        match app.ai_backend {
            AiBackend::Auto => "auto",
            AiBackend::DirectML => "directml",
            AiBackend::Cpu => "cpu",
        }
    ));
    if let Some(dir_p) = &app.quick_export_dir {
        lines.push(format!(
            "quick_export_dir={}",
            dir_p.display().to_string().replace(['\r', '\n'], "")
        ));
    }
    lines.push(format!(
        "quick_export_format={}",
        match app.quick_export_format {
            QuickExportFormat::Png => "png",
            QuickExportFormat::Jpg => "jpg",
            QuickExportFormat::Tiff => "tiff",
        }
    ));
    lines.push(format!("export_scale={}", app.export_scale));
    lines.push(format!("jpeg_quality={}", app.jpeg_quality));
    lines.push(format!(
        "export_tile_repeat={}",
        match app.export_tile_repeat {
            ExportTileRepeat::Single1x1 => "1x1",
            ExportTileRepeat::Grid2x2 => "2x2",
            ExportTileRepeat::Grid3x3 => "3x3",
        }
    ));
    lines.push(format!(
        "color_space_mode={}",
        match app.color_space_mode {
            ColorSpaceMode::Rgb => "rgb",
            ColorSpaceMode::Cmyk => "cmyk",
        }
    ));
    lines.push(format!(
        "cmyk_profile={}",
        match &app.cmyk_options.profile {
            CmykProfileSpec::Fogra39 => "fogra39".to_string(),
            CmykProfileSpec::SwopV2 => "swop".to_string(),
            CmykProfileSpec::CustomPath(p) => p.replace(['\r', '\n'], ""),
        }
    ));
    lines.push(format!(
        "cmyk_intent={}",
        match app.cmyk_options.intent {
            CmykIntent::RelativeColorimetric => "relative",
            CmykIntent::Perceptual => "perceptual",
        }
    ));
    lines.push(format!(
        "cmyk_bpc={}",
        if app.cmyk_options.black_point_compensation { "1" } else { "0" }
    ));
    lines.push(format!(
        "preview_full_res={}",
        if app.preview_full_res { "1" } else { "0" }
    ));
    lines.push(format!("unsharp_radius={:.2}", app.unsharp_radius));
    lines.push(format!("unsharp_percent={:.0}", app.unsharp_percent));
    lines.push(format!("unsharp_threshold={}", app.unsharp_threshold));
    lines.push(format!(
        "cmyk_paper={:02x}{:02x}{:02x}",
        app.cmyk_options.paper_color[0],
        app.cmyk_options.paper_color[1],
        app.cmyk_options.paper_color[2]
    ));
    for (k, v) in &app.ai_model_scales {
        let s = match v {
            Some(n) => n.to_string(),
            None => "native".to_string(),
        };
        lines.push(format!("model_scale:{}={}", k.replace(['\r', '\n', '='], ""), s));
    }
    let _ = std::fs::write(studio_settings_path(), lines.join("\n"));
}

fn serialize_dither(d: DitherMode) -> &'static str {
    match d {
        DitherMode::Auto => "auto",
        DitherMode::None => "none",
        DitherMode::Bayer2 => "bayer2",
        DitherMode::Bayer4 => "bayer4",
        DitherMode::Bayer8 => "bayer8",
        DitherMode::FloydSteinberg => "fs",
    }
}

fn parse_dither(s: &str) -> DitherMode {
    match s {
        "auto" => DitherMode::Auto,
        "none" => DitherMode::None,
        "bayer2" => DitherMode::Bayer2,
        "bayer4" => DitherMode::Bayer4,
        "bayer8" => DitherMode::Bayer8,
        "fs" => DitherMode::FloydSteinberg,
        _ => DitherMode::Bayer4,
    }
}

fn load_user_presets() -> Vec<StudioPreset> {
    let Ok(content) = std::fs::read_to_string(studio_presets_path()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in content.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 18 {
            continue;
        }
        let name = cols[0].trim().to_string();
        if name.is_empty() {
            continue;
        }
        let params = RenderParams {
            mode: if cols[1] == "snapper" {
                AppMode::Snapper
            } else {
                AppMode::Photo
            },
            target_size: cols[2].parse().unwrap_or(140),
            k_colors: cols[3].parse().unwrap_or(24),
            unlimited_colors: cols[4] == "1",
            dither: parse_dither(cols[5]),
            dither_strength: cols[6].parse().unwrap_or(0.3),
            smooth: cols[7].parse().unwrap_or(0.2),
            contrast: cols[8].parse().unwrap_or(1.08),
            saturation: cols[9].parse().unwrap_or(1.12),
            sharpness: cols[10].parse().unwrap_or(0.4),
            despeckle: cols[11].parse().unwrap_or(0),
            pixel_size_override: cols[12].parse().unwrap_or(8.0),
            use_pixel_size_override: cols[13] == "1",
            palette_hex: cols[14].to_string(),
            use_custom_palette: cols[15] == "1",
            output_style: if cols[16] == "smooth" {
                SvgStyle::SmoothCurves
            } else {
                SvgStyle::Orthogonal
            },
            vector_smooth_passes: cols.get(18).and_then(|s| s.parse().ok()).unwrap_or(1),
            vector_simplify: cols.get(19).and_then(|s| s.parse().ok()).unwrap_or(0.0),
        };
        out.push(StudioPreset {
            name,
            builtin: false,
            params,
        });
    }
    out
}

fn save_user_presets(presets: &[StudioPreset]) {
    let mut lines = Vec::new();
    for p in presets.iter().filter(|p| !p.builtin) {
        let clean_name = p.name.replace(['\t', '\r', '\n'], " ");
        let clean_hex = p.params.palette_hex.replace(['\t', '\r', '\n'], "");
        let r = &p.params;
        lines.push(format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t1\t{}\t{}",
            clean_name,
            if r.mode == AppMode::Snapper { "snapper" } else { "photo" },
            r.target_size,
            r.k_colors,
            if r.unlimited_colors { "1" } else { "0" },
            serialize_dither(r.dither),
            r.dither_strength,
            r.smooth,
            r.contrast,
            r.saturation,
            r.sharpness,
            r.despeckle,
            r.pixel_size_override,
            if r.use_pixel_size_override { "1" } else { "0" },
            clean_hex,
            if r.use_custom_palette { "1" } else { "0" },
            if r.output_style == SvgStyle::SmoothCurves {
                "smooth"
            } else {
                "ortho"
            },
            r.vector_smooth_passes,
            r.vector_simplify,
        ));
    }
    let _ = std::fs::create_dir_all(studio_data_dir());
    let _ = std::fs::write(studio_presets_path(), lines.join("\n"));
}

const PSS_MAGIC: &[u8; 4] = b"PSS1";

struct ProjectPayload {
    source_name: String,
    active_tab: StudioTab,
    ai_sub_tab: AiSubTab,
    export_scale: u32,
    jpeg_quality: u8,
    export_tile_repeat: ExportTileRepeat,
    color_space_mode: ColorSpaceMode,
    cmyk_options: CmykOptions,
    use_ai_for_pixel: bool,
    vector_use_ai_source: bool,
    vector_opts: VectorProOptions,
    recolor: RecolorParams,
    recolor_k: usize,
    bg_refine: BgRefineParams,
    bg_backdrop: BgPreviewBackdrop,
    bg_last_info: Option<String>,
    bg_source_kind: String,
    current_ai_version_id: Option<u64>,
    next_ai_version_id: u64,
    current_snap: StudioSnapshot,
    history: Vec<HistoryEntry>,
    history_cursor: usize,
    source_img: DynamicImage,
    ai_versions: Vec<(u64, u32, u32, String, String, RgbaImage)>,
    bg_mask: Option<GrayImage>,
    bg_custom_src: Option<RgbaImage>,
}

fn sanitize_field(s: &str) -> String {
    s.replace(['\t', '\r', '\n'], " ")
}

fn serialize_pattern_axis(a: PatternAxis) -> &'static str {
    match a {
        PatternAxis::Off => "off",
        PatternAxis::Horizontal => "h",
        PatternAxis::Vertical => "v",
        PatternAxis::Both => "both",
    }
}

fn parse_pattern_axis(s: &str) -> PatternAxis {
    match s {
        "h" => PatternAxis::Horizontal,
        "v" => PatternAxis::Vertical,
        "both" => PatternAxis::Both,
        _ => PatternAxis::Off,
    }
}

fn serialize_pattern_method(m: PatternMethod) -> &'static str {
    match m {
        PatternMethod::SmartQuilt => "quilt",
        PatternMethod::CrossBlend => "blend",
        PatternMethod::Mirror => "mirror",
        PatternMethod::BrickH => "brick_h",
        PatternMethod::HalfDropV => "half_v",
        PatternMethod::OffsetOnly => "offset",
    }
}

fn parse_pattern_method(s: &str) -> PatternMethod {
    match s {
        "blend" => PatternMethod::CrossBlend,
        "mirror" => PatternMethod::Mirror,
        "brick_h" => PatternMethod::BrickH,
        "half_v" => PatternMethod::HalfDropV,
        "offset" => PatternMethod::OffsetOnly,
        _ => PatternMethod::SmartQuilt,
    }
}

fn serialize_snapshot(snap: &StudioSnapshot) -> String {
    let r = &snap.params;
    let t = &snap.ai_tone;
    let p = &snap.pattern;
    let crop = match snap.crop_norm {
        Some([x0, y0, x1, y1]) => format!("{},{},{},{}", x0, y0, x1, y1),
        None => "none".to_string(),
    };
    let ai_id = snap
        .ai_version_id
        .map(|id| id.to_string())
        .unwrap_or_else(|| "none".to_string());
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        if r.mode == AppMode::Snapper { "snapper" } else { "photo" },
        r.target_size,
        r.k_colors,
        if r.unlimited_colors { "1" } else { "0" },
        serialize_dither(r.dither),
        r.dither_strength,
        r.smooth,
        r.contrast,
        r.saturation,
        r.sharpness,
        r.despeckle,
        r.pixel_size_override,
        if r.use_pixel_size_override { "1" } else { "0" },
        sanitize_field(&r.palette_hex),
        if r.use_custom_palette { "1" } else { "0" },
        if r.output_style == SvgStyle::SmoothCurves { "smooth" } else { "ortho" },
        r.vector_smooth_passes,
        r.vector_simplify,
        t.strength,
        t.sharpen,
        t.brightness,
        t.contrast,
        t.saturation,
        snap.transform_rot90,
        crop,
        serialize_pattern_axis(p.axis),
        serialize_pattern_method(p.method),
        p.offset_x_pct,
        p.offset_y_pct,
        p.seam_blend,
        p.light_equalize,
        if snap.pattern_enabled { "1" } else { "0" },
        ai_id,
    )
}

fn parse_snapshot(cols: &[&str]) -> Option<StudioSnapshot> {
    if cols.len() < 33 {
        return None;
    }
    let crop_norm = if cols[24] == "none" {
        None
    } else {
        let parts: Vec<f32> = cols[24].split(',').filter_map(|s| s.parse().ok()).collect();
        if parts.len() == 4 {
            Some([parts[0], parts[1], parts[2], parts[3]])
        } else {
            None
        }
    };
    let ai_version_id = if cols[32] == "none" {
        None
    } else {
        cols[32].parse::<u64>().ok()
    };
    Some(StudioSnapshot {
        params: RenderParams {
            mode: if cols[0] == "snapper" { AppMode::Snapper } else { AppMode::Photo },
            target_size: cols[1].parse().unwrap_or(140),
            k_colors: cols[2].parse().unwrap_or(24),
            unlimited_colors: cols[3] == "1",
            dither: parse_dither(cols[4]),
            dither_strength: cols[5].parse().unwrap_or(0.3),
            smooth: cols[6].parse().unwrap_or(0.2),
            contrast: cols[7].parse().unwrap_or(1.08),
            saturation: cols[8].parse().unwrap_or(1.12),
            sharpness: cols[9].parse().unwrap_or(0.4),
            despeckle: cols[10].parse().unwrap_or(0),
            pixel_size_override: cols[11].parse().unwrap_or(8.0),
            use_pixel_size_override: cols[12] == "1",
            palette_hex: cols[13].to_string(),
            use_custom_palette: cols[14] == "1",
            output_style: if cols[15] == "smooth" { SvgStyle::SmoothCurves } else { SvgStyle::Orthogonal },
            vector_smooth_passes: cols[16].parse().unwrap_or(1),
            vector_simplify: cols[17].parse().unwrap_or(0.0),
        },
        ai_tone: AiToneParams {
            strength: cols[18].parse().unwrap_or(1.0),
            sharpen: cols[19].parse().unwrap_or(0.0),
            brightness: cols[20].parse().unwrap_or(0.0),
            contrast: cols[21].parse().unwrap_or(1.0),
            saturation: cols[22].parse().unwrap_or(1.0),
        },
        transform_rot90: cols[23].parse::<u8>().unwrap_or(0) % 4,
        crop_norm,
        pattern: PatternParams {
            axis: parse_pattern_axis(cols[25]),
            method: parse_pattern_method(cols[26]),
            offset_x_pct: cols[27].parse().unwrap_or(0.0),
            offset_y_pct: cols[28].parse().unwrap_or(0.0),
            seam_blend: cols[29].parse().unwrap_or(0.18),
            light_equalize: cols[30].parse().unwrap_or(0.35),
        },
        pattern_enabled: cols[31] == "1",
        ai_version_id,
    })
}

fn encode_png_bytes(img: &DynamicImage) -> Result<Vec<u8>, String> {
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png)
        .map_err(|e| format!("Falha ao codificar PNG: {}", e))?;
    Ok(buf.into_inner())
}

fn pack_pss_entries(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(PSS_MAGIC);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (name, data) in entries {
        let nb = name.as_bytes();
        out.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn unpack_pss_entries(bytes: &[u8]) -> Result<HashMap<String, Vec<u8>>, String> {
    if bytes.len() < 8 || &bytes[0..4] != PSS_MAGIC {
        return Err("Arquivo .pss inválido ou corrompido (cabeçalho desconhecido).".to_string());
    }
    let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    if count > 1024 {
        return Err("Arquivo .pss inválido (excesso de entradas).".to_string());
    }
    let mut pos = 8usize;
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        if pos + 4 > bytes.len() {
            return Err("Arquivo .pss truncado.".to_string());
        }
        let nlen = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + nlen + 8 > bytes.len() {
            return Err("Arquivo .pss truncado.".to_string());
        }
        let name = std::str::from_utf8(&bytes[pos..pos + nlen])
            .map_err(|_| "Nome de entrada UTF-8 inválido no .pss.".to_string())?
            .to_string();
        pos += nlen;
        let dlen = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + dlen > bytes.len() {
            return Err("Arquivo .pss truncado nos dados.".to_string());
        }
        map.insert(name, bytes[pos..pos + dlen].to_vec());
        pos += dlen;
    }
    Ok(map)
}

fn serialize_project_payload(p: &ProjectPayload) -> Result<Vec<u8>, String> {
    let mut meta = Vec::new();
    meta.push(format!("source_name={}", sanitize_field(&p.source_name)));
    meta.push(format!(
        "active_tab={}",
        match p.active_tab {
            StudioTab::Pattern => "pattern",
            StudioTab::Recolor => "recolor",
            StudioTab::Ai => "ai",
            StudioTab::Pixel => "pixel",
            StudioTab::Vector => "vector",
            StudioTab::Export => "export",
        }
    ));
    meta.push(format!(
        "ai_sub_tab={}",
        match p.ai_sub_tab {
            AiSubTab::Upscale => "upscale",
            AiSubTab::RemoveBg => "remove_bg",
        }
    ));
    meta.push(format!("export_scale={}", p.export_scale));
    meta.push(format!("jpeg_quality={}", p.jpeg_quality));
    meta.push(format!(
        "export_tile_repeat={}",
        match p.export_tile_repeat {
            ExportTileRepeat::Single1x1 => "1x1",
            ExportTileRepeat::Grid2x2 => "2x2",
            ExportTileRepeat::Grid3x3 => "3x3",
        }
    ));
    meta.push(format!(
        "color_space_mode={}",
        match p.color_space_mode {
            ColorSpaceMode::Rgb => "rgb",
            ColorSpaceMode::Cmyk => "cmyk",
        }
    ));
    meta.push(format!(
        "cmyk_profile={}",
        match &p.cmyk_options.profile {
            CmykProfileSpec::Fogra39 => "fogra39".to_string(),
            CmykProfileSpec::SwopV2 => "swop".to_string(),
            CmykProfileSpec::CustomPath(cp) => sanitize_field(cp),
        }
    ));
    meta.push(format!(
        "cmyk_intent={}",
        match p.cmyk_options.intent {
            CmykIntent::RelativeColorimetric => "relative",
            CmykIntent::Perceptual => "perceptual",
        }
    ));
    meta.push(format!("cmyk_bpc={}", if p.cmyk_options.black_point_compensation { "1" } else { "0" }));
    meta.push(format!(
        "cmyk_paper={:02x}{:02x}{:02x}",
        p.cmyk_options.paper_color[0], p.cmyk_options.paper_color[1], p.cmyk_options.paper_color[2]
    ));
    meta.push(format!("use_ai_for_pixel={}", if p.use_ai_for_pixel { "1" } else { "0" }));
    meta.push(format!("vector_use_ai_source={}", if p.vector_use_ai_source { "1" } else { "0" }));
    let vo = &p.vector_opts;
    let v_preset = match vo.preset {
        VectorPreset::Auto => "auto",
        VectorPreset::LogoFlat => "logo",
        VectorPreset::Illustration => "illustration",
        VectorPreset::LineArt => "lineart",
        VectorPreset::PhotoPoster => "poster",
    };
    let v_colors = vo.colors.map(|c| c.to_string()).unwrap_or_else(|| "auto".to_string());
    meta.push(format!(
        "vector_opts={},{},{},{},{},{}",
        v_preset,
        v_colors,
        vo.curve_precision,
        vo.corner_sharpness,
        vo.speckle_cleanup,
        if vo.remove_background { "1" } else { "0" }
    ));
    meta.push(format!(
        "recolor={},{},{},{},{}",
        if p.recolor.enabled { "1" } else { "0" },
        p.recolor.strength,
        p.recolor.lightness_follow,
        p.recolor.softness,
        p.recolor_k
    ));
    for g in &p.recolor.groups {
        meta.push(format!(
            "recolor_group={:02x}{:02x}{:02x},{:02x}{:02x}{:02x},{},{},{}",
            g.src[0], g.src[1], g.src[2],
            g.dst[0], g.dst[1], g.dst[2],
            if g.locked { "1" } else { "0" },
            g.area_pct,
            if g.manual { "1" } else { "0" }
        ));
    }
    meta.push(format!(
        "bg_refine={},{},{},{},{}",
        p.bg_refine.edge_shift,
        p.bg_refine.feather,
        p.bg_refine.contrast,
        p.bg_refine.defringe,
        if p.bg_refine.invert { "1" } else { "0" }
    ));
    meta.push(format!(
        "bg_backdrop={}",
        match p.bg_backdrop {
            BgPreviewBackdrop::Checkerboard => "checker",
            BgPreviewBackdrop::Dark => "dark",
            BgPreviewBackdrop::Light => "light",
            BgPreviewBackdrop::ChromaGreen => "green",
        }
    ));
    if let Some(info) = &p.bg_last_info {
        meta.push(format!("bg_last_info={}", sanitize_field(info)));
    }
    meta.push(format!("bg_source_kind={}", p.bg_source_kind));
    if let Some(id) = p.current_ai_version_id {
        meta.push(format!("current_ai_version_id={}", id));
    }
    meta.push(format!("next_ai_version_id={}", p.next_ai_version_id));
    meta.push(format!("history_cursor={}", p.history_cursor));
    meta.push(format!("current_snap={}", serialize_snapshot(&p.current_snap)));

    let mut owned_names: Vec<(String, Vec<u8>)> = Vec::new();
    for (id, scale, passes, label, info, img) in &p.ai_versions {
        meta.push(format!(
            "ai_ver={}\t{}\t{}\t{}\t{}",
            id,
            scale,
            passes,
            sanitize_field(label),
            sanitize_field(info)
        ));
        owned_names.push((
            format!("ai_v{}.png", id),
            encode_png_bytes(&DynamicImage::ImageRgba8(img.clone()))?,
        ));
    }
    for entry in &p.history {
        meta.push(format!(
            "hist={}\t{}",
            sanitize_field(&entry.label),
            serialize_snapshot(&entry.snapshot)
        ));
    }

    let mut entries: Vec<(&str, Vec<u8>)> = Vec::new();
    entries.push(("meta.txt", meta.join("\n").into_bytes()));
    entries.push(("source.png", encode_png_bytes(&p.source_img)?));
    if let Some(mask) = &p.bg_mask {
        entries.push(("bg_mask.png", encode_png_bytes(&DynamicImage::ImageLuma8(mask.clone()))?));
    }
    if let Some(bg_src) = &p.bg_custom_src {
        entries.push(("bg_src.png", encode_png_bytes(&DynamicImage::ImageRgba8(bg_src.clone()))?));
    }
    for (name, data) in &owned_names {
        entries.push((name.as_str(), data.clone()));
    }
    Ok(pack_pss_entries(&entries))
}

fn deserialize_project_payload(bytes: &[u8]) -> Result<ProjectPayload, String> {
    let mut entries = unpack_pss_entries(bytes)?;
    let meta_bytes = entries
        .remove("meta.txt")
        .ok_or_else(|| "Projeto .pss sem meta.txt.".to_string())?;
    let meta_str = std::str::from_utf8(&meta_bytes)
        .map_err(|_| "meta.txt inválido no projeto .pss.".to_string())?;
    let src_bytes = entries
        .remove("source.png")
        .ok_or_else(|| "Projeto .pss sem imagem base (source.png).".to_string())?;
    let source_img = image::load_from_memory_with_format(&src_bytes, image::ImageFormat::Png)
        .map_err(|e| format!("Falha ao decodificar source.png do projeto: {}", e))?;

    let mut source_name = "projeto".to_string();
    let mut active_tab = StudioTab::Pixel;
    let mut ai_sub_tab = AiSubTab::Upscale;
    let mut export_scale = 6u32;
    let mut jpeg_quality = 95u8;
    let mut export_tile_repeat = ExportTileRepeat::Single1x1;
    let mut color_space_mode = ColorSpaceMode::Rgb;
    let mut cmyk_options = CmykOptions::default();
    let mut use_ai_for_pixel = true;
    let mut vector_use_ai_source = true;
    let mut vector_opts = VectorProOptions::default();
    let mut recolor = RecolorParams::default();
    let mut recolor_k = 8usize;
    let mut bg_refine = BgRefineParams::default();
    let mut bg_backdrop = BgPreviewBackdrop::Checkerboard;
    let mut bg_last_info = None;
    let mut bg_source_kind = "orig".to_string();
    let mut current_ai_version_id = None;
    let mut next_ai_version_id = 1u64;
    let mut history_cursor = 0usize;
    let mut current_snap: Option<StudioSnapshot> = None;
    let mut ai_meta: Vec<(u64, u32, u32, String, String)> = Vec::new();
    let mut history: Vec<HistoryEntry> = Vec::new();

    for line in meta_str.lines() {
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        match key {
            "source_name" if !val.trim().is_empty() => source_name = val.trim().to_string(),
            "active_tab" => {
                active_tab = match val.trim() {
                    "pattern" => StudioTab::Pattern,
                    "recolor" => StudioTab::Recolor,
                    "ai" => StudioTab::Ai,
                    "vector" => StudioTab::Vector,
                    "export" => StudioTab::Export,
                    _ => StudioTab::Pixel,
                };
            }
            "ai_sub_tab" => {
                ai_sub_tab = if val.trim() == "remove_bg" {
                    AiSubTab::RemoveBg
                } else {
                    AiSubTab::Upscale
                };
            }
            "export_scale" => {
                if let Ok(v) = val.trim().parse::<u32>() {
                    export_scale = v.clamp(1, 64);
                }
            }
            "jpeg_quality" => {
                if let Ok(v) = val.trim().parse::<u8>() {
                    jpeg_quality = v.clamp(70, 100);
                }
            }
            "export_tile_repeat" => {
                export_tile_repeat = match val.trim() {
                    "2x2" => ExportTileRepeat::Grid2x2,
                    "3x3" => ExportTileRepeat::Grid3x3,
                    _ => ExportTileRepeat::Single1x1,
                };
            }
            "color_space_mode" => {
                color_space_mode = if val.trim() == "cmyk" {
                    ColorSpaceMode::Cmyk
                } else {
                    ColorSpaceMode::Rgb
                };
            }
            "cmyk_profile" => {
                if let Ok(spec) = CmykProfileSpec::parse(val.trim()) {
                    cmyk_options.profile = spec;
                }
            }
            "cmyk_intent" => {
                if let Ok(intent) = CmykIntent::parse(val.trim()) {
                    cmyk_options.intent = intent;
                }
            }
            "cmyk_bpc" => cmyk_options.black_point_compensation = val.trim() != "0",
            "cmyk_paper" => {
                if let Ok(cols) = parse_palette_hex(val.trim()) {
                    if let Some(&c) = cols.first() {
                        cmyk_options.paper_color = c;
                    }
                }
            }
            "use_ai_for_pixel" => use_ai_for_pixel = val.trim() != "0",
            "vector_use_ai_source" => vector_use_ai_source = val.trim() != "0",
            "vector_opts" => {
                let c: Vec<&str> = val.split(',').collect();
                if c.len() >= 6 {
                    vector_opts.preset = match c[0] {
                        "logo" => VectorPreset::LogoFlat,
                        "illustration" => VectorPreset::Illustration,
                        "lineart" => VectorPreset::LineArt,
                        "poster" => VectorPreset::PhotoPoster,
                        _ => VectorPreset::Auto,
                    };
                    vector_opts.colors = if c[1] == "auto" { None } else { c[1].parse().ok() };
                    vector_opts.curve_precision = c[2].parse().unwrap_or(0.65);
                    vector_opts.corner_sharpness = c[3].parse().unwrap_or(0.65);
                    vector_opts.speckle_cleanup = c[4].parse().unwrap_or(0);
                    vector_opts.remove_background = c[5] == "1";
                }
            }
            "recolor" => {
                let c: Vec<&str> = val.split(',').collect();
                if c.len() >= 5 {
                    recolor.enabled = c[0] == "1";
                    recolor.strength = c[1].parse().unwrap_or(1.0);
                    recolor.lightness_follow = c[2].parse().unwrap_or(0.35);
                    recolor.softness = c[3].parse().unwrap_or(0.22);
                    recolor_k = c[4].parse().unwrap_or(8).clamp(2, 16);
                }
            }
            "recolor_group" => {
                let c: Vec<&str> = val.split(',').collect();
                if c.len() >= 5 {
                    if let (Ok(sc), Ok(dc)) = (parse_palette_hex(c[0]), parse_palette_hex(c[1])) {
                        if let (Some(&src), Some(&dst)) = (sc.first(), dc.first()) {
                            recolor.groups.push(RecolorGroup {
                                src,
                                dst,
                                locked: c[2] == "1",
                                area_pct: c[3].parse().unwrap_or(0.0),
                                manual: c[4] == "1",
                            });
                        }
                    }
                }
            }
            "bg_refine" => {
                let c: Vec<&str> = val.split(',').collect();
                if c.len() >= 5 {
                    bg_refine = BgRefineParams {
                        edge_shift: c[0].parse().unwrap_or(0),
                        feather: c[1].parse().unwrap_or(0.5),
                        contrast: c[2].parse().unwrap_or(0.15),
                        defringe: c[3].parse().unwrap_or(0.4),
                        invert: c[4] == "1",
                    };
                }
            }
            "bg_backdrop" => {
                bg_backdrop = match val.trim() {
                    "dark" => BgPreviewBackdrop::Dark,
                    "light" => BgPreviewBackdrop::Light,
                    "green" => BgPreviewBackdrop::ChromaGreen,
                    _ => BgPreviewBackdrop::Checkerboard,
                };
            }
            "bg_last_info" if !val.trim().is_empty() => bg_last_info = Some(val.to_string()),
            "bg_source_kind" => bg_source_kind = val.trim().to_string(),
            "current_ai_version_id" => current_ai_version_id = val.trim().parse().ok(),
            "next_ai_version_id" => next_ai_version_id = val.trim().parse().unwrap_or(1).max(1),
            "history_cursor" => history_cursor = val.trim().parse().unwrap_or(0),
            "current_snap" => {
                let cols: Vec<&str> = val.split('\t').collect();
                current_snap = parse_snapshot(&cols);
            }
            "ai_ver" => {
                let cols: Vec<&str> = val.split('\t').collect();
                if cols.len() >= 5 {
                    if let Ok(id) = cols[0].parse::<u64>() {
                        ai_meta.push((
                            id,
                            cols[1].parse().unwrap_or(4),
                            cols[2].parse().unwrap_or(1),
                            cols[3].to_string(),
                            cols[4].to_string(),
                        ));
                    }
                }
            }
            "hist" => {
                let cols: Vec<&str> = val.split('\t').collect();
                if cols.len() >= 34 {
                    if let Some(snapshot) = parse_snapshot(&cols[1..]) {
                        history.push(HistoryEntry {
                            label: cols[0].to_string(),
                            snapshot,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    let mut ai_versions = Vec::new();
    for (id, scale, passes, label, info) in ai_meta {
        if let Some(png_bytes) = entries.remove(&format!("ai_v{}.png", id)) {
            let img = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
                .map_err(|e| format!("Falha ao decodificar ai_v{}.png: {}", id, e))?
                .to_rgba8();
            ai_versions.push((id, scale, passes, label, info, img));
        }
    }

    let bg_mask = match entries.remove("bg_mask.png") {
        Some(png_bytes) => Some(
            image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
                .map_err(|e| format!("Falha ao decodificar bg_mask.png: {}", e))?
                .to_luma8(),
        ),
        None => None,
    };
    let bg_custom_src = match entries.remove("bg_src.png") {
        Some(png_bytes) => Some(
            image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
                .map_err(|e| format!("Falha ao decodificar bg_src.png: {}", e))?
                .to_rgba8(),
        ),
        None => None,
    };

    let fallback_snap = current_snap.unwrap_or_else(|| StudioSnapshot {
        params: RenderParams::default(),
        ai_tone: AiToneParams::default(),
        transform_rot90: 0,
        crop_norm: None,
        pattern: PatternParams::default(),
        pattern_enabled: false,
        ai_version_id: current_ai_version_id,
    });
    if history.is_empty() {
        history.push(HistoryEntry {
            label: "Projeto carregado".to_string(),
            snapshot: fallback_snap.clone(),
        });
        history_cursor = 0;
    } else {
        history_cursor = history_cursor.min(history.len() - 1);
    }

    Ok(ProjectPayload {
        source_name,
        active_tab,
        ai_sub_tab,
        export_scale,
        jpeg_quality,
        export_tile_repeat,
        color_space_mode,
        cmyk_options,
        use_ai_for_pixel,
        vector_use_ai_source,
        vector_opts,
        recolor,
        recolor_k,
        bg_refine,
        bg_backdrop,
        bg_last_info,
        bg_source_kind,
        current_ai_version_id,
        next_ai_version_id,
        current_snap: fallback_snap,
        history,
        history_cursor,
        source_img,
        ai_versions,
        bg_mask,
        bg_custom_src,
    })
}

#[derive(Clone)]
enum RenderSource {
    Ready(Arc<DynamicImage>),
    AiFull {
        orig: Option<Arc<DynamicImage>>,
        ai: Arc<RgbaImage>,
        tone: AiToneParams,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct AiToneKey(u32, u32, u32, u32, u32);

impl From<AiToneParams> for AiToneKey {
    fn from(t: AiToneParams) -> Self {
        Self(
            t.strength.to_bits(),
            t.sharpen.to_bits(),
            t.brightness.to_bits(),
            t.contrast.to_bits(),
            t.saturation.to_bits(),
        )
    }
}

type AiResolvedCache = Option<(usize, AiToneKey, Arc<DynamicImage>)>;

impl RenderSource {
    fn resolve(&self, cache: &mut AiResolvedCache) -> Arc<DynamicImage> {
        match self {
            RenderSource::Ready(img) => img.clone(),
            RenderSource::AiFull { orig, ai, tone } => {
                let ptr = Arc::as_ptr(ai) as usize;
                let key = AiToneKey::from(*tone);
                if let Some((c_ptr, c_key, c_img)) = cache {
                    if *c_ptr == ptr && *c_key == key {
                        return c_img.clone();
                    }
                }
                let need_blend = (tone.strength - 1.0).abs() > 1e-3;
                let need_tone = tone.sharpen > 1e-3
                    || tone.brightness.abs() > 1e-3
                    || (tone.contrast - 1.0).abs() > 1e-3
                    || (tone.saturation - 1.0).abs() > 1e-3;
                let arc = if !need_blend && !need_tone {
                    Arc::new(DynamicImage::ImageRgba8((**ai).clone()))
                } else if !need_blend {
                    let adjusted = blend_ai_output_tuned(ai, ai, *tone);
                    Arc::new(DynamicImage::ImageRgba8(adjusted))
                } else if let Some(orig_src) = orig {
                    let (aw, ah) = ai.dimensions();
                    let base_resized = image::imageops::resize(
                        &orig_src.to_rgba8(),
                        aw,
                        ah,
                        FilterType::CatmullRom,
                    );
                    let blended = blend_ai_output_tuned(&base_resized, ai, *tone);
                    Arc::new(DynamicImage::ImageRgba8(blended))
                } else {
                    let adjusted = blend_ai_output_tuned(ai, ai, *tone);
                    Arc::new(DynamicImage::ImageRgba8(adjusted))
                };
                *cache = Some((ptr, key, arc.clone()));
                arc
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchFormat {
    PixelPng,
    PixelTiff,
    PixelTiffCmyk,
    PixelJpg,
    PixelSvg,
    PixelPdf,
    AiHdPng,
    AiHdTiff,
    AiHdTiffCmyk,
    QuickSharpenPng,
    QuickSharpenJpg,
    QuickSharpenTiff,
    QuickSharpenTiffCmyk,
}

impl BatchFormat {
    fn label(self) -> &'static str {
        match self {
            Self::PixelPng => "Pixel / Vetor (PNG)",
            Self::PixelTiff => "Pixel / Vetor (TIFF RGB)",
            Self::PixelTiffCmyk => "Pixel / Vetor (TIFF CMYK ICC)",
            Self::PixelJpg => "Pixel / Vetor (JPEG)",
            Self::PixelSvg => "Vetor (SVG)",
            Self::PixelPdf => "Impressão Vetorial (PDF)",
            Self::AiHdPng => "Super-Resolução IA (PNG)",
            Self::AiHdTiff => "Super-Resolução IA (TIFF RGB)",
            Self::AiHdTiffCmyk => "Super-Resolução IA (TIFF CMYK ICC)",
            Self::QuickSharpenPng => "Nitidez Rápida 1x (PNG)",
            Self::QuickSharpenJpg => "Nitidez Rápida 1x (JPEG)",
            Self::QuickSharpenTiff => "Nitidez Rápida 1x (TIFF RGB)",
            Self::QuickSharpenTiffCmyk => "Nitidez Rápida 1x (TIFF CMYK ICC)",
        }
    }
}

struct ProofedTexSlot {
    src_rgba: Arc<RgbaImage>,
    config_hash: u64,
    tex: TextureHandle,
    oog_pct: f32,
}

fn cmyk_options_hash(opts: &CmykOptions, highlight_gamut: bool) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    match &opts.profile {
        CmykProfileSpec::Fogra39 => 0u8.hash(&mut h),
        CmykProfileSpec::SwopV2 => 1u8.hash(&mut h),
        CmykProfileSpec::CustomPath(p) => {
            2u8.hash(&mut h);
            p.hash(&mut h);
        }
    }
    match opts.intent {
        CmykIntent::RelativeColorimetric => 0u8.hash(&mut h),
        CmykIntent::Perceptual => 1u8.hash(&mut h),
    }
    opts.black_point_compensation.hash(&mut h);
    opts.paper_color.hash(&mut h);
    highlight_gamut.hash(&mut h);
    h.finish()
}

enum ModelDownloadMsg {
    Done(Result<PathBuf, String>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AiSubTab {
    Upscale,
    RemoveBg,
}

struct BgReady {
    source_full: Arc<RgbaImage>,
    mask_full: Arc<GrayImage>,
    backend: String,
    elapsed_ms: u128,
}

enum BgWorkerMsg {
    Done(Result<BgReady, String>),
}

enum BatchWorkerMsg {
    Progress(usize, usize, String),
    Done(ExportToast),
}

struct RenderJob {
    job_id: u64,
    source: RenderSource,
    params: RenderParams,
}

struct RenderOutput {
    image: RgbaImage,
    grid_width: u32,
    grid_height: u32,
    palette: Vec<[u8; 3]>,
    vector_nodes: Option<usize>,
    elapsed_ms: u128,
}

struct RenderResponse {
    job_id: u64,
    outcome: Result<RenderOutput, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuickExportFormat {
    Png,
    Jpg,
    Tiff,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportTarget {
    PixelVector,
    AiPhoto,
}

#[derive(Debug, Clone, Copy)]
enum ExportKind {
    Png,
    Tiff,
    Jpg,
    Svg,
    Pdf,
    All,
    AiPng,
    AiTiff,
    AiJpg,
    DirectPng,
    DirectTiff,
    DirectJpg,
}

#[derive(Debug, Clone)]
struct ExportToast {
    ok: bool,
    title: String,
    detail: String,
    primary_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct ExportHistoryItem {
    label: String,
    path: PathBuf,
}

struct AiReadyData {
    model_name: String,
    ai_full: Arc<RgbaImage>,
    ai_prev: Arc<RgbaImage>,
    base_prev: Arc<RgbaImage>,
    scale_factor: u32,
    backend: &'static str,
    elapsed_ms: u128,
    chained: bool,
}

enum AiWorkerMsg {
    Progress(usize, usize),
    Done(Result<AiReadyData, String>),
}

struct VectorWorkerMsg {
    job_id: u64,
    outcome: Result<VectorProResult, String>,
}

struct StudioApp {
    active_tab: StudioTab,
    params: RenderParams,
    export_scale: u32,
    jpeg_quality: u8,
    export_target: ExportTarget,
    quick_export_dir: Option<PathBuf>,
    quick_export_format: QuickExportFormat,
    export_history: Vec<ExportHistoryItem>,

    view_mode: ViewMode,
    preview_full_res: bool,
    zoom: f32,
    pan: Vec2,
    split_ratio: f32,
    dragging_split: bool,

    source_path: Option<PathBuf>,
    raw_loaded: Option<Arc<DynamicImage>>,
    raw_loaded_preview: Option<Arc<RgbaImage>>,
    raw_loaded_tex: Option<TextureHandle>,
    show_first_loaded: bool,
    transform_rot90: u8,
    crop_norm: Option<[f32; 4]>,
    crop_mode: bool,
    crop_draft: [f32; 4],
    crop_aspect: CropAspect,
    crop_drag_start: Option<[f32; 2]>,
    crop_uncropped_tex: Option<TextureHandle>,

    raw_original: Option<Arc<DynamicImage>>,
    raw_original_preview: Option<Arc<RgbaImage>>,
    raw_original_tex: Option<TextureHandle>,

    // 1. Recolor (HD color replacement) state
    recolor: RecolorParams,
    recolor_k: usize,
    recolor_eyedropper: bool,
    recolor_sanzo_filter: u8,
    recolor_sanzo_search: String,
    recolor_sanzo_rotation: usize,
    recolor_active_sanzo_id: Option<u16>,
    recolor_full_dirty: bool,
    pre_recolor_full: Option<Arc<DynamicImage>>,
    recolor_base_preview: Option<Arc<RgbaImage>>,
    recolor_base_tex: Option<TextureHandle>,

    // 0. Pattern builder state
    pattern: PatternParams,
    pattern_enabled: bool,
    pattern_show_quadrant_guides: bool,
    pattern_show_mosaic_grid: bool,
    pattern_preview_mode: PatternPreviewMode,
    pattern_mosaic_grid: PatternMosaicGrid,
    pattern_base_dims: Option<(u32, u32)>,
    pattern_base_preview: Option<Arc<RgbaImage>>,
    pattern_tile_preview: Option<Arc<RgbaImage>>,
    pattern_mosaic_preview: Option<Arc<RgbaImage>>,
    pattern_tile_tex: Option<TextureHandle>,
    pattern_mosaic_tex: Option<TextureHandle>,
    export_tile_repeat: ExportTileRepeat,
    color_space_mode: ColorSpaceMode,
    cmyk_options: CmykOptions,
    soft_proof_enabled: bool,
    soft_proof_gamut_warning: bool,
    soft_proof_converter_key: Option<u64>,
    soft_proof_converter: Option<Arc<CmykConverter>>,
    soft_proof_slots: HashMap<&'static str, ProofedTexSlot>,
    soft_proof_error: Option<String>,

    // Non-destructive timeline history & presets
    history: Vec<HistoryEntry>,
    history_cursor: usize,
    history_dirty: bool,
    history_window_open: bool,
    ab_showing_before: bool,
    ab_after_snapshot: Option<StudioSnapshot>,
    last_committed_cache: AbVisualCache,
    ab_prev_committed: Option<AbVisualCache>,
    user_presets: Vec<StudioPreset>,
    new_preset_name: String,
    selected_palette_idx: Option<usize>,

    // AI state
    ai_models: Vec<PathBuf>,
    selected_ai_model: usize,
    ai_tile_size: u32,
    ai_overlap: u32,
    ai_backend: AiBackend,
    ai_model_scales: HashMap<String, Option<u32>>,
    ai_tone: AiToneParams,
    unsharp_radius: f32,
    unsharp_percent: f32,
    unsharp_threshold: u8,
    ai_chain_mode: bool,
    ai_passes: u32,
    use_ai_for_pixel: bool,
    ai_versions: Vec<AiStoredVersion>,
    next_ai_version_id: u64,
    current_ai_version_id: Option<u64>,

    ai_raw_full: Option<Arc<RgbaImage>>,
    ai_raw_preview: Option<Arc<RgbaImage>>,
    ai_base_preview: Option<Arc<RgbaImage>>,
    ai_blended_preview: Option<Arc<DynamicImage>>,
    ai_blended_rgba: Option<Arc<RgbaImage>>,
    ai_blended_tex: Option<TextureHandle>,
    ai_scale_factor: u32,
    ai_last_info: Option<String>,
    ai_in_progress: bool,
    ai_progress: (usize, usize),
    ai_cancel_flag: Option<Arc<AtomicBool>>,
    ai_rx: Receiver<AiWorkerMsg>,
    ai_tx: Sender<AiWorkerMsg>,

    model_dl_in_progress: Option<String>,
    model_dl_rx: Receiver<ModelDownloadMsg>,
    model_dl_tx: Sender<ModelDownloadMsg>,

    // Background Removal (ONNX BiRefNet / RMBG) state
    ai_sub_tab: AiSubTab,
    bg_models: Vec<PathBuf>,
    selected_bg_model: usize,
    bg_refine: BgRefineParams,
    bg_backdrop: BgPreviewBackdrop,
    bg_source_full: Option<Arc<RgbaImage>>,
    bg_source_preview: Option<Arc<RgbaImage>>,
    bg_mask_full: Option<Arc<GrayImage>>,
    bg_mask_preview: Option<Arc<GrayImage>>,
    bg_preview_rgba: Option<Arc<RgbaImage>>,
    bg_preview_tex: Option<TextureHandle>,
    bg_in_progress: bool,
    bg_last_info: Option<String>,
    bg_rx: Receiver<BgWorkerMsg>,
    bg_tx: Sender<BgWorkerMsg>,
    bg_dl_in_progress: Option<String>,
    bg_dl_rx: Receiver<ModelDownloadMsg>,
    bg_dl_tx: Sender<ModelDownloadMsg>,

    // Batch export state
    batch_files: Vec<PathBuf>,
    batch_out_dir: Option<PathBuf>,
    batch_format: BatchFormat,
    batch_in_progress: Option<(usize, usize, String)>,
    batch_cancel_flag: Option<Arc<AtomicBool>>,
    batch_rx: Receiver<BatchWorkerMsg>,
    batch_tx: Sender<BatchWorkerMsg>,

    // Pro Vectorizer tab state
    vector_opts: VectorProOptions,
    vector_use_ai_source: bool,
    vector_wireframe: bool,
    vector_result: Option<VectorProResult>,
    vector_preview_rgba: Option<Arc<RgbaImage>>,
    vector_preview_tex: Option<TextureHandle>,
    vector_wireframe_rgba: Option<Arc<RgbaImage>>,
    vector_wireframe_tex: Option<TextureHandle>,
    vector_in_progress: bool,
    vector_job_counter: u64,
    vector_latest_job_id: u64,
    vector_rx: Receiver<VectorWorkerMsg>,
    vector_tx: Sender<VectorWorkerMsg>,

    // Pixel preview caches
    pixel_source_preview: Option<Arc<DynamicImage>>,
    pixel_source_rgba: Option<Arc<RgbaImage>>,
    pixel_source_tex: Option<TextureHandle>,
    latest_grid_dims: Option<(u32, u32)>,
    latest_palette: Vec<[u8; 3]>,
    sanzo_wada_filter_count: u8,
    sanzo_wada_search: String,
    sanzo_wada_tones_per_color: u8,
    sanzo_wada_include_neutrals: bool,
    sanzo_wada_active_id: Option<u16>,
    latest_vector_nodes: Option<usize>,
    result_preview_rgba: Option<Arc<RgbaImage>>,
    result_texture: Option<TextureHandle>,
    last_render_ms: u128,
    status_message: String,
    error_message: Option<String>,

    export_in_progress: Option<String>,
    export_toast: Option<ExportToast>,
    export_rx: Receiver<ExportToast>,
    export_tx: Sender<ExportToast>,

    job_counter: u64,
    in_flight_job: Option<u64>,
    job_tx: Sender<RenderJob>,
    result_rx: Receiver<RenderResponse>,
}

impl StudioApp {
    fn new(cc: &eframe::CreationContext<'_>, initial_path: Option<PathBuf>) -> Self {
        configure_style(&cc.egui_ctx);

        let (job_tx, job_rx) = mpsc::channel::<RenderJob>();
        let (result_tx, result_rx) = mpsc::channel::<RenderResponse>();
        let (export_tx, export_rx) = mpsc::channel::<ExportToast>();
        let (ai_tx, ai_rx) = mpsc::channel::<AiWorkerMsg>();
        let (model_dl_tx, model_dl_rx) = mpsc::channel::<ModelDownloadMsg>();
        let (bg_tx, bg_rx) = mpsc::channel::<BgWorkerMsg>();
        let (bg_dl_tx, bg_dl_rx) = mpsc::channel::<ModelDownloadMsg>();
        let bg_models = discover_bg_models();
        let (batch_tx, batch_rx) = mpsc::channel::<BatchWorkerMsg>();
        let (vector_tx, vector_rx) = mpsc::channel::<VectorWorkerMsg>();
        let ctx_clone = cc.egui_ctx.clone();
        let ai_models = discover_onnx_models();
        let saved = load_studio_settings();
        let selected_ai_model = saved
            .selected_model_name
            .as_deref()
            .and_then(|name| {
                ai_models.iter().position(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.eq_ignore_ascii_case(name))
                        .unwrap_or(false)
                })
            })
            .unwrap_or(0);
        let mut user_presets = builtin_studio_presets();
        user_presets.extend(load_user_presets());

        std::thread::spawn(move || {
            let mut ai_cache: AiResolvedCache = None;
            while let Ok(mut job) = job_rx.recv() {
                while let Ok(newer) = job_rx.try_recv() {
                    job = newer;
                }
                let start = Instant::now();
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let source_img = job.source.resolve(&mut ai_cache);
                    run_pipeline(&source_img, &job.params).map(|grid_img| {
                        let (grid_width, grid_height) = grid_img.dimensions();
                        let palette = collect_palette(&grid_img);
                        let vector_nodes = match job.params.output_style {
                            SvgStyle::SmoothCurves => Some(count_vector_nodes(
                                &grid_img,
                                job.params.svg_options(1),
                            )),
                            SvgStyle::Orthogonal => None,
                        };
                        let display_img = match job.params.output_style {
                            SvgStyle::Orthogonal => grid_img,
                            SvgStyle::SmoothCurves => {
                                let preview_scale = if grid_width.max(grid_height) <= 256 {
                                    3
                                } else if grid_width.max(grid_height) <= 512 {
                                    2
                                } else {
                                    1
                                };
                                render_smooth_vector_png_with_options(
                                    &grid_img,
                                    job.params.svg_options(preview_scale),
                                )
                                .unwrap_or(grid_img)
                            }
                        };
                        RenderOutput {
                            image: display_img,
                            grid_width,
                            grid_height,
                            palette,
                            vector_nodes,
                            elapsed_ms: start.elapsed().as_millis(),
                        }
                    })
                }))
                .unwrap_or_else(|_| Err("Erro interno na renderização (thread recuperada).".to_string()));
                let _ = result_tx.send(RenderResponse {
                    job_id: job.job_id,
                    outcome,
                });
                ctx_clone.request_repaint();
            }
        });

        let mut app = Self {
            active_tab: saved.active_tab,
            params: RenderParams::default(),
            export_scale: saved.export_scale,
            jpeg_quality: saved.jpeg_quality,
            export_target: ExportTarget::PixelVector,
            quick_export_dir: saved.quick_export_dir,
            quick_export_format: saved.quick_export_format,
            export_history: Vec::new(),

            view_mode: ViewMode::SplitCompare,
            preview_full_res: saved.preview_full_res,
            zoom: 1.0,
            pan: Vec2::ZERO,
            split_ratio: 0.5,
            dragging_split: false,

            source_path: None,
            raw_loaded: None,
            raw_loaded_preview: None,
            raw_loaded_tex: None,
            show_first_loaded: false,
            transform_rot90: 0,
            crop_norm: None,
            crop_mode: false,
            crop_draft: [0.0, 0.0, 1.0, 1.0],
            crop_aspect: CropAspect::Free,
            crop_drag_start: None,
            crop_uncropped_tex: None,
            raw_original: None,
            raw_original_preview: None,
            raw_original_tex: None,

            recolor: RecolorParams::default(),
            recolor_k: 6,
            recolor_eyedropper: false,
            recolor_sanzo_filter: 0,
            recolor_sanzo_search: String::new(),
            recolor_sanzo_rotation: 0,
            recolor_active_sanzo_id: None,
            recolor_full_dirty: false,
            pre_recolor_full: None,
            recolor_base_preview: None,
            recolor_base_tex: None,

            pattern: PatternParams::default(),
            pattern_enabled: false,
            pattern_show_quadrant_guides: true,
            pattern_show_mosaic_grid: true,
            pattern_preview_mode: PatternPreviewMode::SplitTileAndMosaic,
            pattern_mosaic_grid: PatternMosaicGrid::Auto,
            pattern_base_dims: None,
            pattern_base_preview: None,
            pattern_tile_preview: None,
            pattern_mosaic_preview: None,
            pattern_tile_tex: None,
            pattern_mosaic_tex: None,
            export_tile_repeat: saved.export_tile_repeat,
            color_space_mode: saved.color_space_mode,
            cmyk_options: saved.cmyk_options,
            soft_proof_enabled: false,
            soft_proof_gamut_warning: false,
            soft_proof_converter_key: None,
            soft_proof_converter: None,
            soft_proof_slots: HashMap::new(),
            soft_proof_error: None,

            history: Vec::new(),
            history_cursor: 0,
            history_dirty: false,
            history_window_open: false,
            ab_showing_before: false,
            ab_after_snapshot: None,
            last_committed_cache: AbVisualCache::default(),
            ab_prev_committed: None,
            user_presets,
            new_preset_name: String::new(),
            selected_palette_idx: None,

            ai_models,
            selected_ai_model,
            ai_tile_size: saved.ai_tile_size,
            ai_overlap: saved.ai_overlap,
            ai_backend: saved.ai_backend,
            ai_model_scales: saved.ai_model_scales,
            ai_tone: AiToneParams::default(),
            unsharp_radius: saved.unsharp_radius,
            unsharp_percent: saved.unsharp_percent,
            unsharp_threshold: saved.unsharp_threshold,
            ai_chain_mode: false,
            ai_passes: 0,
            use_ai_for_pixel: true,
            ai_versions: Vec::new(),
            next_ai_version_id: 1,
            current_ai_version_id: None,

            ai_raw_full: None,
            ai_raw_preview: None,
            ai_base_preview: None,
            ai_blended_preview: None,
            ai_blended_rgba: None,
            ai_blended_tex: None,
            ai_scale_factor: 1,
            ai_last_info: None,
            ai_in_progress: false,
            ai_progress: (0, 0),
            ai_cancel_flag: None,
            ai_rx,
            ai_tx,

            model_dl_in_progress: None,
            model_dl_rx,
            model_dl_tx,

            ai_sub_tab: AiSubTab::Upscale,
            bg_models,
            selected_bg_model: 0,
            bg_refine: BgRefineParams::default(),
            bg_backdrop: BgPreviewBackdrop::Checkerboard,
            bg_source_full: None,
            bg_source_preview: None,
            bg_mask_full: None,
            bg_mask_preview: None,
            bg_preview_rgba: None,
            bg_preview_tex: None,
            bg_in_progress: false,
            bg_last_info: None,
            bg_rx,
            bg_tx,
            bg_dl_in_progress: None,
            bg_dl_rx,
            bg_dl_tx,

            batch_files: Vec::new(),
            batch_out_dir: None,
            batch_format: BatchFormat::PixelPng,
            batch_in_progress: None,
            batch_cancel_flag: None,
            batch_rx,
            batch_tx,

            vector_opts: VectorProOptions::default(),
            vector_use_ai_source: true,
            vector_wireframe: false,
            vector_result: None,
            vector_preview_rgba: None,
            vector_preview_tex: None,
            vector_wireframe_rgba: None,
            vector_wireframe_tex: None,
            vector_in_progress: false,
            vector_job_counter: 0,
            vector_latest_job_id: 0,
            vector_rx,
            vector_tx,

            pixel_source_preview: None,
            pixel_source_rgba: None,
            pixel_source_tex: None,
            latest_grid_dims: None,
            latest_palette: Vec::new(),
            sanzo_wada_filter_count: 0,
            sanzo_wada_search: String::new(),
            sanzo_wada_tones_per_color: 5,
            sanzo_wada_include_neutrals: true,
            sanzo_wada_active_id: None,
            latest_vector_nodes: None,
            result_preview_rgba: None,
            result_texture: None,
            last_render_ms: 0,
            status_message: "Arraste uma foto/imagem aqui ou clique em 'Abrir Imagem...'".to_string(),
            error_message: None,
            export_in_progress: None,
            export_toast: None,
            export_rx,
            export_tx,
            job_counter: 0,
            in_flight_job: None,
            job_tx,
            result_rx,
        };

        if let Some(path) = initial_path {
            app.load_image_from_path(&cc.egui_ctx, path);
        }

        app
    }

    fn current_snapshot(&self) -> StudioSnapshot {
        StudioSnapshot {
            params: self.params.clone(),
            ai_tone: self.ai_tone,
            transform_rot90: self.transform_rot90,
            crop_norm: self.crop_norm,
            pattern: self.pattern.clone(),
            pattern_enabled: self.pattern_enabled,
            ai_version_id: self.current_ai_version_id,
        }
    }

    fn can_undo(&self) -> bool {
        self.history_cursor > 0 && !self.history.is_empty()
    }

    fn can_redo(&self) -> bool {
        self.history_cursor + 1 < self.history.len()
    }

    fn capture_visual_cache(&self, label: String) -> AbVisualCache {
        AbVisualCache {
            label,
            result_tex: self.result_texture.clone(),
            result_rgba: self.result_preview_rgba.clone(),
            grid_dims: self.latest_grid_dims,
            ai_tex: self.ai_blended_tex.clone(),
            ai_rgba: self.ai_blended_rgba.clone(),
            ai_scale_factor: self.ai_scale_factor,
            ai_dims: self.ai_raw_full.as_ref().map(|i| i.dimensions()),
            raw_tex: self.raw_original_tex.clone(),
            raw_rgba: self.raw_original_preview.clone(),
            raw_dims: self.raw_original.as_ref().map(|i| i.dimensions()),
            pattern_tile_tex: self.pattern_tile_tex.clone(),
            pattern_tile_rgba: self.pattern_tile_preview.clone(),
            pattern_mosaic_tex: self.pattern_mosaic_tex.clone(),
            pattern_mosaic_rgba: self.pattern_mosaic_preview.clone(),
            pattern_dims: self.pattern_estimated_tile_dims(),
        }
    }

    fn record_history_step(&mut self, explicit_label: Option<String>) {
        self.ab_showing_before = false;
        self.ab_after_snapshot = None;
        self.history_dirty = false;
        let cur = self.current_snapshot();
        if self.history.is_empty() {
            self.history.push(HistoryEntry {
                label: explicit_label.unwrap_or_else(|| "Imagem carregada".to_string()),
                snapshot: cur,
            });
            self.history_cursor = 0;
            return;
        }
        let cursor = self.history_cursor.min(self.history.len() - 1);
        if self.history[cursor].snapshot == cur {
            return;
        }
        let mut prev_cache = self.last_committed_cache.clone();
        prev_cache.label = self.history[cursor].label.clone();
        self.ab_prev_committed = Some(prev_cache);

        let label = explicit_label
            .unwrap_or_else(|| describe_snapshot_diff(&self.history[cursor].snapshot, &cur));
        self.history.truncate(cursor + 1);
        self.history.push(HistoryEntry {
            label,
            snapshot: cur,
        });
        if self.history.len() > 50 {
            self.history.remove(0);
        }
        self.history_cursor = self.history.len() - 1;
    }

    fn restore_ai_version_by_id(&mut self, ctx: &egui::Context, ver_id: Option<u64>) {
        match ver_id {
            Some(id) => {
                if let Some(ver) = self.ai_versions.iter().find(|v| v.id == id).cloned() {
                    self.ai_raw_full = Some(ver.ai_full);
                    self.ai_raw_preview = Some(ver.ai_prev);
                    self.ai_base_preview = Some(ver.base_prev);
                    self.ai_scale_factor = ver.scale_factor;
                    self.ai_passes = ver.passes;
                    self.ai_last_info = Some(ver.info);
                    self.current_ai_version_id = Some(id);
                    self.rebuild_ai_preview_from_full(ctx);
                } else {
                    self.clear_ai_state(ctx);
                }
            }
            None => {
                self.clear_ai_state(ctx);
            }
        }
    }

    fn apply_snapshot(&mut self, ctx: &egui::Context, snap: StudioSnapshot) {
        let geom_changed = self.transform_rot90 != snap.transform_rot90
            || self.crop_norm != snap.crop_norm
            || self.pattern != snap.pattern
            || self.pattern_enabled != snap.pattern_enabled;
        let ai_ver_changed = self.current_ai_version_id != snap.ai_version_id;
        let ai_tone_changed = self.ai_tone != snap.ai_tone;

        self.params = snap.params;
        self.ai_tone = snap.ai_tone;
        self.transform_rot90 = snap.transform_rot90;
        self.crop_norm = snap.crop_norm;
        self.pattern = snap.pattern;
        self.pattern_enabled = snap.pattern_enabled;
        self.selected_palette_idx = None;

        if geom_changed {
            self.rebuild_prepared_source(ctx, true);
        } else if ai_ver_changed {
            self.restore_ai_version_by_id(ctx, snap.ai_version_id);
            if self.current_ai_version_id.is_none() {
                self.schedule_render();
            }
        } else {
            if ai_tone_changed {
                self.refresh_ai_preview_texture(ctx);
            }
            self.schedule_render();
        }
    }

    fn jump_to_history(&mut self, ctx: &egui::Context, idx: usize) {
        if idx >= self.history.len() {
            return;
        }
        self.ab_showing_before = false;
        self.ab_after_snapshot = None;
        self.ab_prev_committed = None;
        self.history_dirty = false;
        self.history_cursor = idx;
        let snap = self.history[idx].snapshot.clone();
        let label = self.history[idx].label.clone();
        self.apply_snapshot(ctx, snap);
        self.status_message = format!("Etapa #{}: {}", idx, label);
    }

    fn toggle_ab_last_change(&mut self, ctx: &egui::Context) {
        if self.ab_showing_before {
            self.ab_showing_before = false;
            if let Some(after) = self.ab_after_snapshot.take() {
                self.apply_snapshot(ctx, after);
            }
            self.status_message = "A/B: Mostrando DEPOIS (última alteração)".to_string();
            return;
        }

        if self
            .ab_prev_committed
            .as_ref()
            .is_some_and(|c| c.has_tab_preview(self.active_tab))
        {
            self.ab_showing_before = true;
            let lbl = self
                .ab_prev_committed
                .as_ref()
                .map(|c| c.label.as_str())
                .unwrap_or("anterior");
            self.status_message = format!(
                "A/B instantâneo: ANTES ({}) — clique ou B p/ voltar",
                lbl
            );
            return;
        }

        if self.history_cursor > 0 && self.history_cursor < self.history.len() {
            let before = self.history[self.history_cursor - 1].snapshot.clone();
            self.ab_after_snapshot = Some(self.current_snapshot());
            self.ab_showing_before = true;
            self.apply_snapshot(ctx, before);
            self.status_message =
                "A/B: Mostrando ANTES da última alteração (clique ou B p/ voltar)".to_string();
        }
    }

    fn undo(&mut self, ctx: &egui::Context) {
        if self.ab_showing_before {
            self.toggle_ab_last_change(ctx);
            return;
        }
        if self.can_undo() {
            let target = self.history_cursor - 1;
            self.jump_to_history(ctx, target);
        }
    }

    fn redo(&mut self, ctx: &egui::Context) {
        if self.can_redo() {
            let target = self.history_cursor + 1;
            self.jump_to_history(ctx, target);
        }
    }

    fn clear_ai_state(&mut self, ctx: &egui::Context) {
        self.ai_raw_full = None;
        self.ai_raw_preview = None;
        self.ai_base_preview = None;
        self.ai_blended_preview = None;
        self.ai_blended_rgba = None;
        self.ai_blended_tex = None;
        self.ai_last_info = None;
        self.ai_chain_mode = false;
        self.ai_passes = 0;
        self.current_ai_version_id = None;
        self.bg_source_full = None;
        self.bg_source_preview = None;
        self.bg_mask_full = None;
        self.bg_mask_preview = None;
        self.bg_preview_rgba = None;
        self.bg_preview_tex = None;
        self.bg_last_info = None;
        self.export_target = ExportTarget::PixelVector;
        self.refresh_pixel_source(ctx);
    }

    fn rotated_loaded_image(&self) -> Option<DynamicImage> {
        let loaded = self.raw_loaded.as_ref()?;
        let rotated = match self.transform_rot90 % 4 {
            1 => DynamicImage::ImageRgba8(image::imageops::rotate90(&loaded.to_rgba8())),
            2 => DynamicImage::ImageRgba8(image::imageops::rotate180(&loaded.to_rgba8())),
            3 => DynamicImage::ImageRgba8(image::imageops::rotate270(&loaded.to_rgba8())),
            _ => (**loaded).clone(),
        };
        Some(rotated)
    }

    fn cropped_rotated_image(&self) -> Option<DynamicImage> {
        let mut prepared = self.rotated_loaded_image()?;
        if let Some([x0, y0, x1, y1]) = self.crop_norm {
            let (pw, ph) = prepared.dimensions();
            let cx0 = ((x0.clamp(0.0, 0.98) * pw as f32).round() as u32).min(pw.saturating_sub(2));
            let cy0 = ((y0.clamp(0.0, 0.98) * ph as f32).round() as u32).min(ph.saturating_sub(2));
            let cx1 = ((x1.clamp(0.02, 1.0) * pw as f32).round() as u32).clamp(cx0 + 2, pw);
            let cy1 = ((y1.clamp(0.02, 1.0) * ph as f32).round() as u32).clamp(cy0 + 2, ph);
            prepared = prepared.crop_imm(cx0, cy0, (cx1 - cx0).max(2), (cy1 - cy0).max(2));
        }
        Some(prepared)
    }

    fn pattern_estimated_tile_dims(&self) -> Option<(u32, u32)> {
        let (pw, ph) = self.pattern_base_dims?;
        Some(estimate_pattern_dims(pw, ph, &self.pattern))
    }

    fn refresh_pattern_preview_textures(&mut self, ctx: &egui::Context) {
        let Some(base_prev) = &self.pattern_base_preview else {
            return;
        };
        let tile_rgba_img = if self.pattern.axis == PatternAxis::Off {
            (**base_prev).clone()
        } else {
            apply_pattern_rgba(base_prev, &self.pattern)
        };
        self.pattern_tile_tex = Some(ctx.load_texture(
            "pattern_tile_tex",
            rgba_to_color_image(&tile_rgba_img),
            TextureOptions::LINEAR,
        ));

        let (cols, rows) = self.pattern_mosaic_grid.resolve(self.pattern.axis);
        let tile_cap = if self.preview_full_res { 1024 } else { 480 };
        let mosaic_cap = if self.preview_full_res { 2560 } else { 1100 };
        let filter = self.preview_filter();
        let tile_small = resize_max_side(&tile_rgba_img, tile_cap, filter);
        let mosaic_full = tile_rgba(&tile_small, cols, rows);
        let mosaic_prev = resize_max_side(&mosaic_full, mosaic_cap, filter);
        self.pattern_mosaic_tex = Some(ctx.load_texture(
            "pattern_mosaic_tex",
            rgba_to_color_image(&mosaic_prev),
            TextureOptions::LINEAR,
        ));
        self.pattern_tile_preview = Some(Arc::new(tile_rgba_img));
        self.pattern_mosaic_preview = Some(Arc::new(mosaic_prev));
    }

    fn save_pattern_png(&mut self, mosaic: bool) {
        let Some(base_img) = self.cropped_rotated_image() else {
            return;
        };
        let tile = if self.pattern.axis != PatternAxis::Off {
            apply_pattern_rgba(&base_img.to_rgba8(), &self.pattern)
        } else {
            base_img.to_rgba8()
        };
        let (cols, rows) = if mosaic {
            self.pattern_mosaic_grid.resolve(self.pattern.axis)
        } else {
            (1, 1)
        };
        let out_img = tile_rgba(&tile, cols, rows);
        let stem = self
            .source_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("imagem");
        let default_name = if mosaic {
            format!("{}_pattern_{}x{}.png", stem, cols, rows)
        } else {
            format!("{}_pattern_tile.png", stem)
        };
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG Image", &["png"])
            .add_filter("TIFF Image (CMYK/RGB)", &["tif", "tiff"])
            .set_file_name(&default_name)
            .save_file()
        {
            let is_tiff = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff"))
                .unwrap_or(false);
            let save_res = if is_tiff {
                save_tiff_with_color_space(
                    &DynamicImage::ImageRgba8(out_img.clone()),
                    &path,
                    self.color_space_mode,
                    &self.cmyk_options,
                )
            } else {
                out_img.save(&path).map_err(|e| e.to_string())
            };
            match save_res {
                Ok(()) => {
                    self.status_message = format!(
                        "Pattern salvo: {} ({}×{} px)",
                        path.file_name().and_then(|n| n.to_str()).unwrap_or("png"),
                        out_img.width(),
                        out_img.height()
                    );
                }
                Err(e) => {
                    self.error_message = Some(format!("Erro ao salvar Pattern: {}", e));
                }
            }
        }
    }

    fn preview_max_side(&self, fast_cap: u32) -> u32 {
        if self.preview_full_res {
            4096
        } else {
            fast_cap
        }
    }

    fn preview_filter(&self) -> FilterType {
        if self.preview_full_res {
            FilterType::CatmullRom
        } else {
            FilterType::Triangle
        }
    }

    fn rebuild_ai_preview_from_full(&mut self, ctx: &egui::Context) {
        let (Some(ai_full), Some(orig_src)) = (&self.ai_raw_full, &self.raw_original) else {
            return;
        };
        let cap = self.preview_max_side(1200);
        let filter = self.preview_filter();
        let ai_prev = resize_max_side(ai_full, cap, filter);
        let base_prev = image::imageops::resize(
            &orig_src.to_rgba8(),
            ai_prev.width().max(1),
            ai_prev.height().max(1),
            FilterType::CatmullRom,
        );
        self.ai_raw_preview = Some(Arc::new(ai_prev));
        self.ai_base_preview = Some(Arc::new(base_prev));
        self.refresh_ai_preview_texture(ctx);
    }

    fn rebuild_bg_preview_from_full(&mut self, ctx: &egui::Context) {
        let (Some(src_full), Some(mask_full)) = (&self.bg_source_full, &self.bg_mask_full) else {
            return;
        };
        let cap = self.preview_max_side(1280);
        let filter = self.preview_filter();
        let (w, h) = src_full.dimensions();
        let (source_prev, mask_prev) = if w.max(h) > cap {
            let src_p = resize_max_side(src_full, cap, filter);
            let mask_p = image::imageops::resize(
                mask_full.as_ref(),
                src_p.width().max(1),
                src_p.height().max(1),
                FilterType::Triangle,
            );
            (Arc::new(src_p), Arc::new(mask_p))
        } else {
            (src_full.clone(), mask_full.clone())
        };
        self.bg_source_preview = Some(source_prev);
        self.bg_mask_preview = Some(mask_prev);
        self.refresh_bg_preview_texture(ctx);
    }

    fn rebuild_preview_textures(&mut self, ctx: &egui::Context) {
        self.soft_proof_slots.clear();
        if let Some(loaded) = &self.raw_loaded {
            let loaded_prev = resize_max_side(
                &loaded.to_rgba8(),
                self.preview_max_side(1024),
                self.preview_filter(),
            );
            self.raw_loaded_tex = Some(ctx.load_texture(
                "raw_loaded_tex",
                rgba_to_color_image(&loaded_prev),
                TextureOptions::LINEAR,
            ));
            self.raw_loaded_preview = Some(Arc::new(loaded_prev));
        }
        self.rebuild_prepared_source(ctx, false);
        if self.ai_raw_full.is_some() {
            self.rebuild_ai_preview_from_full(ctx);
        }
        if self.bg_source_full.is_some() && self.bg_mask_full.is_some() {
            self.rebuild_bg_preview_from_full(ctx);
        }
    }

    fn rebuild_prepared_source(&mut self, ctx: &egui::Context, invalidate_ai: bool) {
        let Some(rotated) = self.rotated_loaded_image() else {
            return;
        };

        let filter = self.preview_filter();
        let main_cap = self.preview_max_side(1024);
        let pat_cap = if self.preview_full_res { 2048 } else { 768 };

        let uncropped_prev = resize_max_side(&rotated.to_rgba8(), main_cap, filter);
        self.crop_uncropped_tex = Some(ctx.load_texture(
            "crop_uncropped_tex",
            rgba_to_color_image(&uncropped_prev),
            TextureOptions::LINEAR,
        ));

        let Some(pre_pattern) = self.cropped_rotated_image() else {
            return;
        };
        self.pattern_base_dims = Some(pre_pattern.dimensions());
        let pat_prev = resize_max_side(&pre_pattern.to_rgba8(), pat_cap, filter);
        self.pattern_base_preview = Some(Arc::new(pat_prev));
        self.refresh_pattern_preview_textures(ctx);

        let pre_recolor = if self.pattern_enabled && self.pattern.axis != PatternAxis::Off {
            apply_pattern(&pre_pattern, &self.pattern)
        } else {
            pre_pattern
        };

        let (w, h) = pre_recolor.dimensions();
        let base_preview_rgba = resize_max_side(&pre_recolor.to_rgba8(), main_cap, filter);
        let base_tex = ctx.load_texture(
            "recolor_base_tex",
            rgba_to_color_image(&base_preview_rgba),
            TextureOptions::LINEAR,
        );

        if self.recolor.groups.is_empty() {
            self.recolor.groups = extract_recolor_groups(&base_preview_rgba, self.recolor_k);
        }

        let preview_rgba = if self.recolor.has_active_changes() {
            apply_recolor_rgba(&base_preview_rgba, &self.recolor)
        } else {
            base_preview_rgba.clone()
        };
        let orig_tex = ctx.load_texture(
            "raw_original_tex",
            rgba_to_color_image(&preview_rgba),
            TextureOptions::LINEAR,
        );

        let prepared = if self.recolor.has_active_changes() {
            DynamicImage::ImageRgba8(apply_recolor_rgba(&pre_recolor.to_rgba8(), &self.recolor))
        } else {
            pre_recolor.clone()
        };

        self.pre_recolor_full = Some(Arc::new(pre_recolor));
        self.recolor_base_preview = Some(Arc::new(base_preview_rgba));
        self.recolor_base_tex = Some(base_tex);
        self.recolor_full_dirty = false;
        self.raw_original = Some(Arc::new(prepared));
        self.raw_original_preview = Some(Arc::new(preview_rgba));
        self.raw_original_tex = Some(orig_tex);

        if invalidate_ai {
            self.clear_ai_state(ctx);
        } else {
            self.refresh_pixel_source(ctx);
        }

        if let Some(path) = &self.source_path {
            self.status_message = format!(
                "Ativa: {} ({}x{})",
                path.file_name().and_then(|n| n.to_str()).unwrap_or("imagem"),
                w,
                h
            );
        }
    }

    fn refresh_recolor_preview(&mut self, ctx: &egui::Context) {
        let Some(base_prev) = &self.recolor_base_preview else {
            return;
        };
        let preview_rgba = if self.recolor.has_active_changes() {
            apply_recolor_rgba(base_prev, &self.recolor)
        } else {
            (**base_prev).clone()
        };
        let orig_tex = ctx.load_texture(
            "raw_original_tex",
            rgba_to_color_image(&preview_rgba),
            TextureOptions::LINEAR,
        );
        self.raw_original_preview = Some(Arc::new(preview_rgba));
        self.raw_original_tex = Some(orig_tex);
        self.recolor_full_dirty = true;
        self.soft_proof_slots.clear();
        self.refresh_pixel_source(ctx);
    }

    fn sync_recolor_full(&mut self) {
        if !self.recolor_full_dirty {
            return;
        }
        if let Some(pre) = &self.pre_recolor_full {
            let full = if self.recolor.has_active_changes() {
                DynamicImage::ImageRgba8(apply_recolor_rgba(&pre.to_rgba8(), &self.recolor))
            } else {
                (**pre).clone()
            };
            self.raw_original = Some(Arc::new(full));
        }
        self.recolor_full_dirty = false;
    }

    fn save_recolor_image(&mut self) {
        self.sync_recolor_full();
        let Some(img) = self.raw_original.clone() else {
            return;
        };
        let stem = self
            .source_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("imagem");
        let default_name = format!("{}_recolor.png", stem);
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG Image", &["png"])
            .add_filter("JPEG Image", &["jpg", "jpeg"])
            .add_filter("TIFF Image (CMYK/RGB)", &["tif", "tiff"])
            .set_file_name(&default_name)
            .save_file()
        {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("png")
                .to_ascii_lowercase();
            let save_res = if ext == "tif" || ext == "tiff" {
                save_tiff_with_color_space(&img, &path, self.color_space_mode, &self.cmyk_options)
            } else if ext == "jpg" || ext == "jpeg" {
                let rgb = img.to_rgb8();
                std::fs::File::create(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|mut f| {
                        let mut enc = JpegEncoder::new_with_quality(&mut f, self.jpeg_quality);
                        enc.encode_image(&DynamicImage::ImageRgb8(rgb))
                            .map_err(|e| e.to_string())
                    })
            } else {
                img.to_rgba8().save(&path).map_err(|e| e.to_string())
            };
            match save_res {
                Ok(()) => {
                    let (w, h) = img.dimensions();
                    self.status_message = format!(
                        "Recoloração salva: {} ({}×{} px)",
                        path.file_name().and_then(|n| n.to_str()).unwrap_or("arquivo"),
                        w,
                        h
                    );
                }
                Err(e) => {
                    self.error_message = Some(format!("Erro ao salvar imagem recolorida: {}", e));
                }
            }
        }
    }

    fn load_dynamic_image(
        &mut self,
        ctx: &egui::Context,
        img: DynamicImage,
        path: Option<PathBuf>,
        display_label: &str,
    ) {
        let (w, h) = img.dimensions();
        if w == 0 || h == 0 {
            self.error_message = Some("Imagem com dimensões inválidas.".to_string());
            return;
        }

        if let Some(p) = &path {
            if self.quick_export_dir.is_none() {
                self.quick_export_dir = p.parent().map(|parent| parent.to_path_buf());
            }
        }
        self.source_path = path.or_else(|| Some(PathBuf::from(format!("{}.png", display_label))));
        let loaded_prev = resize_max_side(
            &img.to_rgba8(),
            self.preview_max_side(1024),
            self.preview_filter(),
        );
        self.raw_loaded_tex = Some(ctx.load_texture(
            "raw_loaded_tex",
            rgba_to_color_image(&loaded_prev),
            TextureOptions::LINEAR,
        ));
        self.raw_loaded_preview = Some(Arc::new(loaded_prev));
        self.show_first_loaded = false;
        self.raw_loaded = Some(Arc::new(img));
        self.transform_rot90 = 0;
        self.crop_norm = None;
        self.crop_mode = false;
        self.crop_draft = [0.0, 0.0, 1.0, 1.0];
        self.pattern = PatternParams::default();
        self.pattern_enabled = false;
        self.recolor = RecolorParams::default();
        self.recolor_eyedropper = false;
        self.recolor_sanzo_rotation = 0;
        self.recolor_active_sanzo_id = None;
        self.recolor_full_dirty = false;
        self.ai_versions.clear();
        self.current_ai_version_id = None;
        self.ab_showing_before = false;
        self.ab_after_snapshot = None;
        self.ab_prev_committed = None;
        self.last_committed_cache = AbVisualCache::default();
        self.selected_palette_idx = None;
        self.vector_result = None;
        self.vector_preview_rgba = None;
        self.vector_preview_tex = None;
        self.vector_wireframe_rgba = None;
        self.vector_wireframe_tex = None;
        self.vector_in_progress = false;
        self.error_message = None;
        self.rebuild_prepared_source(ctx, true);
        if self.active_tab == StudioTab::Vector {
            self.trigger_vectorize_pro(ctx);
        }
        self.history = vec![HistoryEntry {
            label: "Imagem inicial".to_string(),
            snapshot: self.current_snapshot(),
        }];
        self.history_cursor = 0;
        self.history_dirty = false;
    }

    fn load_image_from_path(&mut self, ctx: &egui::Context, path: PathBuf) {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("pss"))
            .unwrap_or(false)
        {
            self.load_project_from_path(ctx, path);
            return;
        }
        match load_dynamic_image_from_path(&path) {
            Ok(img) => {
                let name = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("imagem")
                    .to_string();
                self.load_dynamic_image(ctx, img, Some(path), &name);
            }
            Err(err) => {
                self.error_message = Some(format!("Erro ao abrir imagem: {}", err));
            }
        }
    }

    fn start_save_project(&mut self, ctx: &egui::Context) {
        if self.export_in_progress.is_some() {
            return;
        }
        let Some(raw_loaded) = self.raw_loaded.clone() else {
            self.error_message = Some("Abra uma imagem antes de salvar o projeto.".to_string());
            return;
        };
        let stem = self
            .source_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("projeto");
        let default_name = format!("{}.pss", stem);
        let mut dlg = rfd::FileDialog::new()
            .add_filter("Projeto Pixel Snapper (.pss)", &["pss"])
            .set_file_name(&default_name);
        if let Some(dir) = self
            .source_path
            .as_ref()
            .and_then(|p| p.parent())
            .filter(|d| d.is_dir())
        {
            dlg = dlg.set_directory(dir);
        }
        let Some(save_path) = dlg.save_file() else {
            return;
        };

        let bg_source_kind;
        let bg_custom_src;
        if let Some(bg_src) = &self.bg_source_full {
            if self
                .ai_raw_full
                .as_ref()
                .map(|ai| Arc::ptr_eq(bg_src, ai))
                .unwrap_or(false)
            {
                bg_source_kind = "ai".to_string();
                bg_custom_src = None;
            } else if self
                .raw_original
                .as_ref()
                .map(|orig| orig.dimensions() == bg_src.dimensions())
                .unwrap_or(false)
            {
                bg_source_kind = "orig".to_string();
                bg_custom_src = None;
            } else {
                bg_source_kind = "custom".to_string();
                bg_custom_src = Some((**bg_src).clone());
            }
        } else {
            bg_source_kind = "orig".to_string();
            bg_custom_src = None;
        }

        let mut ai_versions: Vec<(u64, u32, u32, String, String, RgbaImage)> = self
            .ai_versions
            .iter()
            .map(|v| {
                (
                    v.id,
                    v.scale_factor,
                    v.passes,
                    v.label.clone(),
                    v.info.clone(),
                    (*v.ai_full).clone(),
                )
            })
            .collect();
        if ai_versions.is_empty() {
            if let Some(ai_full) = &self.ai_raw_full {
                let id = self.current_ai_version_id.unwrap_or(1);
                ai_versions.push((
                    id,
                    self.ai_scale_factor,
                    self.ai_passes,
                    format!("IA #{}", id),
                    self.ai_last_info.clone().unwrap_or_default(),
                    (**ai_full).clone(),
                ));
            }
        }

        let payload = ProjectPayload {
            source_name: stem.to_string(),
            active_tab: self.active_tab,
            ai_sub_tab: self.ai_sub_tab,
            export_scale: self.export_scale,
            jpeg_quality: self.jpeg_quality,
            export_tile_repeat: self.export_tile_repeat,
            color_space_mode: self.color_space_mode,
            cmyk_options: self.cmyk_options.clone(),
            use_ai_for_pixel: self.use_ai_for_pixel,
            vector_use_ai_source: self.vector_use_ai_source,
            vector_opts: self.vector_opts,
            recolor: self.recolor.clone(),
            recolor_k: self.recolor_k,
            bg_refine: self.bg_refine,
            bg_backdrop: self.bg_backdrop,
            bg_last_info: self.bg_last_info.clone(),
            bg_source_kind,
            current_ai_version_id: self.current_ai_version_id,
            next_ai_version_id: self.next_ai_version_id,
            current_snap: self.current_snapshot(),
            history: self.history.clone(),
            history_cursor: self.history_cursor,
            source_img: (*raw_loaded).clone(),
            ai_versions,
            bg_mask: self.bg_mask_full.as_ref().map(|m| (**m).clone()),
            bg_custom_src,
        };

        let hist_count = payload.history.len();
        let ai_count = payload.ai_versions.len();
        self.export_in_progress = Some("Salvando projeto (.pss)...".to_string());
        self.status_message = "Salvando projeto (.pss)...".to_string();
        let tx = self.export_tx.clone();
        let ctx_clone = ctx.clone();

        std::thread::spawn(move || {
            let toast = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                match serialize_project_payload(&payload) {
                    Ok(bytes) => {
                        let tmp_path = save_path.with_extension("pss.tmp");
                        let write_res = std::fs::write(&tmp_path, &bytes).and_then(|_| {
                            if save_path.exists() {
                                let _ = std::fs::remove_file(&save_path);
                            }
                            std::fs::rename(&tmp_path, &save_path)
                        });
                        match write_res {
                            Ok(()) => {
                                let mb = bytes.len() as f64 / (1024.0 * 1024.0);
                                ExportToast {
                                    ok: true,
                                    title: "Projeto salvo!".to_string(),
                                    detail: format!(
                                        "{:.1} MB • {} etapas no histórico • {} versões IA",
                                        mb, hist_count, ai_count
                                    ),
                                    primary_path: Some(save_path),
                                }
                            }
                            Err(e) => {
                                let _ = std::fs::remove_file(&tmp_path);
                                ExportToast {
                                    ok: false,
                                    title: "Erro ao salvar projeto".to_string(),
                                    detail: e.to_string(),
                                    primary_path: None,
                                }
                            }
                        }
                    }
                    Err(e) => ExportToast {
                        ok: false,
                        title: "Erro ao salvar projeto".to_string(),
                        detail: e,
                        primary_path: None,
                    },
                }
            }))
            .unwrap_or_else(|_| ExportToast {
                ok: false,
                title: "Erro inesperado ao salvar projeto".to_string(),
                detail: "Falha interna ao empacotar o arquivo .pss.".to_string(),
                primary_path: None,
            });
            let _ = tx.send(toast);
            ctx_clone.request_repaint();
        });
    }

    fn load_project_from_path(&mut self, ctx: &egui::Context, path: PathBuf) {
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                self.error_message = Some(format!("Erro ao ler projeto: {}", e));
                return;
            }
        };
        let p = match deserialize_project_payload(&bytes) {
            Ok(p) => p,
            Err(e) => {
                self.error_message = Some(format!("Erro ao abrir projeto: {}", e));
                return;
            }
        };

        let hist_len = p.history.len();
        let ai_len = p.ai_versions.len();
        self.load_dynamic_image(ctx, p.source_img, Some(path.clone()), &p.source_name);
        self.source_path = Some(
            path.parent()
                .map(|dir| dir.join(format!("{}.png", p.source_name)))
                .unwrap_or_else(|| PathBuf::from(format!("{}.png", p.source_name))),
        );

        let snap = p.current_snap;
        self.active_tab = p.active_tab;
        self.ai_sub_tab = p.ai_sub_tab;
        self.params = snap.params;
        self.ai_tone = snap.ai_tone;
        self.transform_rot90 = snap.transform_rot90;
        self.crop_norm = snap.crop_norm;
        self.pattern = snap.pattern;
        self.pattern_enabled = snap.pattern_enabled;
        self.recolor = p.recolor;
        self.recolor_k = p.recolor_k;
        self.use_ai_for_pixel = p.use_ai_for_pixel;
        self.vector_use_ai_source = p.vector_use_ai_source;
        self.vector_opts = p.vector_opts;
        self.export_scale = p.export_scale;
        self.jpeg_quality = p.jpeg_quality;
        self.export_tile_repeat = p.export_tile_repeat;
        self.color_space_mode = p.color_space_mode;
        self.cmyk_options = p.cmyk_options;
        self.bg_refine = p.bg_refine;
        self.bg_backdrop = p.bg_backdrop;
        self.bg_last_info = p.bg_last_info;

        self.rebuild_prepared_source(ctx, true);

        let ai_cap = self.preview_max_side(1200);
        let ai_filter = self.preview_filter();
        let orig_rgba = self.raw_original.as_ref().map(|d| d.to_rgba8());
        self.ai_versions = p
            .ai_versions
            .into_iter()
            .map(|(id, scale_factor, passes, label, info, ai_img)| {
                let ai_prev = resize_max_side(&ai_img, ai_cap, ai_filter);
                let base_prev = match &orig_rgba {
                    Some(orig) => image::imageops::resize(
                        orig,
                        ai_prev.width().max(1),
                        ai_prev.height().max(1),
                        FilterType::CatmullRom,
                    ),
                    None => ai_prev.clone(),
                };
                AiStoredVersion {
                    id,
                    label,
                    info,
                    ai_full: Arc::new(ai_img),
                    ai_prev: Arc::new(ai_prev),
                    base_prev: Arc::new(base_prev),
                    scale_factor,
                    passes,
                }
            })
            .collect();
        let max_ver_id = self.ai_versions.iter().map(|v| v.id).max().unwrap_or(0);
        self.next_ai_version_id = p.next_ai_version_id.max(max_ver_id + 1);
        self.restore_ai_version_by_id(ctx, p.current_ai_version_id);

        if let Some(mask) = p.bg_mask {
            let bg_src = match p.bg_source_kind.as_str() {
                "ai" => self
                    .ai_raw_full
                    .clone()
                    .or_else(|| self.raw_original.as_ref().map(|d| Arc::new(d.to_rgba8()))),
                "custom" => p
                    .bg_custom_src
                    .map(Arc::new)
                    .or_else(|| self.raw_original.as_ref().map(|d| Arc::new(d.to_rgba8()))),
                _ => self.raw_original.as_ref().map(|d| Arc::new(d.to_rgba8())),
            };
            self.bg_source_full = bg_src;
            self.bg_mask_full = Some(Arc::new(mask));
            self.rebuild_bg_preview_from_full(ctx);
        }

        self.history = p.history;
        self.history_cursor = p.history_cursor;
        self.history_dirty = false;
        self.schedule_render();
        if self.active_tab == StudioTab::Vector {
            self.trigger_vectorize_pro(ctx);
        }

        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("projeto.pss");
        self.status_message = format!(
            "Projeto carregado: {} ({} etapas • {} versões IA)",
            fname, hist_len, ai_len
        );
        self.export_toast = Some(ExportToast {
            ok: true,
            title: "Projeto carregado!".to_string(),
            detail: format!("{} ({} etapas no histórico • {} versões IA)", fname, hist_len, ai_len),
            primary_path: None,
        });
    }

    fn ensure_soft_proof_converter(&mut self) -> Option<Arc<CmykConverter>> {
        let key = cmyk_options_hash(&self.cmyk_options, false);
        if self.soft_proof_converter_key == Some(key) {
            return self.soft_proof_converter.clone();
        }
        match CmykConverter::new(&self.cmyk_options) {
            Ok(conv) => {
                let arc = Arc::new(conv);
                self.soft_proof_converter_key = Some(key);
                self.soft_proof_converter = Some(arc.clone());
                self.soft_proof_error = None;
                Some(arc)
            }
            Err(err) => {
                self.soft_proof_converter_key = Some(key);
                self.soft_proof_converter = None;
                self.soft_proof_error = Some(err);
                None
            }
        }
    }

    fn prepare_proof_slot(
        &mut self,
        ctx: &egui::Context,
        slot: &'static str,
        src_rgba: Option<&Arc<RgbaImage>>,
        tex_opts: TextureOptions,
    ) -> Option<f32> {
        let src = src_rgba?;
        let cfg_hash = cmyk_options_hash(&self.cmyk_options, self.soft_proof_gamut_warning);
        if let Some(existing) = self.soft_proof_slots.get(slot) {
            if existing.config_hash == cfg_hash && Arc::ptr_eq(&existing.src_rgba, src) {
                return Some(existing.oog_pct);
            }
        }
        let conv = self.ensure_soft_proof_converter()?;
        match conv.soft_proof_rgba(src, self.soft_proof_gamut_warning) {
            Ok((proofed, oog_pct)) => {
                let tex = ctx.load_texture(
                    format!("proof_{}", slot),
                    rgba_to_color_image(&proofed),
                    tex_opts,
                );
                self.soft_proof_slots.insert(
                    slot,
                    ProofedTexSlot {
                        src_rgba: src.clone(),
                        config_hash: cfg_hash,
                        tex,
                        oog_pct,
                    },
                );
                Some(oog_pct)
            }
            Err(err) => {
                self.soft_proof_error = Some(err);
                None
            }
        }
    }

    fn paste_from_clipboard(&mut self, ctx: &egui::Context) {
        let Ok(mut cb) = arboard::Clipboard::new() else {
            self.error_message = Some("Não foi possível acessar a área de transferência.".to_string());
            return;
        };
        match cb.get_image() {
            Ok(img_data) => {
                let w = img_data.width as u32;
                let h = img_data.height as u32;
                if let Some(rgba) = RgbaImage::from_raw(w, h, img_data.bytes.into_owned()) {
                    self.load_dynamic_image(
                        ctx,
                        DynamicImage::ImageRgba8(rgba),
                        None,
                        "clipboard",
                    );
                    self.status_message = format!("Imagem colada ({}×{} px)", w, h);
                } else {
                    self.error_message = Some("Formato de imagem inválido na área de transferência.".to_string());
                }
            }
            Err(_) => {
                self.error_message = Some("Nenhuma imagem encontrada na área de transferência (Ctrl+V).".to_string());
            }
        }
    }

    fn copy_result_to_clipboard(&mut self) {
        self.sync_recolor_full();
        let rgba_opt: Option<RgbaImage> = match self.active_tab {
            StudioTab::Pattern | StudioTab::Recolor => {
                self.raw_original.as_ref().map(|img| img.to_rgba8())
            }
            StudioTab::Ai => self.current_ai_render_source().or_else(|| self.raw_original.clone().map(RenderSource::Ready)).map(|src| {
                let mut cache = None;
                src.resolve(&mut cache).to_rgba8()
            }),
            StudioTab::Vector => self.vector_preview_rgba.as_ref().map(|img| (**img).clone()),
            StudioTab::Pixel | StudioTab::Export => {
                if self.export_target == ExportTarget::AiPhoto {
                    self.current_ai_render_source().map(|src| {
                        let mut cache = None;
                        src.resolve(&mut cache).to_rgba8()
                    })
                } else {
                    self.current_pixel_render_source().and_then(|src| {
                        let mut cache = None;
                        let resolved = src.resolve(&mut cache);
                        let mut grid = run_pipeline(&resolved, &self.params).ok()?;
                        let (rx, ry) = self.export_tile_repeat.dims();
                        if rx > 1 || ry > 1 {
                            grid = tile_rgba(&grid, rx, ry);
                        }
                        let scale = self.export_scale.max(1);
                        match self.params.output_style {
                            SvgStyle::Orthogonal => Some(upscale_nearest(&grid, scale)),
                            SvgStyle::SmoothCurves => {
                                render_smooth_vector_png_with_options(&grid, self.params.svg_options(scale)).ok()
                            }
                        }
                    })
                }
            }
        };

        let Some(rgba) = rgba_opt else {
            return;
        };
        let (w, h) = rgba.dimensions();
        let Ok(mut cb) = arboard::Clipboard::new() else {
            self.error_message = Some("Não foi possível acessar a área de transferência.".to_string());
            return;
        };
        let img_data = arboard::ImageData {
            width: w as usize,
            height: h as usize,
            bytes: std::borrow::Cow::Owned(rgba.into_raw()),
        };
        match cb.set_image(img_data) {
            Ok(()) => {
                self.status_message = format!("Resultado copiado para a área de transferência ({}×{} px)", w, h);
                self.error_message = None;
            }
            Err(e) => {
                self.error_message = Some(format!("Erro ao copiar imagem: {}", e));
            }
        }
    }

    fn refresh_ai_preview_texture(&mut self, ctx: &egui::Context) {
        let (Some(base), Some(ai)) = (&self.ai_base_preview, &self.ai_raw_preview) else {
            return;
        };
        let blended = blend_ai_output_tuned(base, ai, self.ai_tone);
        let tex = ctx.load_texture(
            "ai_blended_tex",
            rgba_to_color_image(&blended),
            TextureOptions::LINEAR,
        );
        self.ai_blended_tex = Some(tex);
        let blended_arc = Arc::new(blended);
        self.ai_blended_rgba = Some(blended_arc.clone());
        self.ai_blended_preview = Some(Arc::new(DynamicImage::ImageRgba8((*blended_arc).clone())));
        if self.use_ai_for_pixel {
            self.refresh_pixel_source(ctx);
        }
    }

    fn current_ai_render_source(&self) -> Option<RenderSource> {
        let ai = self.ai_raw_full.as_ref()?;
        Some(RenderSource::AiFull {
            orig: self.raw_original.clone(),
            ai: ai.clone(),
            tone: self.ai_tone,
        })
    }

    fn current_pixel_render_source(&self) -> Option<RenderSource> {
        if self.use_ai_for_pixel {
            if let Some(ai_src) = self.current_ai_render_source() {
                return Some(ai_src);
            }
        }
        self.raw_original.clone().map(RenderSource::Ready)
    }

    fn pixel_source_dims(&self) -> Option<(u32, u32)> {
        if self.use_ai_for_pixel {
            if let Some(ai) = &self.ai_raw_full {
                return Some(ai.dimensions());
            }
        }
        self.raw_original.as_ref().map(|img| img.dimensions())
    }

    fn pixel_source_max_dim(&self) -> u32 {
        self.pixel_source_dims()
            .map(|(w, h)| w.max(h))
            .unwrap_or(4096)
    }

    fn refresh_pixel_source(&mut self, _ctx: &egui::Context) {
        if self.use_ai_for_pixel {
            if let (Some(tex), Some(prev)) = (&self.ai_blended_tex, &self.ai_blended_preview) {
                self.pixel_source_tex = Some(tex.clone());
                self.pixel_source_rgba = self.ai_blended_rgba.clone();
                self.pixel_source_preview = Some(prev.clone());
                self.schedule_render();
                return;
            }
        }

        if let Some(raw_p) = &self.raw_original_preview {
            self.pixel_source_tex = self.raw_original_tex.clone();
            self.pixel_source_rgba = Some(raw_p.clone());
            self.pixel_source_preview =
                Some(Arc::new(DynamicImage::ImageRgba8((**raw_p).clone())));
            self.schedule_render();
        }
    }

    fn schedule_render(&mut self) {
        let preview_cap = 1200u32;
        let source = if self.params.mode == AppMode::Snapper || self.params.target_size > preview_cap
        {
            self.current_pixel_render_source()
                .or_else(|| self.pixel_source_preview.clone().map(RenderSource::Ready))
        } else {
            self.pixel_source_preview
                .clone()
                .map(RenderSource::Ready)
                .or_else(|| self.current_pixel_render_source())
        };
        let Some(source) = source else {
            return;
        };
        self.job_counter += 1;
        let job_id = self.job_counter;
        self.in_flight_job = Some(job_id);
        let _ = self.job_tx.send(RenderJob {
            job_id,
            source,
            params: self.params.clone(),
        });
    }

    fn model_scale_key(path: &Path) -> String {
        path.file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.to_ascii_lowercase())
            .unwrap_or_default()
    }

    fn selected_model_scale(&self) -> Option<u32> {
        let path = self.ai_models.get(self.selected_ai_model)?;
        self.ai_model_scales
            .get(&Self::model_scale_key(path))
            .copied()
            .flatten()
    }

    fn estimated_model_scale(&self) -> Option<u32> {
        if let Some(s) = self.selected_model_scale() {
            return Some(s);
        }
        let path = self.ai_models.get(self.selected_ai_model)?;
        let key = Self::model_scale_key(path);
        if key.contains("1x") {
            Some(1)
        } else if key.contains("2x") || key.contains("x2") {
            Some(2)
        } else if key.contains("3x") || key.contains("x3") {
            Some(3)
        } else if key.contains("4x") || key.contains("x4") {
            Some(4)
        } else {
            None
        }
    }

    fn start_ai_upscale(&mut self, ctx: &egui::Context) {
        if self.ai_in_progress {
            return;
        }
        self.sync_recolor_full();
        let Some(orig_src) = self.raw_original.clone() else {
            return;
        };
        let chain_src = if self.ai_chain_mode {
            self.current_ai_render_source()
        } else {
            None
        };
        let chained = chain_src.is_some();
        let Some(model_path) = self.ai_models.get(self.selected_ai_model).cloned() else {
            self.error_message = Some(
                "Nenhum modelo .onnx encontrado na pasta models\\ (ou baixe um modelo abaixo)."
                    .to_string(),
            );
            return;
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.ai_cancel_flag = Some(cancel_flag.clone());
        self.ai_in_progress = true;
        self.ai_progress = (0, 1);
        self.error_message = None;
        self.export_toast = None;

        let tile_size = self.ai_tile_size;
        let overlap = self.ai_overlap;
        let backend = self.ai_backend;
        let target_scale_override = self.selected_model_scale();
        let model_name = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("IA")
            .to_string();
        let tx = self.ai_tx.clone();
        let ctx_clone = ctx.clone();
        let ai_preview_cap = self.preview_max_side(1200);
        let ai_preview_filter = self.preview_filter();

        std::thread::spawn(move || {
            let msg = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let start = Instant::now();
                let input_img = if let Some(cs) = chain_src {
                    let mut cache = None;
                    cs.resolve(&mut cache)
                } else {
                    orig_src.clone()
                };
                let (in_w, in_h) = input_img.dimensions();
                let res = upscale_image_onnx_with_cancel(
                    &input_img,
                    &model_path,
                    tile_size,
                    overlap,
                    backend,
                    Some(cancel_flag.as_ref()),
                    |done, total| {
                        let _ = tx.send(AiWorkerMsg::Progress(done, total));
                        ctx_clone.request_repaint();
                    },
                );
                match res {
                    Ok(out) => {
                        let mut ai_rgba = out.image.to_rgba8();
                        let mut effective_scale = out.scale_factor;
                        if let Some(req_scale) = target_scale_override {
                            let desired_w = in_w.saturating_mul(req_scale).max(1);
                            let desired_h = in_h.saturating_mul(req_scale).max(1);
                            if ai_rgba.dimensions() != (desired_w, desired_h) {
                                ai_rgba = image::imageops::resize(
                                    &ai_rgba,
                                    desired_w,
                                    desired_h,
                                    FilterType::Lanczos3,
                                );
                            }
                            effective_scale = req_scale;
                        }
                        let ai_prev = resize_max_side(&ai_rgba, ai_preview_cap, ai_preview_filter);
                        let base_prev = image::imageops::resize(
                            &orig_src.to_rgba8(),
                            ai_prev.width().max(1),
                            ai_prev.height().max(1),
                            FilterType::CatmullRom,
                        );
                        AiWorkerMsg::Done(Ok(AiReadyData {
                            model_name,
                            ai_full: Arc::new(ai_rgba),
                            ai_prev: Arc::new(ai_prev),
                            base_prev: Arc::new(base_prev),
                            scale_factor: effective_scale,
                            backend: out.backend,
                            elapsed_ms: start.elapsed().as_millis(),
                            chained,
                        }))
                    }
                    Err(e) => AiWorkerMsg::Done(Err(e.to_string())),
                }
            }))
            .unwrap_or_else(|_| {
                AiWorkerMsg::Done(Err(
                    "Falha inesperada na thread da IA (recuperada sem travar o Studio).".to_string(),
                ))
            });
            let _ = tx.send(msg);
            ctx_clone.request_repaint();
        });
    }

    fn start_quick_unsharp(&mut self, ctx: &egui::Context) {
        if self.ai_in_progress {
            return;
        }
        self.sync_recolor_full();
        let Some(orig_src) = self.raw_original.clone() else {
            return;
        };
        let chain_src = if self.ai_chain_mode {
            self.current_ai_render_source()
        } else {
            None
        };
        let chained = chain_src.is_some();

        self.ai_cancel_flag = None;
        self.ai_in_progress = true;
        self.ai_progress = (0, 1);
        self.error_message = None;
        self.export_toast = None;

        let params = UnsharpMaskParams {
            radius: self.unsharp_radius,
            percent: self.unsharp_percent,
            threshold: self.unsharp_threshold,
        };
        let tx = self.ai_tx.clone();
        let ctx_clone = ctx.clone();
        let ai_preview_cap = self.preview_max_side(1200);
        let ai_preview_filter = self.preview_filter();

        std::thread::spawn(move || {
            let msg = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let start = Instant::now();
                let input_img = if let Some(cs) = chain_src {
                    let mut cache = None;
                    cs.resolve(&mut cache)
                } else {
                    orig_src.clone()
                };
                let sharp_rgba = unsharp_mask_rgba(&input_img.to_rgba8(), params);
                let ai_prev = resize_max_side(&sharp_rgba, ai_preview_cap, ai_preview_filter);
                let base_prev = image::imageops::resize(
                    &orig_src.to_rgba8(),
                    ai_prev.width().max(1),
                    ai_prev.height().max(1),
                    FilterType::CatmullRom,
                );
                AiWorkerMsg::Done(Ok(AiReadyData {
                    model_name: "Nitidez Rápida 1x".to_string(),
                    ai_full: Arc::new(sharp_rgba),
                    ai_prev: Arc::new(ai_prev),
                    base_prev: Arc::new(base_prev),
                    scale_factor: 1,
                    backend: "CPU Nativo",
                    elapsed_ms: start.elapsed().as_millis(),
                    chained,
                }))
            }))
            .unwrap_or_else(|_| {
                AiWorkerMsg::Done(Err(
                    "Falha inesperada na nitidez rápida (recuperada sem travar o Studio).".to_string(),
                ))
            });
            let _ = tx.send(msg);
            ctx_clone.request_repaint();
        });
    }

    fn start_model_download(&mut self, ctx: &egui::Context, model: CuratedOnnxModel) {
        if self.model_dl_in_progress.is_some() {
            return;
        }
        self.model_dl_in_progress = Some(model.filename.to_string());
        self.error_message = None;
        let dest_dir = default_models_dir();
        let tx = self.model_dl_tx.clone();
        let ctx_clone = ctx.clone();
        std::thread::spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                download_curated_model(&model, &dest_dir).map_err(|e| e.to_string())
            }))
            .unwrap_or_else(|_| Err("Erro inesperado ao baixar modelo.".to_string()));
            let _ = tx.send(ModelDownloadMsg::Done(res));
            ctx_clone.request_repaint();
        });
    }

    fn start_batch_export(&mut self, ctx: &egui::Context) {
        if self.batch_in_progress.is_some() || self.batch_files.is_empty() {
            return;
        }
        let Some(out_dir) = self.batch_out_dir.clone() else {
            self.error_message = Some("Escolha a pasta de destino para o lote.".to_string());
            return;
        };
        let ai_model_path = if matches!(
            self.batch_format,
            BatchFormat::AiHdPng | BatchFormat::AiHdTiff | BatchFormat::AiHdTiffCmyk
        ) {
            match self.ai_models.get(self.selected_ai_model).cloned() {
                Some(p) => Some(p),
                None => {
                    self.error_message = Some("Selecione um modelo .onnx para o lote IA.".to_string());
                    return;
                }
            }
        } else {
            None
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.batch_cancel_flag = Some(cancel_flag.clone());
        let files = self.batch_files.clone();
        let total = files.len();
        self.batch_in_progress = Some((0, total, String::new()));
        self.error_message = None;
        self.export_toast = None;

        let fmt = self.batch_format;
        let params = self.params.clone();
        let scale = self.export_scale.max(1);
        let jpeg_quality = self.jpeg_quality;
        let cmyk_options = self.cmyk_options.clone();
        let ai_tile = self.ai_tile_size;
        let ai_overlap = self.ai_overlap;
        let ai_backend = self.ai_backend;
        let ai_tone = self.ai_tone;
        let unsharp_params = UnsharpMaskParams {
            radius: self.unsharp_radius,
            percent: self.unsharp_percent,
            threshold: self.unsharp_threshold,
        };
        let tx = self.batch_tx.clone();
        let ctx_clone = ctx.clone();

        std::thread::spawn(move || {
            let toast = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let start = Instant::now();
                let _ = std::fs::create_dir_all(&out_dir);
                let mut ok_count = 0usize;
                let mut err_count = 0usize;
                let mut last_out: Option<PathBuf> = None;
                let mut cancelled = false;

                for (idx, path) in files.iter().enumerate() {
                    if cancel_flag.load(Ordering::Relaxed) {
                        cancelled = true;
                        break;
                    }
                    let fname = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("arquivo")
                        .to_string();
                    let _ = tx.send(BatchWorkerMsg::Progress(idx + 1, total, fname.clone()));
                    ctx_clone.request_repaint();

                    let stem = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("imagem");

                    let img = match load_dynamic_image_from_path(path) {
                        Ok(i) => i,
                        Err(_) => {
                            err_count += 1;
                            continue;
                        }
                    };

                    match fmt {
                        BatchFormat::AiHdPng
                        | BatchFormat::AiHdTiff
                        | BatchFormat::AiHdTiffCmyk => {
                            let model = ai_model_path.as_ref().unwrap();
                            match upscale_image_onnx_with_cancel(
                                &img,
                                model,
                                ai_tile,
                                ai_overlap,
                                ai_backend,
                                Some(cancel_flag.as_ref()),
                                |_, _| {},
                            ) {
                                Ok(ai_out) => {
                                    let ai_rgba = ai_out.image.to_rgba8();
                                    let final_rgba = if (ai_tone.strength - 1.0).abs() > 1e-3 {
                                        let (aw, ah) = ai_rgba.dimensions();
                                        let base_full = image::imageops::resize(
                                            &img.to_rgba8(),
                                            aw,
                                            ah,
                                            FilterType::CatmullRom,
                                        );
                                        blend_ai_output_tuned(&base_full, &ai_rgba, ai_tone)
                                    } else {
                                        blend_ai_output_tuned(&ai_rgba, &ai_rgba, ai_tone)
                                    };
                                    let (ext, suffix) = match fmt {
                                        BatchFormat::AiHdTiff => ("tif", "_ia_hd"),
                                        BatchFormat::AiHdTiffCmyk => ("tif", "_ia_hd_cmyk"),
                                        _ => ("png", "_ia_hd"),
                                    };
                                    let dest = out_dir.join(format!("{}{}.{}", stem, suffix, ext));
                                    let save_res = if fmt == BatchFormat::AiHdTiffCmyk {
                                        save_cmyk_tiff_file(
                                            &DynamicImage::ImageRgba8(final_rgba),
                                            &dest,
                                            &cmyk_options,
                                        )
                                    } else {
                                        final_rgba.save(&dest).map_err(|e| e.to_string())
                                    };
                                    if save_res.is_ok() {
                                        ok_count += 1;
                                        last_out = Some(dest);
                                    } else {
                                        err_count += 1;
                                    }
                                }
                                Err(_) => {
                                    if cancel_flag.load(Ordering::Relaxed) {
                                        cancelled = true;
                                        break;
                                    }
                                    err_count += 1;
                                }
                            }
                        }
                        BatchFormat::QuickSharpenPng
                        | BatchFormat::QuickSharpenJpg
                        | BatchFormat::QuickSharpenTiff
                        | BatchFormat::QuickSharpenTiffCmyk => {
                            let sharp_rgba = unsharp_mask_rgba(&img.to_rgba8(), unsharp_params);
                            let (ext, suffix) = match fmt {
                                BatchFormat::QuickSharpenJpg => ("jpg", "_nitida"),
                                BatchFormat::QuickSharpenTiff => ("tif", "_nitida"),
                                BatchFormat::QuickSharpenTiffCmyk => ("tif", "_nitida_cmyk"),
                                _ => ("png", "_nitida"),
                            };
                            let dest = out_dir.join(format!("{}{}.{}", stem, suffix, ext));
                            let dyn_sharp = DynamicImage::ImageRgba8(sharp_rgba);
                            let save_res = match fmt {
                                BatchFormat::QuickSharpenJpg => {
                                    save_jpeg_file(&dyn_sharp, &dest, jpeg_quality)
                                }
                                BatchFormat::QuickSharpenTiffCmyk => {
                                    save_cmyk_tiff_file(&dyn_sharp, &dest, &cmyk_options)
                                }
                                _ => dyn_sharp.save(&dest).map_err(|e| e.to_string()),
                            };
                            if save_res.is_ok() {
                                ok_count += 1;
                                last_out = Some(dest);
                            } else {
                                err_count += 1;
                            }
                        }
                        BatchFormat::PixelPng
                        | BatchFormat::PixelTiff
                        | BatchFormat::PixelTiffCmyk
                        | BatchFormat::PixelJpg
                        | BatchFormat::PixelSvg
                        | BatchFormat::PixelPdf => {
                            let (kind, ext, batch_cs, suffix) = match fmt {
                                BatchFormat::PixelPng => {
                                    (ExportKind::Png, "png", ColorSpaceMode::Rgb, "_pixel")
                                }
                                BatchFormat::PixelTiff => {
                                    (ExportKind::Tiff, "tif", ColorSpaceMode::Rgb, "_pixel")
                                }
                                BatchFormat::PixelTiffCmyk => {
                                    (ExportKind::Tiff, "tif", ColorSpaceMode::Cmyk, "_pixel_cmyk")
                                }
                                BatchFormat::PixelJpg => {
                                    (ExportKind::Jpg, "jpg", ColorSpaceMode::Rgb, "_pixel")
                                }
                                BatchFormat::PixelSvg => {
                                    (ExportKind::Svg, "svg", ColorSpaceMode::Rgb, "_pixel")
                                }
                                BatchFormat::PixelPdf => {
                                    (ExportKind::Pdf, "pdf", ColorSpaceMode::Rgb, "_pixel")
                                }
                                BatchFormat::AiHdPng
                                | BatchFormat::AiHdTiff
                                | BatchFormat::AiHdTiffCmyk
                                | BatchFormat::QuickSharpenPng
                                | BatchFormat::QuickSharpenJpg
                                | BatchFormat::QuickSharpenTiff
                                | BatchFormat::QuickSharpenTiffCmyk => unreachable!(),
                            };
                            let dest = out_dir.join(format!("{}{}.{}", stem, suffix, ext));
                            let toast = execute_export(
                                &img,
                                &params,
                                scale,
                                (1, 1),
                                jpeg_quality,
                                batch_cs,
                                &cmyk_options,
                                kind,
                                dest.clone(),
                                Instant::now(),
                            );
                            if toast.ok {
                                ok_count += 1;
                                last_out = Some(dest);
                            } else {
                                err_count += 1;
                            }
                        }
                    }
                }

                let title = if cancelled {
                    format!("Lote cancelado ({}/{} concluídos)", ok_count, total)
                } else {
                    format!("Lote concluído ({}s)", start.elapsed().as_secs())
                };
                let detail = format!("{} arquivos salvos, {} erros.", ok_count, err_count);
                ExportToast {
                    ok: err_count == 0 && !cancelled,
                    title,
                    detail,
                    primary_path: last_out.or(Some(out_dir)),
                }
            }))
            .unwrap_or_else(|_| ExportToast {
                ok: false,
                title: "Lote interrompido".to_string(),
                detail: "Erro inesperado no processamento em lote (recuperado).".to_string(),
                primary_path: None,
            });
            let _ = tx.send(BatchWorkerMsg::Done(toast));
            ctx_clone.request_repaint();
        });
    }

    fn poll_results(&mut self, ctx: &egui::Context) {
        while let Ok(resp) = self.result_rx.try_recv() {
            if Some(resp.job_id) == self.in_flight_job {
                self.in_flight_job = None;
            }
            if resp.job_id < self.job_counter && self.in_flight_job.is_some() {
                continue;
            }
            match resp.outcome {
                Ok(out) => {
                    let color_img = rgba_to_color_image(&out.image);
                    self.result_preview_rgba = Some(Arc::new(out.image));
                    self.result_texture = Some(ctx.load_texture(
                        "pixel_art_result",
                        color_img,
                        TextureOptions::NEAREST,
                    ));
                    self.latest_palette = out.palette;
                    self.latest_grid_dims = Some((out.grid_width, out.grid_height));
                    self.latest_vector_nodes = out.vector_nodes;
                    self.last_render_ms = out.elapsed_ms;
                    self.error_message = None;
                }
                Err(err) => {
                    self.error_message = Some(err);
                }
            }
        }

        while let Ok(toast) = self.export_rx.try_recv() {
            self.export_in_progress = None;
            if toast.ok {
                self.error_message = None;
                self.status_message = format!("{} — {}", toast.title, toast.detail);
                if let Some(p) = &toast.primary_path {
                    let name = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("arquivo")
                        .to_string();
                    self.export_history.insert(
                        0,
                        ExportHistoryItem {
                            label: name,
                            path: p.clone(),
                        },
                    );
                    if self.export_history.len() > 8 {
                        self.export_history.truncate(8);
                    }
                }
            } else {
                self.error_message = Some(toast.detail.clone());
            }
            self.export_toast = Some(toast);
        }

        while let Ok(msg) = self.ai_rx.try_recv() {
            match msg {
                AiWorkerMsg::Progress(done, total) => {
                    self.ai_progress = (done, total);
                }
                AiWorkerMsg::Done(outcome) => {
                    self.ai_in_progress = false;
                    self.ai_cancel_flag = None;
                    match outcome {
                        Ok(ready) => {
                            let (aw, ah) = ready.ai_full.dimensions();
                            let scale = ready.scale_factor;
                            let backend = ready.backend;
                            let ms = ready.elapsed_ms;

                            self.ai_passes = if ready.chained {
                                self.ai_passes.saturating_add(1).max(2)
                            } else {
                                1
                            };
                            if ready.chained {
                                self.ai_tone = AiToneParams::default();
                            }
                            let pass_tag = if self.ai_passes > 1 {
                                format!("{} passadas", self.ai_passes)
                            } else {
                                "1 passada".to_string()
                            };
                            let info = format!(
                                "{} ({}x) • {} • {}x{} px • {:.1}s",
                                pass_tag,
                                scale,
                                backend,
                                aw,
                                ah,
                                ms as f64 / 1000.0
                            );

                            let ver_id = self.next_ai_version_id;
                            self.next_ai_version_id += 1;
                            let ver_label = format!(
                                "IA #{}: {} ({}x • {}x{})",
                                ver_id, ready.model_name, scale, aw, ah
                            );
                            let stored = AiStoredVersion {
                                id: ver_id,
                                label: ver_label.clone(),
                                info: info.clone(),
                                ai_full: ready.ai_full.clone(),
                                ai_prev: ready.ai_prev.clone(),
                                base_prev: ready.base_prev.clone(),
                                scale_factor: scale,
                                passes: self.ai_passes,
                            };
                            self.ai_versions.push(stored);
                            if self.ai_versions.len() > 3 {
                                self.ai_versions.remove(0);
                            }

                            self.ai_raw_full = Some(ready.ai_full);
                            self.ai_raw_preview = Some(ready.ai_prev);
                            self.ai_base_preview = Some(ready.base_prev);
                            self.ai_scale_factor = scale;
                            self.current_ai_version_id = Some(ver_id);
                            self.ai_last_info = Some(info.clone());
                            self.status_message = format!("IA concluída: {}", info);
                            self.export_toast = Some(ExportToast {
                                ok: true,
                                title: format!("IA concluída ({} • {}x)", backend, scale),
                                detail: format!("{}x{} px em {:.1}s", aw, ah, ms as f64 / 1000.0),
                                primary_path: None,
                            });
                            self.active_tab = StudioTab::Ai;
                            if backend == "CPU Nativo" {
                                self.export_target = ExportTarget::AiPhoto;
                            }
                            self.view_mode = ViewMode::SplitCompare;
                            self.refresh_ai_preview_texture(ctx);
                            self.record_history_step(Some(ver_label));
                        }
                        Err(err) => {
                            self.error_message = Some(err.clone());
                            self.export_toast = Some(ExportToast {
                                ok: false,
                                title: "Upscale IA interrompido".to_string(),
                                detail: err,
                                primary_path: None,
                            });
                        }
                    }
                }
            }
        }

        while let Ok(dl) = self.model_dl_rx.try_recv() {
            let fname = self.model_dl_in_progress.take().unwrap_or_default();
            match dl {
                ModelDownloadMsg::Done(Ok(path)) => {
                    self.ai_models = discover_onnx_models();
                    if let Some(idx) = self.ai_models.iter().position(|p| p == &path) {
                        self.selected_ai_model = idx;
                    }
                    self.status_message = format!("Modelo instalado: {}", fname);
                    self.export_toast = Some(ExportToast {
                        ok: true,
                        title: "Modelo IA instalado".to_string(),
                        detail: format!("{} pronto para usar!", fname),
                        primary_path: None,
                    });
                }
                ModelDownloadMsg::Done(Err(err)) => {
                    self.error_message = Some(err.clone());
                    self.export_toast = Some(ExportToast {
                        ok: false,
                        title: format!("Falha ao baixar {}", fname),
                        detail: err,
                        primary_path: None,
                    });
                }
            }
        }

        while let Ok(msg) = self.bg_rx.try_recv() {
            match msg {
                BgWorkerMsg::Done(outcome) => {
                    self.bg_in_progress = false;
                    match outcome {
                        Ok(ready) => {
                            let (w, h) = ready.source_full.dimensions();
                            let info = format!(
                                "{} • {}×{} px • {:.1}s",
                                ready.backend,
                                w,
                                h,
                                ready.elapsed_ms as f64 / 1000.0
                            );
                            self.bg_source_full = Some(ready.source_full);
                            self.bg_mask_full = Some(ready.mask_full);
                            self.bg_last_info = Some(info.clone());
                            self.error_message = None;
                            self.status_message = format!("Fundo removido: {}", info);
                            self.export_toast = Some(ExportToast {
                                ok: true,
                                title: format!("Fundo removido ({})", ready.backend),
                                detail: format!("Ajuste as bordas ao vivo ou clique em Aplicar/Salvar PNG ({}×{} px).", w, h),
                                primary_path: None,
                            });
                            self.active_tab = StudioTab::Ai;
                            self.ai_sub_tab = AiSubTab::RemoveBg;
                            self.view_mode = ViewMode::SplitCompare;
                            self.rebuild_bg_preview_from_full(ctx);
                        }
                        Err(err) => {
                            self.error_message = Some(err.clone());
                            self.export_toast = Some(ExportToast {
                                ok: false,
                                title: "Falha ao remover fundo".to_string(),
                                detail: err,
                                primary_path: None,
                            });
                        }
                    }
                }
            }
        }

        while let Ok(dl) = self.bg_dl_rx.try_recv() {
            let fname = self.bg_dl_in_progress.take().unwrap_or_default();
            match dl {
                ModelDownloadMsg::Done(Ok(path)) => {
                    self.bg_models = discover_bg_models();
                    if let Some(idx) = self.bg_models.iter().position(|p| p == &path) {
                        self.selected_bg_model = idx;
                    }
                    self.status_message = format!("Modelo de recorte instalado: {}", fname);
                    self.export_toast = Some(ExportToast {
                        ok: true,
                        title: "Modelo Remover Fundo instalado".to_string(),
                        detail: format!("{} pronto para usar!", fname),
                        primary_path: None,
                    });
                }
                ModelDownloadMsg::Done(Err(err)) => {
                    self.error_message = Some(err.clone());
                    self.export_toast = Some(ExportToast {
                        ok: false,
                        title: format!("Falha ao baixar {}", fname),
                        detail: err,
                        primary_path: None,
                    });
                }
            }
        }

        while let Ok(msg) = self.batch_rx.try_recv() {
            match msg {
                BatchWorkerMsg::Progress(done, total, name) => {
                    self.batch_in_progress = Some((done, total, name));
                }
                BatchWorkerMsg::Done(toast) => {
                    self.batch_in_progress = None;
                    self.batch_cancel_flag = None;
                    if toast.ok {
                        self.error_message = None;
                        self.status_message = format!("{} — {}", toast.title, toast.detail);
                    } else {
                        self.error_message = Some(toast.detail.clone());
                    }
                    self.export_toast = Some(toast);
                }
            }
        }

        while let Ok(msg) = self.vector_rx.try_recv() {
            if msg.job_id < self.vector_latest_job_id {
                continue;
            }
            self.vector_in_progress = false;
            match msg.outcome {
                Ok(res) => {
                    let preview_arc = Arc::new(res.preview_rgba.clone());
                    self.vector_preview_tex = Some(ctx.load_texture(
                        "vector_pro_preview",
                        rgba_to_color_image(&preview_arc),
                        TextureOptions::LINEAR,
                    ));
                    self.vector_preview_rgba = Some(preview_arc);
                    self.vector_wireframe_rgba = None;
                    self.vector_wireframe_tex = None;
                    self.status_message = format!(
                        "Vetor Pro pronto ({} ms): {} • {} cores • {} nós • {:.1} KB SVG",
                        res.elapsed_ms,
                        res.plan.detected_kind,
                        res.color_count,
                        res.node_count,
                        res.svg_bytes as f64 / 1024.0
                    );
                    self.error_message = None;
                    self.vector_result = Some(res);
                    if self.vector_wireframe {
                        self.refresh_vector_wireframe(ctx);
                    }
                }
                Err(err) => {
                    self.error_message = Some(format!("Erro na vetorização Pro: {}", err));
                }
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let (open_sc, save_sc, save_proj_sc, paste_sc, copy_sc, undo_sc, redo_sc, ab_sc, first_sc, hist_sc, reset_zoom, tab0, tab1, tab2, tab3, esc_sc) =
            ctx.input(|i| {
                let cmd = i.modifiers.ctrl || i.modifiers.mac_cmd;
                (
                    cmd && i.key_pressed(egui::Key::O),
                    cmd && !i.modifiers.shift && i.key_pressed(egui::Key::S),
                    cmd && i.modifiers.shift && i.key_pressed(egui::Key::S),
                    cmd && i.key_pressed(egui::Key::V),
                    cmd && i.key_pressed(egui::Key::C),
                    cmd && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                    cmd && (i.key_pressed(egui::Key::Y)
                        || (i.modifiers.shift && i.key_pressed(egui::Key::Z))),
                    !cmd && i.key_pressed(egui::Key::B),
                    !cmd && i.key_pressed(egui::Key::F),
                    !cmd && i.key_pressed(egui::Key::H),
                    !cmd && i.key_pressed(egui::Key::R),
                    !cmd && i.key_pressed(egui::Key::Num0),
                    !cmd && i.key_pressed(egui::Key::Num1),
                    !cmd && i.key_pressed(egui::Key::Num2),
                    !cmd && i.key_pressed(egui::Key::Num3),
                    i.key_pressed(egui::Key::Escape),
                )
            });

        if open_sc {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter(
                    "Imagens e Projetos (.pss)",
                    &["png", "jpg", "jpeg", "webp", "tif", "tiff", "pss"],
                )
                .add_filter("Projetos Pixel Snapper (.pss)", &["pss"])
                .add_filter("Imagens", &["png", "jpg", "jpeg", "webp", "tif", "tiff"])
                .pick_file()
            {
                self.load_image_from_path(ctx, path);
            }
        } else if save_proj_sc && self.raw_loaded.is_some() {
            self.start_save_project(ctx);
        } else if paste_sc {
            self.paste_from_clipboard(ctx);
        } else if copy_sc && self.raw_original.is_some() {
            self.copy_result_to_clipboard();
        } else if save_sc && self.raw_original.is_some() {
            let quick = self.quick_export_dir.clone();
            let kind = match self.export_target {
                ExportTarget::AiPhoto if self.ai_raw_full.is_some() => ExportKind::AiPng,
                _ => ExportKind::Png,
            };
            self.start_export(ctx, kind, quick);
        } else if undo_sc {
            self.undo(ctx);
        } else if redo_sc {
            self.redo(ctx);
        } else if ab_sc && (self.can_undo() || self.ab_showing_before) {
            self.toggle_ab_last_change(ctx);
        } else if first_sc && self.raw_loaded_tex.is_some() {
            self.show_first_loaded = !self.show_first_loaded;
        } else if hist_sc && !self.history.is_empty() {
            self.history_window_open = !self.history_window_open;
        } else if reset_zoom {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
        } else if tab0 {
            self.active_tab = StudioTab::Pattern;
        } else if tab1 {
            self.active_tab = StudioTab::Ai;
        } else if tab2 {
            self.active_tab = StudioTab::Pixel;
        } else if tab3 {
            self.active_tab = StudioTab::Export;
        } else if esc_sc && self.crop_mode {
            self.crop_mode = false;
        } else if esc_sc && self.recolor_eyedropper {
            self.recolor_eyedropper = false;
        }
    }

    fn start_export(&mut self, ctx: &egui::Context, kind: ExportKind, quick_dir: Option<PathBuf>) {
        if self.export_in_progress.is_some() {
            return;
        }
        self.sync_recolor_full();

        let source = match kind {
            ExportKind::AiPng | ExportKind::AiTiff | ExportKind::AiJpg => {
                match self.current_ai_render_source() {
                    Some(src) => src,
                    None => {
                        self.error_message = Some("Execute o Upscale IA primeiro.".to_string());
                        return;
                    }
                }
            }
            ExportKind::DirectPng | ExportKind::DirectTiff | ExportKind::DirectJpg => {
                match self.raw_original.clone() {
                    Some(img) => RenderSource::Ready(img),
                    None => return,
                }
            }
            _ => match self.current_pixel_render_source() {
                Some(src) => src,
                None => return,
            },
        };

        let is_cmyk_tiff = self.color_space_mode == ColorSpaceMode::Cmyk
            && matches!(kind, ExportKind::Tiff | ExportKind::AiTiff | ExportKind::DirectTiff);
        let (ext, filter_name, filter_exts, suffix): (&str, &str, &[&str], &str) = match kind {
            ExportKind::Png => ("png", "PNG Image", &["png"], "_pixel"),
            ExportKind::Tiff => (
                "tif",
                if is_cmyk_tiff {
                    "TIFF CMYK (Impressão ICC)"
                } else {
                    "TIFF Image (Grande Formato)"
                },
                &["tif", "tiff"],
                if is_cmyk_tiff { "_pixel_cmyk" } else { "_pixel" },
            ),
            ExportKind::Jpg => ("jpg", "JPEG Image", &["jpg", "jpeg"], "_pixel"),
            ExportKind::Svg => ("svg", "SVG Vector", &["svg"], "_pixel"),
            ExportKind::Pdf => ("pdf", "PDF Vetorial", &["pdf"], "_pixel"),
            ExportKind::All => ("png", "PNG + SVG + PDF", &["png", "svg", "pdf"], "_pixel"),
            ExportKind::AiPng => ("png", "PNG HD (IA)", &["png"], "_ia_hd"),
            ExportKind::AiTiff => (
                "tif",
                if is_cmyk_tiff {
                    "TIFF CMYK HD (IA)"
                } else {
                    "TIFF HD (IA)"
                },
                &["tif", "tiff"],
                if is_cmyk_tiff { "_ia_hd_cmyk" } else { "_ia_hd" },
            ),
            ExportKind::AiJpg => ("jpg", "JPEG HD (IA)", &["jpg", "jpeg"], "_ia_hd"),
            ExportKind::DirectPng => ("png", "PNG Image", &["png"], "_editado"),
            ExportKind::DirectTiff => (
                "tif",
                if is_cmyk_tiff {
                    "TIFF CMYK (Impressão ICC)"
                } else {
                    "TIFF Image"
                },
                &["tif", "tiff"],
                if is_cmyk_tiff { "_editado_cmyk" } else { "_editado" },
            ),
            ExportKind::DirectJpg => ("jpg", "JPEG Image", &["jpg", "jpeg"], "_editado"),
        };

        let stem = self
            .source_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("imagem");
        let default_name = format!("{}{}.{}", stem, suffix, ext);

        let chosen_path = if let Some(dir) = quick_dir {
            dir.join(default_name)
        } else {
            let Some(path) = rfd::FileDialog::new()
                .add_filter(filter_name, filter_exts)
                .set_file_name(&default_name)
                .save_file()
            else {
                return;
            };
            if self.quick_export_dir.is_none() {
                if let Some(parent) = path.parent() {
                    self.quick_export_dir = Some(parent.to_path_buf());
                    save_studio_settings(self);
                }
            }
            path
        };

        let label = match kind {
            ExportKind::Png => "Exportando PNG...",
            ExportKind::Tiff if is_cmyk_tiff => "Exportando TIFF CMYK (ICC)...",
            ExportKind::Tiff => "Exportando TIFF...",
            ExportKind::Jpg => "Exportando JPEG...",
            ExportKind::Svg => "Gerando SVG vetorial...",
            ExportKind::Pdf => "Gerando PDF vetorial...",
            ExportKind::All => "Exportando PNG + SVG + PDF...",
            ExportKind::AiPng => "Salvando Foto IA (PNG)...",
            ExportKind::AiTiff if is_cmyk_tiff => "Salvando Foto IA (TIFF CMYK ICC)...",
            ExportKind::AiTiff => "Salvando Foto IA (TIFF)...",
            ExportKind::AiJpg => "Salvando Foto IA (JPEG)...",
            ExportKind::DirectPng => "Salvando PNG...",
            ExportKind::DirectTiff if is_cmyk_tiff => "Salvando TIFF CMYK (ICC)...",
            ExportKind::DirectTiff => "Salvando TIFF...",
            ExportKind::DirectJpg => "Salvando JPEG...",
        };
        self.export_in_progress = Some(label.to_string());
        self.export_toast = None;

        let params = self.params.clone();
        let scale = self.export_scale.max(1);
        let tile_repeat = self.export_tile_repeat.dims();
        let jpeg_quality = self.jpeg_quality;
        let color_space_mode = self.color_space_mode;
        let cmyk_options = self.cmyk_options.clone();
        let tx = self.export_tx.clone();
        let ctx_clone = ctx.clone();

        std::thread::spawn(move || {
            let toast = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let start = Instant::now();
                let mut export_cache: AiResolvedCache = None;
                let resolved_source = source.resolve(&mut export_cache);
                execute_export(
                    &resolved_source,
                    &params,
                    scale,
                    tile_repeat,
                    jpeg_quality,
                    color_space_mode,
                    &cmyk_options,
                    kind,
                    chosen_path,
                    start,
                )
            }))
            .unwrap_or_else(|_| ExportToast {
                ok: false,
                title: "Falha na exportação".to_string(),
                detail: "Erro inesperado ao gerar arquivo (thread recuperada).".to_string(),
                primary_path: None,
            });
            let _ = tx.send(toast);
            ctx_clone.request_repaint();
        });
    }

    fn apply_print_target_px(&mut self, target_max_px: u32) {
        if let Some((gw, gh)) = self.latest_grid_dims {
            let max_grid = gw.max(gh).max(1);
            let scale = ((target_max_px as f32) / (max_grid as f32))
                .round()
                .max(1.0) as u32;
            self.export_scale = scale;
        }
    }
}

impl eframe::App for StudioApp {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        save_studio_settings(self);
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_results(ctx);
        self.handle_shortcuts(ctx);

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if let Some(first_path) = dropped.into_iter().next() {
            self.load_image_from_path(ctx, first_path);
        }

        // Top bar: compact Document & History actions (single row)
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.add_space(ui_theme::SPACE_XS);
            ui.horizontal_wrapped(|ui| {
                ui.heading("Pixel Snapper Studio");
                ui.separator();

                if ui
                    .button("Abrir...")
                    .on_hover_text("Abrir imagem ou projeto (Ctrl+O) — PNG, JPEG, WebP, TIFF ou Projeto .pss")
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter(
                            "Imagens e Projetos (.pss)",
                            &["png", "jpg", "jpeg", "webp", "tif", "tiff", "pss"],
                        )
                        .add_filter("Projetos Pixel Snapper (.pss)", &["pss"])
                        .add_filter("Imagens", &["png", "jpg", "jpeg", "webp", "tif", "tiff"])
                        .pick_file()
                    {
                        self.load_image_from_path(ctx, path);
                    }
                }
                let has_img = self.raw_loaded.is_some();
                if ui
                    .add_enabled(
                        has_img && self.export_in_progress.is_none(),
                        egui::Button::new("Salvar Projeto"),
                    )
                    .on_hover_text("Salvar projeto completo (.pss) com etapas do histórico, versões de IA e ajustes (Ctrl+Shift+S)")
                    .clicked()
                {
                    self.start_save_project(ctx);
                }
                if ui
                    .button("Colar")
                    .on_hover_text("Colar imagem da área de transferência (Ctrl+V)")
                    .clicked()
                {
                    self.paste_from_clipboard(ctx);
                }

                if ui
                    .add_enabled(has_img, egui::Button::new("Copiar"))
                    .on_hover_text("Copiar resultado atual para a área de transferência (Ctrl+C)")
                    .clicked()
                {
                    self.copy_result_to_clipboard();
                }
                ui.separator();
                if ui
                    .add_enabled(self.can_undo(), egui::Button::new("↶"))
                    .on_hover_text("Desfazer (Ctrl+Z)")
                    .clicked()
                {
                    self.undo(ctx);
                }
                if ui
                    .add_enabled(self.can_redo(), egui::Button::new("↷"))
                    .on_hover_text("Refazer (Ctrl+Y)")
                    .clicked()
                {
                    self.redo(ctx);
                }
                let can_ab = self.can_undo() || self.ab_showing_before;
                let ab_btn = if self.ab_showing_before {
                    egui::Button::new(
                        egui::RichText::new("A/B: ANTES")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(ui_theme::ACCENT_AMBER)
                } else {
                    egui::Button::new("A/B Última")
                };
                if ui
                    .add_enabled(can_ab, ab_btn)
                    .on_hover_text("Alterna entre antes/depois da última mudança (Atalho: tecla B)")
                    .clicked()
                {
                    self.toggle_ab_last_change(ctx);
                }
                let first_btn = if self.show_first_loaded {
                    egui::Button::new(
                        egui::RichText::new("1ª Foto (ON)")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(ui_theme::ACCENT_BLUE)
                } else {
                    egui::Button::new("1ª Foto")
                };
                if ui
                    .add_enabled(has_img, first_btn)
                    .on_hover_text("Mostra/oculta a imagem original sem edições para comparar o ganho total (Tecla F)")
                    .clicked()
                {
                    self.show_first_loaded = !self.show_first_loaded;
                }
                let hist_label = format!("Histórico ({})", self.history.len());
                let hist_btn = if self.history_window_open {
                    egui::Button::new(egui::RichText::new(&hist_label).color(Color32::WHITE))
                        .fill(ui_theme::ACCENT_PURPLE)
                } else {
                    egui::Button::new(&hist_label)
                };
                if ui
                    .add_enabled(!self.history.is_empty(), hist_btn)
                    .on_hover_text("Abre o histórico não destrutivo de edições e versões de IA (Tecla H)")
                    .clicked()
                {
                    self.history_window_open = !self.history_window_open;
                }
                ui.separator();
                if ui
                    .add_enabled(has_img && !self.ai_in_progress, egui::Button::new("↻ 90°"))
                    .on_hover_text("Girar imagem 90° no sentido horário")
                    .clicked()
                {
                    self.transform_rot90 = (self.transform_rot90 + 1) % 4;
                    self.crop_norm = None;
                    self.crop_draft = [0.0, 0.0, 1.0, 1.0];
                    self.rebuild_prepared_source(ctx, true);
                    self.record_history_step(Some("Girar 90°".to_string()));
                }
                let crop_btn = egui::Button::new(if self.crop_mode {
                    "✂ Recortando..."
                } else {
                    "✂ Recortar"
                });
                if ui
                    .add_enabled(has_img && !self.ai_in_progress, crop_btn)
                    .on_hover_text("Recortar área antes da IA ou Pixel Art")
                    .clicked()
                {
                    self.crop_mode = !self.crop_mode;
                    if self.crop_mode {
                        self.show_first_loaded = false;
                        self.crop_draft = self.crop_norm.unwrap_or([0.0, 0.0, 1.0, 1.0]);
                    }
                }
            });
            ui.add_space(ui_theme::SPACE_XS);
        });

        // Bottom status bar
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if self.in_flight_job.is_some()
                    || self.export_in_progress.is_some()
                    || self.ai_in_progress
                    || self.bg_in_progress
                    || self.vector_in_progress
                    || self.model_dl_in_progress.is_some()
                    || self.bg_dl_in_progress.is_some()
                    || self.batch_in_progress.is_some()
                {
                    ui.spinner();
                }
                if self.ai_in_progress {
                    let (done, total) = self.ai_progress;
                    ui.colored_label(
                        ui_theme::accent_link(ui),
                        format!("IA Super-Resolução: bloco {}/{}", done, total),
                    );
                } else if self.bg_in_progress {
                    ui.colored_label(
                        ui_theme::status_ok(ui),
                        "Removendo fundo com IA (GPU/CPU)...",
                    );
                } else if self.vector_in_progress {
                    ui.colored_label(
                        ui_theme::accent_link(ui),
                        "Vetorizando contornos Pro...",
                    );
                } else if let Some((done, total, fname)) = &self.batch_in_progress {
                    ui.colored_label(
                        ui_theme::status_ok(ui),
                        format!("Lote {}/{}: {}", done, total, fname),
                    );
                } else if let Some(dl_name) = self.model_dl_in_progress.as_ref().or(self.bg_dl_in_progress.as_ref()) {
                    ui.colored_label(
                        ui_theme::accent_link(ui),
                        format!("Baixando modelo {}...", dl_name),
                    );
                } else if let Some(msg) = &self.export_in_progress {
                    ui.colored_label(ui_theme::status_warn(ui), msg);
                } else if let Some(err) = &self.error_message {
                    ui.colored_label(ui_theme::status_err(ui), err);
                } else {
                    ui.label(&self.status_message);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mut parts: Vec<String> = Vec::new();
                    if let Some((ow, oh)) = self.raw_original.as_ref().map(|i| i.dimensions()) {
                        parts.push(format!("Orig: {}×{} px", ow, oh));
                    }
                    if let Some((aw, ah)) = self.ai_raw_full.as_ref().map(|i| i.dimensions()) {
                        parts.push(format!("IA: {}×{} px", aw, ah));
                    }
                    if let Some((gw, gh)) = self.latest_grid_dims {
                        let nodes_part = if let Some(nodes) = self.latest_vector_nodes {
                            format!(" • {} nós", nodes)
                        } else {
                            String::new()
                        };
                        parts.push(format!(
                            "Grade: {}×{} px ({}c{}) • Saída {}x: {}×{} px • {} ms",
                            gw,
                            gh,
                            self.latest_palette.len(),
                            nodes_part,
                            self.export_scale,
                            gw * self.export_scale,
                            gh * self.export_scale,
                            self.last_render_ms
                        ));
                    }
                    if !parts.is_empty() {
                        ui.label(parts.join("  |  "));
                    }
                });
            });
        });

        // Left 6-section panel
        egui::SidePanel::left("controls_panel")
            .resizable(true)
            .default_width(405.0)
            .min_width(355.0)
            .show(ctx, |ui| {
                ui.add_space(ui_theme::SPACE_SM);
                // 6-section tab bar
                ui.columns(6, |cols| {
                    let tab_btn = |ui: &mut egui::Ui,
                                   active: bool,
                                   label: &str,
                                   accent: Color32,
                                   tooltip: &str|
                     -> bool {
                        let fill = if active {
                            accent
                        } else {
                            ui_theme::tab_inactive_bg(ui)
                        };
                        let text_color = if active {
                            Color32::WHITE
                        } else {
                            ui_theme::tab_inactive_text(ui)
                        };
                        ui.add_sized(
                            [ui.available_width(), 32.0],
                            egui::Button::new(egui::RichText::new(label).strong().small().color(text_color))
                                .fill(fill)
                                .rounding(ui_theme::RADIUS_MD),
                        )
                        .on_hover_text(tooltip)
                        .clicked()
                    };

                    let pat_label = if self.pattern_enabled && self.pattern.axis != PatternAxis::Off {
                        "Pattern*"
                    } else {
                        "Pattern"
                    };
                    if tab_btn(
                        &mut cols[0],
                        self.active_tab == StudioTab::Pattern,
                        pat_label,
                        ui_theme::ACCENT_TEAL,
                        "Criar padrão contínuo (seamless) para estamparia e texturas",
                    ) {
                        self.recolor_eyedropper = false;
                        self.active_tab = StudioTab::Pattern;
                    }
                    let rec_label = if self.recolor.has_active_changes() {
                        "Cores*"
                    } else {
                        "Cores"
                    };
                    if tab_btn(
                        &mut cols[1],
                        self.active_tab == StudioTab::Recolor,
                        rec_label,
                        ui_theme::ACCENT_AMBER,
                        "Recolorir grupos de cores com proteção de fundo e paletas Sanzo Wada",
                    ) {
                        self.active_tab = StudioTab::Recolor;
                    }
                    if tab_btn(
                        &mut cols[2],
                        self.active_tab == StudioTab::Ai,
                        "IA (HD)",
                        ui_theme::ACCENT_BLUE,
                        "Super-resolução IA (ONNX) e remoção de fundo com ajuste de bordas",
                    ) {
                        self.recolor_eyedropper = false;
                        self.sync_recolor_full();
                        self.active_tab = StudioTab::Ai;
                    }
                    if tab_btn(
                        &mut cols[3],
                        self.active_tab == StudioTab::Pixel,
                        "Pixel",
                        ui_theme::ACCENT_PURPLE,
                        "Pixel art, snap de grade, dithering e edição de paleta",
                    ) {
                        self.recolor_eyedropper = false;
                        self.sync_recolor_full();
                        self.active_tab = StudioTab::Pixel;
                    }
                    if tab_btn(
                        &mut cols[4],
                        self.active_tab == StudioTab::Vector,
                        "Vetor",
                        ui_theme::ACCENT_VECTOR,
                        "Vetorização Pro em curvas Bézier (SVG / PDF)",
                    ) {
                        self.recolor_eyedropper = false;
                        self.sync_recolor_full();
                        self.active_tab = StudioTab::Vector;
                        if self.raw_original.is_some()
                            && self.vector_result.is_none()
                            && !self.vector_in_progress
                        {
                            self.trigger_vectorize_pro(ctx);
                        }
                    }
                    if tab_btn(
                        &mut cols[5],
                        self.active_tab == StudioTab::Export,
                        "Export",
                        ui_theme::ACCENT_GREEN,
                        "Exportar PNG, JPG, SVG, PDF, TIFF CMYK (ICC) e Lote",
                    ) {
                        self.recolor_eyedropper = false;
                        self.sync_recolor_full();
                        self.active_tab = StudioTab::Export;
                    }
                });
                ui.separator();

                egui::TopBottomPanel::bottom("controls_quick_export_footer")
                    .frame(egui::Frame::none())
                    .show_inside(ui, |ui| {
                        self.render_quick_export_footer(ui, ctx);
                    });

                egui::CentralPanel::default()
                    .frame(egui::Frame::none())
                    .show_inside(ui, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            match self.active_tab {
                                StudioTab::Pattern => self.render_pattern_tab(ui, ctx),
                                StudioTab::Recolor => self.render_recolor_tab(ui, ctx),
                                StudioTab::Ai => self.render_ai_tab(ui, ctx),
                                StudioTab::Pixel => self.render_pixel_tab(ui, ctx),
                                StudioTab::Vector => self.render_vector_tab(ui, ctx),
                                StudioTab::Export => self.render_export_tab(ui, ctx),
                            }
                        });
                    });
            });

        // Main preview area
        egui::CentralPanel::default().show(ctx, |ui| {
            if self.raw_original_tex.is_none() {
                ui.centered_and_justified(|ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(60.0);
                        ui.heading("Arraste uma imagem (PNG, JPG, WebP, TIFF) ou Projeto (.pss) para cá");
                        ui.add_space(ui_theme::SPACE_MD);
                        ui.label(
                            egui::RichText::new("ou clique em \"Abrir...\" (Ctrl+O) • Ctrl+V para colar")
                                .color(ui_theme::text_muted(ui)),
                        );
                    });
                });
                return;
            }

            if !self.crop_mode {
                let mut vp_style_changed = false;
                ui_theme::sub_bar_frame(ui).show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if matches!(self.active_tab, StudioTab::Pixel | StudioTab::Export) {
                            ui.label("Estilo:");
                            vp_style_changed |= ui
                                .selectable_value(
                                    &mut self.params.output_style,
                                    SvgStyle::Orthogonal,
                                    "Pixel Quadrado",
                                )
                                .on_hover_text("Mantém pixels nítidos (sem limite 16K em TIFF/PNG)")
                                .changed();
                            vp_style_changed |= ui
                                .selectable_value(
                                    &mut self.params.output_style,
                                    SvgStyle::SmoothCurves,
                                    "Curvas Suaves HD",
                                )
                                .on_hover_text("Vetoriza contornos curvos em alta definição")
                                .changed();

                            ui.separator();
                        }
                        ui.label("Visão:");
                        ui.selectable_value(&mut self.view_mode, ViewMode::SplitCompare, "Comparar");
                        ui.selectable_value(&mut self.view_mode, ViewMode::SideBySide, "Lado a Lado");
                        ui.selectable_value(&mut self.view_mode, ViewMode::ResultOnly, "Resultado");
                        ui.selectable_value(&mut self.view_mode, ViewMode::OriginalOnly, "Original");

                        ui.separator();
                        let proof_btn = if self.soft_proof_enabled {
                            egui::Button::new(egui::RichText::new("Prova CMYK (ON)").color(Color32::WHITE))
                                .fill(ui_theme::ACCENT_PROOF)
                        } else {
                            egui::Button::new("Prova CMYK")
                        };
                        if ui
                            .add(proof_btn)
                            .on_hover_text("Soft-Proof ICC: simula na tela as cores impressas no perfil CMYK selecionado")
                            .clicked()
                        {
                            self.soft_proof_enabled = !self.soft_proof_enabled;
                        }
                        if self.soft_proof_enabled {
                            let gamut_btn = if self.soft_proof_gamut_warning {
                                egui::Button::new(egui::RichText::new("Fora de Gama (ON)").color(Color32::WHITE))
                                    .fill(ui_theme::ACCENT_GAMUT)
                            } else {
                                egui::Button::new("Fora de Gama")
                            };
                            if ui
                                .add(gamut_btn)
                                .on_hover_text("Destaca em magenta pixels RGB que ultrapassam o limite físico da tinta CMYK")
                                .clicked()
                            {
                                self.soft_proof_gamut_warning = !self.soft_proof_gamut_warning;
                            }
                            let active_slot = if self.active_tab == StudioTab::Pattern {
                                "pattern_tile"
                            } else {
                                "cmp_right"
                            };
                            if let Some(slot) = self.soft_proof_slots.get(active_slot) {
                                if slot.oog_pct < 0.05 {
                                    ui.colored_label(
                                        ui_theme::status_ok(ui),
                                        egui::RichText::new("100% na gama").small(),
                                    );
                                } else {
                                    ui.colored_label(
                                        ui_theme::status_warn(ui),
                                        egui::RichText::new(format!("Fora da gama: {:.1}%", slot.oog_pct)).small(),
                                    );
                                }
                            }
                        }

                        ui.separator();
                        let hd_btn = if self.preview_full_res {
                            egui::Button::new(egui::RichText::new("HD 1:1 (ON)").color(Color32::WHITE))
                                .fill(ui_theme::ACCENT_TEAL)
                        } else {
                            egui::Button::new("Preview Rápido")
                        };
                        if ui
                            .add(hd_btn)
                            .on_hover_text(if self.preview_full_res {
                                "Visualizador em Qualidade Real (até 4096 px, filtro CatmullRom). Clique para voltar ao Preview Rápido (1024 px)."
                            } else {
                                "Visualizador reduzido (1024 px) para máxima velocidade. Clique para ativar Qualidade Real (até 4096 px)."
                            })
                            .clicked()
                        {
                            self.preview_full_res = !self.preview_full_res;
                            self.rebuild_preview_textures(ctx);
                            save_studio_settings(self);
                        }

                        ui.separator();
                        ui.add(
                            egui::Slider::new(&mut self.zoom, 0.5..=16.0)
                                .logarithmic(true)
                                .text("Zoom"),
                        );
                        if ui.small_button("Resetar").on_hover_text("Resetar zoom e posição (Tecla R)").clicked() {
                            self.zoom = 1.0;
                            self.pan = Vec2::ZERO;
                        }
                    });
                });
                if vp_style_changed {
                    self.record_history_step(None);
                    self.schedule_render();
                }

                if self.show_first_loaded {
                    ui.add_space(ui_theme::SPACE_XS);
                    egui::Frame::none()
                        .fill(ui_theme::ACCENT_BLUE)
                        .rounding(ui_theme::RADIUS_SM)
                        .inner_margin(egui::Margin::symmetric(ui_theme::SPACE_MD, ui_theme::SPACE_XS))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.colored_label(
                                    Color32::WHITE,
                                    egui::RichText::new("1ª IMAGEM CARREGADA (ORIGINAL DO ARQUIVO)").strong(),
                                );
                                if ui.small_button("Voltar (F)").clicked() {
                                    self.show_first_loaded = false;
                                }
                            });
                        });
                } else if self.ab_showing_before {
                    ui.add_space(ui_theme::SPACE_XS);
                    egui::Frame::none()
                        .fill(ui_theme::ACCENT_AMBER)
                        .rounding(ui_theme::RADIUS_SM)
                        .inner_margin(egui::Margin::symmetric(ui_theme::SPACE_MD, ui_theme::SPACE_XS))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.colored_label(
                                    Color32::WHITE,
                                    egui::RichText::new("MODO A/B: MOSTRANDO ANTES DA ÚLTIMA MUDANÇA").strong(),
                                );
                                if ui.small_button("Voltar (B)").clicked() {
                                    self.toggle_ab_last_change(ctx);
                                }
                            });
                        });
                } else if self.soft_proof_enabled {
                    if let Some(err) = self.soft_proof_error.clone() {
                        ui.add_space(ui_theme::SPACE_XS);
                        ui_theme::err_banner_frame(ui).show(ui, |ui| {
                            ui.colored_label(ui_theme::status_err(ui), err);
                        });
                    }
                }
                ui.add_space(ui_theme::SPACE_XS);
            }

            let available = ui.available_size();

            if self.crop_mode {
                let mut apply_crop = false;
                let mut cancel_crop = false;
                let mut reset_crop = false;
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("✂ Modo Recorte:").strong());
                    for aspect in [
                        CropAspect::Free,
                        CropAspect::Square1x1,
                        CropAspect::Portrait3x4,
                        CropAspect::Landscape4x3,
                        CropAspect::Wide16x9,
                    ] {
                        ui.selectable_value(&mut self.crop_aspect, aspect, aspect.label());
                    }
                    ui.separator();
                    if ui
                        .add(
                            egui::Button::new(egui::RichText::new("✔ Aplicar Recorte").color(Color32::WHITE))
                                .fill(Color32::from_rgb(42, 135, 85)),
                        )
                        .clicked()
                    {
                        apply_crop = true;
                    }
                    if ui.button("Limpar Recorte").clicked() {
                        reset_crop = true;
                    }
                    if ui.button("Cancelar").clicked() {
                        cancel_crop = true;
                    }
                });
                ui.separator();
                let crop_size = Vec2::new(available.x, (ui.available_height() - 6.0).max(120.0));
                draw_crop_canvas(
                    ui,
                    self.crop_uncropped_tex.as_ref().or(self.raw_original_tex.as_ref()),
                    crop_size,
                    self.crop_aspect,
                    &mut self.crop_draft,
                    &mut self.crop_drag_start,
                );
                if apply_crop {
                    self.crop_norm = Some(self.crop_draft);
                    self.crop_mode = false;
                    self.rebuild_prepared_source(ctx, true);
                    self.record_history_step(Some("Recorte aplicado".to_string()));
                } else if reset_crop {
                    self.crop_norm = None;
                    self.crop_draft = [0.0, 0.0, 1.0, 1.0];
                    self.crop_mode = false;
                    self.rebuild_prepared_source(ctx, true);
                    self.record_history_step(Some("Recorte limpo".to_string()));
                } else if cancel_crop {
                    self.crop_mode = false;
                }
                self.render_history_window(ctx);
                return;
            }

            if self.active_tab == StudioTab::Recolor && self.recolor_eyedropper {
                egui::Frame::none()
                    .fill(ui_theme::ACCENT_AMBER)
                    .rounding(ui_theme::RADIUS_SM)
                    .inner_margin(egui::Margin::symmetric(ui_theme::SPACE_MD, ui_theme::SPACE_XS))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.colored_label(
                                Color32::WHITE,
                                egui::RichText::new("CONTA-GOTAS ATIVO — Clique em qualquer cor da imagem original para adicioná-la aos grupos de troca")
                                    .strong(),
                            );
                            if ui.small_button("Cancelar (Esc)").clicked() {
                                self.recolor_eyedropper = false;
                            }
                        });
                    });
                ui.add_space(ui_theme::SPACE_XS);
                let pane_size = ui.available_size();
                if let (Some(tex), Some(base_img)) = (&self.recolor_base_tex, &self.recolor_base_preview) {
                    let (rect, response) = ui.allocate_exact_size(pane_size, egui::Sense::click());
                    let img_rect = fitted_image_rect(rect, tex.size_vec2(), self.zoom, self.pan);
                    let painter = ui.painter().with_clip_rect(rect);
                    let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                    painter.image(tex.id(), img_rect, uv, Color32::WHITE);
                    if response.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                    }
                    if response.clicked() {
                        if let Some(pos) = response.interact_pointer_pos() {
                            if img_rect.contains(pos) {
                                let nx = ((pos.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 0.9999);
                                let ny = ((pos.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 0.9999);
                                let (bw, bh) = base_img.dimensions();
                                let px = (nx * bw as f32) as u32;
                                let py = (ny * bh as f32) as u32;
                                let p = base_img.get_pixel(px.min(bw.saturating_sub(1)), py.min(bh.saturating_sub(1)));
                                let rgb = [p[0], p[1], p[2]];
                                self.recolor.groups.insert(
                                    0,
                                    RecolorGroup {
                                        src: rgb,
                                        dst: rgb,
                                        locked: false,
                                        area_pct: 0.0,
                                        manual: true,
                                    },
                                );
                                self.recolor_eyedropper = false;
                                self.status_message = format!(
                                    "Cor adicionada pelo conta-gotas: #{:02x}{:02x}{:02x}",
                                    rgb[0], rgb[1], rgb[2]
                                );
                            }
                        }
                    }
                }
                self.render_history_window(ctx);
                return;
            }

            // Pick left/right textures contextually based on the active section!
            let orig_dims = self.raw_original.as_ref().map(|i| i.dimensions());
            let ai_dims = self.ai_raw_full.as_ref().map(|i| i.dimensions());
            let src_dims = self.pixel_source_dims();
            let fmt_dims = |d: Option<(u32, u32)>| -> String {
                d.map(|(w, h)| format!(" ({}×{} px)", w, h))
                    .unwrap_or_default()
            };
            let ab_cache = if self.ab_showing_before {
                self.ab_prev_committed
                    .as_ref()
                    .filter(|_| self.ab_after_snapshot.is_none())
                    .cloned()
            } else {
                None
            };
            let ab_cache = ab_cache.as_ref();
            let space_peek_before = !ctx.wants_keyboard_input()
                && ctx.input(|i| i.key_down(egui::Key::Space));
            if self.show_first_loaded {
                let _ = draw_interactive_pane(
                    ui,
                    self.raw_loaded_tex.as_ref(),
                    available,
                    &mut self.zoom,
                    &mut self.pan,
                );
            } else if self.active_tab == StudioTab::Pattern && !space_peek_before {
                let mut proof_oog: Option<f32> = None;
                if self.soft_proof_enabled {
                    let tile_src = ab_cache
                        .and_then(|c| c.pattern_tile_rgba.clone())
                        .or_else(|| self.pattern_tile_preview.clone())
                        .or_else(|| self.raw_original_preview.clone());
                    let mosaic_src = ab_cache
                        .and_then(|c| c.pattern_mosaic_rgba.clone())
                        .or_else(|| self.pattern_mosaic_preview.clone())
                        .or_else(|| tile_src.clone());
                    proof_oog = self.prepare_proof_slot(
                        ctx,
                        "pattern_tile",
                        tile_src.as_ref(),
                        TextureOptions::LINEAR,
                    );
                    let _ = self.prepare_proof_slot(
                        ctx,
                        "pattern_mosaic",
                        mosaic_src.as_ref(),
                        TextureOptions::LINEAR,
                    );
                }
                let raw_tile_tex = ab_cache
                    .and_then(|c| c.pattern_tile_tex.as_ref())
                    .or(self.pattern_tile_tex.as_ref())
                    .or(self.raw_original_tex.as_ref());
                let raw_mosaic_tex = ab_cache
                    .and_then(|c| c.pattern_mosaic_tex.as_ref())
                    .or(self.pattern_mosaic_tex.as_ref())
                    .or(raw_tile_tex);
                let tile_tex = if self.soft_proof_enabled {
                    self.soft_proof_slots
                        .get("pattern_tile")
                        .map(|s| &s.tex)
                        .or(raw_tile_tex)
                } else {
                    raw_tile_tex
                };
                let mosaic_tex = if self.soft_proof_enabled {
                    self.soft_proof_slots
                        .get("pattern_mosaic")
                        .map(|s| &s.tex)
                        .or(raw_mosaic_tex)
                } else {
                    raw_mosaic_tex
                };
                let (m_cols, m_rows) = self.pattern_mosaic_grid.resolve(self.pattern.axis);
                let tile_dims_str = fmt_dims(
                    ab_cache
                        .and_then(|c| c.pattern_dims)
                        .or_else(|| self.pattern_estimated_tile_dims()),
                );
                let axis_tag = match self.pattern.axis {
                    PatternAxis::Off => "Normal",
                    PatternAxis::Horizontal => "Horizontal",
                    PatternAxis::Vertical => "Vertical",
                    PatternAxis::Both => "H + V",
                };
                let ab_suffix = if self.ab_showing_before { " [ANTES]" } else { "" };
                let proof_suffix = if self.soft_proof_enabled {
                    match proof_oog {
                        Some(p) if p >= 0.05 => format!(" [PROVA CMYK • Fora {:.1}%]", p),
                        _ => " [PROVA CMYK]".to_string(),
                    }
                } else {
                    String::new()
                };
                let tile_title = format!(
                    "Tile Pattern • {}{}{}{}",
                    axis_tag, tile_dims_str, ab_suffix, proof_suffix
                );
                let mosaic_title = format!(
                    "Mosaico Repetido ({}×{}) ao vivo{}{}",
                    m_cols, m_rows, ab_suffix, proof_suffix
                );

                match self.pattern_preview_mode {
                    PatternPreviewMode::SplitTileAndMosaic => {
                        let half_w = (available.x - 16.0).max(100.0) * 0.5;
                        let pane_h = (available.y - 26.0).max(100.0);
                        ui.columns(2, |cols| {
                            cols[0].vertical_centered(|ui| {
                                ui.label(egui::RichText::new(&tile_title).strong());
                            });
                            if let Some((clip_r, img_r)) = draw_interactive_pane(
                                &mut cols[0],
                                tile_tex,
                                Vec2::new(half_w, pane_h),
                                &mut self.zoom,
                                &mut self.pan,
                            ) {
                                if self.pattern_show_quadrant_guides {
                                    draw_quadrant_guides_overlay(&cols[0], clip_r, img_r, &self.pattern);
                                }
                            }

                            cols[1].vertical_centered(|ui| {
                                ui.label(egui::RichText::new(&mosaic_title).strong());
                            });
                            if let Some((clip_r, img_r)) = draw_interactive_pane(
                                &mut cols[1],
                                mosaic_tex,
                                Vec2::new(half_w, pane_h),
                                &mut self.zoom,
                                &mut self.pan,
                            ) {
                                if self.pattern_show_mosaic_grid {
                                    draw_mosaic_grid_overlay(&cols[1], clip_r, img_r, m_cols, m_rows);
                                }
                            }
                        });
                    }
                    PatternPreviewMode::MosaicOnly => {
                        ui.vertical_centered(|ui| {
                            ui.label(egui::RichText::new(&mosaic_title).strong());
                        });
                        let pane_h = (available.y - 26.0).max(100.0);
                        if let Some((clip_r, img_r)) = draw_interactive_pane(
                            ui,
                            mosaic_tex,
                            Vec2::new(available.x, pane_h),
                            &mut self.zoom,
                            &mut self.pan,
                        ) {
                            if self.pattern_show_mosaic_grid {
                                draw_mosaic_grid_overlay(ui, clip_r, img_r, m_cols, m_rows);
                            }
                        }
                    }
                    PatternPreviewMode::TileOnly => {
                        ui.vertical_centered(|ui| {
                            ui.label(egui::RichText::new(&tile_title).strong());
                        });
                        let pane_h = (available.y - 26.0).max(100.0);
                        if let Some((clip_r, img_r)) = draw_interactive_pane(
                            ui,
                            tile_tex,
                            Vec2::new(available.x, pane_h),
                            &mut self.zoom,
                            &mut self.pan,
                        ) {
                            if self.pattern_show_quadrant_guides {
                                draw_quadrant_guides_overlay(ui, clip_r, img_r, &self.pattern);
                            }
                        }
                    }
                }
            } else {
                let mut proof_oog: Option<f32> = None;
                let right_tex_opts = if matches!(self.active_tab, StudioTab::Pixel | StudioTab::Export)
                    && self.params.output_style == SvgStyle::Orthogonal
                {
                    TextureOptions::NEAREST
                } else {
                    TextureOptions::LINEAR
                };
                if self.soft_proof_enabled && !space_peek_before {
                    let (left_src, right_src) = match self.active_tab {
                        StudioTab::Recolor => {
                            let l = self.recolor_base_preview.clone().or_else(|| self.raw_original_preview.clone());
                            let r = self.raw_original_preview.clone().or_else(|| l.clone());
                            (l, r)
                        }
                        StudioTab::Pattern | StudioTab::Ai => {
                            let l = ab_cache
                                .and_then(|c| c.raw_rgba.clone())
                                .or_else(|| self.raw_original_preview.clone());
                            let r = if let Some(c) = ab_cache {
                                c.ai_rgba.clone()
                            } else {
                                self.ai_blended_rgba.clone()
                            }
                            .or_else(|| l.clone());
                            (l, r)
                        }
                        StudioTab::Pixel | StudioTab::Export => {
                            let l = self
                                .pixel_source_rgba
                                .clone()
                                .or_else(|| self.raw_original_preview.clone());
                            let r = ab_cache
                                .and_then(|c| c.result_rgba.clone())
                                .or_else(|| self.result_preview_rgba.clone());
                            (l, r)
                        }
                        StudioTab::Vector => {
                            let l = if self.vector_use_ai_source && self.ai_blended_rgba.is_some() {
                                self.ai_blended_rgba.clone()
                            } else {
                                self.raw_original_preview.clone()
                            };
                            let r = if self.vector_wireframe {
                                self.vector_wireframe_rgba
                                    .clone()
                                    .or_else(|| self.vector_preview_rgba.clone())
                            } else {
                                self.vector_preview_rgba.clone()
                            };
                            (l, r)
                        }
                    };
                    let _ = self.prepare_proof_slot(
                        ctx,
                        "cmp_left",
                        left_src.as_ref(),
                        TextureOptions::LINEAR,
                    );
                    proof_oog = self.prepare_proof_slot(
                        ctx,
                        "cmp_right",
                        right_src.as_ref(),
                        right_tex_opts,
                    );
                }

                let (raw_left_tex, raw_right_tex, left_label_base, right_label_base) =
                    match self.active_tab {
                    StudioTab::Recolor => {
                        let before_tex = self.recolor_base_tex.as_ref().or(self.raw_original_tex.as_ref());
                        let after_tex = self.raw_original_tex.as_ref().or(before_tex);
                        let right_text = if self.recolor.has_active_changes() {
                            format!("Recolorida (HD){}", fmt_dims(orig_dims))
                        } else {
                            format!("Sem alteração{}", fmt_dims(orig_dims))
                        };
                        (
                            before_tex,
                            after_tex,
                            format!("Original{}", fmt_dims(orig_dims)),
                            right_text,
                        )
                    }
                    StudioTab::Pattern | StudioTab::Ai => {
                        if self.active_tab == StudioTab::Ai && self.ai_sub_tab == AiSubTab::RemoveBg {
                            let base_tex = self
                                .ai_blended_tex
                                .as_ref()
                                .or(self.raw_original_tex.as_ref());
                            let base_dims = if self.ai_blended_tex.is_some() {
                                ai_dims.or(orig_dims)
                            } else {
                                orig_dims
                            };
                            let right_tex = self.bg_preview_tex.as_ref();
                            let right_text = if self.bg_in_progress {
                                "Removendo fundo (IA)...".to_string()
                            } else if right_tex.is_some() {
                                format!("Sem Fundo (Ao Vivo){}", fmt_dims(base_dims))
                            } else {
                                "Clique em 'Remover Fundo (IA)'...".to_string()
                            };
                            (
                                base_tex,
                                right_tex.or(base_tex),
                                format!("Original{}", fmt_dims(base_dims)),
                                right_text,
                            )
                        } else {
                            let base_tex = ab_cache
                                .and_then(|c| c.raw_tex.as_ref())
                                .or(self.raw_original_tex.as_ref());
                            let base_dims = ab_cache.and_then(|c| c.raw_dims).or(orig_dims);
                            let after = if let Some(c) = ab_cache {
                                c.ai_tex.as_ref()
                            } else {
                                self.ai_blended_tex.as_ref()
                            };
                            let shown_ai_dims = ab_cache.and_then(|c| c.ai_dims).or(ai_dims);
                            let shown_ai_scale = ab_cache
                                .map(|c| c.ai_scale_factor)
                                .unwrap_or(self.ai_scale_factor);
                            let right_text = if after.is_some() {
                                format!(
                                    "IA {}x{}",
                                    shown_ai_scale,
                                    fmt_dims(shown_ai_dims)
                                )
                            } else {
                                "Aguardando IA...".to_string()
                            };
                            (
                                base_tex,
                                after.or(base_tex),
                                format!("Original{}", fmt_dims(base_dims)),
                                right_text,
                            )
                        }
                    }
                    StudioTab::Vector => {
                        let use_ai = self.vector_use_ai_source && self.ai_blended_tex.is_some();
                        let left_tex = if use_ai {
                            self.ai_blended_tex.as_ref().or(self.raw_original_tex.as_ref())
                        } else {
                            self.raw_original_tex.as_ref()
                        };
                        let left_label = if use_ai {
                            format!("Original IA{}", fmt_dims(ai_dims))
                        } else {
                            format!("Original{}", fmt_dims(orig_dims))
                        };
                        let right_tex = if self.vector_wireframe {
                            self.vector_wireframe_tex
                                .as_ref()
                                .or(self.vector_preview_tex.as_ref())
                        } else {
                            self.vector_preview_tex.as_ref()
                        };
                        let right_label = if self.vector_in_progress {
                            "Vetorizando (Melhor Caminho)...".to_string()
                        } else if let Some(res) = &self.vector_result {
                            let mode_tag = if self.vector_wireframe {
                                "Contornos / Nós"
                            } else {
                                "Vetor Pro (Cúbico)"
                            };
                            format!(
                                "{} • {} cores • {} nós • {:.1} KB",
                                mode_tag,
                                res.color_count,
                                res.node_count,
                                res.svg_bytes as f64 / 1024.0
                            )
                        } else {
                            "Aguardando vetorização...".to_string()
                        };
                        (left_tex, right_tex.or(left_tex), left_label, right_label)
                    }
                    StudioTab::Pixel | StudioTab::Export => {
                        let input_tex = self.pixel_source_tex.as_ref().or(self.raw_original_tex.as_ref());
                        let in_label = if self.use_ai_for_pixel && ai_dims.is_some() {
                            format!("Entrada IA{}", fmt_dims(src_dims))
                        } else {
                            format!("Entrada Original{}", fmt_dims(src_dims))
                        };
                        let out_base = match self.params.output_style {
                            SvgStyle::Orthogonal => "Pixel Quadrado",
                            SvgStyle::SmoothCurves => "Curvas Suaves HD",
                        };
                        let shown_grid = ab_cache
                            .and_then(|c| c.grid_dims)
                            .or(self.latest_grid_dims);
                        let out_tex = ab_cache
                            .and_then(|c| c.result_tex.as_ref())
                            .or(self.result_texture.as_ref());
                        let out_label = if let Some((gw, gh)) = shown_grid {
                            format!(
                                "{} (Grade {}×{} → {}×{} px)",
                                out_base,
                                gw,
                                gh,
                                gw * self.export_scale,
                                gh * self.export_scale
                            )
                        } else {
                            out_base.to_string()
                        };
                        (input_tex, out_tex, in_label, out_label)
                    }
                };
                let left_tex = if self.soft_proof_enabled && !space_peek_before {
                    self.soft_proof_slots
                        .get("cmp_left")
                        .map(|s| &s.tex)
                        .or(raw_left_tex)
                } else {
                    raw_left_tex
                };
                let right_tex = if self.soft_proof_enabled && !space_peek_before {
                    self.soft_proof_slots
                        .get("cmp_right")
                        .map(|s| &s.tex)
                        .or(raw_right_tex)
                } else {
                    raw_right_tex
                };
                let left_label_owned = if self.soft_proof_enabled && !space_peek_before {
                    format!("{} [PROVA CMYK]", left_label_base)
                } else {
                    left_label_base.clone()
                };
                let left_label = left_label_owned.as_str();
                let right_label = right_label_base.as_str();

                let mut right_label_owned = if self.ab_showing_before {
                    format!("{}  [ANTES da última — A/B ON]", right_label)
                } else {
                    right_label.to_string()
                };
                if self.soft_proof_enabled && !space_peek_before {
                    match proof_oog {
                        Some(p) if p >= 0.05 => {
                            right_label_owned.push_str(&format!("  [PROVA CMYK • Fora {:.1}%]", p));
                        }
                        _ => right_label_owned.push_str("  [PROVA CMYK]"),
                    }
                }
                let right_label = right_label_owned.as_str();

                let effective_view = if space_peek_before {
                    ViewMode::OriginalOnly
                } else {
                    self.view_mode
                };

                match effective_view {
                    ViewMode::SplitCompare => {
                        draw_split_compare_pane(
                            ui,
                            left_tex,
                            right_tex,
                            left_label,
                            right_label,
                            available,
                            &mut self.zoom,
                            &mut self.pan,
                            &mut self.split_ratio,
                            &mut self.dragging_split,
                        );
                    }
                    ViewMode::SideBySide => {
                        let half_w = (available.x - 16.0).max(100.0) * 0.5;
                        let pane_h = (available.y - 26.0).max(100.0);
                        ui.columns(2, |cols| {
                            cols[0].vertical_centered(|ui| {
                                ui.label(egui::RichText::new(left_label).strong());
                            });
                            let _ = draw_interactive_pane(
                                &mut cols[0],
                                left_tex,
                                Vec2::new(half_w, pane_h),
                                &mut self.zoom,
                                &mut self.pan,
                            );

                            cols[1].vertical_centered(|ui| {
                                ui.label(egui::RichText::new(right_label).strong());
                            });
                            let _ = draw_interactive_pane(
                                &mut cols[1],
                                right_tex,
                                Vec2::new(half_w, pane_h),
                                &mut self.zoom,
                                &mut self.pan,
                            );
                        });
                    }
                    ViewMode::ResultOnly => {
                        draw_interactive_pane(ui, right_tex, available, &mut self.zoom, &mut self.pan);
                    }
                    ViewMode::OriginalOnly => {
                        draw_interactive_pane(ui, left_tex, available, &mut self.zoom, &mut self.pan);
                    }
                }
            }

            if self.ai_in_progress
                || self.bg_in_progress
                || self.vector_in_progress
                || self.batch_in_progress.is_some()
                || self.export_in_progress.is_some()
                || self.export_toast.is_some()
            {
                egui::Area::new(egui::Id::new("export_toast_overlay"))
                    .anchor(egui::Align2::RIGHT_BOTTOM, [-16.0, -36.0])
                    .order(egui::Order::Foreground)
                    .show(ctx, |ui| {
                        if self.ai_in_progress {
                            let (done, total) = self.ai_progress;
                            let frac = if total > 0 {
                                done as f32 / total as f32
                            } else {
                                0.0
                            };
                            ui_theme::toast_frame(
                                ui,
                                Color32::from_rgba_unmultiplied(28, 32, 46, 245),
                                Color32::from_rgba_unmultiplied(238, 245, 255, 248),
                                ui_theme::accent_link(ui),
                            )
                            .show(ui, |ui| {
                                ui.set_width(290.0);
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.colored_label(
                                        ui_theme::accent_link(ui),
                                        egui::RichText::new("Melhorando Foto com IA...").strong(),
                                    );
                                });
                                ui.add_space(ui_theme::SPACE_XS);
                                ui.add(
                                    egui::ProgressBar::new(frac)
                                        .text(format!("Bloco {} / {}", done, total)),
                                );
                                ui.add_space(ui_theme::SPACE_XS);
                                if ui.small_button("✖ Cancelar IA").clicked() {
                                    if let Some(flag) = &self.ai_cancel_flag {
                                        flag.store(true, Ordering::Relaxed);
                                    }
                                }
                            });
                        } else if self.bg_in_progress {
                            ui_theme::toast_frame(
                                ui,
                                Color32::from_rgba_unmultiplied(24, 38, 34, 245),
                                Color32::from_rgba_unmultiplied(235, 249, 241, 248),
                                ui_theme::status_ok(ui),
                            )
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.colored_label(
                                        ui_theme::status_ok(ui),
                                        egui::RichText::new("Removendo fundo com IA...").strong(),
                                    );
                                });
                            });
                        } else if self.vector_in_progress {
                            ui_theme::toast_frame(
                                ui,
                                Color32::from_rgba_unmultiplied(24, 34, 44, 245),
                                Color32::from_rgba_unmultiplied(236, 247, 253, 248),
                                ui_theme::accent_link(ui),
                            )
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.colored_label(
                                        ui_theme::accent_link(ui),
                                        egui::RichText::new("Vetorizando contornos Pro...").strong(),
                                    );
                                });
                            });
                        } else if let Some((done, total, fname)) = &self.batch_in_progress {
                            let frac = if *total > 0 {
                                *done as f32 / *total as f32
                            } else {
                                0.0
                            };
                            ui_theme::toast_frame(
                                ui,
                                Color32::from_rgba_unmultiplied(24, 38, 34, 245),
                                Color32::from_rgba_unmultiplied(235, 249, 241, 248),
                                ui_theme::status_ok(ui),
                            )
                            .show(ui, |ui| {
                                ui.set_width(290.0);
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.colored_label(
                                        ui_theme::status_ok(ui),
                                        egui::RichText::new(format!("Lote {}/{}", done, total)).strong(),
                                    );
                                });
                                ui.label(egui::RichText::new(fname).small());
                                ui.add(egui::ProgressBar::new(frac));
                                ui.add_space(ui_theme::SPACE_XS);
                                if ui.small_button("✖ Cancelar Lote").clicked() {
                                    if let Some(flag) = &self.batch_cancel_flag {
                                        flag.store(true, Ordering::Relaxed);
                                    }
                                }
                            });
                        } else if let Some(msg) = &self.export_in_progress {
                            ui_theme::toast_frame(
                                ui,
                                Color32::from_rgba_unmultiplied(32, 34, 42, 245),
                                Color32::from_rgba_unmultiplied(255, 248, 232, 248),
                                ui_theme::status_warn(ui),
                            )
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.colored_label(
                                        ui_theme::status_warn(ui),
                                        egui::RichText::new(msg).strong(),
                                    );
                                });
                            });
                        } else if let Some(toast) = self.export_toast.clone() {
                            let (bg_dark, bg_light, fg) = if toast.ok {
                                (
                                    Color32::from_rgba_unmultiplied(20, 44, 30, 245),
                                    Color32::from_rgba_unmultiplied(234, 249, 239, 248),
                                    ui_theme::status_ok(ui),
                                )
                            } else {
                                (
                                    Color32::from_rgba_unmultiplied(54, 22, 22, 245),
                                    Color32::from_rgba_unmultiplied(253, 235, 236, 248),
                                    ui_theme::status_err(ui),
                                )
                            };
                            ui_theme::toast_frame(ui, bg_dark, bg_light, fg).show(ui, |ui| {
                                ui.set_max_width(330.0);
                                ui.horizontal(|ui| {
                                    ui.colored_label(
                                        fg,
                                        egui::RichText::new(&toast.title).strong(),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .small_button("✕")
                                                .on_hover_text("Fechar aviso")
                                                .clicked()
                                            {
                                                self.export_toast = None;
                                            }
                                        },
                                    );
                                });
                                ui.add_space(ui_theme::SPACE_XS);
                                ui.label(&toast.detail);
                                if let Some(path) = &toast.primary_path {
                                    ui.add_space(ui_theme::SPACE_SM);
                                    ui.horizontal(|ui| {
                                        if ui.button("Abrir Arquivo").clicked() {
                                            open_file_in_os(path);
                                        }
                                        if ui.button("Abrir Pasta").clicked() {
                                            reveal_in_explorer(path);
                                        }
                                    });
                                }
                            });
                        }
                    });
            }
        });
        self.render_history_window(ctx);

        if !self.history_dirty
            && self.in_flight_job.is_none()
            && !self.ai_in_progress
            && !self.ab_showing_before
        {
            let cur_label = self
                .history
                .get(self.history_cursor)
                .map(|h| h.label.clone())
                .unwrap_or_default();
            self.last_committed_cache = self.capture_visual_cache(cur_label);
        }
    }
}

impl StudioApp {
    fn render_history_window(&mut self, ctx: &egui::Context) {
        if !self.history_window_open {
            return;
        }
        let mut open = self.history_window_open;
        let mut jump_to: Option<usize> = None;
        let mut switch_ai: Option<Option<u64>> = None;

        egui::Window::new("📜 Histórico Não Destrutivo")
            .open(&mut open)
            .default_width(310.0)
            .max_height(480.0)
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new("Clique em qualquer etapa para voltar instantaneamente sem apagar as etapas seguintes.")
                        .small()
                        .color(ui_theme::text_muted(ui)),
                );
                ui.separator();

                if !self.ai_versions.is_empty() {
                    ui.label(egui::RichText::new("Versões de IA em Memória").strong());
                    ui.horizontal_wrapped(|ui| {
                        let none_sel = self.current_ai_version_id.is_none();
                        if ui.selectable_label(none_sel, "Sem IA (Original)").clicked() {
                            switch_ai = Some(None);
                        }
                        for ver in &self.ai_versions {
                            let is_sel = self.current_ai_version_id == Some(ver.id);
                            if ui.selectable_label(is_sel, &ver.label).clicked() {
                                switch_ai = Some(Some(ver.id));
                            }
                        }
                    });
                    ui.separator();
                }

                ui.label(egui::RichText::new("Linha do Tempo de Edições").strong());
                egui::ScrollArea::vertical()
                    .max_height(260.0)
                    .show(ui, |ui| {
                        for (idx, entry) in self.history.iter().enumerate() {
                            let is_cur = idx == self.history_cursor;
                            let prefix = if is_cur { "▶" } else { "  " };
                            let text = format!("{} #{}. {}", prefix, idx, entry.label);
                            let rt = if is_cur {
                                egui::RichText::new(text).strong()
                            } else if idx > self.history_cursor {
                                egui::RichText::new(text).color(ui_theme::text_muted(ui))
                            } else {
                                egui::RichText::new(text)
                            };
                            if ui.selectable_label(is_cur, rt).clicked() {
                                jump_to = Some(idx);
                            }
                        }
                    });
            });

        self.history_window_open = open;
        if let Some(ver_opt) = switch_ai {
            self.restore_ai_version_by_id(ctx, ver_opt);
            self.record_history_step(None);
        } else if let Some(idx) = jump_to {
            self.jump_to_history(ctx, idx);
        }
    }

    fn render_pattern_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.label(egui::RichText::new("Pattern / Textura Repetível (Opcional)").strong());
        ui.label(
            egui::RichText::new(
                "Transforme a imagem em padrão horizontal, vertical ou ambos, ou apenas confira se as bordas já se encaixam antes de ir para 1. IA e 2. Pixel.",
            )
            .small()
            .color(ui_theme::text_muted(ui)),
        );

        let has_img = self.raw_loaded.is_some();
        if !has_img {
            ui.add_space(ui_theme::SPACE_MD);
            ui.colored_label(
                ui_theme::status_warn(ui),
                "Carregue uma imagem primeiro para configurar o Pattern.",
            );
            return;
        }

        let mut immediate_commit = false;
        let mut preview_dirty = false;
        let mut commit_label: Option<String> = None;

        // Clear dimension card
        if let Some((bw, bh)) = self.pattern_base_dims {
            let (tw, th) = self.pattern_estimated_tile_dims().unwrap_or((bw, bh));
            ui.add_space(ui_theme::SPACE_XS);
            ui_theme::info_card_frame(ui).show(ui, |ui| {
                ui.label(
                    egui::RichText::new(format!("Entrada (após recorte): {}×{} px", bw, bh)).small(),
                );
                if self.pattern_enabled && self.pattern.axis != PatternAxis::Off {
                    ui.colored_label(
                        ui_theme::status_ok(ui),
                        egui::RichText::new(format!("Tile Pattern ativo: {}×{} px", tw, th))
                            .small()
                            .strong(),
                    );
                } else {
                    ui.label(
                        egui::RichText::new(
                            "Modo Normal: 1. IA e 2. Pixel recebem a foto sem alterações de Pattern.",
                        )
                        .small()
                        .color(ui_theme::text_muted(ui)),
                    );
                }
            });
        }

        ui.add_space(ui_theme::SPACE_SM);
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    !self.ai_in_progress,
                    egui::Button::new(if self.crop_mode {
                        "✂ Recortando..."
                    } else {
                        "✂ Recortar antes"
                    }),
                )
                .on_hover_text("Recortar a imagem base antes de montar os quadrantes do Pattern")
                .clicked()
            {
                self.crop_mode = !self.crop_mode;
                if self.crop_mode {
                    self.show_first_loaded = false;
                    self.crop_draft = self.crop_norm.unwrap_or([0.0, 0.0, 1.0, 1.0]);
                }
            }
            if ui
                .add_enabled(!self.ai_in_progress, egui::Button::new("↻ 90°"))
                .on_hover_text("Girar imagem 90° antes do Pattern")
                .clicked()
            {
                self.transform_rot90 = (self.transform_rot90 + 1) % 4;
                self.crop_norm = None;
                self.crop_draft = [0.0, 0.0, 1.0, 1.0];
                self.rebuild_prepared_source(ctx, true);
                self.record_history_step(Some("Girar 90°".to_string()));
            }
        });

        ui.separator();
        ui.label(egui::RichText::new("1. Eixo de Repetição").strong());
        let old_axis = self.pattern.axis;
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.pattern.axis, PatternAxis::Off, "Normal (Off)");
            ui.selectable_value(&mut self.pattern.axis, PatternAxis::Horizontal, "Horizontal ↔");
            ui.selectable_value(&mut self.pattern.axis, PatternAxis::Vertical, "Vertical ↕");
            ui.selectable_value(&mut self.pattern.axis, PatternAxis::Both, "Ambos (H + V)");
        });
        if self.pattern.axis != old_axis {
            if self.pattern.axis == PatternAxis::Off {
                self.pattern_enabled = false;
            } else {
                self.pattern_enabled = true;
            }
            immediate_commit = true;
        }

        let pat_active_toggle = ui
            .checkbox(
                &mut self.pattern_enabled,
                "Aplicar este Pattern na arte (enviar para 1. IA → 2. Pixel)",
            )
            .on_hover_text(
                "Desmarque a qualquer hora para usar a foto normal em 1. IA e 2. Pixel sem perder o preview aqui.",
            )
            .changed();
        if pat_active_toggle {
            if self.pattern_enabled && self.pattern.axis == PatternAxis::Off {
                self.pattern.axis = PatternAxis::Both;
            }
            immediate_commit = true;
        }

        ui.separator();
        ui.label(egui::RichText::new("2. Método Offline, Quadrantes & Luz").strong());
        let old_method = self.pattern.method;
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.pattern.method, PatternMethod::SmartQuilt, "✂ Costura Inteligente")
                .on_hover_text("Recorta seguindo o caminho sinuoso de menor diferença entre as bordas (sem borrão de linha reta).");
            ui.selectable_value(&mut self.pattern.method, PatternMethod::CrossBlend, "〰 Fusão Suave")
                .on_hover_text("Mantém o mesmo tamanho misturando suavemente as bordas opostas.");
            ui.selectable_value(&mut self.pattern.method, PatternMethod::Mirror, "🪞 Espelho (2×)")
                .on_hover_text("Espelha nos eixos ativos (zero emenda matemática).");
            ui.selectable_value(&mut self.pattern.method, PatternMethod::BrickH, "🧱 Tijolo ↔")
                .on_hover_text("Repete em fileiras alternadas 50% sem partir o elemento ao meio.");
            ui.selectable_value(&mut self.pattern.method, PatternMethod::HalfDropV, "⬇ Meio-Passo ↕")
                .on_hover_text("Repete em colunas alternadas 50% (Meio-Passo vertical).");
            ui.selectable_value(&mut self.pattern.method, PatternMethod::OffsetOnly, "⊞ Só Quadrantes")
                .on_hover_text("Apenas desloca os quadrantes sem alterar cores/bordas.");
        });
        if self.pattern.method != old_method {
            if self.pattern.axis == PatternAxis::Off {
                self.pattern.axis = PatternAxis::Both;
                self.pattern_enabled = true;
            }
            commit_label = Some(match self.pattern.method {
                PatternMethod::SmartQuilt => "Pattern: Costura Inteligente".to_string(),
                PatternMethod::CrossBlend => "Pattern: Fusão Suave".to_string(),
                PatternMethod::Mirror => "Pattern: Espelho (Mirror)".to_string(),
                PatternMethod::BrickH => "Pattern: Tijolo ↔".to_string(),
                PatternMethod::HalfDropV => "Pattern: Meio-Passo ↕".to_string(),
                PatternMethod::OffsetOnly => "Pattern: Só Quadrantes".to_string(),
            });
            immediate_commit = true;
        }

        ui.add_space(ui_theme::SPACE_XS);
        ui.horizontal_wrapped(|ui| {
            let swap_btn = egui::Button::new(
                egui::RichText::new("⇄ Trocar Quadrantes 50% (Q1↔Q4 • Q2↔Q3)")
                    .strong()
                    .color(Color32::WHITE),
            )
            .fill(Color32::from_rgb(38, 118, 132));
            if ui
                .add(swap_btn)
                .on_hover_text(
                    "Desloca 50% (troca Q1↔Q4 e Q2↔Q3) para trazer as bordas para o centro e conferir/posicionar o encaixe",
                )
                .clicked()
            {
                if self.pattern.axis == PatternAxis::Off {
                    self.pattern.axis = PatternAxis::Both;
                    self.pattern_enabled = true;
                }
                self.pattern.offset_x_pct = 50.0;
                self.pattern.offset_y_pct = 50.0;
                commit_label = Some("Troca de Quadrantes 50%".to_string());
                immediate_commit = true;
            }
            if ui.small_button("Zerar 0%").clicked() {
                self.pattern.offset_x_pct = 0.0;
                self.pattern.offset_y_pct = 0.0;
                commit_label = Some("Pattern Offset 0%".to_string());
                immediate_commit = true;
            }
        });

        let mut slider_changed = false;
        let mut any_dragging = false;
        ui.add_enabled_ui(self.pattern.axis.has_x(), |ui| {
            let r = ui.add(
                egui::Slider::new(&mut self.pattern.offset_x_pct, 0.0..=100.0)
                    .suffix("%")
                    .text("Deslocar Horizontal"),
            );
            slider_changed |= r.changed();
            any_dragging |= r.dragged();
        });
        ui.add_enabled_ui(self.pattern.axis.has_y(), |ui| {
            let r = ui.add(
                egui::Slider::new(&mut self.pattern.offset_y_pct, 0.0..=100.0)
                    .suffix("%")
                    .text("Deslocar Vertical"),
            );
            slider_changed |= r.changed();
            any_dragging |= r.dragged();
        });

        ui.add_space(ui_theme::SPACE_XS);
        let seam_enabled = self.pattern.axis != PatternAxis::Off
            && !matches!(self.pattern.method, PatternMethod::Mirror | PatternMethod::OffsetOnly);
        let seam_range = if self.pattern.method == PatternMethod::SmartQuilt {
            0.04..=0.38
        } else {
            0.0..=0.45
        };
        let seam_label = if self.pattern.method == PatternMethod::SmartQuilt {
            "Sobreposição da Costura"
        } else {
            "Suavizar Emenda"
        };
        ui.add_enabled_ui(seam_enabled, |ui| {
            let r = ui.add(
                egui::Slider::new(&mut self.pattern.seam_blend, seam_range)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .text(seam_label),
            )
            .on_hover_text(
                "Controla a largura da costura inteligente / transição entre bordas opostas.",
            );
            slider_changed |= r.changed();
            any_dragging |= r.dragged();
        });

        let eq_enabled = self.pattern.axis != PatternAxis::Off
            && self.pattern.method != PatternMethod::OffsetOnly;
        ui.add_enabled_ui(eq_enabled, |ui| {
            let r = ui.add(
                egui::Slider::new(&mut self.pattern.light_equalize, 0.0..=1.0)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .text("Igualar Luz/Cor (Anti-Mancha)"),
            )
            .on_hover_text(
                "Remove diferenças de brilho/sombra entre lados opostos para o mosaico não ficar listrado.",
            );
            slider_changed |= r.changed();
            any_dragging |= r.dragged();
        });

        ui.separator();
        ui.label(egui::RichText::new("3. Visualização ao Vivo").strong());
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(
                &mut self.pattern_preview_mode,
                PatternPreviewMode::SplitTileAndMosaic,
                "Tile + Mosaico",
            );
            ui.selectable_value(
                &mut self.pattern_preview_mode,
                PatternPreviewMode::MosaicOnly,
                "Só Mosaico",
            );
            ui.selectable_value(
                &mut self.pattern_preview_mode,
                PatternPreviewMode::TileOnly,
                "Só Quadrantes",
            );
        });
        let old_grid = self.pattern_mosaic_grid;
        ui.horizontal_wrapped(|ui| {
            ui.label("Grade:");
            ui.selectable_value(&mut self.pattern_mosaic_grid, PatternMosaicGrid::Auto, "Auto");
            ui.selectable_value(&mut self.pattern_mosaic_grid, PatternMosaicGrid::Grid2x2, "2×2");
            ui.selectable_value(&mut self.pattern_mosaic_grid, PatternMosaicGrid::Grid3x3, "3×3");
            ui.selectable_value(&mut self.pattern_mosaic_grid, PatternMosaicGrid::Strip3x1, "3×1");
            ui.selectable_value(&mut self.pattern_mosaic_grid, PatternMosaicGrid::Strip1x3, "1×3");
        });
        if self.pattern_mosaic_grid != old_grid {
            preview_dirty = true;
        }
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(
                &mut self.pattern_show_quadrant_guides,
                "Guias Q1–Q4 no Tile",
            );
            ui.checkbox(
                &mut self.pattern_show_mosaic_grid,
                "Bordas no Mosaico",
            );
        });

        let pointer_down = ctx.input(|i| i.pointer.any_down());
        if slider_changed {
            if self.pattern.axis == PatternAxis::Off {
                self.pattern.axis = PatternAxis::Both;
                self.pattern_enabled = true;
            }
            preview_dirty = true;
            if pointer_down || any_dragging {
                self.history_dirty = true;
            } else {
                immediate_commit = true;
            }
        } else if !pointer_down && !any_dragging && self.history_dirty && !immediate_commit {
            immediate_commit = true;
        }

        if preview_dirty && !immediate_commit {
            self.refresh_pattern_preview_textures(ctx);
        }
        if immediate_commit {
            self.rebuild_prepared_source(ctx, self.ai_raw_full.is_some());
            self.record_history_step(commit_label);
        }

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("💾 Salvar Tile PNG...")
                .on_hover_text("Salva o bloco 1×1 do Pattern em PNG antes de IA/Pixel")
                .clicked()
            {
                self.save_pattern_png(false);
            }
            if ui
                .button("💾 Salvar Mosaico PNG...")
                .on_hover_text("Salva a grade repetida do preview atual em PNG")
                .clicked()
            {
                self.save_pattern_png(true);
            }
        });
        ui.add_space(ui_theme::SPACE_XS);
        ui.horizontal_wrapped(|ui| {
            if ui
                .add(
                    egui::Button::new(egui::RichText::new("Ir para 1. IA (HD) →").color(Color32::WHITE))
                        .fill(Color32::from_rgb(45, 105, 190)),
                )
                .clicked()
            {
                self.active_tab = StudioTab::Ai;
            }
            if ui.button("Ir para 2. Pixel & Vetor →").clicked() {
                self.active_tab = StudioTab::Pixel;
            }
            if self.pattern_enabled && ui.small_button("Desligar Pattern").clicked() {
                self.pattern.axis = PatternAxis::Off;
                self.pattern_enabled = false;
                self.rebuild_prepared_source(ctx, self.ai_raw_full.is_some());
                self.record_history_step(Some("Pattern desligado".to_string()));
            }
        });
    }

    fn render_recolor_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Cores — Recolorir Arte (HD)");
        ui.label(
            egui::RichText::new(
                "Substitui as cores principais mantendo 100% das texturas, sombras, aquarela e resolução original.",
            )
            .small()
            .color(ui_theme::text_muted(ui)),
        );

        if self.recolor_base_preview.is_none() {
            ui.add_space(10.0);
            ui.label("Abra uma imagem primeiro para detectar e trocar as cores.");
            return;
        }

        let mut changed = false;

        ui.add_space(ui_theme::SPACE_SM);
        ui_theme::card_frame(ui).show(ui, |ui| {
            changed |= ui
                .checkbox(&mut self.recolor.enabled, "Ativar recoloração (aplica em IA / Pixel / Export)")
                .changed();

            ui.add_space(ui_theme::SPACE_XS);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add(
                        egui::Button::new(egui::RichText::new("Girar Ordem").color(Color32::WHITE))
                            .fill(ui_theme::ACCENT_AMBER),
                    )
                    .on_hover_text("Alterna qual cor nova vai em cada grupo destravado (1 clique = nova variação)")
                    .clicked()
                {
                    self.recolor_sanzo_rotation = self.recolor_sanzo_rotation.wrapping_add(1);
                    if let Some(sw_id) = self.recolor_active_sanzo_id {
                        if let Some(combo) = SANZO_WADA_COMBOS.iter().find(|c| c.id == sw_id) {
                            self.recolor
                                .apply_palette_to_unlocked(combo.rgb, self.recolor_sanzo_rotation);
                        } else {
                            self.recolor.rotate_unlocked_targets();
                        }
                    } else {
                        self.recolor.rotate_unlocked_targets();
                    }
                    changed = true;
                }
                if ui
                    .button("Resetar")
                    .on_hover_text("Volta todas as cores para as originais da imagem")
                    .clicked()
                {
                    self.recolor.reset_targets();
                    self.recolor_active_sanzo_id = None;
                    self.recolor_sanzo_rotation = 0;
                    changed = true;
                }
                if ui
                    .add(
                        egui::Button::new(egui::RichText::new("Salvar PNG/TIFF").color(Color32::WHITE))
                            .fill(ui_theme::ACCENT_GREEN),
                    )
                    .on_hover_text("Salva a imagem recolorida em resolução 100% original (PNG, JPG ou TIFF CMYK/RGB)")
                    .clicked()
                {
                    self.save_recolor_image();
                }
            });
        });

        ui.add_space(ui_theme::SPACE_SM);
        ui_theme::card_frame(ui).show(ui, |ui| {
            ui.label(egui::RichText::new("Cores Principais da Arte").strong());
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::Slider::new(&mut self.recolor_k, 3..=8)
                        .text("Grupos")
                        .clamping(egui::SliderClamping::Always),
                );
                if ui
                    .small_button("Detectar")
                    .on_hover_text("Re-detecta automaticamente as cores principais da imagem")
                    .clicked()
                {
                    if let Some(base) = &self.recolor_base_preview {
                        self.recolor.groups = extract_recolor_groups(base, self.recolor_k);
                        self.recolor_active_sanzo_id = None;
                        changed = true;
                    }
                }
                let eye_btn = if self.recolor_eyedropper {
                    egui::Button::new(egui::RichText::new("Conta-gotas (ON)").color(Color32::WHITE))
                        .fill(ui_theme::ACCENT_AMBER)
                } else {
                    egui::Button::new("Conta-gotas")
                };
                if ui
                    .add(eye_btn)
                    .on_hover_text("Clique em qualquer ponto da imagem para adicionar essa cor como um novo grupo")
                    .clicked()
                {
                    self.recolor_eyedropper = !self.recolor_eyedropper;
                }
            });

            ui.label(
                egui::RichText::new("Fundos neutros claros/escuros já vêm travados para não manchar o papel.")
                    .small()
                    .color(ui_theme::text_muted(ui)),
            );
            ui.add_space(ui_theme::SPACE_XS);

            let mut remove_idx: Option<usize> = None;
            let group_count = self.recolor.groups.len();
            for i in 0..group_count {
                ui.horizontal(|ui| {
                    let g = &mut self.recolor.groups[i];
                    let (src_rect, _) = ui.allocate_exact_size(Vec2::new(22.0, 20.0), egui::Sense::hover());
                    ui.painter().rect_filled(
                        src_rect,
                        3.0,
                        Color32::from_rgb(g.src[0], g.src[1], g.src[2]),
                    );
                    ui.painter().rect_stroke(
                        src_rect,
                        3.0,
                        egui::Stroke::new(1.0_f32, Color32::from_gray(110)),
                    );

                    ui.label("->");

                    let mut dst_rgb = g.dst;
                    let picked = ui.color_edit_button_srgb(&mut dst_rgb).changed();
                    if picked {
                        g.dst = dst_rgb;
                        g.locked = false;
                        self.recolor.enabled = true;
                        self.recolor_active_sanzo_id = None;
                        changed = true;
                    }

                    let pct_label = if g.manual {
                        "Manual".to_string()
                    } else {
                        format!("{:4.1}%", g.area_pct)
                    };
                    ui.label(
                        egui::RichText::new(pct_label)
                            .monospace()
                            .small()
                            .color(ui_theme::text_muted(ui)),
                    );

                    let lock_label = if g.locked { "Travada" } else { "Livre" };
                    let lock_btn = if g.locked {
                        egui::Button::new(egui::RichText::new(lock_label).small().color(Color32::WHITE))
                            .fill(Color32::from_rgb(75, 82, 98))
                    } else {
                        egui::Button::new(egui::RichText::new(lock_label).small())
                    };
                    if ui
                        .add(lock_btn)
                        .on_hover_text("Travar protege esta cor original de ser alterada")
                        .clicked()
                    {
                        g.locked = !g.locked;
                        changed = true;
                    }

                    if group_count > 1
                        && ui
                            .small_button("x")
                            .on_hover_text("Remover este grupo de cor")
                            .clicked()
                    {
                        remove_idx = Some(i);
                    }
                });
            }
            if let Some(idx) = remove_idx {
                self.recolor.groups.remove(idx);
                changed = true;
            }
        });

        ui.add_space(ui_theme::SPACE_SM);
        ui_theme::card_frame(ui).show(ui, |ui| {
            ui.label(egui::RichText::new("Refino Suave (Oklab)").strong());
            let mut strength_pct = self.recolor.strength * 100.0;
            if ui
                .add(egui::Slider::new(&mut strength_pct, 0.0..=100.0).text("Força (%)"))
                .changed()
            {
                self.recolor.strength = (strength_pct / 100.0).clamp(0.0, 1.0);
                changed = true;
            }
            let mut l_pct = self.recolor.lightness_follow * 100.0;
            if ui
                .add(
                    egui::Slider::new(&mut l_pct, 0.0..=100.0)
                        .text("Ajuste Brilho (%)"),
                )
                .on_hover_text("0% = preserva 100% do claro/escuro original; maior = acompanha o brilho da cor destino")
                .changed()
            {
                self.recolor.lightness_follow = (l_pct / 100.0).clamp(0.0, 1.0);
                changed = true;
            }
            if ui
                .add(
                    egui::Slider::new(&mut self.recolor.softness, 0.06..=0.45)
                        .text("Suavidade"),
                )
                .on_hover_text("Controla o quão suave é a transição entre áreas de cores vizinhas")
                .changed()
            {
                changed = true;
            }
        });

        ui.add_space(ui_theme::SPACE_SM);
        ui_theme::card_frame(ui).show(ui, |ui| {
            ui.label(egui::RichText::new("Sanzo Wada — 348 Combinações").strong());
            ui.label(
                egui::RichText::new("Clique em qualquer combinação para aplicar nas cores livres da arte:")
                    .small()
                    .color(ui_theme::text_muted(ui)),
            );
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.recolor_sanzo_filter, 0, "Todas (348)");
                ui.selectable_value(&mut self.recolor_sanzo_filter, 2, "2 cores");
                ui.selectable_value(&mut self.recolor_sanzo_filter, 3, "3 cores");
                ui.selectable_value(&mut self.recolor_sanzo_filter, 4, "4 cores");
            });
            ui.add(
                egui::TextEdit::singleline(&mut self.recolor_sanzo_search)
                    .hint_text("Buscar por nº ou nome (ex: 12, Pink, Olive, Blue)...")
                    .desired_width(ui.available_width()),
            );

            let q = self.recolor_sanzo_search.trim().to_ascii_lowercase();
            let active_sw = self.recolor_active_sanzo_id;
            egui::ScrollArea::vertical()
                .id_salt("recolor_sanzo_wada_list")
                .max_height(240.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    for combo in SANZO_WADA_COMBOS {
                        if self.recolor_sanzo_filter != 0
                            && combo.count != self.recolor_sanzo_filter
                        {
                            continue;
                        }
                        if !q.is_empty() {
                            let id_str = combo.id.to_string();
                            let id_pad = format!("{:03}", combo.id);
                            if !id_str.contains(&q)
                                && !id_pad.contains(&q)
                                && !combo.name.to_ascii_lowercase().contains(&q)
                            {
                                continue;
                            }
                        }
                        let is_sel = active_sw == Some(combo.id) && self.recolor.enabled;
                        let row_res = ui.horizontal(|ui| {
                            for &[r, g, b] in combo.rgb {
                                let (rect, _) = ui.allocate_exact_size(
                                    Vec2::new(12.0, 12.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter()
                                    .rect_filled(rect, 2.0, Color32::from_rgb(r, g, b));
                                ui.painter().rect_stroke(
                                    rect,
                                    2.0,
                                    egui::Stroke::new(0.6_f32, Color32::from_gray(85)),
                                );
                            }
                            ui.selectable_label(
                                is_sel,
                                format!("#{:03} {}", combo.id, combo.name),
                            )
                        });
                        if row_res.inner.clicked() {
                            self.recolor_sanzo_rotation = 0;
                            self.recolor_active_sanzo_id = Some(combo.id);
                            self.recolor.apply_palette_to_unlocked(combo.rgb, 0);
                            changed = true;
                        }
                    }
                });
        });

        if changed {
            self.refresh_recolor_preview(ctx);
        }
    }

    fn start_bg_remove(&mut self, ctx: &egui::Context) {
        if self.bg_in_progress {
            return;
        }
        let Some(model_path) = self.bg_models.get(self.selected_bg_model).cloned() else {
            self.error_message = Some("Baixe ou selecione um modelo .onnx de remoção de fundo.".into());
            return;
        };
        let src_full: Option<RgbaImage> = if let Some(ai_full) = &self.ai_raw_full {
            Some((**ai_full).clone())
        } else {
            self.raw_original.as_ref().map(|d| d.to_rgba8())
        };
        let Some(src_full) = src_full else {
            self.error_message = Some("Abra uma imagem primeiro.".into());
            return;
        };

        self.bg_in_progress = true;
        self.error_message = None;
        self.status_message = "Removendo fundo com IA (GPU/CPU)...".to_string();
        let tx = self.bg_tx.clone();
        let ctx_clone = ctx.clone();

        std::thread::spawn(move || {
            let started = Instant::now();
            let result = predict_bg_mask(&src_full, &model_path).map(|(mask_full, backend)| {
                BgReady {
                    source_full: Arc::new(src_full),
                    mask_full: Arc::new(mask_full),
                    backend,
                    elapsed_ms: started.elapsed().as_millis(),
                }
            });
            let _ = tx.send(BgWorkerMsg::Done(result.map_err(|e| e.to_string())));
            ctx_clone.request_repaint();
        });
    }

    fn start_bg_model_download(&mut self, ctx: &egui::Context, model: CuratedBgModel) {
        if self.bg_dl_in_progress.is_some() {
            return;
        }
        self.bg_dl_in_progress = Some(model.filename.to_string());
        self.status_message = format!("Baixando {} ({})...", model.label, model.approx_size);
        let tx = self.bg_dl_tx.clone();
        let ctx_clone = ctx.clone();
        std::thread::spawn(move || {
            let dest = default_bg_models_dir();
            let res = download_bg_model(&model, &dest).map_err(|e| e.to_string());
            let _ = tx.send(ModelDownloadMsg::Done(res));
            ctx_clone.request_repaint();
        });
    }

    fn refresh_bg_preview_texture(&mut self, ctx: &egui::Context) {
        let (Some(src_prev), Some(mask_prev)) = (&self.bg_source_preview, &self.bg_mask_preview) else {
            return;
        };
        let mut preview_refine = self.bg_refine;
        if let Some(src_full) = &self.bg_source_full {
            let full_max = src_full.width().max(src_full.height()).max(1) as f32;
            let prev_max = src_prev.width().max(src_prev.height()).max(1) as f32;
            if prev_max < full_max {
                let scale = prev_max / full_max;
                preview_refine.edge_shift = (preview_refine.edge_shift as f32 * scale).round() as i32;
                preview_refine.feather *= scale;
            }
        }
        let cutout = apply_bg_mask(src_prev, mask_prev, preview_refine);
        let composited = composite_preview_backdrop(&cutout, self.bg_backdrop);
        let tex = ctx.load_texture(
            "bg_remove_preview_tex",
            rgba_to_color_image(&composited),
            TextureOptions::LINEAR,
        );
        self.bg_preview_rgba = Some(Arc::new(cutout));
        self.bg_preview_tex = Some(tex);
    }

    fn apply_bg_to_active_image(&mut self, ctx: &egui::Context) {
        let (Some(src_full), Some(mask_full)) = (self.bg_source_full.clone(), self.bg_mask_full.clone()) else {
            return;
        };
        let cutout_full = apply_bg_mask(&src_full, &mask_full, self.bg_refine);
        self.raw_loaded = Some(Arc::new(DynamicImage::ImageRgba8(cutout_full)));
        self.transform_rot90 = 0;
        self.crop_norm = None;
        self.rebuild_prepared_source(ctx, true);
        self.record_history_step(Some("Fundo removido (IA)".to_string()));
        self.status_message = "Fundo removido aplicado à imagem ativa!".to_string();
        self.export_toast = Some(ExportToast {
            ok: true,
            title: "Recorte aplicado".to_string(),
            detail: "A imagem ativa agora está com fundo transparente (pronta para Pattern, Vetor ou Export PNG).".to_string(),
            primary_path: None,
        });
    }

    fn save_bg_png_dialog(&mut self) {
        let (Some(src_full), Some(mask_full)) = (self.bg_source_full.clone(), self.bg_mask_full.clone()) else {
            return;
        };
        let stem = self
            .source_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("imagem");
        let default_name = format!("{}_sem_fundo.png", stem);
        if let Some(save_path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("PNG Transparente", &["png"])
            .save_file()
        {
            let cutout_full = apply_bg_mask(&src_full, &mask_full, self.bg_refine);
            match cutout_full.save(&save_path) {
                Ok(()) => {
                    self.status_message = format!("PNG transparente salvo em {}", save_path.display());
                    self.export_toast = Some(ExportToast {
                        ok: true,
                        title: "PNG Transparente salvo!".to_string(),
                        detail: save_path.display().to_string(),
                        primary_path: Some(save_path),
                    });
                }
                Err(e) => {
                    self.error_message = Some(format!("Erro ao salvar PNG: {}", e));
                }
            }
        }
    }

    fn render_bg_remove_subtab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.label(egui::RichText::new("Remover Fundo com IA (BiRefNet / RMBG)").strong());
        ui.label(
            egui::RichText::new(
                "Recorte de alta precisão offline na GPU com preview ao vivo, ajuste de bordas e descontaminação de halo.",
            )
            .small()
            .color(ui_theme::text_muted(ui)),
        );
        ui.add_space(ui_theme::SPACE_SM);

        ui.label(egui::RichText::new("Modelo de Recorte (.onnx)").strong());
        if self.bg_models.is_empty() {
            ui.colored_label(
                ui_theme::status_warn(ui),
                "Nenhum modelo instalado — clique em 'Baixar' em um dos modelos abaixo (recomendado: BiRefNet Lite).",
            );
        } else {
            let current_name = self
                .bg_models
                .get(self.selected_bg_model)
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("modelo.onnx")
                .to_string();
            egui::ComboBox::from_id_salt("bg_model_combo")
                .width(ui.available_width() - 8.0)
                .selected_text(&current_name)
                .show_ui(ui, |ui| {
                    for (idx, p) in self.bg_models.iter().enumerate() {
                        let name = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("modelo.onnx");
                        ui.selectable_value(&mut self.selected_bg_model, idx, name);
                    }
                });
        }

        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Escolher .onnx...").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("ONNX Model", &["onnx"])
                    .pick_file()
                {
                    if let Some(pos) = self.bg_models.iter().position(|p| p == &path) {
                        self.selected_bg_model = pos;
                    } else {
                        self.bg_models.push(path);
                        self.selected_bg_model = self.bg_models.len() - 1;
                    }
                }
            }
            if ui.small_button("Pasta bg_remove\\").clicked() {
                let dir = default_bg_models_dir();
                let _ = std::fs::create_dir_all(&dir);
                open_file_in_os(&dir);
            }
            if ui.small_button("Recarregar").clicked() {
                self.bg_models = discover_bg_models();
                self.selected_bg_model = 0;
            }
        });

        ui.add_space(ui_theme::SPACE_XS);
        if self.bg_in_progress {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(egui::RichText::new("Recortando fundo na GPU/CPU...").strong());
            });
        } else {
            let can_run = self.raw_original.is_some() && !self.bg_models.is_empty();
            if ui
                .add_enabled(
                    can_run,
                    egui::Button::new(
                        egui::RichText::new("✂ Remover Fundo (IA)")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .min_size([ui.available_width(), 34.0].into())
                    .fill(ui_theme::ACCENT_GREEN),
                )
                .clicked()
            {
                self.start_bg_remove(ctx);
            }
        }

        if let Some(info) = &self.bg_last_info {
            ui.colored_label(ui_theme::status_ok(ui), format!("✔ {}", info));
        }

        if self.bg_mask_preview.is_some() {
            ui.add_space(ui_theme::SPACE_SM);
            ui_theme::card_frame(ui).show(ui, |ui| {
                ui.label(egui::RichText::new("Ajuste Fino das Bordas (Ao Vivo)").strong());
                ui.add_space(ui_theme::SPACE_XS);

                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("Fundo preview:").small());
                    let mut bd_changed = false;
                    for (bd, lbl) in [
                        (BgPreviewBackdrop::Checkerboard, "Xadrez"),
                        (BgPreviewBackdrop::Dark, "Escuro"),
                        (BgPreviewBackdrop::Light, "Claro"),
                        (BgPreviewBackdrop::ChromaGreen, "Verde"),
                    ] {
                        bd_changed |= ui.selectable_value(&mut self.bg_backdrop, bd, lbl).changed();
                    }
                    if bd_changed {
                        self.refresh_bg_preview_texture(ctx);
                    }
                });

                ui.add_space(ui_theme::SPACE_XS);
                let mut changed = false;
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.bg_refine.edge_shift, -6..=6)
                            .text("Encolher / Expandir (px)"),
                    )
                    .on_hover_text("Valores negativos (-1 ou -2) removem bordinha branca ao redor do recorte")
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.bg_refine.feather, 0.0..=6.0)
                            .step_by(0.5)
                            .text("Suavidade (Feather)"),
                    )
                    .changed();
                let mut contrast_pct = (self.bg_refine.contrast * 100.0).round();
                if ui
                    .add(egui::Slider::new(&mut contrast_pct, 0.0..=100.0).text("Corte Firme (%)"))
                    .on_hover_text("0% = recorte suave/natural; 50–100% = bordas mais secas")
                    .changed()
                {
                    self.bg_refine.contrast = contrast_pct / 100.0;
                    changed = true;
                }
                let mut defringe_pct = (self.bg_refine.defringe * 100.0).round();
                if ui
                    .add(egui::Slider::new(&mut defringe_pct, 0.0..=100.0).text("Descontaminar Borda (%)"))
                    .on_hover_text("Remove o reflexo/halo da cor do fundo antigo nas bordas semitransparentes")
                    .changed()
                {
                    self.bg_refine.defringe = defringe_pct / 100.0;
                    changed = true;
                }
                ui.horizontal(|ui| {
                    changed |= ui.checkbox(&mut self.bg_refine.invert, "Inverter máscara").changed();
                    if ui.small_button("Resetar bordas").clicked() {
                        self.bg_refine = BgRefineParams::default();
                        changed = true;
                    }
                });

                if changed {
                    self.refresh_bg_preview_texture(ctx);
                }

                ui.add_space(ui_theme::SPACE_SM);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new("✔ Aplicar na Imagem")
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(ui_theme::ACCENT_BLUE),
                        )
                        .on_hover_text("Substitui a imagem ativa pelo recorte em resolução cheia (com Ctrl+Z)")
                        .clicked()
                    {
                        self.apply_bg_to_active_image(ctx);
                    }
                    if ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new("💾 Salvar PNG...")
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(ui_theme::ACCENT_GREEN),
                        )
                        .clicked()
                    {
                        self.save_bg_png_dialog();
                    }
                });
            });
        }

        ui.add_space(ui_theme::SPACE_SM);
        egui::CollapsingHeader::new("⬇ Modelos de Remoção de Fundo (1 clique)")
            .default_open(self.bg_models.is_empty())
            .show(ui, |ui| {
                for &m in CURATED_BG_MODELS {
                    let installed_idx = self.bg_models.iter().position(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| n.eq_ignore_ascii_case(m.filename))
                            .unwrap_or(false)
                    });
                    let is_active = installed_idx == Some(self.selected_bg_model);
                    let card = if is_active {
                        ui_theme::card_active_frame(ui)
                    } else {
                        ui_theme::card_frame(ui)
                    };
                    card.inner_margin(egui::Margin::symmetric(6.0, 5.0))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.colored_label(
                                    ui_theme::status_warn(ui),
                                    egui::RichText::new(format!("{} • {}", m.badge, m.approx_size))
                                        .small()
                                        .strong(),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if let Some(idx) = installed_idx {
                                        let use_txt = if is_active { "✔ Ativo" } else { "Usar" };
                                        if ui.small_button(use_txt).clicked() {
                                            self.selected_bg_model = idx;
                                        }
                                    } else {
                                        let busy = self.bg_dl_in_progress.is_some();
                                        if ui
                                            .add_enabled(!busy, egui::Button::new("Baixar").small())
                                            .clicked()
                                        {
                                            self.start_bg_model_download(ctx, m);
                                        }
                                    }
                                });
                            });
                            let lbl = if is_active {
                                egui::RichText::new(m.label)
                                    .strong()
                                    .color(ui_theme::accent_link(ui))
                            } else {
                                egui::RichText::new(m.label).strong()
                            };
                            ui.label(lbl);
                            ui.label(
                                egui::RichText::new(m.description)
                                    .small()
                                    .color(ui_theme::text_muted(ui)),
                            );
                        });
                }
                if let Some(dl_name) = &self.bg_dl_in_progress {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(format!("Baixando {}...", dl_name));
                    });
                }
            });
    }

    fn render_ai_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.columns(2, |cols| {
            let sub_btn = |ui: &mut egui::Ui, active: bool, label: &str, accent: Color32| -> bool {
                let fill = if active {
                    accent
                } else {
                    ui_theme::tab_inactive_bg(ui)
                };
                let text_color = if active {
                    Color32::WHITE
                } else {
                    ui_theme::tab_inactive_text(ui)
                };
                ui.add_sized(
                    [ui.available_width(), 28.0],
                    egui::Button::new(egui::RichText::new(label).strong().small().color(text_color))
                        .fill(fill)
                        .rounding(ui_theme::RADIUS_MD),
                )
                .clicked()
            };
            if sub_btn(
                &mut cols[0],
                self.ai_sub_tab == AiSubTab::Upscale,
                "✨ Upscale & Textura",
                ui_theme::ACCENT_BLUE,
            ) {
                self.ai_sub_tab = AiSubTab::Upscale;
            }
            if sub_btn(
                &mut cols[1],
                self.ai_sub_tab == AiSubTab::RemoveBg,
                "✂ Remover Fundo",
                ui_theme::ACCENT_GREEN,
            ) {
                self.ai_sub_tab = AiSubTab::RemoveBg;
            }
        });
        ui.add_space(ui_theme::SPACE_SM);

        if self.ai_sub_tab == AiSubTab::RemoveBg {
            self.render_bg_remove_subtab(ui, ctx);
            return;
        }

        ui.label(egui::RichText::new("Super-Resolução & Restauração IA").strong());
        ui.label(
            egui::RichText::new(
                "Melhora nitidez, remove ruído/compressão e amplia a foto antes de pixelizar ou salvar em HD.",
            )
            .small()
            .color(ui_theme::text_muted(ui)),
        );

        if let Some((ow, oh)) = self.raw_original.as_ref().map(|i| i.dimensions()) {
            ui.add_space(ui_theme::SPACE_XS);
            ui_theme::info_card_frame(ui).show(ui, |ui| {
                    let loaded_dims = self.raw_loaded.as_ref().map(|i| i.dimensions());
                    if let Some((lw, lh)) = loaded_dims {
                        if (lw, lh) != (ow, oh) {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Original ativa: {}×{} px (arquivo: {}×{} px)",
                                    ow, oh, lw, lh
                                ))
                                .small(),
                            );
                        } else {
                            ui.label(
                                egui::RichText::new(format!("Original: {}×{} px", ow, oh)).small(),
                            );
                        }
                    }
                    if let Some((aw, ah)) = self.ai_raw_full.as_ref().map(|i| i.dimensions()) {
                        ui.colored_label(
                            ui_theme::status_ok(ui),
                            egui::RichText::new(format!(
                                "IA atual: {}×{} px ({}x)",
                                aw, ah, self.ai_scale_factor
                            ))
                            .small()
                            .strong(),
                        );
                    }
                    let (in_w, in_h) = if self.ai_chain_mode {
                        self.ai_raw_full
                            .as_ref()
                            .map(|i| i.dimensions())
                            .unwrap_or((ow, oh))
                    } else {
                        (ow, oh)
                    };
                    let src_tag = if self.ai_chain_mode && self.ai_raw_full.is_some() {
                        "sobre IA atual"
                    } else {
                        "sobre Original"
                    };
                    if let Some(s) = self.estimated_model_scale() {
                        ui.colored_label(
                            ui_theme::accent_link(ui),
                            egui::RichText::new(format!(
                                "Próxima saída ({}): {}×{} → {}×{} px ({}x)",
                                src_tag,
                                in_w,
                                in_h,
                                in_w.saturating_mul(s),
                                in_h.saturating_mul(s),
                                s
                            ))
                            .small(),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new(format!(
                                "Entrada IA ({}): {}×{} px",
                                src_tag, in_w, in_h
                            ))
                            .small(),
                        );
                    }
                });
        }

        ui.add_space(ui_theme::SPACE_SM);
        ui_theme::card_frame(ui).show(ui, |ui| {
            ui.label(egui::RichText::new("⚡ Nitidez Rápida Nativa (1x, sem IA)").strong());
            ui.label(
                egui::RichText::new(
                    "Filtro UnsharpMask paralelo direto em Rust: leva poucos segundos mesmo em 8K, mantendo o tamanho original.",
                )
                .small()
                .color(ui_theme::text_muted(ui)),
            );
            let mut unsharp_changed = false;
            unsharp_changed |= ui
                .add(
                    egui::Slider::new(&mut self.unsharp_radius, 0.5..=5.0)
                        .step_by(0.1)
                        .text("Raio (px)"),
                )
                .changed();
            unsharp_changed |= ui
                .add(
                    egui::Slider::new(&mut self.unsharp_percent, 10.0..=300.0)
                        .step_by(5.0)
                        .suffix("%")
                        .text("Força"),
                )
                .changed();
            let mut thresh_u32 = self.unsharp_threshold as u32;
            if ui
                .add(egui::Slider::new(&mut thresh_u32, 0..=20).text("Limiar"))
                .changed()
            {
                self.unsharp_threshold = thresh_u32 as u8;
                unsharp_changed = true;
            }
            if unsharp_changed {
                save_studio_settings(self);
            }
            let can_quick = self.raw_original.is_some() && !self.ai_in_progress;
            let quick_label = if self.ai_chain_mode && self.ai_raw_full.is_some() {
                "⚡ Aplicar Nitidez Rápida sobre IA Atual (1x)"
            } else {
                "⚡ Aplicar Nitidez Rápida (1x)"
            };
            if ui
                .add_enabled(
                    can_quick,
                    egui::Button::new(
                        egui::RichText::new(quick_label)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .min_size([ui.available_width(), 32.0].into())
                    .fill(ui_theme::ACCENT_TEAL),
                )
                .clicked()
            {
                self.start_quick_unsharp(ctx);
            }
        });

        ui.add_space(ui_theme::SPACE_SM);
        ui.label(egui::RichText::new("Modelo ONNX").strong());
        if self.ai_models.is_empty() {
            ui.colored_label(
                ui_theme::status_warn(ui),
                "Nenhum .onnx encontrado em models\\",
            );
        } else {
            let current_name = self
                .ai_models
                .get(self.selected_ai_model)
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("modelo.onnx")
                .to_string();
            egui::ComboBox::from_id_salt("ai_model_combo")
                .width(ui.available_width() - 8.0)
                .selected_text(&current_name)
                .show_ui(ui, |ui| {
                    for (idx, p) in self.ai_models.iter().enumerate() {
                        let name = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("modelo.onnx");
                        ui.selectable_value(&mut self.selected_ai_model, idx, name);
                    }
                });

            if let Some(sel_path) = self.ai_models.get(self.selected_ai_model).cloned() {
                if let Some(info) = find_curated_model_info(&sel_path) {
                    ui_theme::info_card_frame(ui).show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                let (badge_txt, badge_bg) = if info.is_texture {
                                    ("TEXTURA", ui_theme::ACCENT_GREEN)
                                } else {
                                    ("UPSCALE", ui_theme::ACCENT_BLUE)
                                };
                                egui::Frame::none()
                                    .fill(badge_bg)
                                    .rounding(3.0)
                                    .inner_margin(egui::Margin::symmetric(5.0, 1.0))
                                    .show(ui, |ui| {
                                        ui.label(
                                            egui::RichText::new(badge_txt)
                                                .small()
                                                .strong()
                                                .color(Color32::WHITE),
                                        );
                                    });
                                ui.colored_label(
                                    ui_theme::status_warn(ui),
                                    egui::RichText::new(info.tier).small().strong(),
                                );
                                ui.label(egui::RichText::new(info.label).small().strong());
                            });
                            ui.label(
                                egui::RichText::new(info.description)
                                    .small()
                                    .color(ui_theme::text_muted(ui)),
                            );
                        });
                }

                let key = Self::model_scale_key(&sel_path);
                let mut cur_scale = self.ai_model_scales.get(&key).copied().flatten();
                let mut scale_changed = false;
                ui.add_space(3.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label("Escala:");
                    scale_changed |= ui.selectable_value(&mut cur_scale, None, "Nativa").changed();
                    for s in [1u32, 2, 3, 4] {
                        scale_changed |= ui
                            .selectable_value(&mut cur_scale, Some(s), format!("{}x", s))
                            .changed();
                    }
                })
                .response
                .on_hover_text(
                    "Escolha a escala individual para este modelo (Nativa, 1x, 2x, 3x ou 4x). Fica salva separadamente por modelo.",
                );
                if scale_changed {
                    self.ai_model_scales.insert(key, cur_scale);
                    save_studio_settings(self);
                }
            }
        }

        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Escolher .onnx...").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("ONNX Model", &["onnx"])
                    .pick_file()
                {
                    if let Some(pos) = self.ai_models.iter().position(|p| p == &path) {
                        self.selected_ai_model = pos;
                    } else {
                        self.ai_models.push(path);
                        self.selected_ai_model = self.ai_models.len() - 1;
                    }
                }
            }
            if ui.small_button("Pasta models\\").clicked() {
                let dir = default_models_dir();
                let _ = std::fs::create_dir_all(&dir);
                open_file_in_os(&dir);
            }
            if ui.small_button("Recarregar lista").clicked() {
                self.ai_models = discover_onnx_models();
                self.selected_ai_model = 0;
            }
        });

        egui::CollapsingHeader::new("⬇ Modelos Especializados (Textura vs Upscale)")
            .default_open(true)
            .show(ui, |ui| {
                let groups: [(&str, &str, bool, Color32); 2] = [
                    (
                        "Recuperar & Preservar Textura",
                        "Mantém e puxa fibras, linho, papel, madeira e grão — sem plastificar.",
                        true,
                        ui_theme::ACCENT_GREEN,
                    ),
                    (
                        "Upscale (Ampliar & Limpar)",
                        "Amplia com nitidez limpa e remove ruído/compressão JPEG.",
                        false,
                        ui_theme::ACCENT_BLUE,
                    ),
                ];

                for (group_title, group_desc, want_texture, badge_bg) in groups {
                    ui.add_space(ui_theme::SPACE_XS);
                    ui.horizontal_wrapped(|ui| {
                        let tag = if want_texture { "TEXTURA" } else { "UPSCALE" };
                        egui::Frame::none()
                            .fill(badge_bg)
                            .rounding(4.0)
                            .inner_margin(egui::Margin::symmetric(6.0, 2.0))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(tag)
                                        .small()
                                        .strong()
                                        .color(Color32::WHITE),
                                );
                            });
                        ui.label(egui::RichText::new(group_title).strong());
                    });
                    ui.label(
                        egui::RichText::new(group_desc)
                            .small()
                            .color(ui_theme::text_muted(ui)),
                    );
                    ui.add_space(2.0);

                    for &m in CURATED_ONNX_MODELS.iter().filter(|m| m.is_texture == want_texture) {
                        let installed_idx = self.ai_models.iter().position(|p| {
                            p.file_name()
                                .and_then(|n| n.to_str())
                                .map(|n| n.eq_ignore_ascii_case(m.filename))
                                .unwrap_or(false)
                        });
                        let key = m.filename.to_ascii_lowercase();
                        let cur_model_scale = self.ai_model_scales.get(&key).copied().flatten();
                        let is_active = installed_idx == Some(self.selected_ai_model);

                        let card = if is_active {
                            ui_theme::card_active_frame(ui)
                        } else {
                            ui_theme::card_frame(ui)
                        };
                        card.inner_margin(egui::Margin::symmetric(6.0, 5.0))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let badge_txt = if m.is_texture { "TEXTURA" } else { "UPSCALE" };
                                    egui::Frame::none()
                                        .fill(badge_bg)
                                        .rounding(3.0)
                                        .inner_margin(egui::Margin::symmetric(4.0, 1.0))
                                        .show(ui, |ui| {
                                            ui.label(
                                                egui::RichText::new(badge_txt)
                                                    .small()
                                                    .strong()
                                                    .color(Color32::WHITE),
                                            );
                                        });
                                    ui.colored_label(
                                        ui_theme::status_warn(ui),
                                        egui::RichText::new(format!("{} • {}", m.tier, m.approx_size))
                                            .small()
                                            .strong(),
                                    );
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if let Some(idx) = installed_idx {
                                            let use_txt = if is_active { "✔ Ativo" } else { "Usar" };
                                            if ui.small_button(use_txt).clicked() {
                                                self.selected_ai_model = idx;
                                            }
                                        } else {
                                            let busy = self.model_dl_in_progress.is_some();
                                            if ui
                                                .add_enabled(!busy, egui::Button::new("Baixar").small())
                                                .clicked()
                                            {
                                                self.start_model_download(ctx, m);
                                            }
                                        }
                                    });
                                });
                                let label_rt = if is_active {
                                    egui::RichText::new(m.label)
                                        .strong()
                                        .color(ui_theme::accent_link(ui))
                                } else {
                                    egui::RichText::new(m.label).strong()
                                };
                                ui.label(label_rt);
                                ui.label(
                                    egui::RichText::new(m.description)
                                        .small()
                                        .color(ui_theme::text_muted(ui)),
                                );
                                if let Some(idx) = installed_idx {
                                    ui.horizontal(|ui| {
                                        ui.add_space(ui_theme::SPACE_SM);
                                        for (opt, lbl) in [
                                            (None, "Nativa"),
                                            (Some(1u32), "1x"),
                                            (Some(2u32), "2x"),
                                            (Some(3u32), "3x"),
                                            (Some(4u32), "4x"),
                                        ] {
                                            let selected_chip = cur_model_scale == opt;
                                            let btn = if selected_chip {
                                                egui::Button::new(
                                                    egui::RichText::new(lbl)
                                                        .small()
                                                        .color(Color32::WHITE),
                                                )
                                                .fill(if is_active {
                                                    Color32::from_rgb(45, 105, 190)
                                                } else {
                                                    Color32::from_rgb(65, 80, 105)
                                                })
                                            } else {
                                                egui::Button::new(egui::RichText::new(lbl).small())
                                            };
                                            if ui.add(btn).clicked() {
                                                self.selected_ai_model = idx;
                                                self.ai_model_scales.insert(key.clone(), opt);
                                                save_studio_settings(self);
                                            }
                                        }
                                    });
                                }
                            });
                    }
                    ui.add_space(ui_theme::SPACE_XS);
                }
                if let Some(dl_name) = &self.model_dl_in_progress {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(format!("Baixando {}...", dl_name));
                    });
                }
            });

        ui.separator();
        ui.label(egui::RichText::new("Controladores de Execução").strong());

        ui.horizontal(|ui| {
            ui.label("Dispositivo:");
            ui.radio_value(&mut self.ai_backend, AiBackend::Auto, "Auto");
            ui.radio_value(&mut self.ai_backend, AiBackend::DirectML, "GPU DirectML");
            ui.radio_value(&mut self.ai_backend, AiBackend::Cpu, "CPU");
        });

        ui.add_space(ui_theme::SPACE_XS);
        ui.horizontal_wrapped(|ui| {
            ui.label("Bloco (Tile):");
            for t in [128u32, 192, 256, 384, 512] {
                ui.selectable_value(&mut self.ai_tile_size, t, format!("{}px", t));
            }
        });
        ui.label(
            egui::RichText::new("Blocos maiores (256–384) são mais rápidos na GPU; menores (128–192) usam menos VRAM.")
                .small()
                .color(ui_theme::text_muted(ui)),
        );

        ui.add_space(ui_theme::SPACE_XS);
        ui.horizontal_wrapped(|ui| {
            ui.label("Sobreposição:");
            for ov in [8u32, 16, 24, 32] {
                ui.selectable_value(&mut self.ai_overlap, ov, format!("{}px", ov));
            }
        });

        ui.add_space(ui_theme::SPACE_SM);
        if let Some(ai_full) = &self.ai_raw_full {
            ui.checkbox(
                &mut self.ai_chain_mode,
                "Encadear sobre a IA atual (somar passadas)",
            )
            .on_hover_text(
                "Executa o modelo escolhido sobre o resultado atual da IA em vez da foto original. Ideal: 1x primeiro -> 4x depois.",
            );

            let (in_w, in_h) = if self.ai_chain_mode {
                ai_full.dimensions()
            } else {
                self.raw_original
                    .as_ref()
                    .map(|img| img.dimensions())
                    .unwrap_or((0, 0))
            };
            let mp = (in_w as f64 * in_h as f64) / 1_000_000.0;
            let mult_warn = self.selected_model_scale().unwrap_or(4);
            if self.ai_chain_mode && in_w.max(in_h) >= 2000 && mult_warn > 1 {
                let est_w = in_w.saturating_mul(mult_warn);
                let est_h = in_h.saturating_mul(mult_warn);
                let est_mp = (est_w as f64 * est_h as f64) / 1_000_000.0;
                ui_theme::warn_card_frame(ui).show(ui, |ui| {
                        ui.colored_label(
                            ui_theme::status_warn(ui),
                            format!(
                                "⚠ Atenção: a imagem IA atual já tem {}x{} px ({:.1} MP).\nEm {}x a saída irá para {}x{} px (~{:.0} MP — muito pesado na GPU!). Use 'Escala Final: 1x' ou um modelo 1x.",
                                in_w, in_h, mp, mult_warn, est_w, est_h, est_mp
                            ),
                        );
                    });
            }
        }

        ui.add_space(ui_theme::SPACE_SM);
        if self.ai_in_progress {
            let (done, total) = self.ai_progress;
            let frac = if total > 0 {
                done as f32 / total as f32
            } else {
                0.0
            };
            ui.add(
                egui::ProgressBar::new(frac)
                    .text(format!("Processando bloco {}/{}", done, total)),
            );
            ui.add_space(ui_theme::SPACE_XS);
            if ui
                .add(
                    egui::Button::new(
                        egui::RichText::new("✖ Cancelar IA")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .min_size([ui.available_width(), 30.0].into())
                    .fill(Color32::from_rgb(165, 55, 55)),
                )
                .clicked()
            {
                if let Some(flag) = &self.ai_cancel_flag {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        } else {
            let can_ai = self.raw_original.is_some() && !self.ai_models.is_empty();
            let btn_label = if self.ai_chain_mode && self.ai_raw_full.is_some() {
                "🔗 Encadear Passada IA"
            } else {
                "✨ Melhorar Foto com IA"
            };
            let run_btn = ui.add_enabled(
                can_ai,
                egui::Button::new(
                    egui::RichText::new(btn_label)
                        .strong()
                        .color(Color32::WHITE),
                )
                .min_size([ui.available_width(), 34.0].into())
                .fill(Color32::from_rgb(45, 105, 190)),
            );
            if run_btn.clicked() {
                self.start_ai_upscale(ctx);
            }
        }

        ui.separator();
        ui.label(egui::RichText::new("Ajuste Fino Pós-IA (Ao Vivo)").strong());
        let has_ai = self.ai_raw_preview.is_some();
        if !has_ai {
            ui.label(
                egui::RichText::new(
                    "Rode a IA acima para liberar a mistura Antes/Depois e ajustes de luz/cor em tempo real!",
                )
                .small()
                .color(ui_theme::text_muted(ui)),
            );
        } else {
            if let Some(info) = &self.ai_last_info {
                ui.colored_label(ui_theme::status_ok(ui), format!("✔ {}", info));
            }

            let mut ai_adjust_changed = false;
            let mut any_dragging = false;

            let mut strength_pct = self.ai_tone.strength * 100.0;
            let r_str = ui.add(
                egui::Slider::new(&mut strength_pct, 0.0..=100.0)
                    .suffix("%")
                    .text("Força da IA"),
            );
            if r_str.changed() {
                self.ai_tone.strength = (strength_pct / 100.0).clamp(0.0, 1.0);
                ai_adjust_changed = true;
            }
            any_dragging |= r_str.dragged();

            let r_sh = ui.add(
                egui::Slider::new(&mut self.ai_tone.sharpen, 0.0..=1.0).text("Nitidez Extra"),
            );
            ai_adjust_changed |= r_sh.changed();
            any_dragging |= r_sh.dragged();

            let r_br = ui.add(
                egui::Slider::new(&mut self.ai_tone.brightness, -0.35..=0.35).text("Brilho / Luz"),
            );
            ai_adjust_changed |= r_br.changed();
            any_dragging |= r_br.dragged();

            let r_ct = ui.add(
                egui::Slider::new(&mut self.ai_tone.contrast, 0.6..=1.8).text("Contraste"),
            );
            ai_adjust_changed |= r_ct.changed();
            any_dragging |= r_ct.dragged();

            let r_st = ui.add(
                egui::Slider::new(&mut self.ai_tone.saturation, 0.0..=2.0).text("Saturação"),
            );
            ai_adjust_changed |= r_st.changed();
            any_dragging |= r_st.dragged();

            let pointer_down = ctx.input(|i| i.pointer.any_down());
            if ai_adjust_changed {
                if pointer_down || any_dragging {
                    self.history_dirty = true;
                } else {
                    self.record_history_step(None);
                }
                self.refresh_ai_preview_texture(ctx);
            } else if !pointer_down && !any_dragging && self.history_dirty {
                self.record_history_step(None);
            }

            if ui.small_button("Resetar Ajustes IA").clicked() {
                self.ai_tone = AiToneParams::default();
                self.refresh_ai_preview_texture(ctx);
                self.record_history_step(Some("Resetar Ajustes IA".to_string()));
            }

            ui.add_space(ui_theme::SPACE_XS);
            if ui
                .checkbox(
                    &mut self.use_ai_for_pixel,
                    "Usar resultado da IA como entrada da Pixel Art",
                )
                .changed()
            {
                self.refresh_pixel_source(ctx);
            }

            ui.add_space(ui_theme::SPACE_SM);
            ui.horizontal_wrapped(|ui| {
                if ui.button("Ir para Pixel & Vetor →").clicked() {
                    self.active_tab = StudioTab::Pixel;
                }
                if ui.button("Exportar Foto IA →").clicked() {
                    self.export_target = ExportTarget::AiPhoto;
                    self.active_tab = StudioTab::Export;
                }
                if ui.small_button("Descartar IA").clicked() {
                    self.clear_ai_state(ctx);
                    self.record_history_step(Some("Sem IA (Original)".to_string()));
                }
            });

            if !self.ai_versions.is_empty() {
                ui.add_space(ui_theme::SPACE_XS);
                let mut pick_ver: Option<Option<u64>> = None;
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("Versões IA:").small());
                    for ver in &self.ai_versions {
                        let sel = self.current_ai_version_id == Some(ver.id);
                        if ui.selectable_label(sel, format!("IA #{}", ver.id)).on_hover_text(&ver.label).clicked() {
                            pick_ver = Some(Some(ver.id));
                        }
                    }
                });
                if let Some(vid) = pick_ver {
                    self.restore_ai_version_by_id(ctx, vid);
                    self.record_history_step(None);
                }
            }
        }
    }

    fn render_pixel_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut changed = false;

        egui::CollapsingHeader::new("⭐ Meus Presets / Estilos Salvos")
            .default_open(false)
            .show(ui, |ui| {
                let mut delete_idx: Option<usize> = None;
                let mut apply_params: Option<RenderParams> = None;
                for (i, preset) in self.user_presets.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.button(&preset.name).clicked() {
                            apply_params = Some(preset.params.clone());
                        }
                        if !preset.builtin && ui.small_button("✖").on_hover_text("Excluir preset").clicked() {
                            delete_idx = Some(i);
                        }
                    });
                }
                if let Some(p) = apply_params {
                    self.params = p;
                    self.selected_palette_idx = None;
                    changed = true;
                }
                if let Some(idx) = delete_idx {
                    self.user_presets.remove(idx);
                    save_user_presets(&self.user_presets);
                }

                ui.add_space(ui_theme::SPACE_XS);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.new_preset_name)
                            .desired_width(170.0)
                            .hint_text("Nome do novo preset..."),
                    );
                    let can_save = !self.new_preset_name.trim().is_empty();
                    if ui
                        .add_enabled(can_save, egui::Button::new("Salvar Atual"))
                        .clicked()
                    {
                        let name = self.new_preset_name.trim().to_string();
                        self.user_presets.retain(|p| p.builtin || p.name != name);
                        self.user_presets.push(StudioPreset {
                            name,
                            builtin: false,
                            params: self.params.clone(),
                        });
                        save_user_presets(&self.user_presets);
                        self.new_preset_name.clear();
                        self.status_message = "Preset salvo!".to_string();
                    }
                });
            });
        ui.separator();

        if self.ai_raw_preview.is_some() {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Fonte:").strong());
                if ui
                    .selectable_label(self.use_ai_for_pixel, "Foto IA HD")
                    .clicked()
                    && !self.use_ai_for_pixel
                {
                    self.use_ai_for_pixel = true;
                    self.refresh_pixel_source(ctx);
                }
                if ui
                    .selectable_label(!self.use_ai_for_pixel, "Foto Original")
                    .clicked()
                    && self.use_ai_for_pixel
                {
                    self.use_ai_for_pixel = false;
                    self.refresh_pixel_source(ctx);
                }
            });
            ui.separator();
        }

        ui.label(egui::RichText::new("Modo de Processamento").strong());
        ui.horizontal(|ui| {
            changed |= ui
                .radio_value(&mut self.params.mode, AppMode::Photo, "Qualquer Foto")
                .changed();
            changed |= ui
                .radio_value(
                    &mut self.params.mode,
                    AppMode::Snapper,
                    "Grade Automática (Snapper)",
                )
                .changed();
        });

        ui.add_space(ui_theme::SPACE_XS);
        ui.label(egui::RichText::new("Estilo do Vetor & Escala HD").strong());
        ui.horizontal(|ui| {
            changed |= ui
                .radio_value(
                    &mut self.params.output_style,
                    SvgStyle::Orthogonal,
                    "Pixel Quadrado",
                )
                .changed();
            changed |= ui
                .radio_value(
                    &mut self.params.output_style,
                    SvgStyle::SmoothCurves,
                    "Curvas Suaves (HD)",
                )
                .changed();
        });

        if self.params.output_style == SvgStyle::SmoothCurves {
            ui_theme::card_frame(ui)
                .inner_margin(6.0)
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("Controles do Vetor (SVG / PDF / HD)")
                            .small()
                            .strong(),
                    );
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.params.vector_simplify, 0.0..=1.0)
                                .text("Simplificação de Nós (px)"),
                        )
                        .on_hover_text(
                            "0 = todos os nós da borda; 0.08–0.20 = curvas mais limpas e leves mantendo junções sem frestas; >0.4 = mais minimalista",
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.params.vector_smooth_passes, 0..=4)
                                .text("Suavidade da Curva"),
                        )
                        .on_hover_text("Quantidade de passadas de arredondamento antes da geração Bézier")
                        .changed();
                    if let Some(nodes) = self.latest_vector_nodes {
                        ui.label(
                            egui::RichText::new(format!("Nós vetoriais atuais: {}", nodes))
                                .small()
                                .color(ui_theme::accent_link(ui)),
                        );
                    }
                });
        }

        ui.separator();

        if self.params.mode == AppMode::Photo {
            let max_source_dim = self.pixel_source_max_dim().max(16);

            ui.label(egui::RichText::new("Grade & Cores").strong());
            if let Some((iw, ih)) = self.pixel_source_dims() {
                let src_kind = if self.use_ai_for_pixel && self.ai_raw_full.is_some() {
                    "IA HD"
                } else {
                    "Original"
                };
                let grid_part = self
                    .latest_grid_dims
                    .map(|(gw, gh)| format!("  →  Grade: {}×{} px", gw, gh))
                    .unwrap_or_default();
                ui.colored_label(
                    ui_theme::accent_link(ui),
                    egui::RichText::new(format!("Entrada ({}): {}×{} px{}", src_kind, iw, ih, grid_part))
                        .small(),
                );
            }
            changed |= ui
                .add(
                    egui::Slider::new(&mut self.params.target_size, 8..=max_source_dim)
                        .clamping(egui::SliderClamping::Never)
                        .text("Grade (px)"),
                )
                .on_hover_text(
                    "Resolução interna da grade de pixel/vetor (não é o tamanho final do arquivo; você amplia na aba 3. Exportação).",
                )
                .changed();

            ui.horizontal_wrapped(|ui| {
                ui.label("Presets:");
                for preset in [48u32, 96, 160, 256, 512] {
                    if preset <= max_source_dim
                        && ui.small_button(format!("{}", preset)).clicked()
                    {
                        self.params.target_size = preset;
                        changed = true;
                    }
                }
                if ui.small_button("Original").clicked() {
                    self.params.target_size = max_source_dim;
                    changed = true;
                }
            });

            changed |= ui
                .checkbox(
                    &mut self.params.unlimited_colors,
                    "Sem limite de cores (originais)",
                )
                .changed();

            if !self.params.unlimited_colors {
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.params.k_colors, 2..=512)
                            .logarithmic(true)
                            .clamping(egui::SliderClamping::Never)
                            .text("Cores"),
                    )
                    .changed();

                ui.horizontal_wrapped(|ui| {
                    ui.label("Presets:");
                    for k in [8usize, 16, 24, 32, 64, 128, 256, 512] {
                        if ui.small_button(format!("{}", k)).clicked() {
                            self.params.k_colors = k;
                            changed = true;
                        }
                    }
                });
            }

            if !self.params.unlimited_colors || self.params.use_custom_palette {
                ui.add_space(ui_theme::SPACE_XS);
                ui.label(egui::RichText::new("Dithering").strong());
                egui::ComboBox::from_id_salt("dither_combo")
                    .selected_text(dither_label(self.params.dither))
                    .show_ui(ui, |ui| {
                        for mode in [
                            DitherMode::None,
                            DitherMode::Bayer2,
                            DitherMode::Bayer4,
                            DitherMode::Bayer8,
                            DitherMode::FloydSteinberg,
                        ] {
                            changed |= ui
                                .selectable_value(&mut self.params.dither, mode, dither_label(mode))
                                .changed();
                        }
                    });

                if self.params.dither != DitherMode::None {
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.params.dither_strength, 0.0..=1.0)
                                .text("Força Dither"),
                        )
                        .changed();
                }
            }

            ui.separator();
            ui.label(egui::RichText::new("Detalhes & Cor").strong());
            changed |= ui
                .add(egui::Slider::new(&mut self.params.sharpness, 0.0..=1.5).text("Nitidez"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.params.smooth, 0.0..=1.0).text("Suavização"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.params.contrast, 0.5..=2.0).text("Contraste"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.params.saturation, 0.0..=2.0).text("Saturação"))
                .changed();
            changed |= ui
                .add(
                    egui::Slider::new(&mut self.params.despeckle, 0..=8)
                        .text("Limpar Ruído (Despeckle)"),
                )
                .changed();
        } else {
            ui.label(egui::RichText::new("Configuração do Snapper").strong());
            changed |= ui
                .checkbox(
                    &mut self.params.unlimited_colors,
                    "Sem limite de cores (originais)",
                )
                .changed();
            if !self.params.unlimited_colors {
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.params.k_colors, 2..=512)
                            .logarithmic(true)
                            .clamping(egui::SliderClamping::Never)
                            .text("Cores"),
                    )
                    .changed();
            }
            changed |= ui
                .checkbox(
                    &mut self.params.use_pixel_size_override,
                    "Forçar tamanho do pixel",
                )
                .changed();
            if self.params.use_pixel_size_override {
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.params.pixel_size_override, 1.0..=64.0)
                            .text("Pixel (px)"),
                    )
                    .changed();
            }
        }

        ui.separator();
        ui.label(egui::RichText::new("Paleta Fixa / Retrô").strong());
        changed |= ui
            .checkbox(&mut self.params.use_custom_palette, "Usar paleta fixa")
            .changed();

        let selected_preset_label: String = if !self.params.use_custom_palette {
            "Automática (da foto)".to_string()
        } else {
            let cur_hex = self.params.palette_hex.trim();
            if cur_hex == SANZO_WADA_ALL_HEX {
                "Sanzo Wada — Completa (159)".to_string()
            } else if let Some((name, _)) = PRESET_PALETTES.iter().find(|(_, hex)| *hex == cur_hex) {
                (*name).to_string()
            } else if let Some(sw) = self
                .sanzo_wada_active_id
                .and_then(|id| SANZO_WADA_COMBOS.iter().find(|c| c.id == id))
                .or_else(|| SANZO_WADA_COMBOS.iter().find(|c| c.hex == cur_hex))
            {
                let mode_tag = if self.sanzo_wada_tones_per_color == 1 && !self.sanzo_wada_include_neutrals {
                    format!("{} cores", sw.count)
                } else if self.sanzo_wada_include_neutrals {
                    format!("{} tons + neutros", self.sanzo_wada_tones_per_color)
                } else {
                    format!("{} tons", self.sanzo_wada_tones_per_color)
                };
                format!("Sanzo Wada #{:03} ({}): {}", sw.id, mode_tag, sw.name)
            } else {
                "Personalizada (Hex)".to_string()
            }
        };

        egui::ComboBox::from_id_salt("palette_preset_combo")
            .selected_text(&selected_preset_label)
            .show_ui(ui, |ui| {
                if ui
                    .selectable_label(!self.params.use_custom_palette, "Automática (da foto)")
                    .clicked()
                {
                    self.params.use_custom_palette = false;
                    self.sanzo_wada_active_id = None;
                    changed = true;
                }
                ui.separator();
                for &(name, hex) in PRESET_PALETTES {
                    let is_sel =
                        self.params.use_custom_palette && self.params.palette_hex.trim() == hex;
                    if ui.selectable_label(is_sel, name).clicked() {
                        self.params.palette_hex = hex.to_string();
                        self.params.use_custom_palette = true;
                        self.params.unlimited_colors = false;
                        self.sanzo_wada_active_id = None;
                        changed = true;
                    }
                }
                ui.separator();
                let is_sw_all = self.params.use_custom_palette
                    && self.params.palette_hex.trim() == SANZO_WADA_ALL_HEX;
                if ui
                    .selectable_label(is_sw_all, "Sanzo Wada — Completa (159)")
                    .clicked()
                {
                    self.params.palette_hex = SANZO_WADA_ALL_HEX.to_string();
                    self.params.use_custom_palette = true;
                    self.params.unlimited_colors = false;
                    self.sanzo_wada_active_id = None;
                    changed = true;
                }
            });

        if self.params.use_custom_palette {
            if ui
                .add(
                    egui::TextEdit::singleline(&mut self.params.palette_hex)
                        .hint_text("ex: 0d2b45,203c56,544e68,ffecd6"),
                )
                .changed()
            {
                self.sanzo_wada_active_id = None;
                changed = true;
            }
        }

        ui.horizontal_wrapped(|ui| {
            for &(short_name, hex) in &[
                ("Game Boy", "0f380f,306230,8bac0f,9bbc0f"),
                ("1-Bit", "000000,ffffff"),
                ("SLSO8", "0d2b45,203c56,544e68,8d697a,d08159,ffaa5e,ffd4a3,ffecd6"),
                ("PICO-8", "000000,1d2b53,7e2553,008751,ab5236,5f574f,c2c3c7,fff1e8,ff004d,ffa300,ffec27,00e436,29adff,83769c,ff77a8,ffccaa"),
                ("Sweetie 16", "1a1c2c,5d275d,b13e53,ef7d57,ffcd75,a7f070,38b764,257179,29366f,3b5dc9,41a6f6,73eff7,f4f4f4,94b0c2,566c86,333c57"),
                ("Cyberpunk", "0d0221,261447,541388,d90368,ff2a6d,05d9e8,d1f7ff,ffd300"),
                ("Endesga 32", "be4a2f,d77643,ead4aa,e4a672,b86f50,733e39,3e2731,a22633,e43b44,f77622,feae34,fee761,63c74d,3e8948,265c42,193c3e,124e89,0099db,2ce8f5,ffffff,c0cbdc,8b9bb4,5a6988,3a4466,262b44,181425,ff0044,68386c,b55088,f6757a,e8b796,c28569"),
            ] {
                if ui.small_button(short_name).clicked() {
                    self.params.palette_hex = hex.to_string();
                    self.params.use_custom_palette = true;
                    self.params.unlimited_colors = false;
                    self.sanzo_wada_active_id = None;
                    changed = true;
                }
            }
        });

        ui.add_space(ui_theme::SPACE_XS);
        egui::CollapsingHeader::new("Sanzo Wada — 348 Combinações")
            .id_salt("sanzo_wada_browser")
            .default_open(false)
            .show(ui, |ui| {
                let mut sw_opts_changed = false;
                ui.horizontal_wrapped(|ui| {
                    ui.label("Tons/cor:");
                    sw_opts_changed |= ui
                        .selectable_value(&mut self.sanzo_wada_tones_per_color, 1, "1 (Puro)")
                        .changed();
                    sw_opts_changed |= ui
                        .selectable_value(&mut self.sanzo_wada_tones_per_color, 3, "3")
                        .changed();
                    sw_opts_changed |= ui
                        .selectable_value(&mut self.sanzo_wada_tones_per_color, 5, "5")
                        .changed();
                    sw_opts_changed |= ui
                        .selectable_value(&mut self.sanzo_wada_tones_per_color, 7, "7")
                        .changed();
                });
                sw_opts_changed |= ui
                    .checkbox(
                        &mut self.sanzo_wada_include_neutrals,
                        "Neutros harmonizados (papel + contorno)",
                    )
                    .on_hover_text("Adiciona branco/papel, neutro suave e sombra escura harmonizados na temperatura da combinação")
                    .changed();

                if sw_opts_changed {
                    if let Some(active_id) = self.sanzo_wada_active_id {
                        if let Some(combo) = SANZO_WADA_COMBOS.iter().find(|c| c.id == active_id) {
                            self.params.palette_hex = expand_sanzo_wada_palette(
                                combo.rgb,
                                self.sanzo_wada_tones_per_color,
                                self.sanzo_wada_include_neutrals,
                            );
                            self.params.use_custom_palette = true;
                            self.params.unlimited_colors = false;
                            changed = true;
                        }
                    }
                }

                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut self.sanzo_wada_filter_count, 0, "Todas (348)");
                    ui.selectable_value(&mut self.sanzo_wada_filter_count, 2, "2 cores");
                    ui.selectable_value(&mut self.sanzo_wada_filter_count, 3, "3 cores");
                    ui.selectable_value(&mut self.sanzo_wada_filter_count, 4, "4 cores");
                });
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.sanzo_wada_search)
                            .hint_text("Buscar por nº ou nome (ex: 12, Pink, Blue)...")
                            .desired_width(ui.available_width() - 56.0),
                    );
                    if ui.small_button("159").on_hover_text("Aplicar todas as 159 cores do dicionário Sanzo Wada").clicked() {
                        self.params.palette_hex = SANZO_WADA_ALL_HEX.to_string();
                        self.params.use_custom_palette = true;
                        self.params.unlimited_colors = false;
                        self.sanzo_wada_active_id = None;
                        changed = true;
                    }
                });

                let q = self.sanzo_wada_search.trim().to_ascii_lowercase();
                let active_id = self.sanzo_wada_active_id;
                let cur_hex = self.params.palette_hex.trim().to_string();
                egui::ScrollArea::vertical()
                    .id_salt("sanzo_wada_list")
                    .max_height(210.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        for combo in SANZO_WADA_COMBOS {
                            if self.sanzo_wada_filter_count != 0
                                && combo.count != self.sanzo_wada_filter_count
                            {
                                continue;
                            }
                            if !q.is_empty() {
                                let id_str = combo.id.to_string();
                                let id_pad = format!("{:03}", combo.id);
                                if !id_str.contains(&q)
                                    && !id_pad.contains(&q)
                                    && !combo.name.to_ascii_lowercase().contains(&q)
                                {
                                    continue;
                                }
                            }
                            let is_sel = self.params.use_custom_palette
                                && (active_id == Some(combo.id) || cur_hex == combo.hex);
                            let row_res = ui.horizontal(|ui| {
                                for &[r, g, b] in combo.rgb {
                                    let (rect, _) = ui.allocate_exact_size(
                                        Vec2::new(12.0, 12.0),
                                        egui::Sense::hover(),
                                    );
                                    ui.painter().rect_filled(
                                        rect,
                                        2.0,
                                        Color32::from_rgb(r, g, b),
                                    );
                                    ui.painter().rect_stroke(
                                        rect,
                                        2.0,
                                        egui::Stroke::new(0.6_f32, Color32::from_gray(85)),
                                    );
                                }
                                ui.selectable_label(
                                    is_sel,
                                    format!("#{:03} {}", combo.id, combo.name),
                                )
                            });
                            if row_res.inner.clicked() {
                                self.params.palette_hex = expand_sanzo_wada_palette(
                                    combo.rgb,
                                    self.sanzo_wada_tones_per_color,
                                    self.sanzo_wada_include_neutrals,
                                );
                                self.params.use_custom_palette = true;
                                self.params.unlimited_colors = false;
                                self.sanzo_wada_active_id = Some(combo.id);
                                changed = true;
                            }
                        }
                    });
            });

        if !self.latest_palette.is_empty() {
            ui.add_space(ui_theme::SPACE_SM);
            ui.horizontal(|ui| {
                ui.label(format!("Paleta ativa ({} cores):", self.latest_palette.len()));
                ui.label(
                    egui::RichText::new("(clique para editar/mesclar)")
                        .small()
                        .color(ui_theme::text_muted(ui)),
                );
            });
            let max_swatches = 96usize;
            if self.selected_palette_idx.map(|i| i >= self.latest_palette.len()).unwrap_or(false) {
                self.selected_palette_idx = None;
            }
            ui.horizontal_wrapped(|ui| {
                for (idx, &[r, g, b]) in self.latest_palette.iter().take(max_swatches).enumerate() {
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::splat(18.0), egui::Sense::click());
                    ui.painter()
                        .rect_filled(rect, 2.0, Color32::from_rgb(r, g, b));
                    if self.selected_palette_idx == Some(idx) {
                        ui.painter().rect_stroke(
                            rect.expand(1.0),
                            2.0,
                            egui::Stroke::new(2.0, Color32::WHITE),
                        );
                    }
                    if resp
                        .clone()
                        .on_hover_text(format!("#{:02x}{:02x}{:02x} — clique para editar", r, g, b))
                        .clicked()
                    {
                        self.selected_palette_idx = if self.selected_palette_idx == Some(idx) {
                            None
                        } else {
                            Some(idx)
                        };
                    }
                }
            });
            if self.latest_palette.len() > max_swatches {
                ui.label(format!(
                    "(+ {} cores ocultas na visualização)",
                    self.latest_palette.len() - max_swatches
                ));
            }

            if let Some(sel_idx) = self.selected_palette_idx {
                if let Some(&orig_rgb) = self.latest_palette.get(sel_idx) {
                    let mut rgb = orig_rgb;
                    let can_remove = self.latest_palette.len() > 2;
                    ui_theme::card_frame(ui)
                        .inner_margin(6.0)
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(format!("Cor #{}:", sel_idx + 1));
                                if ui.color_edit_button_srgb(&mut rgb).changed() {
                                    let mut pal = self.latest_palette.clone();
                                    pal[sel_idx] = rgb;
                                    self.params.palette_hex = palette_to_hex(&pal);
                                    self.params.use_custom_palette = true;
                                    self.params.unlimited_colors = false;
                                    changed = true;
                                }
                                ui.label(format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]));
                                if ui
                                    .add_enabled(can_remove, egui::Button::new("Mesclar / Remover").small())
                                    .on_hover_text("Remove esta cor; os pixels assumem a cor restante mais próxima")
                                    .clicked()
                                {
                                    let mut pal = self.latest_palette.clone();
                                    pal.remove(sel_idx);
                                    self.params.palette_hex = palette_to_hex(&pal);
                                    self.params.use_custom_palette = true;
                                    self.params.unlimited_colors = false;
                                    self.selected_palette_idx = None;
                                    changed = true;
                                }
                                if ui.small_button("+ Duplicar").clicked() {
                                    let mut pal = self.latest_palette.clone();
                                    pal.push(rgb);
                                    self.params.palette_hex = palette_to_hex(&pal);
                                    self.params.use_custom_palette = true;
                                    self.params.unlimited_colors = false;
                                    self.selected_palette_idx = Some(pal.len() - 1);
                                    changed = true;
                                }
                            });
                        });
                }
            }
        }

        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Restaurar Padrões").clicked() {
                self.params = RenderParams::default();
                self.selected_palette_idx = None;
                changed = true;
            }
            if ui.button("Ir para Exportação →").clicked() {
                self.export_target = ExportTarget::PixelVector;
                self.active_tab = StudioTab::Export;
            }
        });

        let pointer_down = ctx.input(|i| i.pointer.any_down());
        if changed {
            if pointer_down {
                self.history_dirty = true;
            } else {
                self.record_history_step(None);
            }
            self.schedule_render();
        } else if !pointer_down && self.history_dirty {
            self.record_history_step(None);
        }
    }

    fn trigger_vectorize_pro(&mut self, ctx: &egui::Context) {
        self.sync_recolor_full();
        let src_rgba: Option<RgbaImage> = if self.vector_use_ai_source && self.ai_raw_full.is_some()
        {
            self.current_ai_render_source().map(|s| {
                let mut cache = None;
                s.resolve(&mut cache).to_rgba8()
            })
        } else {
            self.raw_original.as_ref().map(|img| img.to_rgba8())
        };

        let Some(src_img) = src_rgba else {
            return;
        };

        self.vector_job_counter = self.vector_job_counter.wrapping_add(1);
        let job_id = self.vector_job_counter;
        self.vector_latest_job_id = job_id;
        self.vector_in_progress = true;
        self.status_message = "Analisando imagem e vetorizando (Melhor Caminho)...".to_string();

        let opts = self.vector_opts;
        let tx = self.vector_tx.clone();
        let ctx_clone = ctx.clone();

        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                vectorize_pro(&src_img, opts).map_err(|e| e.to_string())
            }))
            .unwrap_or_else(|_| Err("Erro interno inesperado na vetorização Pro.".to_string()));
            let _ = tx.send(VectorWorkerMsg { job_id, outcome });
            ctx_clone.request_repaint();
        });
    }

    fn refresh_vector_wireframe(&mut self, ctx: &egui::Context) {
        let Some(res) = &self.vector_result else {
            return;
        };
        let (ww, wh) = res.work_dims;
        let pw = res.preview_rgba.width();
        let ph = res.preview_rgba.height();
        if let Ok(wf) = render_cubic_layers_rgba(&res.layers, ww, wh, pw, ph, true) {
            let arc = Arc::new(wf);
            self.vector_wireframe_tex = Some(ctx.load_texture(
                "vector_pro_wireframe",
                rgba_to_color_image(&arc),
                TextureOptions::LINEAR,
            ));
            self.vector_wireframe_rgba = Some(arc);
        }
    }

    fn default_vector_stem(&self) -> String {
        self.source_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("vetor")
            .to_string()
    }

    fn save_vector_svg(&mut self) {
        self.save_vector_svg_to(None);
    }

    fn save_vector_svg_to(&mut self, quick_dir: Option<PathBuf>) {
        let Some(res) = &self.vector_result else {
            return;
        };
        let stem = self.default_vector_stem();
        let file_name = format!("{}_vetor.svg", stem);
        let chosen_path = if let Some(dir) = quick_dir {
            Some(dir.join(&file_name))
        } else {
            let mut dialog = rfd::FileDialog::new()
                .add_filter("SVG Vetorial", &["svg"])
                .set_file_name(&file_name);
            if let Some(dir) = &self.quick_export_dir {
                dialog = dialog.set_directory(dir);
            }
            dialog.save_file()
        };
        if let Some(path) = chosen_path {
            match std::fs::write(&path, res.svg.as_bytes()) {
                Ok(_) => {
                    if self.quick_export_dir.is_none() {
                        if let Some(parent) = path.parent() {
                            self.quick_export_dir = Some(parent.to_path_buf());
                            save_studio_settings(self);
                        }
                    }
                    self.status_message = format!("SVG salvo em {}", path.display());
                    self.export_toast = Some(ExportToast {
                        ok: true,
                        title: "SVG Vetorial salvo!".to_string(),
                        detail: format!(
                            "{} • {} cores • {} nós • {:.1} KB",
                            path.file_name().and_then(|n| n.to_str()).unwrap_or("vetor.svg"),
                            res.color_count,
                            res.node_count,
                            res.svg_bytes as f64 / 1024.0
                        ),
                        primary_path: Some(path),
                    });
                }
                Err(e) => {
                    self.error_message = Some(format!("Erro ao salvar SVG: {}", e));
                }
            }
        }
    }

    fn save_vector_pdf(&mut self) {
        let Some(res) = &self.vector_result else {
            return;
        };
        let stem = self.default_vector_stem();
        let mut dialog = rfd::FileDialog::new()
            .add_filter("PDF Vetorial", &["pdf"])
            .set_file_name(format!("{}_vetor.pdf", stem));
        if let Some(dir) = &self.quick_export_dir {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.save_file() {
            let pdf_bytes = build_vector_pro_pdf(res);
            match std::fs::write(&path, &pdf_bytes) {
                Ok(_) => {
                    self.status_message = format!("PDF Vetorial salvo em {}", path.display());
                    self.export_toast = Some(ExportToast {
                        ok: true,
                        title: "PDF Vetorial salvo!".to_string(),
                        detail: format!(
                            "{} • {:.1} KB",
                            path.file_name().and_then(|n| n.to_str()).unwrap_or("vetor.pdf"),
                            pdf_bytes.len() as f64 / 1024.0
                        ),
                        primary_path: Some(path),
                    });
                }
                Err(e) => {
                    self.error_message = Some(format!("Erro ao salvar PDF: {}", e));
                }
            }
        }
    }

    fn copy_vector_svg_text(&mut self) {
        let Some(res) = &self.vector_result else {
            return;
        };
        match arboard::Clipboard::new().and_then(|mut cb| cb.set_text(res.svg.clone())) {
            Ok(_) => {
                self.status_message = format!(
                    "Código SVG copiado ({:.1} KB) — cole direto no Illustrator, Figma ou editor!",
                    res.svg_bytes as f64 / 1024.0
                );
            }
            Err(e) => {
                self.error_message = Some(format!("Erro ao copiar SVG: {}", e));
            }
        }
    }

    fn render_vector_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.label(
            egui::RichText::new("Vetorizador Pro (Bézier Cúbica)")
                .strong()
                .size(14.0),
        );
        ui.label(
            egui::RichText::new(
                "Jogue qualquer imagem: o motor analisa o estilo, limpa ruído/halos AA e gera curvas cúbicas (C) sem frestas.",
            )
            .small()
            .color(ui_theme::text_muted(ui)),
        );
        ui.add_space(ui_theme::SPACE_SM);

        if self.raw_original.is_none() {
            ui_theme::info_card_frame(ui).show(ui, |ui| {
                ui.label(egui::RichText::new("Nenhuma imagem carregada").strong());
                ui.label(
                    egui::RichText::new("Arraste uma imagem para a janela, aperte Ctrl+V ou clique abaixo:")
                        .small()
                        .color(ui_theme::text_muted(ui)),
                );
                ui.add_space(ui_theme::SPACE_SM);
                if ui
                    .add_sized(
                        [ui.available_width(), 34.0],
                        egui::Button::new(
                            egui::RichText::new("Abrir Imagem para Vetorizar...")
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(ui_theme::ACCENT_VECTOR)
                        .rounding(ui_theme::RADIUS_MD),
                    )
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Imagens", &["png", "jpg", "jpeg", "webp", "tif", "tiff"])
                        .pick_file()
                    {
                        self.load_image_from_path(ctx, path);
                    }
                }
            });
            return;
        }

        let mut needs_retrace = false;

        // Primary action / status
        if self.vector_in_progress {
            ui_theme::info_card_frame(ui).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        egui::RichText::new("Calculando melhor caminho e ajustando curvas...")
                            .strong(),
                    );
                });
            });
        } else if ui
            .add_sized(
                [ui.available_width(), 34.0],
                egui::Button::new(
                    egui::RichText::new("Vetorizar Agora (Melhor Caminho)")
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(ui_theme::ACCENT_VECTOR)
                .rounding(ui_theme::RADIUS_MD),
            )
            .clicked()
        {
            needs_retrace = true;
        }

        ui.add_space(ui_theme::SPACE_SM);

        // Auto diagnostic card
        if let Some(res) = &self.vector_result {
            ui_theme::info_card_frame(ui).show(ui, |ui| {
                ui.label(
                    egui::RichText::new(format!("Caminho escolhido: {}", res.plan.detected_kind))
                        .strong()
                        .color(ui_theme::status_ok(ui)),
                );
                ui.label(
                    egui::RichText::new(&res.plan.summary)
                        .small()
                        .color(ui_theme::text_muted(ui)),
                );
                ui.add_space(ui_theme::SPACE_XS);
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new(format!("Cores: {}", res.color_count)).small());
                    ui.label(egui::RichText::new("•").small().color(ui_theme::text_muted(ui)));
                    ui.label(egui::RichText::new(format!("Formas: {}", res.path_count)).small());
                    ui.label(egui::RichText::new("•").small().color(ui_theme::text_muted(ui)));
                    ui.label(
                        egui::RichText::new(format!(
                            "Nós: {} ({}C / {}L)",
                            res.node_count, res.cubic_count, res.line_count
                        ))
                        .small(),
                    );
                    ui.label(egui::RichText::new("•").small().color(ui_theme::text_muted(ui)));
                    ui.label(
                        egui::RichText::new(format!(
                            "SVG: {:.1} KB ({} ms)",
                            res.svg_bytes as f64 / 1024.0,
                            res.elapsed_ms
                        ))
                        .small(),
                    );
                });
            });
            ui.add_space(ui_theme::SPACE_SM);
        }

        // Preset & Options card
        ui_theme::card_frame(ui).show(ui, |ui| {
            ui.label(egui::RichText::new("Caminho / Perfil").strong());
            egui::ComboBox::from_id_salt("vector_preset_combo")
                .width(ui.available_width())
                .selected_text(self.vector_opts.preset.label())
                .show_ui(ui, |ui| {
                    for preset in VectorPreset::ALL {
                        if ui
                            .selectable_value(&mut self.vector_opts.preset, preset, preset.label())
                            .changed()
                        {
                            needs_retrace = true;
                        }
                    }
                });

            ui.add_space(ui_theme::SPACE_SM);

            // Colors: Auto or Manual
            let mut auto_colors = self.vector_opts.colors.is_none();
            if ui
                .checkbox(&mut auto_colors, "Cores automáticas (recomendado)")
                .changed()
            {
                if auto_colors {
                    self.vector_opts.colors = None;
                } else {
                    let fallback = self
                        .vector_result
                        .as_ref()
                        .map(|r| r.plan.resolved_colors)
                        .unwrap_or(12);
                    self.vector_opts.colors = Some(fallback);
                }
                needs_retrace = true;
            }
            if let Some(ref mut k) = self.vector_opts.colors {
                let mut k_u32 = *k as u32;
                let resp = ui.add(
                    egui::Slider::new(&mut k_u32, 2..=64)
                        .text("Qtd. de cores"),
                );
                if resp.changed() {
                    *k = k_u32 as usize;
                }
                if resp.drag_stopped() || (resp.changed() && !ctx.input(|i| i.pointer.any_down())) {
                    needs_retrace = true;
                }
            }

            ui.add_space(ui_theme::SPACE_XS);

            let prec_resp = ui.add(
                egui::Slider::new(&mut self.vector_opts.curve_precision, 0.0..=1.0)
                    .text("Precisão das curvas"),
            );
            if prec_resp.drag_stopped()
                || (prec_resp.changed() && !ctx.input(|i| i.pointer.any_down()))
            {
                needs_retrace = true;
            }

            let corner_resp = ui.add(
                egui::Slider::new(&mut self.vector_opts.corner_sharpness, 0.0..=1.0)
                    .text("Cantos vivos"),
            );
            if corner_resp.drag_stopped()
                || (corner_resp.changed() && !ctx.input(|i| i.pointer.any_down()))
            {
                needs_retrace = true;
            }

            let speckle_resp = ui.add(
                egui::Slider::new(&mut self.vector_opts.speckle_cleanup, 0..=64)
                    .text("Limpar ruído (0=Auto)"),
            );
            if speckle_resp.drag_stopped()
                || (speckle_resp.changed() && !ctx.input(|i| i.pointer.any_down()))
            {
                needs_retrace = true;
            }

            ui.add_space(ui_theme::SPACE_XS);
            if ui
                .checkbox(
                    &mut self.vector_opts.remove_background,
                    "Remover fundo sólido das bordas (SVG transparente)",
                )
                .changed()
            {
                needs_retrace = true;
            }

            if self.ai_raw_full.is_some() {
                if ui
                    .checkbox(
                        &mut self.vector_use_ai_source,
                        "Usar imagem melhorada pela IA (HD)",
                    )
                    .changed()
                {
                    needs_retrace = true;
                }
            }

            if ui
                .checkbox(
                    &mut self.vector_wireframe,
                    "Ver contornos e nós (Wireframe)",
                )
                .changed()
            {
                if self.vector_wireframe && self.vector_wireframe_tex.is_none() {
                    self.refresh_vector_wireframe(ctx);
                }
            }
        });

        ui.add_space(ui_theme::SPACE_SM);

        // Direct Export Card
        let has_vec = self.vector_result.is_some() && !self.vector_in_progress;
        ui_theme::card_frame(ui).show(ui, |ui| {
            ui.label(egui::RichText::new("Exportar Vetor").strong());
            ui.add_space(ui_theme::SPACE_XS);
            ui.add_enabled_ui(has_vec, |ui| {
                if ui
                    .add_sized(
                        [ui.available_width(), 34.0],
                        egui::Button::new(
                            egui::RichText::new("Salvar SVG Vetorial (.svg)")
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(ui_theme::ACCENT_GREEN)
                        .rounding(ui_theme::RADIUS_MD),
                    )
                    .clicked()
                {
                    self.save_vector_svg();
                }
                ui.add_space(ui_theme::SPACE_XS);
                ui.columns(2, |cols| {
                    if cols[0]
                        .add_sized(
                            [cols[0].available_width(), 28.0],
                            egui::Button::new("Salvar PDF Vetorial"),
                        )
                        .clicked()
                    {
                        self.save_vector_pdf();
                    }
                    if cols[1]
                        .add_sized(
                            [cols[1].available_width(), 28.0],
                            egui::Button::new("Copiar SVG"),
                        )
                        .clicked()
                    {
                        self.copy_vector_svg_text();
                    }
                });
            });
        });

        ui.add_space(ui_theme::SPACE_XS);
        if ui.button("Restaurar Auto (Padrão)").clicked() {
            self.vector_opts = VectorProOptions::default();
            self.vector_wireframe = false;
            needs_retrace = true;
        }

        if needs_retrace {
            self.trigger_vectorize_pro(ctx);
        }
    }

    fn render_export_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.label(egui::RichText::new("O que exportar").strong());
        let has_ai = self.ai_raw_full.is_some();
        ui.horizontal(|ui| {
            ui.radio_value(
                &mut self.export_target,
                ExportTarget::PixelVector,
                "Arte Pixel / Vetor",
            );
            ui.add_enabled_ui(has_ai, |ui| {
                ui.radio_value(
                    &mut self.export_target,
                    ExportTarget::AiPhoto,
                    "Foto IA (HD Realista)",
                );
            });
        });

        ui.separator();
        let mut cmyk_changed = false;
        ui_theme::card_frame(ui).show(ui, |ui| {
            ui.label(egui::RichText::new("Cor e Impressão CMYK (TIFF ICC)").strong());
                ui.horizontal_wrapped(|ui| {
                    ui.label("Espaço do TIFF:");
                    cmyk_changed |= ui
                        .selectable_value(&mut self.color_space_mode, ColorSpaceMode::Rgb, "RGB (Tela)")
                        .changed();
                    cmyk_changed |= ui
                        .selectable_value(&mut self.color_space_mode, ColorSpaceMode::Cmyk, "CMYK (Gráfica ICC)")
                        .changed();
                });

                let profile_label = self.cmyk_options.profile.display_name();
                ui.horizontal_wrapped(|ui| {
                    ui.label("Perfil ICC:");
                    egui::ComboBox::from_id_salt("cmyk_profile_combo")
                        .selected_text(&profile_label)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_value(
                                    &mut self.cmyk_options.profile,
                                    CmykProfileSpec::Fogra39,
                                    "FOGRA39 (ISO Coated v2 300%)",
                                )
                                .changed()
                            {
                                cmyk_changed = true;
                            }
                            if ui
                                .selectable_value(
                                    &mut self.cmyk_options.profile,
                                    CmykProfileSpec::SwopV2,
                                    "SWOP v2 (CGATS001)",
                                )
                                .changed()
                            {
                                cmyk_changed = true;
                            }
                            if ui.button("Carregar .icc / .icm...").clicked() {
                                if let Some(path) = rfd::FileDialog::new()
                                    .add_filter("Perfil ICC / ICM", &["icc", "icm"])
                                    .pick_file()
                                {
                                    let candidate = CmykProfileSpec::CustomPath(
                                        path.to_string_lossy().into_owned(),
                                    );
                                    match candidate.validate_cmyk() {
                                        Ok(()) => {
                                            self.cmyk_options.profile = candidate;
                                            self.soft_proof_error = None;
                                            self.error_message = None;
                                            cmyk_changed = true;
                                        }
                                        Err(err) => {
                                            self.error_message = Some(err.clone());
                                            self.export_toast = Some(ExportToast {
                                                ok: false,
                                                title: "Perfil ICC inválido".to_string(),
                                                detail: err,
                                                primary_path: None,
                                            });
                                        }
                                    }
                                }
                            }
                        });
                });

                ui.horizontal_wrapped(|ui| {
                    ui.label("Conversão:");
                    cmyk_changed |= ui
                        .selectable_value(
                            &mut self.cmyk_options.intent,
                            CmykIntent::RelativeColorimetric,
                            "Colorimétrico Relativo",
                        )
                        .changed();
                    cmyk_changed |= ui
                        .selectable_value(
                            &mut self.cmyk_options.intent,
                            CmykIntent::Perceptual,
                            "Perceptual",
                        )
                        .changed();
                });

                ui.horizontal_wrapped(|ui| {
                    ui.add_enabled_ui(
                        self.cmyk_options.intent == CmykIntent::RelativeColorimetric,
                        |ui| {
                            cmyk_changed |= ui
                                .checkbox(
                                    &mut self.cmyk_options.black_point_compensation,
                                    "BPC (Ponto Preto)",
                                )
                                .on_hover_text("Preserva detalhes nas sombras convertendo preto RGB ao preto real do papel")
                                .changed();
                        },
                    );
                    ui.label("Papel (alfa):");
                    if ui.color_edit_button_srgb(&mut self.cmyk_options.paper_color).changed() {
                        cmyk_changed = true;
                    }
                });

                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.soft_proof_enabled, "Ativar Prova CMYK na tela");
                    if self.soft_proof_enabled {
                        ui.checkbox(&mut self.soft_proof_gamut_warning, "Alertar fora de gama");
                    }
                });
            });
        if cmyk_changed {
            save_studio_settings(self);
        }

        ui.separator();
        let can_export = self.raw_original.is_some() && self.export_in_progress.is_none();
        let tiff_is_cmyk = self.color_space_mode == ColorSpaceMode::Cmyk;

        if self.export_target == ExportTarget::PixelVector {
            ui.label(egui::RichText::new("Tamanho de Saída (Pixels)").strong());
            ui.add(
                egui::Slider::new(&mut self.export_scale, 1..=64)
                    .clamping(egui::SliderClamping::Never)
                    .text("Escala"),
            );

            ui.horizontal_wrapped(|ui| {
                if ui.small_button("1x").clicked() {
                    self.export_scale = 1;
                }
                if ui.small_button("2x").clicked() {
                    self.export_scale = 2;
                }
                if ui.small_button("4x").clicked() {
                    self.export_scale = 4;
                }
                if self.pixel_source_dims().is_some()
                    && ui
                        .small_button("Original")
                        .on_hover_text("Ajusta a escala para sair próximo ao tamanho da imagem de entrada")
                        .clicked()
                {
                    self.apply_print_target_px(self.pixel_source_max_dim());
                }
                if ui.small_button("Full HD").clicked() {
                    self.apply_print_target_px(1920);
                }
                if ui.small_button("4K").clicked() {
                    self.apply_print_target_px(3840);
                }
            });

            if let Some((gw, gh)) = self.latest_grid_dims {
                let (rx, ry) = self.export_tile_repeat.dims();
                let out_w = gw * self.export_scale * rx;
                let out_h = gh * self.export_scale * ry;
                let style_name = match self.params.output_style {
                    SvgStyle::Orthogonal => "Pixel Quadrado",
                    SvgStyle::SmoothCurves => "Curvas Suaves (HD)",
                };
                let src_line = self.pixel_source_dims().map(|(iw, ih)| {
                    let kind = if self.use_ai_for_pixel && self.ai_raw_full.is_some() {
                        "IA HD"
                    } else {
                        "Original"
                    };
                    format!("Entrada usada ({}): {}×{} px", kind, iw, ih)
                });
                ui.add_space(ui_theme::SPACE_XS);
                ui.horizontal_wrapped(|ui| {
                    ui.label("Repetição (Tile):");
                    ui.selectable_value(&mut self.export_tile_repeat, ExportTileRepeat::Single1x1, "1×1 (Normal)");
                    ui.selectable_value(&mut self.export_tile_repeat, ExportTileRepeat::Grid2x2, "2×2");
                    ui.selectable_value(&mut self.export_tile_repeat, ExportTileRepeat::Grid3x3, "3×3");
                });
                ui.add_space(ui_theme::SPACE_XS);
                ui_theme::card_frame(ui).show(ui, |ui| {
                    if let Some(line) = src_line {
                        ui.label(line);
                    }
                    ui.label(format!("Grade base: {}×{} px ({} cores)", gw, gh, self.latest_palette.len()));
                    ui.colored_label(
                        ui_theme::status_ok(ui),
                        egui::RichText::new(format!(
                            "Arquivo PNG/TIFF/JPG ({}x): {}×{} px",
                            self.export_scale, out_w, out_h
                        ))
                        .strong(),
                    );
                    ui.label(format!("SVG / PDF: Vetor infinito ({})", style_name));
                });
            }

            ui.add_space(ui_theme::SPACE_SM);
            ui.add(
                egui::Slider::new(&mut self.jpeg_quality, 70..=100)
                    .suffix("%")
                    .text("Qualidade JPEG"),
            );

            ui.add_space(ui_theme::SPACE_SM);
            ui.label(egui::RichText::new("Salvar escolhendo destino").strong());
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(can_export, egui::Button::new("Salvar PNG..."))
                    .clicked()
                {
                    self.start_export(ctx, ExportKind::Png, None);
                }
                let tiff_btn_lbl = if tiff_is_cmyk {
                    "Salvar TIFF (CMYK)..."
                } else {
                    "Salvar TIFF..."
                };
                if ui
                    .add_enabled(can_export, egui::Button::new(tiff_btn_lbl))
                    .on_hover_text(if tiff_is_cmyk {
                        "TIFF LZW em CMYK8 com perfil ICC embutido (pronto para gráfica)"
                    } else {
                        "Lossless sem perda, rápido para imagens e impressões grandes"
                    })
                    .clicked()
                {
                    self.start_export(ctx, ExportKind::Tiff, None);
                }
                if ui
                    .add_enabled(can_export, egui::Button::new("Salvar JPEG..."))
                    .clicked()
                {
                    self.start_export(ctx, ExportKind::Jpg, None);
                }
                if ui
                    .add_enabled(can_export, egui::Button::new("Salvar SVG..."))
                    .clicked()
                {
                    self.start_export(ctx, ExportKind::Svg, None);
                }
                if ui
                    .add_enabled(can_export, egui::Button::new("Salvar PDF Vetor..."))
                    .clicked()
                {
                    self.start_export(ctx, ExportKind::Pdf, None);
                }
            });
            ui.add_space(ui_theme::SPACE_XS);
            if ui
                .add_enabled(
                    can_export,
                    egui::Button::new(
                        egui::RichText::new("Exportar Tudo (PNG + SVG + PDF)")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .min_size([ui.available_width(), 32.0].into())
                    .fill(ui_theme::ACCENT_GREEN),
                )
                .clicked()
            {
                self.start_export(ctx, ExportKind::All, None);
            }
        } else {
            // Exporting AI-enhanced realistic photo directly
            ui.horizontal_wrapped(|ui| {
                ui.label("Repetição (Tile):");
                ui.selectable_value(&mut self.export_tile_repeat, ExportTileRepeat::Single1x1, "1×1 (Normal)");
                ui.selectable_value(&mut self.export_tile_repeat, ExportTileRepeat::Grid2x2, "2×2");
                ui.selectable_value(&mut self.export_tile_repeat, ExportTileRepeat::Grid3x3, "3×3");
            });
            if let Some(ai_full) = &self.ai_raw_full {
                let (aw, ah) = ai_full.dimensions();
                let (rx, ry) = self.export_tile_repeat.dims();
                ui_theme::card_frame(ui).show(ui, |ui| {
                    if let Some((ow, oh)) = self.raw_original.as_ref().map(|i| i.dimensions()) {
                        ui.label(format!("Original ativa: {}×{} px", ow, oh));
                    }
                    ui.colored_label(
                        ui_theme::status_ok(ui),
                        egui::RichText::new(format!(
                            "Foto IA final: {}×{} px ({}x)",
                            aw * rx,
                            ah * ry,
                            self.ai_scale_factor
                        ))
                        .strong(),
                    );
                    ui.label(format!("Força da IA: {:.0}%", self.ai_tone.strength * 100.0));
                });
            }
            ui.add_space(ui_theme::SPACE_SM);
            ui.add(
                egui::Slider::new(&mut self.jpeg_quality, 70..=100)
                    .suffix("%")
                    .text("Qualidade JPEG"),
            );
            ui.add_space(ui_theme::SPACE_SM);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(can_export && has_ai, egui::Button::new("Salvar Foto IA (PNG)..."))
                    .clicked()
                {
                    self.start_export(ctx, ExportKind::AiPng, None);
                }
                let ai_tiff_lbl = if tiff_is_cmyk {
                    "Salvar Foto IA (TIFF CMYK)..."
                } else {
                    "Salvar Foto IA (TIFF)..."
                };
                if ui
                    .add_enabled(can_export && has_ai, egui::Button::new(ai_tiff_lbl))
                    .on_hover_text(if tiff_is_cmyk {
                        "Salva Foto IA em TIFF CMYK8 LZW com perfil ICC embutido"
                    } else {
                        "Salva em TIFF lossless (rápido para arquivos grandes e Photoshop/gráfica)"
                    })
                    .clicked()
                {
                    self.start_export(ctx, ExportKind::AiTiff, None);
                }
                if ui
                    .add_enabled(can_export && has_ai, egui::Button::new("Salvar Foto IA (JPEG)..."))
                    .clicked()
                {
                    self.start_export(ctx, ExportKind::AiJpg, None);
                }
            });
        }

        // Quick 1-click export folder
        ui.separator();
        ui.label(egui::RichText::new("Exportação Rápida (1 Clique)").strong());
        let folder_label = self
            .quick_export_dir
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("Escolher pasta...")
            .to_string();
        ui.horizontal(|ui| {
            ui.label(format!("Pasta: {}", folder_label));
            if ui.small_button("Alterar...").clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    self.quick_export_dir = Some(dir);
                    save_studio_settings(self);
                }
            }
        });
        if let Some(dir) = self.quick_export_dir.clone() {
            let quick_hint = "Salva direto na pasta rápida (sobrescreve se já existir com o mesmo nome)";
            ui.horizontal_wrapped(|ui| {
                if self.export_target == ExportTarget::PixelVector {
                    if ui
                        .add_enabled(can_export, egui::Button::new("⚡ Salvar PNG"))
                        .on_hover_text(quick_hint)
                        .clicked()
                    {
                        self.start_export(ctx, ExportKind::Png, Some(dir.clone()));
                    }
                    let quick_tiff_lbl = if tiff_is_cmyk {
                        "⚡ Salvar TIFF CMYK"
                    } else {
                        "⚡ Salvar TIFF"
                    };
                    if ui
                        .add_enabled(can_export, egui::Button::new(quick_tiff_lbl))
                        .on_hover_text(quick_hint)
                        .clicked()
                    {
                        self.start_export(ctx, ExportKind::Tiff, Some(dir.clone()));
                    }
                    if ui
                        .add_enabled(can_export, egui::Button::new("⚡ Salvar SVG"))
                        .on_hover_text(quick_hint)
                        .clicked()
                    {
                        self.start_export(ctx, ExportKind::Svg, Some(dir.clone()));
                    }
                    if ui
                        .add_enabled(can_export, egui::Button::new("⚡ Salvar PDF"))
                        .on_hover_text(quick_hint)
                        .clicked()
                    {
                        self.start_export(ctx, ExportKind::Pdf, Some(dir.clone()));
                    }
                } else if has_ai {
                    if ui
                        .add_enabled(can_export, egui::Button::new("⚡ Salvar Foto IA PNG"))
                        .on_hover_text(quick_hint)
                        .clicked()
                    {
                        self.start_export(ctx, ExportKind::AiPng, Some(dir.clone()));
                    }
                    if ui
                        .add_enabled(can_export, egui::Button::new("⚡ Salvar Foto IA JPEG"))
                        .on_hover_text(quick_hint)
                        .clicked()
                    {
                        self.start_export(ctx, ExportKind::AiJpg, Some(dir.clone()));
                    }
                    let quick_ai_tiff_lbl = if tiff_is_cmyk {
                        "⚡ Salvar Foto IA TIFF CMYK"
                    } else {
                        "⚡ Salvar Foto IA TIFF"
                    };
                    if ui
                        .add_enabled(can_export, egui::Button::new(quick_ai_tiff_lbl))
                        .on_hover_text(quick_hint)
                        .clicked()
                    {
                        self.start_export(ctx, ExportKind::AiTiff, Some(dir));
                    }
                }
            });
        }

        ui.separator();
        egui::CollapsingHeader::new("Processamento em Lote (Várias Fotos)")
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Escolher Fotos...").clicked() {
                        if let Some(files) = rfd::FileDialog::new()
                            .add_filter("Imagens", &["png", "jpg", "jpeg", "webp", "tif", "tiff"])
                            .pick_files()
                        {
                            self.batch_files = files;
                        }
                    }
                    if ui.button("Pasta Saída...").clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.batch_out_dir = Some(dir);
                        }
                    }
                });

                let out_name = self
                    .batch_out_dir
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .unwrap_or("(nenhuma)");
                ui.label(
                    egui::RichText::new(format!(
                        "{} fotos selecionadas  •  Saída: {}",
                        self.batch_files.len(),
                        out_name
                    ))
                    .small(),
                );

                egui::ComboBox::from_id_salt("batch_format_combo")
                    .selected_text(self.batch_format.label())
                    .show_ui(ui, |ui| {
                        for fmt in [
                            BatchFormat::PixelPng,
                            BatchFormat::PixelTiff,
                            BatchFormat::PixelTiffCmyk,
                            BatchFormat::PixelJpg,
                            BatchFormat::PixelSvg,
                            BatchFormat::PixelPdf,
                            BatchFormat::AiHdPng,
                            BatchFormat::AiHdTiff,
                            BatchFormat::AiHdTiffCmyk,
                            BatchFormat::QuickSharpenPng,
                            BatchFormat::QuickSharpenJpg,
                            BatchFormat::QuickSharpenTiff,
                            BatchFormat::QuickSharpenTiffCmyk,
                        ] {
                            ui.selectable_value(&mut self.batch_format, fmt, fmt.label());
                        }
                    });

                ui.add_space(ui_theme::SPACE_XS);
                if let Some((done, total, fname)) = &self.batch_in_progress {
                    ui.label(egui::RichText::new(format!("{}/{}: {}", done, total, fname)).small());
                    if ui.button("✖ Cancelar Lote").clicked() {
                        if let Some(flag) = &self.batch_cancel_flag {
                            flag.store(true, Ordering::Relaxed);
                        }
                    }
                } else {
                    let can_batch = !self.batch_files.is_empty() && self.batch_out_dir.is_some();
                    if ui
                        .add_enabled(can_batch, egui::Button::new("▶ Iniciar Lote"))
                        .clicked()
                    {
                        self.start_batch_export(ctx);
                    }
                }
            });

        if !self.export_history.is_empty() {
            ui.separator();
            ui.label(egui::RichText::new("Exportados Nesta Sessão").strong());
            for item in &self.export_history {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&item.label).small());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Pasta").clicked() {
                            reveal_in_explorer(&item.path);
                        }
                        if ui.small_button("Abrir").clicked() {
                            open_file_in_os(&item.path);
                        }
                    });
                });
            }
        }
    }

    fn render_quick_export_footer(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let is_vector_mode = self.active_tab == StudioTab::Vector && self.vector_result.is_some();
        let is_ai_mode = self.ai_raw_full.is_some()
            && (self.active_tab == StudioTab::Ai
                || (self.active_tab != StudioTab::Pixel && self.export_target == ExportTarget::AiPhoto));
        let is_pixel_mode = !is_vector_mode
            && !is_ai_mode
            && (self.active_tab == StudioTab::Pixel
                || (self.active_tab == StudioTab::Export && self.export_target == ExportTarget::PixelVector));

        let can_export = if is_vector_mode {
            self.vector_result.is_some() && !self.vector_in_progress && self.export_in_progress.is_none()
        } else {
            self.raw_original.is_some() && self.export_in_progress.is_none()
        };

        let target_tag = if is_vector_mode {
            "Vetor"
        } else if is_ai_mode {
            "Foto IA / 1x"
        } else if is_pixel_mode {
            "Pixel"
        } else {
            "Foto"
        };

        let fmt_tag = if is_vector_mode {
            "SVG"
        } else {
            match self.quick_export_format {
                QuickExportFormat::Png => "PNG",
                QuickExportFormat::Jpg => "JPG",
                QuickExportFormat::Tiff if self.color_space_mode == ColorSpaceMode::Cmyk => "TIFF CMYK",
                QuickExportFormat::Tiff => "TIFF",
            }
        };

        ui.separator();
        ui_theme::sub_bar_frame(ui).show(ui, |ui| {
            ui.horizontal(|ui| {
                if !is_vector_mode {
                    let mut fmt_changed = false;
                    fmt_changed |= ui
                        .selectable_value(&mut self.quick_export_format, QuickExportFormat::Png, "PNG")
                        .changed();
                    fmt_changed |= ui
                        .selectable_value(&mut self.quick_export_format, QuickExportFormat::Jpg, "JPG")
                        .changed();
                    let tiff_lbl = if self.color_space_mode == ColorSpaceMode::Cmyk {
                        "TIFF CMYK"
                    } else {
                        "TIFF"
                    };
                    fmt_changed |= ui
                        .selectable_value(&mut self.quick_export_format, QuickExportFormat::Tiff, tiff_lbl)
                        .changed();
                    if fmt_changed {
                        save_studio_settings(self);
                    }
                } else {
                    ui.label(egui::RichText::new("SVG Vetor").small().strong());
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let folder_name = self
                        .quick_export_dir
                        .as_ref()
                        .and_then(|p| p.file_name().or_else(|| p.as_os_str().into()))
                        .and_then(|n| n.to_str())
                        .unwrap_or("Escolher pasta");
                    let folder_tooltip = match &self.quick_export_dir {
                        Some(dir) => format!(
                            "Pasta rápida: {}\nClique para alterar onde o Exportar Rápido salva",
                            dir.display()
                        ),
                        None => "Escolher pasta para salvar direto em 1 clique".to_string(),
                    };
                    if ui
                        .small_button(format!("📁 {}", folder_name))
                        .on_hover_text(folder_tooltip)
                        .clicked()
                    {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.quick_export_dir = Some(dir);
                            save_studio_settings(self);
                        }
                    }
                });
            });

            ui.add_space(ui_theme::SPACE_XS);
            let btn_label = format!("⚡ Exportar Rápido ({} • {})", target_tag, fmt_tag);
            let btn_tooltip = match &self.quick_export_dir {
                Some(dir) => format!("Salva direto em {}", dir.display()),
                None => "Salva escolhendo a pasta de destino".to_string(),
            };
            if ui
                .add_enabled(
                    can_export,
                    egui::Button::new(
                        egui::RichText::new(btn_label)
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .min_size([ui.available_width(), 34.0].into())
                    .fill(ui_theme::ACCENT_GREEN)
                    .rounding(ui_theme::RADIUS_MD),
                )
                .on_hover_text(btn_tooltip)
                .clicked()
            {
                let quick_dir = self.quick_export_dir.clone();
                if is_vector_mode {
                    self.save_vector_svg_to(quick_dir);
                } else {
                    let kind = if is_ai_mode {
                        match self.quick_export_format {
                            QuickExportFormat::Png => ExportKind::AiPng,
                            QuickExportFormat::Jpg => ExportKind::AiJpg,
                            QuickExportFormat::Tiff => ExportKind::AiTiff,
                        }
                    } else if is_pixel_mode {
                        match self.quick_export_format {
                            QuickExportFormat::Png => ExportKind::Png,
                            QuickExportFormat::Jpg => ExportKind::Jpg,
                            QuickExportFormat::Tiff => ExportKind::Tiff,
                        }
                    } else {
                        match self.quick_export_format {
                            QuickExportFormat::Png => ExportKind::DirectPng,
                            QuickExportFormat::Jpg => ExportKind::DirectJpg,
                            QuickExportFormat::Tiff => ExportKind::DirectTiff,
                        }
                    };
                    self.start_export(ctx, kind, quick_dir);
                }
            }
        });
    }
}

fn resize_max_side(img: &RgbaImage, max_side: u32, filter: FilterType) -> RgbaImage {
    let (w, h) = img.dimensions();
    if w.max(h) <= max_side {
        return img.clone();
    }
    let scale = max_side as f64 / w.max(h) as f64;
    let nw = ((w as f64) * scale).round().max(1.0) as u32;
    let nh = ((h as f64) * scale).round().max(1.0) as u32;
    image::imageops::resize(img, nw, nh, filter)
}

fn handle_zoom_pan(
    ui: &egui::Ui,
    rect: Rect,
    response: &egui::Response,
    zoom: &mut f32,
    pan: &mut Vec2,
) {
    if response.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 0.0 {
            let factor = (scroll * 0.0025).exp();
            let old_zoom = *zoom;
            let new_zoom = (old_zoom * factor).clamp(0.5, 16.0);
            if let Some(pointer) = ui.input(|i| i.pointer.hover_pos()) {
                let rel = pointer - rect.center() - *pan;
                *pan -= rel * (new_zoom / old_zoom - 1.0);
            }
            *zoom = new_zoom;
        }
    }
    if response.dragged() {
        *pan += response.drag_delta();
    }
    if response.double_clicked() {
        *zoom = 1.0;
        *pan = Vec2::ZERO;
    }
}

fn fitted_image_rect(rect: Rect, tex_size: Vec2, zoom: f32, pan: Vec2) -> Rect {
    let sx = (rect.width() - 16.0).max(32.0) / tex_size.x.max(1.0);
    let sy = (rect.height() - 16.0).max(32.0) / tex_size.y.max(1.0);
    let display_size = tex_size * sx.min(sy) * zoom;
    Rect::from_center_size(rect.center() + pan, display_size)
}

fn palette_to_hex(pal: &[[u8; 3]]) -> String {
    pal.iter()
        .map(|&[r, g, b]| format!("{:02x}{:02x}{:02x}", r, g, b))
        .collect::<Vec<_>>()
        .join(",")
}

fn draw_crop_canvas(
    ui: &mut egui::Ui,
    texture: Option<&TextureHandle>,
    pane_size: Vec2,
    aspect: CropAspect,
    crop_draft: &mut [f32; 4],
    drag_start: &mut Option<[f32; 2]>,
) {
    let Some(tex) = texture else {
        ui.centered_and_justified(|ui| {
            ui.label("Sem imagem para recortar.");
        });
        return;
    };

    let (rect, response) = ui.allocate_exact_size(pane_size, egui::Sense::click_and_drag());
    let img_rect = fitted_image_rect(rect, tex.size_vec2(), 1.0, Vec2::ZERO);
    let painter = ui.painter().with_clip_rect(rect);
    let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
    painter.image(tex.id(), img_rect, uv, Color32::WHITE);

    let to_norm = |pos: Pos2| -> [f32; 2] {
        [
            ((pos.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 1.0),
            ((pos.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 1.0),
        ]
    };

    if response.drag_started() {
        if let Some(pos) = response.interact_pointer_pos() {
            *drag_start = Some(to_norm(pos));
        }
    }
    if response.dragged() {
        if let (Some([sx, sy]), Some(pos)) = (*drag_start, response.interact_pointer_pos()) {
            let [nx, ny] = to_norm(pos);
            let mut ex = nx;
            let mut ey = ny;
            if let Some(ratio) = aspect.ratio() {
                let dx_px = (ex - sx) * img_rect.width();
                let sign_y = if ey >= sy { 1.0 } else { -1.0 };
                let dy_norm = (dx_px.abs() / ratio) / img_rect.height().max(1.0);
                ey = (sy + sign_y * dy_norm).clamp(0.0, 1.0);
                let actual_dy_px = (ey - sy).abs() * img_rect.height();
                let sign_x = if ex >= sx { 1.0 } else { -1.0 };
                ex = (sx + sign_x * (actual_dy_px * ratio) / img_rect.width().max(1.0))
                    .clamp(0.0, 1.0);
            }
            let x0 = sx.min(ex);
            let y0 = sy.min(ey);
            let x1 = sx.max(ex);
            let y1 = sy.max(ey);
            if x1 - x0 >= 0.02 && y1 - y0 >= 0.02 {
                *crop_draft = [x0, y0, x1, y1];
            }
        }
    } else {
        *drag_start = None;
    }

    let c_left = img_rect.left() + crop_draft[0] * img_rect.width();
    let c_top = img_rect.top() + crop_draft[1] * img_rect.height();
    let c_right = img_rect.left() + crop_draft[2] * img_rect.width();
    let c_bottom = img_rect.top() + crop_draft[3] * img_rect.height();
    let crop_rect = Rect::from_min_max(Pos2::new(c_left, c_top), Pos2::new(c_right, c_bottom));

    let dim = Color32::from_rgba_unmultiplied(0, 0, 0, 160);
    if crop_rect.top() > img_rect.top() {
        painter.rect_filled(
            Rect::from_min_max(img_rect.min, Pos2::new(img_rect.right(), crop_rect.top())),
            0.0,
            dim,
        );
    }
    if crop_rect.bottom() < img_rect.bottom() {
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(img_rect.left(), crop_rect.bottom()), img_rect.max),
            0.0,
            dim,
        );
    }
    if crop_rect.left() > img_rect.left() {
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(img_rect.left(), crop_rect.top()),
                Pos2::new(crop_rect.left(), crop_rect.bottom()),
            ),
            0.0,
            dim,
        );
    }
    if crop_rect.right() < img_rect.right() {
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(crop_rect.right(), crop_rect.top()),
                Pos2::new(img_rect.right(), crop_rect.bottom()),
            ),
            0.0,
            dim,
        );
    }

    painter.rect_stroke(crop_rect, 0.0, egui::Stroke::new(2.0, Color32::from_rgb(95, 210, 140)));
    let w_pct = ((crop_draft[2] - crop_draft[0]) * 100.0).round() as u32;
    let h_pct = ((crop_draft[3] - crop_draft[1]) * 100.0).round() as u32;
    painter.text(
        crop_rect.left_top() + Vec2::new(6.0, 6.0),
        egui::Align2::LEFT_TOP,
        format!("Arraste para selecionar ({}% x {}%)", w_pct, h_pct),
        egui::TextStyle::Button.resolve(ui.style()),
        Color32::WHITE,
    );
}

fn draw_interactive_pane(
    ui: &mut egui::Ui,
    texture: Option<&TextureHandle>,
    pane_size: Vec2,
    zoom: &mut f32,
    pan: &mut Vec2,
) -> Option<(Rect, Rect)> {
    let Some(tex) = texture else {
        ui.centered_and_justified(|ui| {
            ui.label("Sem imagem para exibir.");
        });
        return None;
    };

    let (rect, response) = ui.allocate_exact_size(pane_size, egui::Sense::click_and_drag());
    handle_zoom_pan(ui, rect, &response, zoom, pan);

    let img_rect = fitted_image_rect(rect, tex.size_vec2(), *zoom, *pan);
    let painter = ui.painter().with_clip_rect(rect);
    painter.image(
        tex.id(),
        img_rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
    Some((rect, img_rect))
}

fn draw_quadrant_guides_overlay(
    ui: &egui::Ui,
    clip_rect: Rect,
    img_rect: Rect,
    pattern: &PatternParams,
) {
    let painter = ui.painter().with_clip_rect(clip_rect);
    let sx = if pattern.axis.has_x() {
        (pattern.offset_x_pct.rem_euclid(100.0) / 100.0).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let sy = if pattern.axis.has_y() {
        (pattern.offset_y_pct.rem_euclid(100.0) / 100.0).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let cx = img_rect.left() + img_rect.width() * if sx <= 0.001 { 0.5 } else { sx };
    let cy = img_rect.top() + img_rect.height() * if sy <= 0.001 { 0.5 } else { sy };
    let stroke = egui::Stroke::new(1.5, Color32::from_rgba_unmultiplied(80, 225, 240, 200));

    if pattern.axis.has_x() || pattern.axis == PatternAxis::Off {
        painter.line_segment([Pos2::new(cx, img_rect.top()), Pos2::new(cx, img_rect.bottom())], stroke);
    }
    if pattern.axis.has_y() || pattern.axis == PatternAxis::Off {
        painter.line_segment([Pos2::new(img_rect.left(), cy), Pos2::new(img_rect.right(), cy)], stroke);
    }

    let badges = if pattern.axis == PatternAxis::Both && (sx - 0.5).abs() < 0.02 && (sy - 0.5).abs() < 0.02 {
        [("Q4", 0.25, 0.25), ("Q3", 0.75, 0.25), ("Q2", 0.25, 0.75), ("Q1", 0.75, 0.75)]
    } else {
        [("Q1", 0.25, 0.25), ("Q2", 0.75, 0.25), ("Q3", 0.25, 0.75), ("Q4", 0.75, 0.75)]
    };
    for (lbl, rx, ry) in badges {
        let p = Pos2::new(img_rect.left() + img_rect.width() * rx, img_rect.top() + img_rect.height() * ry);
        painter.text(
            p,
            egui::Align2::CENTER_CENTER,
            lbl,
            egui::TextStyle::Body.resolve(ui.style()),
            Color32::from_rgba_unmultiplied(255, 255, 255, 190),
        );
    }
}

fn draw_mosaic_grid_overlay(ui: &egui::Ui, clip_rect: Rect, img_rect: Rect, cols: u32, rows: u32) {
    let painter = ui.painter().with_clip_rect(clip_rect);
    let stroke = egui::Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 210, 90, 175));
    for c in 1..cols {
        let x = img_rect.left() + img_rect.width() * (c as f32 / cols as f32);
        painter.line_segment([Pos2::new(x, img_rect.top()), Pos2::new(x, img_rect.bottom())], stroke);
    }
    for r in 1..rows {
        let y = img_rect.top() + img_rect.height() * (r as f32 / rows as f32);
        painter.line_segment([Pos2::new(img_rect.left(), y), Pos2::new(img_rect.right(), y)], stroke);
    }
    painter.rect_stroke(img_rect, 0.0, stroke);
}

#[allow(clippy::too_many_arguments)]
fn draw_split_compare_pane(
    ui: &mut egui::Ui,
    orig_tex: Option<&TextureHandle>,
    res_tex: Option<&TextureHandle>,
    left_label: &str,
    right_label: &str,
    pane_size: Vec2,
    zoom: &mut f32,
    pan: &mut Vec2,
    split_ratio: &mut f32,
    dragging_split: &mut bool,
) {
    let Some(orig) = orig_tex else {
        ui.centered_and_justified(|ui| {
            ui.spinner();
        });
        return;
    };

    let (rect, response) = ui.allocate_exact_size(pane_size, egui::Sense::click_and_drag());
    let img_rect = fitted_image_rect(rect, orig.size_vec2(), *zoom, *pan);

    let span_left = img_rect.left().max(rect.left());
    let span_right = img_rect.right().min(rect.right()).max(span_left + 1.0);
    let current_split_x = span_left + (span_right - span_left) * (*split_ratio).clamp(0.0, 1.0);

    let hover_pos = ui.input(|i| i.pointer.hover_pos());
    let latest_pos = ui.input(|i| i.pointer.latest_pos());
    let near_divider = hover_pos
        .or(latest_pos)
        .map(|p| (p.x - current_split_x).abs() <= 28.0 && rect.contains(p))
        .unwrap_or(false);

    if near_divider || *dragging_split {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }

    if response.drag_started() {
        let start_x = latest_pos.or(hover_pos).map(|p| p.x);
        let started_near = start_x
            .map(|px| (px - current_split_x).abs() <= 28.0)
            .unwrap_or(false);
        *dragging_split = started_near || ui.input(|i| i.pointer.secondary_down());
    }

    if *dragging_split && response.dragged() {
        if let Some(p) = latest_pos.or(hover_pos) {
            *split_ratio = ((p.x - span_left) / (span_right - span_left)).clamp(0.0, 1.0);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                let factor = (scroll * 0.0025).exp();
                *zoom = (*zoom * factor).clamp(0.5, 16.0);
            }
        }
    } else {
        if !response.dragged() {
            *dragging_split = false;
        }
        if response.clicked() && near_divider {
            if let Some(p) = latest_pos {
                *split_ratio = ((p.x - span_left) / (span_right - span_left)).clamp(0.0, 1.0);
            }
        }
        handle_zoom_pan(ui, rect, &response, zoom, pan);
    }

    let split_x = span_left + (span_right - span_left) * (*split_ratio).clamp(0.0, 1.0);
    let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

    let left_clip = Rect::from_min_max(rect.min, Pos2::new(split_x, rect.max.y));
    ui.painter()
        .with_clip_rect(left_clip)
        .image(orig.id(), img_rect, uv, Color32::WHITE);

    if let Some(res) = res_tex {
        let right_clip = Rect::from_min_max(Pos2::new(split_x, rect.min.y), rect.max);
        ui.painter()
            .with_clip_rect(right_clip)
            .image(res.id(), img_rect, uv, Color32::WHITE);
    }

    let painter = ui.painter().with_clip_rect(rect);
    painter.line_segment(
        [Pos2::new(split_x, rect.top()), Pos2::new(split_x, rect.bottom())],
        egui::Stroke::new(2.0, Color32::WHITE),
    );
    let handle_center = Pos2::new(split_x, rect.center().y);
    painter.circle_filled(
        handle_center,
        14.0,
        Color32::from_rgba_unmultiplied(20, 20, 25, 230),
    );
    painter.circle_stroke(handle_center, 14.0, egui::Stroke::new(2.0, Color32::WHITE));
    painter.text(
        handle_center,
        egui::Align2::CENTER_CENTER,
        "<>",
        egui::TextStyle::Small.resolve(ui.style()),
        Color32::WHITE,
    );
    let pill_bg = Color32::from_rgba_unmultiplied(16, 18, 24, 195);
    let pill_font = egui::TextStyle::Button.resolve(ui.style());
    let left_text = format!("{} ({:.0}%)", left_label, *split_ratio * 100.0);
    let left_galley = painter.layout_no_wrap(
        left_text,
        pill_font.clone(),
        Color32::WHITE,
    );
    let left_pos = Pos2::new(rect.left() + 12.0, rect.top() + 10.0);
    let left_bg = Rect::from_min_size(left_pos, left_galley.size()).expand2(Vec2::new(7.0, 3.0));
    painter.rect_filled(left_bg, ui_theme::RADIUS_SM, pill_bg);
    painter.galley(left_pos, left_galley, Color32::WHITE);

    let right_galley = painter.layout_no_wrap(
        right_label.to_string(),
        pill_font,
        Color32::WHITE,
    );
    let right_pos = Pos2::new(
        rect.right() - 12.0 - right_galley.size().x,
        rect.top() + 10.0,
    );
    let right_bg = Rect::from_min_size(right_pos, right_galley.size()).expand2(Vec2::new(7.0, 3.0));
    painter.rect_filled(right_bg, ui_theme::RADIUS_SM, pill_bg);
    painter.galley(right_pos, right_galley, Color32::WHITE);
}

fn save_jpeg_file(img: &DynamicImage, path: &PathBuf, quality: u8) -> std::result::Result<(), String> {
    let rgb = img.to_rgb8();
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut writer = std::io::BufWriter::new(file);
    let mut encoder = JpegEncoder::new_with_quality(&mut writer, quality.clamp(10, 100));
    encoder
        .encode(rgb.as_raw(), rgb.width(), rgb.height(), image::ColorType::Rgb8)
        .map_err(|e| e.to_string())
}

fn save_tiff_with_color_space(
    img: &DynamicImage,
    path: &Path,
    color_space: ColorSpaceMode,
    cmyk: &CmykOptions,
) -> std::result::Result<(), String> {
    match color_space {
        ColorSpaceMode::Cmyk => save_cmyk_tiff_file(img, path, cmyk),
        ColorSpaceMode::Rgb => img.save(path).map_err(|e| e.to_string()),
    }
}

fn execute_export(
    source: &DynamicImage,
    params: &RenderParams,
    scale: u32,
    tile_repeat: (u32, u32),
    jpeg_quality: u8,
    color_space: ColorSpaceMode,
    cmyk_options: &CmykOptions,
    kind: ExportKind,
    chosen_path: PathBuf,
    start: Instant,
) -> ExportToast {
    let (rx, ry) = (tile_repeat.0.max(1), tile_repeat.1.max(1));
    match kind {
        ExportKind::AiPng | ExportKind::AiTiff | ExportKind::DirectPng | ExportKind::DirectTiff => {
            let is_tiff = matches!(kind, ExportKind::AiTiff | ExportKind::DirectTiff);
            let title_prefix = if matches!(kind, ExportKind::DirectPng | ExportKind::DirectTiff) {
                "Imagem"
            } else {
                "Foto IA"
            };
            let fmt_tag = if is_tiff && color_space == ColorSpaceMode::Cmyk {
                "TIFF CMYK"
            } else if is_tiff {
                "TIFF"
            } else {
                "PNG"
            };
            let repeated = if rx > 1 || ry > 1 {
                DynamicImage::ImageRgba8(tile_rgba(&source.to_rgba8(), rx, ry))
            } else {
                source.clone()
            };
            let save_res = if is_tiff {
                save_tiff_with_color_space(&repeated, &chosen_path, color_space, cmyk_options)
            } else {
                repeated.save(&chosen_path).map_err(|e| e.to_string())
            };
            match save_res {
                Ok(()) => {
                    let (w, h) = repeated.dimensions();
                    let size_kb = std::fs::metadata(&chosen_path)
                        .map(|m| (m.len() / 1024).max(1))
                        .unwrap_or(0);
                    let icc_note = if is_tiff && color_space == ColorSpaceMode::Cmyk {
                        format!(" • {}", cmyk_options.profile.display_name())
                    } else {
                        String::new()
                    };
                    ExportToast {
                        ok: true,
                        title: format!(
                            "{} {} salva ({} ms)",
                            title_prefix,
                            fmt_tag,
                            start.elapsed().as_millis()
                        ),
                        detail: format!(
                            "{}x{} px • {} KB{}\n{}",
                            w,
                            h,
                            size_kb,
                            icc_note,
                            chosen_path.file_name().and_then(|n| n.to_str()).unwrap_or("")
                        ),
                        primary_path: Some(chosen_path),
                    }
                }
                Err(e) => ExportToast {
                    ok: false,
                    title: format!("Erro ao salvar {} ({})", title_prefix, fmt_tag),
                    detail: e,
                    primary_path: None,
                },
            }
        }
        ExportKind::AiJpg | ExportKind::DirectJpg => {
            let title_prefix = if matches!(kind, ExportKind::DirectJpg) {
                "Imagem"
            } else {
                "Foto IA"
            };
            let repeated = if rx > 1 || ry > 1 {
                DynamicImage::ImageRgba8(tile_rgba(&source.to_rgba8(), rx, ry))
            } else {
                source.clone()
            };
            match save_jpeg_file(&repeated, &chosen_path, jpeg_quality) {
                Ok(()) => {
                    let (w, h) = repeated.dimensions();
                    let size_kb = std::fs::metadata(&chosen_path)
                        .map(|m| (m.len() / 1024).max(1))
                        .unwrap_or(0);
                    ExportToast {
                        ok: true,
                        title: format!("{} JPEG salva ({} ms)", title_prefix, start.elapsed().as_millis()),
                        detail: format!(
                            "{}x{} px • {} KB (Q={}%)\n{}",
                            w,
                            h,
                            size_kb,
                            jpeg_quality,
                            chosen_path.file_name().and_then(|n| n.to_str()).unwrap_or("")
                        ),
                        primary_path: Some(chosen_path),
                    }
                }
                Err(e) => ExportToast {
                    ok: false,
                    title: format!("Erro ao salvar {} JPEG", title_prefix),
                    detail: e,
                    primary_path: None,
                },
            }
        }
        _ => {
            let mut grid_img = match run_pipeline(source, params) {
                Ok(img) => img,
                Err(err) => {
                    return ExportToast {
                        ok: false,
                        title: "Falha na exportação".to_string(),
                        detail: err,
                        primary_path: None,
                    };
                }
            };
            if rx > 1 || ry > 1 {
                grid_img = tile_rgba(&grid_img, rx, ry);
            }

            let svg_opts = params.svg_options(scale);

            match kind {
                ExportKind::Png | ExportKind::Tiff => {
                    let is_tiff = matches!(kind, ExportKind::Tiff);
                    let fmt_tag = if is_tiff && color_space == ColorSpaceMode::Cmyk {
                        "TIFF CMYK"
                    } else if is_tiff {
                        "TIFF"
                    } else {
                        "PNG"
                    };
                    let scaled = match params.output_style {
                        SvgStyle::Orthogonal => Ok(upscale_nearest(&grid_img, scale)),
                        SvgStyle::SmoothCurves => {
                            render_smooth_vector_png_with_options(&grid_img, svg_opts)
                        }
                    };
                    match scaled {
                        Ok(img) => {
                            let (w, h) = img.dimensions();
                            let save_res = if is_tiff {
                                save_tiff_with_color_space(
                                    &DynamicImage::ImageRgba8(img),
                                    &chosen_path,
                                    color_space,
                                    cmyk_options,
                                )
                            } else {
                                img.save(&chosen_path).map_err(|e| e.to_string())
                            };
                            match save_res {
                                Ok(()) => {
                                    let size_kb = std::fs::metadata(&chosen_path)
                                        .map(|m| (m.len() / 1024).max(1))
                                        .unwrap_or(0);
                                    let icc_note = if is_tiff && color_space == ColorSpaceMode::Cmyk
                                    {
                                        format!(" • {}", cmyk_options.profile.display_name())
                                    } else {
                                        String::new()
                                    };
                                    ExportToast {
                                        ok: true,
                                        title: format!(
                                            "{} exportado ({} ms)",
                                            fmt_tag,
                                            start.elapsed().as_millis()
                                        ),
                                        detail: format!(
                                            "{}x{} px • {} KB{}\n{}",
                                            w,
                                            h,
                                            size_kb,
                                            icc_note,
                                            chosen_path
                                                .file_name()
                                                .and_then(|n| n.to_str())
                                                .unwrap_or("")
                                        ),
                                        primary_path: Some(chosen_path),
                                    }
                                }
                                Err(e) => ExportToast {
                                    ok: false,
                                    title: format!("Erro ao salvar {}", fmt_tag),
                                    detail: e,
                                    primary_path: None,
                                },
                            }
                        }
                        Err(e) => ExportToast {
                            ok: false,
                            title: format!("Erro ao renderizar {}", fmt_tag),
                            detail: e.to_string(),
                            primary_path: None,
                        },
                    }
                }
                ExportKind::Jpg => {
                    let scaled = match params.output_style {
                        SvgStyle::Orthogonal => Ok(upscale_nearest(&grid_img, scale)),
                        SvgStyle::SmoothCurves => {
                            render_smooth_vector_png_with_options(&grid_img, svg_opts)
                        }
                    };
                    match scaled {
                        Ok(img) => {
                            let dyn_img = DynamicImage::ImageRgba8(img);
                            match save_jpeg_file(&dyn_img, &chosen_path, jpeg_quality) {
                                Ok(()) => {
                                    let size_kb = std::fs::metadata(&chosen_path)
                                        .map(|m| (m.len() / 1024).max(1))
                                        .unwrap_or(0);
                                    ExportToast {
                                        ok: true,
                                        title: format!(
                                            "JPEG exportado ({} ms)",
                                            start.elapsed().as_millis()
                                        ),
                                        detail: format!(
                                            "{}x{} px • {} KB\n{}",
                                            dyn_img.width(),
                                            dyn_img.height(),
                                            size_kb,
                                            chosen_path
                                                .file_name()
                                                .and_then(|n| n.to_str())
                                                .unwrap_or("")
                                        ),
                                        primary_path: Some(chosen_path),
                                    }
                                }
                                Err(e) => ExportToast {
                                    ok: false,
                                    title: "Erro ao salvar JPEG".to_string(),
                                    detail: e,
                                    primary_path: None,
                                },
                            }
                        }
                        Err(e) => ExportToast {
                            ok: false,
                            title: "Erro ao renderizar JPEG".to_string(),
                            detail: e.to_string(),
                            primary_path: None,
                        },
                    }
                }
                ExportKind::Svg => {
                    let svg_text = image_to_svg(&grid_img, svg_opts);
                    let path_count = svg_text.matches("<path ").count();
                    match std::fs::write(&chosen_path, svg_text.as_bytes()) {
                        Ok(()) => ExportToast {
                            ok: true,
                            title: format!("SVG exportado ({} ms)", start.elapsed().as_millis()),
                            detail: format!(
                                "{} paths • {} KB\n{}",
                                path_count,
                                (svg_text.len() / 1024).max(1),
                                chosen_path
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or("")
                            ),
                            primary_path: Some(chosen_path),
                        },
                        Err(e) => ExportToast {
                            ok: false,
                            title: "Erro ao salvar SVG".to_string(),
                            detail: e.to_string(),
                            primary_path: None,
                        },
                    }
                }
                ExportKind::Pdf => {
                    let pdf_bytes = image_to_pdf(&grid_img, svg_opts);
                    match std::fs::write(&chosen_path, &pdf_bytes) {
                        Ok(()) => ExportToast {
                            ok: true,
                            title: format!(
                                "PDF vetorial exportado ({} ms)",
                                start.elapsed().as_millis()
                            ),
                            detail: format!(
                                "{} KB • vetorial infinito\n{}",
                                (pdf_bytes.len() / 1024).max(1),
                                chosen_path
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or("")
                            ),
                            primary_path: Some(chosen_path),
                        },
                        Err(e) => ExportToast {
                            ok: false,
                            title: "Erro ao salvar PDF".to_string(),
                            detail: e.to_string(),
                            primary_path: None,
                        },
                    }
                }
                ExportKind::All => {
                    let base_png = chosen_path.with_extension("png");
                    let base_svg = chosen_path.with_extension("svg");
                    let base_pdf = chosen_path.with_extension("pdf");

                    let scaled = match params.output_style {
                        SvgStyle::Orthogonal => Ok(upscale_nearest(&grid_img, scale)),
                        SvgStyle::SmoothCurves => {
                            render_smooth_vector_png_with_options(&grid_img, svg_opts)
                        }
                    };
                    let scaled = match scaled {
                        Ok(img) => img,
                        Err(e) => {
                            return ExportToast {
                                ok: false,
                                title: "Erro ao renderizar PNG".to_string(),
                                detail: e.to_string(),
                                primary_path: None,
                            };
                        }
                    };
                    if let Err(e) = scaled.save(&base_png) {
                        return ExportToast {
                            ok: false,
                            title: "Erro ao salvar PNG".to_string(),
                            detail: e.to_string(),
                            primary_path: None,
                        };
                    }
                    let svg_text = image_to_svg(&grid_img, svg_opts);
                    if let Err(e) = std::fs::write(&base_svg, svg_text.as_bytes()) {
                        return ExportToast {
                            ok: false,
                            title: "Erro ao salvar SVG".to_string(),
                            detail: e.to_string(),
                            primary_path: None,
                        };
                    }
                    let pdf_bytes = image_to_pdf(&grid_img, svg_opts);
                    if let Err(e) = std::fs::write(&base_pdf, &pdf_bytes) {
                        return ExportToast {
                            ok: false,
                            title: "Erro ao salvar PDF".to_string(),
                            detail: e.to_string(),
                            primary_path: None,
                        };
                    }

                    let path_count = svg_text.matches("<path ").count();
                    ExportToast {
                        ok: true,
                        title: format!("Pacote exportado ({} ms)", start.elapsed().as_millis()),
                        detail: format!(
                            "PNG {}x{} + SVG ({} paths) + PDF ({} KB)",
                            scaled.width(),
                            scaled.height(),
                            path_count,
                            (pdf_bytes.len() / 1024).max(1),
                        ),
                        primary_path: Some(base_png),
                    }
                }
                ExportKind::AiPng
                | ExportKind::AiTiff
                | ExportKind::AiJpg
                | ExportKind::DirectPng
                | ExportKind::DirectTiff
                | ExportKind::DirectJpg => unreachable!(),
            }
        }
    }
}

fn run_pipeline(source: &DynamicImage, params: &RenderParams) -> Result<RgbaImage, String> {
    let custom_palette = if params.use_custom_palette && !params.palette_hex.trim().is_empty() {
        Some(parse_palette_hex(&params.palette_hex).map_err(|e| e.to_string())?)
    } else {
        None
    };

    match params.mode {
        AppMode::Photo => {
            let opts = PhotoOptions {
                k_colors: params.k_colors,
                unlimited_colors: params.unlimited_colors,
                target_size: Some(params.target_size),
                palette: custom_palette,
                dither: params.dither,
                dither_strength: params.dither_strength,
                smooth: params.smooth,
                contrast: params.contrast,
                saturation: params.saturation,
                sharpness: params.sharpness,
                despeckle: params.despeckle,
                ..Default::default()
            };
            process_photo(source, &opts)
                .map(|res| res.image)
                .map_err(|e| e.to_string())
        }
        AppMode::Snapper => {
            let mut cfg = Config::default();
            cfg.k_colors = params.k_colors;
            cfg.unlimited_colors = params.unlimited_colors;
            cfg.pixel_size_override = if params.use_pixel_size_override {
                Some(params.pixel_size_override)
            } else {
                None
            };
            cfg.set_palette(custom_palette);
            snap_dynamic_image(source, &cfg)
                .map(|(img, _)| {
                    if params.despeckle > 0 {
                        despeckle_image(&img, params.despeckle)
                    } else {
                        img
                    }
                })
                .map_err(|e| e.to_string())
        }
    }
}

fn collect_palette(img: &RgbaImage) -> Vec<[u8; 3]> {
    let mut set = BTreeSet::new();
    for p in img.pixels() {
        if p[3] > 0 {
            set.insert([p[0], p[1], p[2]]);
        }
    }
    set.into_iter().collect()
}

fn rgba_to_color_image(img: &RgbaImage) -> ColorImage {
    ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw())
}

fn dither_label(mode: DitherMode) -> &'static str {
    match mode {
        DitherMode::Auto => "Automático",
        DitherMode::None => "Sem Dither (Limpo / SVG)",
        DitherMode::Bayer2 => "Bayer 2x2",
        DitherMode::Bayer4 => "Bayer 4x4 (Retrô)",
        DitherMode::Bayer8 => "Bayer 8x8 (Suave)",
        DitherMode::FloydSteinberg => "Floyd-Steinberg",
    }
}

fn open_file_in_os(path: &PathBuf) {
    let _ = std::process::Command::new("cmd")
        .args(["/C", "start", "", &path.to_string_lossy()])
        .spawn();
}

fn reveal_in_explorer(path: &PathBuf) {
    let arg = format!("/select,{}", path.to_string_lossy());
    let _ = std::process::Command::new("explorer").arg(arg).spawn();
}

fn configure_style(ctx: &egui::Context) {
    ui_theme::apply(ctx);
}

fn main() -> eframe::Result<()> {
    let initial_path = std::env::args_os().nth(1).map(PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1320.0, 860.0])
            .with_min_inner_size([960.0, 640.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "Pixel Snapper Studio",
        options,
        Box::new(move |cc| Ok(Box::new(StudioApp::new(cc, initial_path)))),
    )
}

#[cfg(test)]
mod project_tests {
    use super::*;
    use image::{Luma, Rgba};

    #[test]
    fn pss_project_roundtrip_preserves_images_history_and_settings() {
        let src = DynamicImage::ImageRgba8(RgbaImage::from_pixel(4, 3, Rgba([12, 34, 56, 255])));
        let ai_img = RgbaImage::from_pixel(8, 6, Rgba([90, 120, 150, 255]));
        let mask = GrayImage::from_pixel(4, 3, Luma([200]));

        let mut snap1 = StudioSnapshot {
            params: RenderParams::default(),
            ai_tone: AiToneParams { strength: 0.8, sharpen: 0.4, brightness: 0.05, contrast: 1.1, saturation: 1.2 },
            transform_rot90: 1,
            crop_norm: Some([0.1, 0.2, 0.9, 0.8]),
            pattern: PatternParams { axis: PatternAxis::Both, method: PatternMethod::Mirror, offset_x_pct: 50.0, offset_y_pct: 25.0, seam_blend: 0.2, light_equalize: 0.5 },
            pattern_enabled: true,
            ai_version_id: Some(2),
        };
        snap1.params.k_colors = 32;
        snap1.params.palette_hex = "ff0000,00ff00".to_string();

        let payload = ProjectPayload {
            source_name: "estampa_floral".to_string(),
            active_tab: StudioTab::Recolor,
            ai_sub_tab: AiSubTab::RemoveBg,
            export_scale: 4,
            jpeg_quality: 92,
            export_tile_repeat: ExportTileRepeat::Grid2x2,
            color_space_mode: ColorSpaceMode::Cmyk,
            cmyk_options: CmykOptions::default(),
            use_ai_for_pixel: true,
            vector_use_ai_source: false,
            vector_opts: VectorProOptions { preset: VectorPreset::LogoFlat, colors: Some(12), curve_precision: 0.8, corner_sharpness: 0.5, speckle_cleanup: 4, remove_background: true },
            recolor: RecolorParams {
                enabled: true,
                groups: vec![RecolorGroup { src: [10, 20, 30], dst: [200, 100, 50], locked: false, area_pct: 42.5, manual: true }],
                strength: 0.9,
                lightness_follow: 0.4,
                softness: 0.3,
            },
            recolor_k: 6,
            bg_refine: BgRefineParams { edge_shift: -2, feather: 1.5, contrast: 0.4, defringe: 0.6, invert: true },
            bg_backdrop: BgPreviewBackdrop::ChromaGreen,
            bg_last_info: Some("GPU DirectML • 4×3 px".to_string()),
            bg_source_kind: "ai".to_string(),
            current_ai_version_id: Some(2),
            next_ai_version_id: 3,
            current_snap: snap1.clone(),
            history: vec![
                HistoryEntry { label: "Imagem inicial".to_string(), snapshot: StudioSnapshot { params: RenderParams::default(), ai_tone: AiToneParams::default(), transform_rot90: 0, crop_norm: None, pattern: PatternParams::default(), pattern_enabled: false, ai_version_id: None } },
                HistoryEntry { label: "Pattern + IA".to_string(), snapshot: snap1.clone() },
            ],
            history_cursor: 1,
            source_img: src,
            ai_versions: vec![(2, 4, 1, "IA #2: UltraSharp".to_string(), "4x GPU".to_string(), ai_img)],
            bg_mask: Some(mask),
            bg_custom_src: None,
        };

        let bytes = serialize_project_payload(&payload).expect("serialize pss");
        let loaded = deserialize_project_payload(&bytes).expect("deserialize pss");

        assert_eq!(loaded.source_name, "estampa_floral");
        assert_eq!(loaded.active_tab, StudioTab::Recolor);
        assert_eq!(loaded.ai_sub_tab, AiSubTab::RemoveBg);
        assert_eq!(loaded.source_img.dimensions(), (4, 3));
        assert_eq!(loaded.history.len(), 2);
        assert_eq!(loaded.history_cursor, 1);
        assert_eq!(loaded.history[1].label, "Pattern + IA");
        assert_eq!(loaded.history[1].snapshot.transform_rot90, 1);
        assert_eq!(loaded.history[1].snapshot.crop_norm, Some([0.1, 0.2, 0.9, 0.8]));
        assert_eq!(loaded.history[1].snapshot.pattern.method, PatternMethod::Mirror);
        assert_eq!(loaded.history[1].snapshot.ai_version_id, Some(2));
        assert_eq!(loaded.ai_versions.len(), 1);
        assert_eq!(loaded.ai_versions[0].5.dimensions(), (8, 6));
        assert_eq!(loaded.recolor.groups.len(), 1);
        assert_eq!(loaded.recolor.groups[0].dst, [200, 100, 50]);
        assert_eq!(loaded.bg_refine.edge_shift, -2);
        assert!(loaded.bg_refine.invert);
        assert_eq!(loaded.bg_mask.as_ref().unwrap().get_pixel(0, 0)[0], 200);
        assert_eq!(loaded.vector_opts.preset, VectorPreset::LogoFlat);
        assert_eq!(loaded.vector_opts.colors, Some(12));
        assert!(deserialize_project_payload(b"NOT_PSS").is_err());
    }
}
