#[cfg(not(target_arch = "wasm32"))]
pub mod bg_remove;
pub mod cmyk;
pub mod pattern;
pub mod photo;
pub mod recolor;
pub mod svg;
#[cfg(not(target_arch = "wasm32"))]
pub mod upscale_ai;
#[cfg(not(target_arch = "wasm32"))]
pub mod vectorize;

use cmyk::{encode_cmyk_tiff, load_dynamic_image_from_memory, ColorSpaceMode, CmykIntent, CmykOptions, CmykProfileSpec};

use image::{GenericImageView, ImageBuffer, Rgba, RgbaImage};
use pattern::{apply_pattern, tile_rgba, PatternAxis, PatternMethod, PatternParams};
use photo::{process_photo, upscale_nearest, DitherMode, PhotoOptions};
use rand::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, WeightedIndex};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::env;
use std::error::Error;
use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use svg::{
    image_to_pdf, image_to_svg, render_smooth_vector_png_with_options, SvgOptions, SvgStyle,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

/// Output file format selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputFormat {
    /// Infers SVG/PDF/TIFF/JPG from extension, otherwise PNG.
    #[default]
    Auto,
    Png,
    Jpg,
    Tiff,
    Svg,
    Pdf,
}

impl OutputFormat {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "png" => Ok(Self::Png),
            "jpg" | "jpeg" => Ok(Self::Jpg),
            "tif" | "tiff" => Ok(Self::Tiff),
            "svg" => Ok(Self::Svg),
            "pdf" => Ok(Self::Pdf),
            _ => Err(PixelSnapperError::InvalidInput(format!(
                "invalid --format '{}': expected auto, png, jpg, tif, svg, or pdf",
                value
            ))),
        }
    }

    fn resolve(self, output_path: &str) -> Self {
        match self {
            Self::Auto => {
                let lower = output_path.to_ascii_lowercase();
                if lower.ends_with(".svg") {
                    Self::Svg
                } else if lower.ends_with(".pdf") {
                    Self::Pdf
                } else if lower.ends_with(".tif") || lower.ends_with(".tiff") {
                    Self::Tiff
                } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
                    Self::Jpg
                } else {
                    Self::Png
                }
            }
            other => other,
        }
    }
}

#[derive(Debug, Clone)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct Config {
    pub k_colors: usize,
    pub unlimited_colors: bool,
    pub pixel_size_override: Option<f64>,
    palette: Option<Vec<[u8; 3]>>,
    pub photo_mode: bool,
    pub target_size: Option<u32>,
    pub target_width: Option<u32>,
    pub target_height: Option<u32>,
    pub(crate) dither: DitherMode,
    pub dither_strength: f32,
    pub smooth: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub sharpness: f32,
    pub despeckle: u32,
    pub scale: u32,
    pub(crate) output_format: OutputFormat,
    pub(crate) svg_style: SvgStyle,
    pub svg_smooth_passes: u32,
    pub svg_simplify: f32,
    pub(crate) pattern: PatternParams,
    pub tile_repeat: (u32, u32),
    pub(crate) color_space: ColorSpaceMode,
    pub(crate) cmyk: CmykOptions,
    pub jpeg_quality: u8,
    pub unsharp: bool,
    pub unsharp_radius: f32,
    pub unsharp_percent: f32,
    pub unsharp_threshold: u8,
    #[cfg(not(target_arch = "wasm32"))]
    ai_upscale_model: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    ai_only: bool,
    #[cfg(not(target_arch = "wasm32"))]
    ai_backend: upscale_ai::AiBackend,
    #[cfg(not(target_arch = "wasm32"))]
    ai_tile: u32,
    #[cfg(not(target_arch = "wasm32"))]
    ai_overlap: u32,
    #[cfg(not(target_arch = "wasm32"))]
    ai_scale: Option<u32>,
    #[cfg(not(target_arch = "wasm32"))]
    ai_tone: upscale_ai::AiToneParams,
    k_seed: u64,
    /// Input image path only used for CLI use
    #[allow(dead_code)]
    input_path: String,
    /// Output image path only used for CLI use
    #[allow(dead_code)]
    output_path: String,
    max_kmeans_iterations: usize,
    peak_threshold_multiplier: f64,
    peak_distance_filter: usize,
    walker_search_window_ratio: f64,
    walker_min_search_window: f64,
    walker_strength_threshold: f64,
    min_cuts_per_axis: usize,
    fallback_target_segments: usize,
    max_step_ratio: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            k_colors: 16,
            unlimited_colors: false,
            k_seed: 42,
            input_path: "samples/2/skeleton.png".to_string(),
            output_path: "samples/2/skeleton_fixed_clean2.png".to_string(),
            max_kmeans_iterations: 15,
            peak_threshold_multiplier: 0.2,
            peak_distance_filter: 4,
            walker_search_window_ratio: 0.35,
            walker_min_search_window: 2.0,
            walker_strength_threshold: 0.5,
            min_cuts_per_axis: 4,
            fallback_target_segments: 64,
            max_step_ratio: 1.8, // Lowered from 3.0 to catch more skew cases
            pixel_size_override: None,
            palette: None,
            photo_mode: false,
            target_size: None,
            target_width: None,
            target_height: None,
            dither: DitherMode::Auto,
            dither_strength: 0.35,
            smooth: 0.25,
            contrast: 1.08,
            saturation: 1.12,
            sharpness: 0.35,
            despeckle: 0,
            scale: 1,
            output_format: OutputFormat::Auto,
            svg_style: SvgStyle::Orthogonal,
            svg_smooth_passes: 1,
            svg_simplify: 0.0,
            pattern: PatternParams::default(),
            tile_repeat: (1, 1),
            color_space: ColorSpaceMode::Rgb,
            cmyk: CmykOptions::default(),
            jpeg_quality: 95,
            unsharp: false,
            unsharp_radius: 2.0,
            unsharp_percent: 140.0,
            unsharp_threshold: 2,
            #[cfg(not(target_arch = "wasm32"))]
            ai_upscale_model: None,
            #[cfg(not(target_arch = "wasm32"))]
            ai_only: false,
            #[cfg(not(target_arch = "wasm32"))]
            ai_backend: upscale_ai::AiBackend::Auto,
            #[cfg(not(target_arch = "wasm32"))]
            ai_tile: 256,
            #[cfg(not(target_arch = "wasm32"))]
            ai_overlap: 16,
            #[cfg(not(target_arch = "wasm32"))]
            ai_scale: None,
            #[cfg(not(target_arch = "wasm32"))]
            ai_tone: upscale_ai::AiToneParams::default(),
        }
    }
}

#[derive(Debug)]
pub enum PixelSnapperError {
    ImageError(image::ImageError),
    InvalidInput(String),
    ProcessingError(String),
}

impl fmt::Display for PixelSnapperError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PixelSnapperError::ImageError(e) => write!(f, "Image error: {}", e),
            PixelSnapperError::InvalidInput(msg) => write!(f, "Invalid input: {}", msg),
            PixelSnapperError::ProcessingError(msg) => write!(f, "Processing error: {}", msg),
        }
    }
}

impl Error for PixelSnapperError {}

impl From<image::ImageError> for PixelSnapperError {
    fn from(error: image::ImageError) -> Self {
        PixelSnapperError::ImageError(error)
    }
}

#[cfg(target_arch = "wasm32")]
impl From<PixelSnapperError> for wasm_bindgen::JsValue {
    fn from(err: PixelSnapperError) -> wasm_bindgen::JsValue {
        wasm_bindgen::JsValue::from_str(&err.to_string())
    }
}

pub type Result<T> = std::result::Result<T, PixelSnapperError>;

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
struct ProcessedImage {
    output_bytes: Vec<u8>,
    pixel_size: f64,
    pixel_size_override: bool,
    output_width: u32,
    output_height: u32,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct BatchConfig {
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub k_colors: usize,
    pub unlimited_colors: bool,
    pub pixel_size_override: Option<f64>,
    pub palette: Option<Vec<[u8; 3]>>,
    pub photo_mode: bool,
    pub target_size: Option<u32>,
    pub target_width: Option<u32>,
    pub target_height: Option<u32>,
    pub dither: DitherMode,
    pub dither_strength: f32,
    pub smooth: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub sharpness: f32,
    pub despeckle: u32,
    pub scale: u32,
    pub output_format: OutputFormat,
    pub svg_style: SvgStyle,
    pub svg_smooth_passes: u32,
    pub svg_simplify: f32,
    pub pattern: PatternParams,
    pub tile_repeat: (u32, u32),
    pub color_space: ColorSpaceMode,
    pub cmyk: CmykOptions,
    pub jpeg_quality: u8,
    pub unsharp: bool,
    pub unsharp_radius: f32,
    pub unsharp_percent: f32,
    pub unsharp_threshold: u8,
    pub ai_upscale_model: Option<String>,
    pub ai_only: bool,
    pub ai_backend: upscale_ai::AiBackend,
    pub ai_tile: u32,
    pub ai_overlap: u32,
    pub ai_scale: Option<u32>,
    pub ai_tone: upscale_ai::AiToneParams,
}

#[cfg(not(target_arch = "wasm32"))]
impl From<&Config> for BatchConfig {
    fn from(config: &Config) -> Self {
        Self {
            input_dir: PathBuf::from(&config.input_path),
            output_dir: PathBuf::from(&config.output_path),
            k_colors: config.k_colors,
            unlimited_colors: config.unlimited_colors,
            pixel_size_override: config.pixel_size_override,
            palette: config.palette.clone(),
            photo_mode: config.photo_mode,
            target_size: config.target_size,
            target_width: config.target_width,
            target_height: config.target_height,
            dither: config.dither,
            dither_strength: config.dither_strength,
            smooth: config.smooth,
            contrast: config.contrast,
            saturation: config.saturation,
            sharpness: config.sharpness,
            despeckle: config.despeckle,
            scale: config.scale,
            output_format: config.output_format,
            svg_style: config.svg_style,
            svg_smooth_passes: config.svg_smooth_passes,
            svg_simplify: config.svg_simplify,
            pattern: config.pattern.clone(),
            tile_repeat: config.tile_repeat,
            color_space: config.color_space,
            cmyk: config.cmyk.clone(),
            jpeg_quality: config.jpeg_quality,
            unsharp: config.unsharp,
            unsharp_radius: config.unsharp_radius,
            unsharp_percent: config.unsharp_percent,
            unsharp_threshold: config.unsharp_threshold,
            ai_upscale_model: config.ai_upscale_model.clone(),
            ai_only: config.ai_only,
            ai_backend: config.ai_backend,
            ai_tile: config.ai_tile,
            ai_overlap: config.ai_overlap,
            ai_scale: config.ai_scale,
            ai_tone: config.ai_tone,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl From<&BatchConfig> for Config {
    fn from(config: &BatchConfig) -> Self {
        Self {
            k_colors: config.k_colors,
            unlimited_colors: config.unlimited_colors,
            pixel_size_override: config.pixel_size_override,
            palette: config.palette.clone(),
            photo_mode: config.photo_mode,
            target_size: config.target_size,
            target_width: config.target_width,
            target_height: config.target_height,
            dither: config.dither,
            dither_strength: config.dither_strength,
            smooth: config.smooth,
            contrast: config.contrast,
            saturation: config.saturation,
            sharpness: config.sharpness,
            despeckle: config.despeckle,
            scale: config.scale,
            output_format: config.output_format,
            svg_style: config.svg_style,
            svg_smooth_passes: config.svg_smooth_passes,
            svg_simplify: config.svg_simplify,
            pattern: config.pattern.clone(),
            tile_repeat: config.tile_repeat,
            color_space: config.color_space,
            cmyk: config.cmyk.clone(),
            jpeg_quality: config.jpeg_quality,
            unsharp: config.unsharp,
            unsharp_radius: config.unsharp_radius,
            unsharp_percent: config.unsharp_percent,
            unsharp_threshold: config.unsharp_threshold,
            ai_upscale_model: config.ai_upscale_model.clone(),
            ai_only: config.ai_only,
            ai_backend: config.ai_backend,
            ai_tile: config.ai_tile,
            ai_overlap: config.ai_overlap,
            ai_scale: config.ai_scale,
            ai_tone: config.ai_tone,
            ..Default::default()
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub enum BatchEvent {
    BatchStarted {
        input_dir: PathBuf,
        total: usize,
    },
    Started {
        input: PathBuf,
        index: usize,
        total: usize,
    },
    Finished {
        input: PathBuf,
        output: PathBuf,
        index: usize,
        total: usize,
    },
    Failed {
        input: PathBuf,
        output: PathBuf,
        error: String,
        index: usize,
        total: usize,
    },
    BatchFinished {
        input_dir: PathBuf,
        total: usize,
    },
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
enum CliCommand {
    Run(Config),
    Help,
    Version,
    ListModels,
}

/// Internal entry point used by the packaged CLI binary.
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub fn run_cli() -> std::process::ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();

    match parse_cli_args(&args) {
        Ok(CliCommand::Help) => {
            print_cli_help();
            std::process::ExitCode::SUCCESS
        }
        Ok(CliCommand::Version) => {
            println!("spritefusion-pixel-snapper {}", env!("CARGO_PKG_VERSION"));
            std::process::ExitCode::SUCCESS
        }
        Ok(CliCommand::ListModels) => {
            let models = upscale_ai::discover_onnx_models();
            if models.is_empty() {
                println!(
                    "No .onnx models found. Expected folder: {}",
                    upscale_ai::default_models_dir().display()
                );
            } else {
                println!("Available ONNX models ({}):", models.len());
                for path in models {
                    let name = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("model.onnx");
                    if let Some(info) = upscale_ai::find_curated_model_info(&path) {
                        println!("  {}  [{} - {}]  ({})", name, info.tier, info.label, path.display());
                    } else {
                        println!("  {}  ({})", name, path.display());
                    }
                }
            }
            std::process::ExitCode::SUCCESS
        }
        Ok(CliCommand::Run(config)) => match process(&config) {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("Error: {error}");
                std::process::ExitCode::from(1)
            }
        },
        Err(error) => {
            eprintln!("Error: {error}");
            eprintln!("Run 'spritefusion-pixel-snapper --help' for usage.");
            std::process::ExitCode::from(2)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn print_cli_help() {
    println!(
        concat!(
            "Pixel Snapper Studio CLI {version}\n",
            "Fix inconsistent pixel art, build seamless patterns, run ONNX AI upscale, and export PNG/SVG/PDF.\n\n",
            "USAGE:\n",
            "  spritefusion-pixel-snapper <INPUT> <OUTPUT> [COLORS] [OPTIONS]\n\n",
            "ARGUMENTS:\n",
            "  <INPUT>   Input PNG/JPEG/WebP/TIFF file, or a directory for batch processing\n",
            "  <OUTPUT>  Output PNG/TIFF/SVG/PDF file, or an output directory for a batch\n",
            "  [COLORS]  Number of palette colors [default: 16]\n\n",
            "GENERAL OPTIONS:\n",
            "  --pixel-size <PIXELS>         Override auto-detected pixel size\n",
            "  --palette <HEX,...>           Comma-separated 6-digit hex colors\n",
            "  --all-colors                  Keep all colors without quantization\n",
            "  --format <FMT>                Output format: auto, png, jpg, tif, svg, pdf [default: auto]\n",
            "  --jpeg-quality <10..100>      JPEG output quality [default: 95]\n",
            "  --svg-style <STYLE>           Vector/upscale style: squares, smooth [default: squares]\n",
            "  --svg-smooth-passes <0..4>    Bezier curve smoothing passes [default: 1]\n",
            "  --svg-simplify <0.0..1.0>     RDP node simplification tolerance [default: 0.0]\n",
            "  --despeckle <N>               Remove isolated 1..N pixel speckles [default: 0]\n",
            "  --scale <N>                   Output scale multiplier [default: 1]\n",
            "  --tile-repeat <1x1|2x2|3x3>   Repeat final tile into a grid [default: 1x1]\n",
            "  -h, --help                    Print help\n",
            "  -V, --version                 Print version\n\n",
            "AI SUPER-RESOLUTION (ONNX):\n",
            "  --list-models                 List discovered .onnx models and tiers\n",
            "  --ai-upscale <MODEL>          ONNX model filename or path before processing\n",
            "  --ai-only                     Save AI-enhanced output directly as PNG\n",
            "  --ai-backend <MODE>           Backend: auto, directml, cpu [default: auto]\n",
            "  --ai-scale <1|2|3|4|native>   Post-AI resize factor [default: native]\n",
            "  --ai-tile <PIXELS>            Tile size for AI inference [default: 256]\n",
            "  --ai-overlap <PIXELS>         Tile overlap in pixels [default: 16]\n",
            "  --ai-strength <0.0..1.0>      Post-AI blend with original [default: 1.0]\n",
            "  --ai-sharpen <0.0..1.5>       Post-AI extra sharpness [default: 0.0]\n",
            "  --ai-brightness <-0.5..0.5>   Post-AI brightness offset [default: 0.0]\n",
            "  --ai-contrast <0.5..2.0>      Post-AI contrast multiplier [default: 1.0]\n",
            "  --ai-saturation <0.0..2.0>    Post-AI saturation multiplier [default: 1.0]\n\n",
            "FAST NATIVE SHARPENING (1x UNSHARP MASK, NO AI):\n",
            "  --unsharp                     Apply fast native Gaussian Unsharp Mask (1x)\n",
            "  --unsharp-radius <0.1..10.0>  Gaussian blur radius in px [default: 2.0]\n",
            "  --unsharp-percent <0..500>    Sharpening strength in % [default: 140]\n",
            "  --unsharp-threshold <0..255>  Edge threshold [default: 2]\n\n",
            "PATTERN BUILDER (OFFLINE SEAMLESS TILING):\n",
            "  --pattern <AXIS>              off, h, v, both [default: off]\n",
            "  --pattern-method <M>          quilt, blend, mirror, brick, halfdrop, offset [default: quilt]\n",
            "  --pattern-offset-x <PCT>      Circular horizontal offset 0..100 [default: 0]\n",
            "  --pattern-offset-y <PCT>      Circular vertical offset 0..100 [default: 0]\n",
            "  --pattern-seam-blend <0..0.45> Overlap / seam blend ratio [default: 0.18]\n",
            "  --pattern-light-equalize <0..1> Illumination balance strength [default: 0.35]\n\n",
            "CMYK PRINT EXPORT (ICC COLOR-MANAGED TIFF):\n",
            "  --cmyk                        Export TIFF using ICC CMYK8 + embedded profile\n",
            "  --cmyk-profile <PRESET|PATH>  fogra39 (default), swop, or path to .icc/.icm\n",
            "  --cmyk-intent <INTENT>        relative (default + BPC) or perceptual\n",
            "  --cmyk-no-bpc                 Disable Black Point Compensation\n",
            "  --cmyk-paper <HEX>            Paper flatten color for alpha [default: ffffff]\n\n",
            "PHOTO-TO-PIXEL-ART OPTIONS:\n",
            "  --photo                       Enable photo-to-pixel-art pipeline\n",
            "  --size <PIXELS>               Longest side of pixel-art grid [default: 96]\n",
            "  --width <PIXELS>              Explicit pixel-art grid width\n",
            "  --height <PIXELS>             Explicit pixel-art grid height\n",
            "  --dither <MODE>               auto, none, bayer2, bayer4, bayer8, floyd\n",
            "  --dither-strength <F>         Dither strength 0.0..1.0 [default: 0.35]\n",
            "  --smooth <F>                  Pre-smoothing 0.0..1.0 [default: 0.25]\n",
            "  --contrast <F>                Contrast multiplier [default: 1.08]\n",
            "  --saturation <F>              Saturation multiplier [default: 1.12]\n",
            "  --sharpness <F>               Sharpening 0.0..2.0 [default: 0.35]\n"
        ),
        version = env!("CARGO_PKG_VERSION")
    );
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_ai_model_path(spec: &str) -> PathBuf {
    let direct = Path::new(spec);
    if direct.is_file() {
        return direct.to_path_buf();
    }
    upscale_ai::discover_onnx_models()
        .into_iter()
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.eq_ignore_ascii_case(spec))
                .unwrap_or(false)
        })
        .unwrap_or_else(|| direct.to_path_buf())
}

fn encode_raster_output(
    rgba: &RgbaImage,
    resolved_format: OutputFormat,
    config: &Config,
) -> Result<Vec<u8>> {
    if resolved_format == OutputFormat::Tiff && config.color_space == ColorSpaceMode::Cmyk {
        return encode_cmyk_tiff(rgba, &config.cmyk).map_err(PixelSnapperError::ProcessingError);
    }
    if resolved_format == OutputFormat::Jpg {
        let (w, h) = rgba.dimensions();
        let [bg_r, bg_g, bg_b] = config.cmyk.paper_color;
        let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
        for p in rgba.pixels() {
            let a = p[3];
            if a == 255 {
                rgb.push(p[0]);
                rgb.push(p[1]);
                rgb.push(p[2]);
            } else if a == 0 {
                rgb.push(bg_r);
                rgb.push(bg_g);
                rgb.push(bg_b);
            } else {
                let af = a as f32 / 255.0;
                let inv = 1.0 - af;
                rgb.push((p[0] as f32 * af + bg_r as f32 * inv).round().clamp(0.0, 255.0) as u8);
                rgb.push((p[1] as f32 * af + bg_g as f32 * inv).round().clamp(0.0, 255.0) as u8);
                rgb.push((p[2] as f32 * af + bg_b as f32 * inv).round().clamp(0.0, 255.0) as u8);
            }
        }
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(
            &mut bytes,
            config.jpeg_quality.clamp(10, 100),
        );
        encoder
            .encode(&rgb, w, h, image::ColorType::Rgb8)
            .map_err(PixelSnapperError::ImageError)?;
        return Ok(bytes);
    }
    let img_fmt = if resolved_format == OutputFormat::Tiff {
        image::ImageFormat::Tiff
    } else {
        image::ImageFormat::Png
    };
    let mut bytes = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut bytes);
    rgba.write_to(&mut cursor, img_fmt)
        .map_err(PixelSnapperError::ImageError)?;
    Ok(bytes)
}

fn process_image_common(input_bytes: &[u8], config: Option<Config>) -> Result<ProcessedImage> {
    let config = config.unwrap_or_default();

    let mut img = load_dynamic_image_from_memory(input_bytes)
        .map_err(PixelSnapperError::ProcessingError)?;
    if config.pattern.axis != PatternAxis::Off {
        img = apply_pattern(&img, &config.pattern);
    }

    #[cfg(not(target_arch = "wasm32"))]
    let img = if let Some(model_spec) = config.ai_upscale_model.as_deref() {
        let model_path = resolve_ai_model_path(model_spec);
        let (in_w, in_h) = img.dimensions();
        let res = upscale_ai::upscale_image_onnx_with_cancel(
            &img,
            &model_path,
            config.ai_tile,
            config.ai_overlap,
            config.ai_backend,
            None,
            |_, _| {},
        )?;
        let mut ai_img = res.image;
        let mut eff_scale = res.scale_factor;
        if let Some(req_scale) = config.ai_scale {
            let dw = in_w.saturating_mul(req_scale).max(1);
            let dh = in_h.saturating_mul(req_scale).max(1);
            if ai_img.dimensions() != (dw, dh) {
                ai_img = image::DynamicImage::ImageRgba8(image::imageops::resize(
                    &ai_img.to_rgba8(),
                    dw,
                    dh,
                    image::imageops::FilterType::Lanczos3,
                ));
            }
            eff_scale = req_scale;
        }
        let tone = config.ai_tone;
        let need_tone = (tone.strength - 1.0).abs() > 1e-3
            || tone.sharpen > 1e-3
            || tone.brightness.abs() > 1e-3
            || (tone.contrast - 1.0).abs() > 1e-3
            || (tone.saturation - 1.0).abs() > 1e-3;
        if need_tone {
            let ai_rgba = ai_img.to_rgba8();
            let adjusted = if (tone.strength - 1.0).abs() > 1e-3 {
                let (aw, ah) = ai_rgba.dimensions();
                let base_resized = image::imageops::resize(
                    &img.to_rgba8(),
                    aw,
                    ah,
                    image::imageops::FilterType::CatmullRom,
                );
                upscale_ai::blend_ai_output_tuned(&base_resized, &ai_rgba, tone)
            } else {
                upscale_ai::blend_ai_output_tuned(&ai_rgba, &ai_rgba, tone)
            };
            ai_img = image::DynamicImage::ImageRgba8(adjusted);
        }
        if config.ai_only {
            let (rx, ry) = (config.tile_repeat.0.max(1), config.tile_repeat.1.max(1));
            let final_rgba = if rx > 1 || ry > 1 {
                tile_rgba(&ai_img.to_rgba8(), rx, ry)
            } else {
                ai_img.to_rgba8()
            };
            let (gw, gh) = final_rgba.dimensions();
            let resolved_ai_fmt = config.output_format.resolve(&config.output_path);
            let bytes = encode_raster_output(&final_rgba, resolved_ai_fmt, &config)?;
            return Ok(ProcessedImage {
                output_bytes: bytes,
                pixel_size: eff_scale as f64,
                pixel_size_override: false,
                output_width: gw,
                output_height: gh,
            });
        }
        ai_img
    } else {
        img
    };

    let img = if config.unsharp {
        let params = photo::UnsharpMaskParams {
            radius: config.unsharp_radius,
            percent: config.unsharp_percent,
            threshold: config.unsharp_threshold,
        };
        let sharpened = photo::unsharp_mask_rgba(&img.to_rgba8(), params);
        if !config.photo_mode {
            let (rx, ry) = (config.tile_repeat.0.max(1), config.tile_repeat.1.max(1));
            let final_rgba = if rx > 1 || ry > 1 {
                tile_rgba(&sharpened, rx, ry)
            } else {
                sharpened
            };
            let (gw, gh) = final_rgba.dimensions();
            let resolved_fmt = config.output_format.resolve(&config.output_path);
            let bytes = encode_raster_output(&final_rgba, resolved_fmt, &config)?;
            return Ok(ProcessedImage {
                output_bytes: bytes,
                pixel_size: 1.0,
                pixel_size_override: false,
                output_width: gw,
                output_height: gh,
            });
        }
        image::DynamicImage::ImageRgba8(sharpened)
    } else {
        img
    };
    let (width, height) = img.dimensions();

    validate_image_dimensions(width, height)?;

    if let Some(px) = config.pixel_size_override {
        if !px.is_finite() || px < 1.0 || px > (width.min(height) as f64 / 2.0) {
            return Err(PixelSnapperError::InvalidInput(format!(
                "pixel_size_override {:.1} is out of valid range [1, {}]",
                px,
                width.min(height) / 2
            )));
        }
    }

    let resolved_format = config.output_format.resolve(&config.output_path);

    let (mut output_img, pixel_size) = if config.photo_mode {
        let effective_dither = match config.dither {
            DitherMode::Auto => match resolved_format {
                OutputFormat::Svg | OutputFormat::Pdf => DitherMode::None,
                OutputFormat::Png | OutputFormat::Jpg | OutputFormat::Tiff | OutputFormat::Auto => {
                    DitherMode::Bayer4
                }
            },
            explicit => explicit,
        };

        let photo_opts = PhotoOptions {
            k_colors: config.k_colors,
            unlimited_colors: config.unlimited_colors,
            k_seed: config.k_seed,
            max_kmeans_iterations: config.max_kmeans_iterations.max(20),
            target_size: if config.target_width.is_none()
                && config.target_height.is_none()
                && config.pixel_size_override.is_none()
            {
                Some(config.target_size.unwrap_or(96))
            } else {
                config.target_size
            },
            target_width: config.target_width,
            target_height: config.target_height,
            pixel_size_override: config.pixel_size_override,
            palette: config.palette.clone(),
            dither: effective_dither,
            dither_strength: config.dither_strength,
            smooth: config.smooth,
            contrast: config.contrast,
            saturation: config.saturation,
            sharpness: config.sharpness,
            despeckle: config.despeckle,
        };

        let photo_res = process_photo(&img, &photo_opts)?;
        (photo_res.image, photo_res.effective_pixel_size)
    } else {
        snap_dynamic_image(&img, &config)?
    };

    let (rx, ry) = (config.tile_repeat.0.max(1), config.tile_repeat.1.max(1));
    if rx > 1 || ry > 1 {
        output_img = tile_rgba(&output_img, rx, ry);
    }

    let (grid_w, grid_h) = output_img.dimensions();
    let scale = config.scale.max(1);
    let svg_opts = SvgOptions {
        scale,
        crisp_edges: config.svg_style == SvgStyle::Orthogonal,
        style: config.svg_style,
        smooth_passes: config.svg_smooth_passes,
        simplify_tolerance: config.svg_simplify as f64,
    };

    let output_bytes = match resolved_format {
        OutputFormat::Svg => image_to_svg(&output_img, svg_opts).into_bytes(),
        OutputFormat::Pdf => image_to_pdf(&output_img, SvgOptions { crisp_edges: false, ..svg_opts }),
        OutputFormat::Png | OutputFormat::Jpg | OutputFormat::Tiff | OutputFormat::Auto => {
            let scaled_img = match config.svg_style {
                SvgStyle::SmoothCurves => render_smooth_vector_png_with_options(&output_img, svg_opts)?,
                SvgStyle::Orthogonal => upscale_nearest(&output_img, scale),
            };
            encode_raster_output(&scaled_img, resolved_format, &config)?
        }
    };

    Ok(ProcessedImage {
        output_bytes,
        pixel_size,
        pixel_size_override: config.pixel_size_override.is_some(),
        output_width: grid_w,
        output_height: grid_h,
    })
}

/// Runs the classic pixel-grid snapper pipeline directly on an already-decoded image.
pub fn snap_dynamic_image(img: &image::DynamicImage, config: &Config) -> Result<(RgbaImage, f64)> {
    let (width, height) = img.dimensions();
    validate_image_dimensions(width, height)?;

    if let Some(px) = config.pixel_size_override {
        if !px.is_finite() || px < 1.0 || px > (width.min(height) as f64 / 2.0) {
            return Err(PixelSnapperError::InvalidInput(format!(
                "pixel_size_override {:.1} is out of valid range [1, {}]",
                px,
                width.min(height) / 2
            )));
        }
    }

    let rgba_img = img.to_rgba8();
    let analysis_img = quantize_image(&rgba_img, config)?;
    let (profile_x, profile_y) = compute_profiles(&analysis_img)?;

    let step_x_opt = estimate_step_size(&profile_x, config);
    let step_y_opt = estimate_step_size(&profile_y, config);
    let (step_x, step_y) = resolve_step_sizes(step_x_opt, step_y_opt, width, height, config);

    let raw_col_cuts = walk(&profile_x, step_x, width as usize, config)?;
    let raw_row_cuts = walk(&profile_y, step_y, height as usize, config)?;

    let (col_cuts, row_cuts) = stabilize_both_axes(
        &profile_x,
        &profile_y,
        raw_col_cuts,
        raw_row_cuts,
        width as usize,
        height as usize,
        config,
    );

    let snapped_img = resample(&analysis_img, &col_cuts, &row_cuts)?;
    let final_img = match config.palette.as_deref() {
        Some(palette) => apply_palette(&snapped_img, palette)?,
        None => snapped_img,
    };
    Ok((final_img, step_x))
}

impl Config {
    pub fn set_palette(&mut self, palette: Option<Vec<[u8; 3]>>) {
        self.palette = palette;
    }
}

/// WASM entry point
/// `palette_hex` is a comma-separated list of hex colors: `"0d2b45,ffecd6"`.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn process_image(
    input_bytes: &[u8],
    k_colors: Option<u32>,
    pixel_size_override: Option<f64>,
    palette_hex: Option<String>,
) -> std::result::Result<Vec<u8>, wasm_bindgen::JsValue> {
    let mut config = Config::default();
    if let Some(k) = k_colors {
        if k == 0 {
            return Err(wasm_bindgen::JsValue::from_str(
                "k_colors must be greater than 0",
            ));
        }
        config.k_colors = k as usize;
    }

    config.pixel_size_override = pixel_size_override;
    config.palette = palette_hex
        .as_deref()
        .map(parse_palette_hex)
        .transpose()
        .map_err(wasm_bindgen::JsValue::from)?;

    process_image_common(input_bytes, Some(config))
        .map(|processed| processed.output_bytes)
        .map_err(wasm_bindgen::JsValue::from)
}

/// WASM entry point for converting any photo into pixel art (PNG or SVG).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn process_photo_image(
    input_bytes: &[u8],
    k_colors: Option<u32>,
    target_size: Option<u32>,
    dither_mode: Option<String>,
    palette_hex: Option<String>,
    as_svg: Option<bool>,
    scale: Option<u32>,
) -> std::result::Result<Vec<u8>, wasm_bindgen::JsValue> {
    let mut config = Config {
        photo_mode: true,
        target_size: Some(target_size.unwrap_or(96).max(1)),
        scale: scale.unwrap_or(1).max(1),
        output_format: if as_svg.unwrap_or(false) {
            OutputFormat::Svg
        } else {
            OutputFormat::Png
        },
        ..Default::default()
    };
    if let Some(k) = k_colors {
        if k == 0 {
            return Err(wasm_bindgen::JsValue::from_str(
                "k_colors must be greater than 0",
            ));
        }
        config.k_colors = k as usize;
    }
    if let Some(mode) = dither_mode.as_deref() {
        config.dither = DitherMode::parse(mode).map_err(wasm_bindgen::JsValue::from)?;
    }
    config.palette = palette_hex
        .as_deref()
        .map(parse_palette_hex)
        .transpose()
        .map_err(wasm_bindgen::JsValue::from)?;

    process_image_common(input_bytes, Some(config))
        .map(|processed| processed.output_bytes)
        .map_err(wasm_bindgen::JsValue::from)
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_cli_args(args: &[String]) -> Result<CliCommand> {
    if args.is_empty()
        || args
            .iter()
            .any(|arg| matches!(arg.as_str(), "-h" | "--help"))
    {
        return Ok(CliCommand::Help);
    }
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "-V" | "--version"))
    {
        return Ok(CliCommand::Version);
    }
    if args.iter().any(|arg| arg == "--list-models") {
        return Ok(CliCommand::ListModels);
    }
    if args.len() < 2 {
        return Err(PixelSnapperError::InvalidInput(
            "missing output path".to_string(),
        ));
    }

    let mut config = Config {
        input_path: args[0].clone(),
        output_path: args[1].clone(),
        ..Default::default()
    };

    let next_val = |args: &[String], i: usize, flag: &str| -> Result<String> {
        args.get(i + 1).cloned().ok_or_else(|| {
            PixelSnapperError::InvalidInput(format!("{} requires a value", flag))
        })
    };

    let parse_u32_pos = |val: &str, flag: &str| -> Result<u32> {
        match val.parse::<u32>() {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(PixelSnapperError::InvalidInput(format!(
                "invalid {} '{}': expected a positive integer",
                flag, val
            ))),
        }
    };

    let parse_f32_finite = |val: &str, flag: &str| -> Result<f32> {
        match val.parse::<f32>() {
            Ok(n) if n.is_finite() && n >= 0.0 => Ok(n),
            _ => Err(PixelSnapperError::InvalidInput(format!(
                "invalid {} '{}': expected a non-negative number",
                flag, val
            ))),
        }
    };

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--pixel-size" => {
                let val = next_val(args, i, "--pixel-size")?;
                match val.parse::<f64>() {
                    Ok(px) if px.is_finite() && px > 0.0 => config.pixel_size_override = Some(px),
                    _ => {
                        return Err(PixelSnapperError::InvalidInput(format!(
                            "invalid --pixel-size '{}': expected a positive number",
                            val
                        )))
                    }
                }
                i += 2;
            }
            "--palette" => {
                let val = next_val(args, i, "--palette")?;
                config.palette = Some(parse_palette_hex(&val)?);
                i += 2;
            }
            "--all-colors" => {
                config.unlimited_colors = true;
                i += 1;
            }
            "--photo" => {
                config.photo_mode = true;
                i += 1;
            }
            "--size" => {
                let val = next_val(args, i, "--size")?;
                config.target_size = Some(parse_u32_pos(&val, "--size")?);
                config.photo_mode = true;
                i += 2;
            }
            "--width" => {
                let val = next_val(args, i, "--width")?;
                config.target_width = Some(parse_u32_pos(&val, "--width")?);
                config.photo_mode = true;
                i += 2;
            }
            "--height" => {
                let val = next_val(args, i, "--height")?;
                config.target_height = Some(parse_u32_pos(&val, "--height")?);
                config.photo_mode = true;
                i += 2;
            }
            "--dither" => {
                let val = next_val(args, i, "--dither")?;
                config.dither = DitherMode::parse(&val)?;
                config.photo_mode = true;
                i += 2;
            }
            "--dither-strength" => {
                let val = next_val(args, i, "--dither-strength")?;
                let strength = parse_f32_finite(&val, "--dither-strength")?;
                if strength > 1.0 {
                    return Err(PixelSnapperError::InvalidInput(format!(
                        "invalid --dither-strength '{}': expected 0.0..1.0",
                        val
                    )));
                }
                config.dither_strength = strength;
                config.photo_mode = true;
                i += 2;
            }
            "--smooth" => {
                let val = next_val(args, i, "--smooth")?;
                let smooth = parse_f32_finite(&val, "--smooth")?;
                if smooth > 1.0 {
                    return Err(PixelSnapperError::InvalidInput(format!(
                        "invalid --smooth '{}': expected 0.0..1.0",
                        val
                    )));
                }
                config.smooth = smooth;
                config.photo_mode = true;
                i += 2;
            }
            "--contrast" => {
                let val = next_val(args, i, "--contrast")?;
                let contrast = parse_f32_finite(&val, "--contrast")?;
                if contrast <= 0.0 {
                    return Err(PixelSnapperError::InvalidInput(format!(
                        "invalid --contrast '{}': expected a positive number",
                        val
                    )));
                }
                config.contrast = contrast;
                config.photo_mode = true;
                i += 2;
            }
            "--saturation" => {
                let val = next_val(args, i, "--saturation")?;
                config.saturation = parse_f32_finite(&val, "--saturation")?;
                config.photo_mode = true;
                i += 2;
            }
            "--sharpness" => {
                let val = next_val(args, i, "--sharpness")?;
                let sharpness = parse_f32_finite(&val, "--sharpness")?;
                if sharpness > 2.0 {
                    return Err(PixelSnapperError::InvalidInput(format!(
                        "invalid --sharpness '{}': expected 0.0..2.0",
                        val
                    )));
                }
                config.sharpness = sharpness;
                config.photo_mode = true;
                i += 2;
            }
            "--scale" => {
                let val = next_val(args, i, "--scale")?;
                config.scale = parse_u32_pos(&val, "--scale")?;
                i += 2;
            }
            "--format" => {
                let val = next_val(args, i, "--format")?;
                config.output_format = OutputFormat::parse(&val)?;
                i += 2;
            }
            "--svg-style" => {
                let val = next_val(args, i, "--svg-style")?;
                config.svg_style = match val.trim().to_ascii_lowercase().as_str() {
                    "squares" | "pixel" | "orthogonal" => SvgStyle::Orthogonal,
                    "smooth" | "curves" | "hd" => SvgStyle::SmoothCurves,
                    _ => {
                        return Err(PixelSnapperError::InvalidInput(format!(
                            "invalid --svg-style '{}': expected squares or smooth",
                            val
                        )))
                    }
                };
                i += 2;
            }
            "--despeckle" => {
                let val = next_val(args, i, "--despeckle")?;
                match val.parse::<u32>() {
                    Ok(n) => config.despeckle = n,
                    _ => {
                        return Err(PixelSnapperError::InvalidInput(format!(
                            "invalid --despeckle '{}': expected a non-negative integer",
                            val
                        )))
                    }
                }
                config.photo_mode = true;
                i += 2;
            }
            "--ai-upscale" => {
                let val = next_val(args, i, "--ai-upscale")?;
                config.ai_upscale_model = Some(val);
                i += 2;
            }
            "--ai-only" => {
                config.ai_only = true;
                i += 1;
            }
            "--ai-backend" => {
                let val = next_val(args, i, "--ai-backend")?;
                config.ai_backend = upscale_ai::AiBackend::parse(&val)?;
                i += 2;
            }
            "--ai-tile" => {
                let val = next_val(args, i, "--ai-tile")?;
                config.ai_tile = parse_u32_pos(&val, "--ai-tile")?;
                i += 2;
            }
            "--ai-overlap" => {
                let val = next_val(args, i, "--ai-overlap")?;
                config.ai_overlap = val.parse::<u32>().map_err(|_| {
                    PixelSnapperError::InvalidInput(format!(
                        "invalid --ai-overlap '{}': expected non-negative integer",
                        val
                    ))
                })?;
                i += 2;
            }
            "--ai-scale" => {
                let val = next_val(args, i, "--ai-scale")?;
                config.ai_scale = match val.trim().to_ascii_lowercase().as_str() {
                    "native" | "nativa" => None,
                    "1" | "1x" => Some(1),
                    "2" | "2x" => Some(2),
                    "3" | "3x" => Some(3),
                    "4" | "4x" => Some(4),
                    _ => {
                        return Err(PixelSnapperError::InvalidInput(format!(
                            "invalid --ai-scale '{}': expected 1, 2, 3, 4, or native",
                            val
                        )))
                    }
                };
                i += 2;
            }
            "--ai-strength" => {
                let val = next_val(args, i, "--ai-strength")?;
                config.ai_tone.strength = parse_f32_finite(&val, "--ai-strength")?.clamp(0.0, 1.0);
                i += 2;
            }
            "--ai-sharpen" => {
                let val = next_val(args, i, "--ai-sharpen")?;
                config.ai_tone.sharpen = parse_f32_finite(&val, "--ai-sharpen")?.clamp(0.0, 1.5);
                i += 2;
            }
            "--ai-brightness" => {
                let val = next_val(args, i, "--ai-brightness")?;
                let b = val.parse::<f32>().map_err(|_| {
                    PixelSnapperError::InvalidInput(format!(
                        "invalid --ai-brightness '{}': expected -0.5..0.5",
                        val
                    ))
                })?;
                config.ai_tone.brightness = b.clamp(-0.5, 0.5);
                i += 2;
            }
            "--ai-contrast" => {
                let val = next_val(args, i, "--ai-contrast")?;
                config.ai_tone.contrast = parse_f32_finite(&val, "--ai-contrast")?.clamp(0.5, 2.0);
                i += 2;
            }
            "--ai-saturation" => {
                let val = next_val(args, i, "--ai-saturation")?;
                config.ai_tone.saturation = parse_f32_finite(&val, "--ai-saturation")?.clamp(0.0, 2.0);
                i += 2;
            }
            "--jpeg-quality" => {
                let val = next_val(args, i, "--jpeg-quality")?;
                let q = val.parse::<u8>().map_err(|_| {
                    PixelSnapperError::InvalidInput(format!(
                        "invalid --jpeg-quality '{}': expected 10..100",
                        val
                    ))
                })?;
                config.jpeg_quality = q.clamp(10, 100);
                i += 2;
            }
            "--unsharp" => {
                config.unsharp = true;
                i += 1;
            }
            "--unsharp-radius" => {
                let val = next_val(args, i, "--unsharp-radius")?;
                config.unsharp_radius = parse_f32_finite(&val, "--unsharp-radius")?.clamp(0.1, 10.0);
                config.unsharp = true;
                i += 2;
            }
            "--unsharp-percent" => {
                let val = next_val(args, i, "--unsharp-percent")?;
                config.unsharp_percent = parse_f32_finite(&val, "--unsharp-percent")?.clamp(0.0, 500.0);
                config.unsharp = true;
                i += 2;
            }
            "--unsharp-threshold" => {
                let val = next_val(args, i, "--unsharp-threshold")?;
                config.unsharp_threshold = val.parse::<u8>().map_err(|_| {
                    PixelSnapperError::InvalidInput(format!(
                        "invalid --unsharp-threshold '{}': expected 0..255",
                        val
                    ))
                })?;
                config.unsharp = true;
                i += 2;
            }
            "--svg-smooth-passes" => {
                let val = next_val(args, i, "--svg-smooth-passes")?;
                let passes = val.parse::<u32>().map_err(|_| {
                    PixelSnapperError::InvalidInput(format!(
                        "invalid --svg-smooth-passes '{}': expected 0..4",
                        val
                    ))
                })?;
                if passes > 4 {
                    return Err(PixelSnapperError::InvalidInput(format!(
                        "invalid --svg-smooth-passes '{}': expected 0..4",
                        val
                    )));
                }
                config.svg_smooth_passes = passes;
                i += 2;
            }
            "--svg-simplify" => {
                let val = next_val(args, i, "--svg-simplify")?;
                let tol = parse_f32_finite(&val, "--svg-simplify")?;
                if tol > 1.0 {
                    return Err(PixelSnapperError::InvalidInput(format!(
                        "invalid --svg-simplify '{}': expected 0.0..1.0",
                        val
                    )));
                }
                config.svg_simplify = tol;
                i += 2;
            }
            "--pattern" => {
                let val = next_val(args, i, "--pattern")?;
                config.pattern.axis = match val.trim().to_ascii_lowercase().as_str() {
                    "off" | "none" => PatternAxis::Off,
                    "h" | "horizontal" => PatternAxis::Horizontal,
                    "v" | "vertical" => PatternAxis::Vertical,
                    "both" | "hv" => PatternAxis::Both,
                    _ => {
                        return Err(PixelSnapperError::InvalidInput(format!(
                            "invalid --pattern '{}': expected off, h, v, or both",
                            val
                        )))
                    }
                };
                i += 2;
            }
            "--pattern-method" => {
                let val = next_val(args, i, "--pattern-method")?;
                config.pattern.method = match val.trim().to_ascii_lowercase().as_str() {
                    "quilt" | "smart" => PatternMethod::SmartQuilt,
                    "blend" | "crossfade" => PatternMethod::CrossBlend,
                    "mirror" => PatternMethod::Mirror,
                    "brick" | "brickh" => PatternMethod::BrickH,
                    "halfdrop" | "halfdropv" => PatternMethod::HalfDropV,
                    "offset" => PatternMethod::OffsetOnly,
                    _ => {
                        return Err(PixelSnapperError::InvalidInput(format!(
                            "invalid --pattern-method '{}': expected quilt, blend, mirror, brick, halfdrop, or offset",
                            val
                        )))
                    }
                };
                if config.pattern.axis == PatternAxis::Off {
                    config.pattern.axis = PatternAxis::Both;
                }
                i += 2;
            }
            "--pattern-offset-x" => {
                let val = next_val(args, i, "--pattern-offset-x")?;
                config.pattern.offset_x_pct = parse_f32_finite(&val, "--pattern-offset-x")?;
                i += 2;
            }
            "--pattern-offset-y" => {
                let val = next_val(args, i, "--pattern-offset-y")?;
                config.pattern.offset_y_pct = parse_f32_finite(&val, "--pattern-offset-y")?;
                i += 2;
            }
            "--pattern-seam-blend" => {
                let val = next_val(args, i, "--pattern-seam-blend")?;
                let b = parse_f32_finite(&val, "--pattern-seam-blend")?;
                if b > 0.45 {
                    return Err(PixelSnapperError::InvalidInput(format!(
                        "invalid --pattern-seam-blend '{}': expected 0.0..0.45",
                        val
                    )));
                }
                config.pattern.seam_blend = b;
                i += 2;
            }
            "--pattern-light-equalize" => {
                let val = next_val(args, i, "--pattern-light-equalize")?;
                let eq = parse_f32_finite(&val, "--pattern-light-equalize")?;
                if eq > 1.0 {
                    return Err(PixelSnapperError::InvalidInput(format!(
                        "invalid --pattern-light-equalize '{}': expected 0.0..1.0",
                        val
                    )));
                }
                config.pattern.light_equalize = eq;
                i += 2;
            }
            "--tile-repeat" => {
                let val = next_val(args, i, "--tile-repeat")?;
                config.tile_repeat = match val.trim().to_ascii_lowercase().as_str() {
                    "1x1" | "1" => (1, 1),
                    "2x2" | "2" => (2, 2),
                    "3x3" | "3" => (3, 3),
                    "3x1" => (3, 1),
                    "1x3" => (1, 3),
                    _ => {
                        return Err(PixelSnapperError::InvalidInput(format!(
                            "invalid --tile-repeat '{}': expected 1x1, 2x2, 3x3, 3x1, or 1x3",
                            val
                        )))
                    }
                };
                i += 2;
            }
            "--cmyk" => {
                config.color_space = ColorSpaceMode::Cmyk;
                i += 1;
            }
            "--cmyk-profile" => {
                let val = next_val(args, i, "--cmyk-profile")?;
                config.cmyk.profile = CmykProfileSpec::parse(&val)
                    .map_err(PixelSnapperError::InvalidInput)?;
                config.color_space = ColorSpaceMode::Cmyk;
                i += 2;
            }
            "--cmyk-intent" => {
                let val = next_val(args, i, "--cmyk-intent")?;
                config.cmyk.intent = CmykIntent::parse(&val)
                    .map_err(PixelSnapperError::InvalidInput)?;
                i += 2;
            }
            "--cmyk-no-bpc" => {
                config.cmyk.black_point_compensation = false;
                i += 1;
            }
            "--cmyk-paper" => {
                let val = next_val(args, i, "--cmyk-paper")?;
                let parsed = parse_palette_hex(&val)?;
                if parsed.len() != 1 {
                    return Err(PixelSnapperError::InvalidInput(format!(
                        "invalid --cmyk-paper '{}': expected single 6-digit hex color",
                        val
                    )));
                }
                config.cmyk.paper_color = parsed[0];
                i += 2;
            }
            arg if arg.starts_with("--") => {
                return Err(PixelSnapperError::InvalidInput(format!(
                    "unknown argument '{}'",
                    arg
                )));
            }
            k_arg => {
                match k_arg.parse::<usize>() {
                    Ok(k) if k > 0 => config.k_colors = k,
                    _ => {
                        return Err(PixelSnapperError::InvalidInput(format!(
                            "invalid color count '{}': expected a positive integer",
                            k_arg
                        )))
                    }
                }
                i += 1;
            }
        }
    }

    Ok(CliCommand::Run(config))
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
fn process(config: &Config) -> Result<()> {
    let input_path = Path::new(&config.input_path);
    if input_path.is_dir() {
        process_batch(config)
    } else {
        process_single(config)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
fn process_single(config: &Config) -> Result<()> {
    let input_path = Path::new(&config.input_path);
    let output_path = Path::new(&config.output_path);
    let processed = process_file(input_path, output_path, config)?;
    println!("Processing: {}", config.input_path);
    print_processed_image(
        processed.pixel_size,
        processed.pixel_size_override,
        processed.output_width,
        processed.output_height,
        config.photo_mode,
        config.scale,
        config.output_format.resolve(&config.output_path),
    );
    println!("Saved to: {}", config.output_path);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
fn process_batch(config: &Config) -> Result<()> {
    process_batch_with_reporter(&BatchConfig::from(config), |event| match event {
        BatchEvent::BatchStarted { input_dir, total } => {
            println!(
                "Batch processing {} image{} from: {}",
                total,
                if total == 1 { "" } else { "s" },
                input_dir.display()
            );
        }
        BatchEvent::Started {
            input,
            index,
            total,
        } => {
            println!("Processing {}/{}: {}", index + 1, total, input.display());
        }
        BatchEvent::Finished {
            input,
            output,
            index,
            total,
        } => {
            println!(
                "Done {}/{}: {} -> {}",
                index + 1,
                total,
                input.display(),
                output.display()
            );
        }
        BatchEvent::Failed {
            input,
            output,
            error,
            index,
            total,
        } => {
            eprintln!(
                "Failed {}/{}: {} -> {} ({})",
                index + 1,
                total,
                input.display(),
                output.display(),
                error
            );
        }
        BatchEvent::BatchFinished { input_dir, total } => {
            println!(
                "Processed {} image{} in: {}",
                total,
                if total == 1 { "" } else { "s" },
                input_dir.display()
            );
        }
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub fn process_batch_with_reporter<F>(config: &BatchConfig, reporter: F) -> Result<()>
where
    F: Fn(BatchEvent) + Send + Sync,
{
    let input_dir = &config.input_dir;
    let output_dir = &config.output_dir;

    // Do not silently replace inputs; maybe that's ok though
    if input_dir == output_dir {
        return Err(PixelSnapperError::InvalidInput(
            "Batch output directory must be different from the input directory".to_string(),
        ));
    }

    if output_dir.exists() && !output_dir.is_dir() {
        return Err(PixelSnapperError::InvalidInput(format!(
            "Batch output path must be a directory: {}",
            output_dir.display()
        )));
    }

    std::fs::create_dir_all(output_dir).map_err(|e| {
        PixelSnapperError::ProcessingError(format!(
            "Failed to create output directory '{}': {}",
            output_dir.display(),
            e
        ))
    })?;

    let mut inputs = collect_batch_inputs(input_dir)?;
    inputs.sort();

    if inputs.is_empty() {
        return Err(PixelSnapperError::InvalidInput(format!(
            "No supported images found in '{}'",
            input_dir.display()
        )));
    }

    let batch_fmt = if config.color_space == ColorSpaceMode::Cmyk
        && config.output_format == OutputFormat::Auto
    {
        OutputFormat::Tiff
    } else {
        config.output_format
    };

    let items: Vec<(PathBuf, PathBuf)> = inputs
        .iter()
        .map(|input| {
            Ok((
                input.clone(),
                get_output_path(output_dir, input, batch_fmt)?,
            ))
        })
        .collect::<Result<_>>()?;

    reporter(BatchEvent::BatchStarted {
        input_dir: input_dir.clone(),
        total: items.len(),
    });

    let run_item = |(index, (input, output)): (usize, &(PathBuf, PathBuf))| {
        reporter(BatchEvent::Started {
            input: input.clone(),
            index,
            total: items.len(),
        });
        let item_config = Config::from(config);
        let result = process_file(input, output, &item_config).map(|_| ());
        match &result {
            Ok(()) => reporter(BatchEvent::Finished {
                input: input.clone(),
                output: output.clone(),
                index,
                total: items.len(),
            }),
            Err(err) => reporter(BatchEvent::Failed {
                input: input.clone(),
                output: output.clone(),
                error: err.to_string(),
                index,
                total: items.len(),
            }),
        }
        (input.clone(), result)
    };

    // Run AI batches sequentially so ONNX/DirectML does not deadlock or contend for GPU VRAM across threads.
    let results: Vec<(PathBuf, Result<()>)> = if config.ai_upscale_model.is_some() {
        items.iter().enumerate().map(run_item).collect()
    } else {
        items.par_iter().enumerate().map(run_item).collect()
    };

    let mut failures = Vec::new();
    for (input, result) in results {
        match result {
            Ok(()) => {}
            Err(err) => failures.push(format!("{} ({})", input.display(), err)),
        }
    }

    if failures.is_empty() {
        reporter(BatchEvent::BatchFinished {
            input_dir: input_dir.clone(),
            total: items.len(),
        });
        Ok(())
    } else {
        Err(PixelSnapperError::ProcessingError(format!(
            "Batch completed with {} failure{}: {}",
            failures.len(),
            if failures.len() == 1 { "" } else { "s" },
            failures.join("; ")
        )))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn process_file(input_path: &Path, output_path: &Path, config: &Config) -> Result<ProcessedImage> {
    let img_bytes = std::fs::read(input_path).map_err(|e| {
        PixelSnapperError::ProcessingError(format!(
            "Failed to read input file '{}': {}",
            input_path.display(),
            e
        ))
    })?;

    let mut effective_config = config.clone();
    effective_config.output_path = output_path.to_string_lossy().into_owned();
    let processed = process_image_common(&img_bytes, Some(effective_config))?;

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                PixelSnapperError::ProcessingError(format!(
                    "Failed to create output directory '{}': {}",
                    parent.display(),
                    e
                ))
            })?;
        }
    }

    std::fs::write(output_path, &processed.output_bytes).map_err(|e| {
        PixelSnapperError::ProcessingError(format!(
            "Failed to write output file '{}': {}",
            output_path.display(),
            e
        ))
    })?;

    Ok(processed)
}

#[cfg(not(target_arch = "wasm32"))]
fn print_processed_image(
    pixel_size: f64,
    pixel_size_override: bool,
    output_width: u32,
    output_height: u32,
    photo_mode: bool,
    scale: u32,
    format: OutputFormat,
) {
    if photo_mode {
        println!("Mode: photo-to-pixel-art (scale factor: {:.1}x)", pixel_size);
    } else {
        println!(
            "Pixel size: {:.1}px ({})",
            pixel_size,
            if pixel_size_override {
                "override"
            } else {
                "auto-detected"
            }
        );
    }
    let fmt_label = match format {
        OutputFormat::Svg => "SVG vector",
        OutputFormat::Pdf => "PDF vector",
        OutputFormat::Tiff => "TIFF",
        OutputFormat::Jpg => "JPEG",
        OutputFormat::Png | OutputFormat::Auto => "PNG",
    };
    if scale > 1 {
        println!(
            "Grid size: {}x{} (exported {} at {}x -> {}x{})",
            output_width,
            output_height,
            fmt_label,
            scale,
            output_width * scale,
            output_height * scale
        );
    } else {
        println!("Output size: {}x{} ({})", output_width, output_height, fmt_label);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_batch_inputs(input_dir: &Path) -> Result<Vec<PathBuf>> {
    let entries = std::fs::read_dir(input_dir).map_err(|e| {
        PixelSnapperError::ProcessingError(format!(
            "Failed to read input directory '{}': {}",
            input_dir.display(),
            e
        ))
    })?;

    let mut inputs = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| {
            PixelSnapperError::ProcessingError(format!(
                "Failed to read an entry from '{}': {}",
                input_dir.display(),
                e
            ))
        })?;
        let path = entry.path();
        if path.is_file() && is_supported_image_path(&path) {
            inputs.push(path);
        }
    }

    Ok(inputs)
}

#[cfg(not(target_arch = "wasm32"))]
fn is_supported_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "tif" | "tiff"
            )
        })
        .unwrap_or(false)
}

#[cfg(not(target_arch = "wasm32"))]
fn get_output_path(
    output_dir: &Path,
    input_path: &Path,
    output_format: OutputFormat,
) -> Result<PathBuf> {
    let stem = input_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .ok_or_else(|| {
            PixelSnapperError::InvalidInput(format!(
                "Input path has no file stem: {}",
                input_path.display()
            ))
        })?;

    let ext = match output_format {
        OutputFormat::Svg => "svg",
        OutputFormat::Pdf => "pdf",
        OutputFormat::Tiff => "tif",
        OutputFormat::Jpg => "jpg",
        OutputFormat::Png | OutputFormat::Auto => "png",
    };

    Ok(output_dir.join(format!("{}.{}", stem, ext)))
}

fn validate_image_dimensions(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(PixelSnapperError::InvalidInput(
            "Image dimensions cannot be zero".to_string(),
        ));
    }
    if width > 10000 || height > 10000 {
        return Err(PixelSnapperError::InvalidInput(
            "Image dimensions too large (max 10000x10000)".to_string(),
        ));
    }
    Ok(())
}

fn quantize_image(img: &RgbaImage, config: &Config) -> Result<RgbaImage> {
    if config.unlimited_colors {
        return Ok(img.clone());
    }
    if config.k_colors == 0 {
        return Err(PixelSnapperError::InvalidInput(
            "Number of colors must be greater than 0".to_string(),
        ));
    }

    let opaque_pixels: Vec<[f32; 3]> = img
        .pixels()
        .filter_map(|p| {
            if p[3] == 0 {
                None
            } else {
                Some([p[0] as f32, p[1] as f32, p[2] as f32])
            }
        })
        .collect();
    let n_pixels = opaque_pixels.len();
    if n_pixels == 0 {
        return Ok(img.clone());
    }

    let mut rng = ChaCha8Rng::seed_from_u64(config.k_seed);
    let k = config.k_colors.min(n_pixels);

    fn sample_index(rng: &mut ChaCha8Rng, upper: usize) -> usize {
        debug_assert!(upper > 0);
        let upper = upper as u64;
        rng.gen_range(0..upper) as usize
    }

    fn dist_sq(p: &[f32; 3], c: &[f32; 3]) -> f32 {
        let dr = p[0] - c[0];
        let dg = p[1] - c[1];
        let db = p[2] - c[2];
        dr * dr + dg * dg + db * db
    }

    let mut centroids: Vec<[f32; 3]> = Vec::with_capacity(k);
    let first_idx = sample_index(&mut rng, n_pixels);
    centroids.push(opaque_pixels[first_idx]);
    let mut distances = vec![f32::MAX; n_pixels];

    // Maybe try a faster algorithm for this? like https://crates.io/crates/kmeans_colors
    for _ in 1..k {
        let last_c = centroids.last().unwrap();
        let mut sum_sq_dist = 0.0;

        for (i, p) in opaque_pixels.iter().enumerate() {
            let d_sq = dist_sq(p, last_c);
            if d_sq < distances[i] {
                distances[i] = d_sq;
            }
            sum_sq_dist += distances[i];
        }

        if sum_sq_dist <= 0.0 {
            let idx = sample_index(&mut rng, n_pixels);
            centroids.push(opaque_pixels[idx]);
        } else {
            let dist = WeightedIndex::new(&distances).map_err(|e| {
                PixelSnapperError::ProcessingError(format!("Failed to sample new centroid: {}", e))
            })?;
            let idx = dist.sample(&mut rng);
            centroids.push(opaque_pixels[idx]);
        }
    }

    let mut prev_centroids = centroids.clone();
    for iteration in 0..config.max_kmeans_iterations {
        let mut sums = vec![[0.0f32; 3]; k];
        let mut counts = vec![0usize; k];

        for p in &opaque_pixels {
            let mut min_dist = f32::MAX;
            let mut best_k = 0;

            for (i, c) in centroids.iter().enumerate() {
                let d = dist_sq(p, c);
                if d < min_dist {
                    min_dist = d;
                    best_k = i;
                }
            }
            sums[best_k][0] += p[0];
            sums[best_k][1] += p[1];
            sums[best_k][2] += p[2];
            counts[best_k] += 1;
        }

        for i in 0..k {
            if counts[i] > 0 {
                let fcount = counts[i] as f32;
                centroids[i] = [
                    sums[i][0] / fcount,
                    sums[i][1] / fcount,
                    sums[i][2] / fcount,
                ];
            }
        }

        if iteration > 0 {
            let mut max_movement = 0.0f32;
            for (new_c, old_c) in centroids.iter().zip(prev_centroids.iter()) {
                let movement = dist_sq(new_c, old_c);
                if movement > max_movement {
                    max_movement = movement;
                }
            }

            if max_movement < 0.01 {
                break;
            }
        }

        prev_centroids.copy_from_slice(&centroids);
    }

    let mut new_img = RgbaImage::new(img.width(), img.height());
    for (x, y, pixel) in img.enumerate_pixels() {
        if pixel[3] == 0 {
            new_img.put_pixel(x, y, *pixel);
            continue;
        }
        let p = [pixel[0] as f32, pixel[1] as f32, pixel[2] as f32];
        let mut min_dist = f32::MAX;
        let mut best_c = [pixel[0], pixel[1], pixel[2]];

        for c in &centroids {
            let d = dist_sq(&p, c);
            if d < min_dist {
                min_dist = d;
                best_c = [c[0].round() as u8, c[1].round() as u8, c[2].round() as u8];
            }
        }
        new_img.put_pixel(x, y, Rgba([best_c[0], best_c[1], best_c[2], pixel[3]]));
    }
    Ok(new_img)
}

pub fn parse_palette_hex(value: &str) -> Result<Vec<[u8; 3]>> {
    if value.trim().is_empty() {
        return Err(PixelSnapperError::InvalidInput(
            "Palette must contain at least one color".to_string(),
        ));
    }

    let mut seen = std::collections::HashSet::new();
    let mut palette = Vec::new();
    for part in value.split(',') {
        let hex = part.trim().trim_start_matches('#');
        if hex.len() != 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(PixelSnapperError::InvalidInput(format!(
                "invalid palette color '{}', expected a 6-digit hex code",
                part.trim()
            )));
        }
        let color = [
            u8::from_str_radix(&hex[0..2], 16).unwrap(),
            u8::from_str_radix(&hex[2..4], 16).unwrap(),
            u8::from_str_radix(&hex[4..6], 16).unwrap(),
        ];
        if seen.insert(color) {
            palette.push(color);
        }
    }

    Ok(palette)
}

fn nearest_palette_color(rgb: [u8; 3], palette: &[[u8; 3]]) -> [u8; 3] {
    let mut best_color = palette[0];
    let mut best_distance = u32::MAX;
    for color in palette {
        let dr = rgb[0] as i32 - color[0] as i32;
        let dg = rgb[1] as i32 - color[1] as i32;
        let db = rgb[2] as i32 - color[2] as i32;
        let distance = (dr * dr + dg * dg + db * db) as u32;
        if distance < best_distance {
            best_distance = distance;
            best_color = *color;
        }
    }
    best_color
}

fn apply_palette(img: &RgbaImage, palette: &[[u8; 3]]) -> Result<RgbaImage> {
    if palette.is_empty() {
        return Err(PixelSnapperError::InvalidInput(
            "Palette must contain at least one RGB color".to_string(),
        ));
    }

    let mut cache: HashMap<[u8; 3], [u8; 3]> = HashMap::new();
    let mut recolored_img = RgbaImage::new(img.width(), img.height());

    for (x, y, pixel) in img.enumerate_pixels() {
        if pixel[3] == 0 {
            recolored_img.put_pixel(x, y, *pixel);
            continue;
        }

        let key = [pixel[0], pixel[1], pixel[2]];
        let color = *cache
            .entry(key)
            .or_insert_with(|| nearest_palette_color(key, palette));
        recolored_img.put_pixel(x, y, Rgba([color[0], color[1], color[2], pixel[3]]));
    }

    Ok(recolored_img)
}

fn compute_profiles(img: &RgbaImage) -> Result<(Vec<f64>, Vec<f64>)> {
    let (w, h) = img.dimensions();

    if w < 3 || h < 3 {
        return Err(PixelSnapperError::InvalidInput(
            "Image too small (minimum 3x3)".to_string(),
        ));
    }

    let mut col_proj = vec![0.0; w as usize];
    let mut row_proj = vec![0.0; h as usize];

    let gray = |x, y| {
        let p = img.get_pixel(x, y);
        if p[3] == 0 {
            0.0
        } else {
            0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64
        }
    };

    // kernels: [-1, 0, 1]
    for y in 0..h {
        for x in 1..w - 1 {
            let left = gray(x - 1, y);
            let right = gray(x + 1, y);
            let grad = (right - left).abs();
            col_proj[x as usize] += grad;
        }
    }
    for x in 0..w {
        for y in 1..h - 1 {
            let top = gray(x, y - 1);
            let bottom = gray(x, y + 1);
            let grad = (bottom - top).abs();
            row_proj[y as usize] += grad;
        }
    }

    Ok((col_proj, row_proj))
}

fn estimate_step_size(profile: &[f64], config: &Config) -> Option<f64> {
    if profile.is_empty() {
        return None;
    }

    let max_val = profile.iter().cloned().fold(f64::NAN, f64::max);
    if max_val == 0.0 {
        return None; // Decide later
    }
    let threshold = max_val * config.peak_threshold_multiplier;

    let mut peaks = Vec::new();
    for i in 1..profile.len() - 1 {
        if profile[i] > threshold && profile[i] > profile[i - 1] && profile[i] > profile[i + 1] {
            peaks.push(i);
        }
    }

    if peaks.len() < 2 {
        return None;
    }

    let mut clean_peaks = vec![peaks[0]];
    for &p in peaks.iter().skip(1) {
        if p - clean_peaks.last().unwrap() > (config.peak_distance_filter - 1) {
            clean_peaks.push(p);
        }
    }

    if clean_peaks.len() < 2 {
        return None;
    }

    // Compute diffs
    let mut diffs: Vec<f64> = clean_peaks
        .windows(2)
        .map(|w| (w[1] - w[0]) as f64)
        .collect();

    // Median
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    Some(diffs[diffs.len() / 2])
}

fn resolve_step_sizes(
    step_x_opt: Option<f64>,
    step_y_opt: Option<f64>,
    width: u32,
    height: u32,
    config: &Config,
) -> (f64, f64) {
    if let Some(px) = config.pixel_size_override {
        return (px, px);
    }

    match (step_x_opt, step_y_opt) {
        (Some(sx), Some(sy)) => {
            let ratio = if sx > sy { sx / sy } else { sy / sx };
            if ratio > config.max_step_ratio {
                let smaller = sx.min(sy);
                (smaller, smaller)
            } else {
                let avg = (sx + sy) / 2.0;
                (avg, avg)
            }
        }

        (Some(sx), None) => (sx, sx),

        (None, Some(sy)) => (sy, sy),

        (None, None) => {
            let fallback_step =
                ((width.min(height) as f64) / config.fallback_target_segments as f64).max(1.0);
            (fallback_step, fallback_step)
        }
    }
}

fn stabilize_both_axes(
    profile_x: &[f64],
    profile_y: &[f64],
    raw_col_cuts: Vec<usize>,
    raw_row_cuts: Vec<usize>,
    width: usize,
    height: usize,
    config: &Config,
) -> (Vec<usize>, Vec<usize>) {
    let col_cuts_pass1 = stabilize_cuts(
        profile_x,
        raw_col_cuts.clone(),
        width,
        &raw_row_cuts,
        height,
        config,
    );
    let row_cuts_pass1 = stabilize_cuts(
        profile_y,
        raw_row_cuts.clone(),
        height,
        &raw_col_cuts,
        width,
        config,
    );

    // Check if the results are coherent
    let col_cells = col_cuts_pass1.len().saturating_sub(1).max(1);
    let row_cells = row_cuts_pass1.len().saturating_sub(1).max(1);
    let col_step = width as f64 / col_cells as f64;
    let row_step = height as f64 / row_cells as f64;

    let step_ratio = if col_step > row_step {
        col_step / row_step
    } else {
        row_step / col_step
    };

    if step_ratio > config.max_step_ratio {
        let target_step = col_step.min(row_step);

        let final_col_cuts = if col_step > target_step * 1.2 {
            snap_uniform_cuts(
                profile_x,
                width,
                target_step,
                config,
                config.min_cuts_per_axis,
            )
        } else {
            col_cuts_pass1
        };

        let final_row_cuts = if row_step > target_step * 1.2 {
            snap_uniform_cuts(
                profile_y,
                height,
                target_step,
                config,
                config.min_cuts_per_axis,
            )
        } else {
            row_cuts_pass1
        };

        (final_col_cuts, final_row_cuts)
    } else {
        (col_cuts_pass1, row_cuts_pass1)
    }
}

// Tried uniform grid instead of an elastic-ish walker, but the result was a bit worse.
// Keeping the walker for now. But some distortions might happen...
fn walk(profile: &[f64], step_size: f64, limit: usize, config: &Config) -> Result<Vec<usize>> {
    if profile.is_empty() {
        return Err(PixelSnapperError::ProcessingError(
            "Cannot walk on empty profile".to_string(),
        ));
    }

    let mut cuts = vec![0];
    let mut current_pos = 0.0;
    let search_window =
        (step_size * config.walker_search_window_ratio).max(config.walker_min_search_window);
    let mean_val: f64 = profile.iter().sum::<f64>() / profile.len() as f64;

    while current_pos < limit as f64 {
        let target = current_pos + step_size;
        if target >= limit as f64 {
            cuts.push(limit);
            break;
        }

        let start_search = ((target - search_window) as usize).max((current_pos + 1.0) as usize);
        let end_search = ((target + search_window) as usize).min(limit);

        if end_search <= start_search {
            current_pos = target;
            continue;
        }

        let mut max_val = -1.0;
        let mut max_idx = start_search;
        for (i, &value) in profile
            .iter()
            .enumerate()
            .take(end_search)
            .skip(start_search)
        {
            if value > max_val {
                max_val = value;
                max_idx = i;
            }
        }

        if max_val > mean_val * config.walker_strength_threshold {
            cuts.push(max_idx);
            current_pos = max_idx as f64;
        } else {
            cuts.push(target as usize);
            current_pos = target;
        }
    }
    Ok(cuts)
}

fn stabilize_cuts(
    profile: &[f64],
    cuts: Vec<usize>,
    limit: usize,
    sibling_cuts: &[usize],
    sibling_limit: usize,
    config: &Config,
) -> Vec<usize> {
    if limit == 0 {
        return vec![0];
    }

    let cuts = sanitize_cuts(cuts, limit);
    let min_required = config.min_cuts_per_axis.max(2).min(limit.saturating_add(1));
    let axis_cells = cuts.len().saturating_sub(1);
    let sibling_cells = sibling_cuts.len().saturating_sub(1);
    let sibling_has_grid =
        sibling_limit > 0 && sibling_cells >= min_required.saturating_sub(1) && sibling_cells > 0;
    let steps_skewed = sibling_has_grid && axis_cells > 0 && {
        let axis_step = limit as f64 / axis_cells as f64;
        let sibling_step = sibling_limit as f64 / sibling_cells as f64;
        let step_ratio = axis_step / sibling_step;
        step_ratio > config.max_step_ratio || step_ratio < 1.0 / config.max_step_ratio
    };
    let has_enough = cuts.len() >= min_required;

    if has_enough && !steps_skewed {
        return cuts;
    }

    let mut target_step = if sibling_has_grid {
        sibling_limit as f64 / sibling_cells as f64
    } else if config.fallback_target_segments > 1 {
        limit as f64 / config.fallback_target_segments as f64
    } else if axis_cells > 0 {
        limit as f64 / axis_cells as f64
    } else {
        limit as f64
    };
    if !target_step.is_finite() || target_step <= 0.0 {
        target_step = 1.0;
    }

    snap_uniform_cuts(profile, limit, target_step, config, min_required)
}

fn sanitize_cuts(mut cuts: Vec<usize>, limit: usize) -> Vec<usize> {
    if limit == 0 {
        return vec![0];
    }

    let mut has_zero = false;
    let mut has_limit = false;

    for value in cuts.iter_mut() {
        if *value == 0 {
            has_zero = true;
        }
        if *value >= limit {
            *value = limit;
        }
        if *value == limit {
            has_limit = true;
        }
    }

    if !has_zero {
        cuts.push(0);
    }
    if !has_limit {
        cuts.push(limit);
    }

    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

fn snap_uniform_cuts(
    profile: &[f64],
    limit: usize,
    target_step: f64,
    config: &Config,
    min_required: usize,
) -> Vec<usize> {
    if limit == 0 {
        return vec![0];
    }
    if limit == 1 {
        return vec![0, 1];
    }

    // Get desired cells
    let mut desired_cells = if target_step.is_finite() && target_step > 0.0 {
        (limit as f64 / target_step).round() as usize
    } else {
        0
    };
    desired_cells = desired_cells
        .max(min_required.saturating_sub(1))
        .max(1)
        .min(limit);

    let cell_width = limit as f64 / desired_cells as f64;
    let search_window =
        (cell_width * config.walker_search_window_ratio).max(config.walker_min_search_window);
    let mean_val = if profile.is_empty() {
        0.0
    } else {
        profile.iter().sum::<f64>() / profile.len() as f64
    };

    let mut cuts = Vec::with_capacity(desired_cells + 1);
    cuts.push(0);
    for idx in 1..desired_cells {
        let target = cell_width * idx as f64;
        let prev = *cuts.last().unwrap();
        if prev + 1 >= limit {
            break;
        }
        let mut start = ((target - search_window).floor() as isize)
            .max(prev as isize + 1)
            .max(0);
        let mut end = ((target + search_window).ceil() as isize).min(limit as isize - 1);
        if end < start {
            start = prev as isize + 1;
            end = start;
        }
        let start = start as usize;
        let end = end as usize;
        let mut best_idx = start.min(profile.len().saturating_sub(1));
        let mut best_val = -1.0;
        for i in start..=end.min(profile.len().saturating_sub(1)) {
            let v = profile.get(i).copied().unwrap_or(0.0);
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        let strength_threshold = mean_val * config.walker_strength_threshold;
        if best_val < strength_threshold {
            let mut fallback_idx = target.round() as isize;
            if fallback_idx <= prev as isize {
                fallback_idx = prev as isize + 1;
            }
            if fallback_idx >= limit as isize {
                fallback_idx = (limit as isize - 1).max(prev as isize + 1);
            }
            best_idx = fallback_idx as usize;
        }
        cuts.push(best_idx);
    }
    if *cuts.last().unwrap() != limit {
        cuts.push(limit);
    }
    cuts = sanitize_cuts(cuts, limit);
    cuts
}

fn resample(img: &RgbaImage, cols: &[usize], rows: &[usize]) -> Result<RgbaImage> {
    if cols.len() < 2 || rows.len() < 2 {
        return Err(PixelSnapperError::ProcessingError(
            "Insufficient grid cuts for resampling".to_string(),
        ));
    }
    let out_w = (cols.len().max(1) - 1) as u32;
    let out_h = (rows.len().max(1) - 1) as u32;
    let mut final_img: RgbaImage = ImageBuffer::new(out_w, out_h);

    for (y_i, w_y) in rows.windows(2).enumerate() {
        for (x_i, w_x) in cols.windows(2).enumerate() {
            let ys = w_y[0];
            let ye = w_y[1];
            let xs = w_x[0];
            let xe = w_x[1];

            if xe <= xs || ye <= ys {
                continue;
            }

            let mut counts: HashMap<[u8; 4], usize> = HashMap::new();

            for y in ys..ye {
                for x in xs..xe {
                    if x < img.width() as usize && y < img.height() as usize {
                        let p = img.get_pixel(x as u32, y as u32).0;
                        *counts.entry(p).or_insert(0) += 1;
                    }
                }
            }

            let mut best_pixel = [0, 0, 0, 0];

            let mut candidates: Vec<([u8; 4], usize)> = counts.into_iter().collect();
            candidates.sort_by(|a, b| {
                let count_cmp = b.1.cmp(&a.1);
                if count_cmp == Ordering::Equal {
                    a.0.cmp(&b.0)
                } else {
                    count_cmp
                }
            });

            if let Some(winner) = candidates.first() {
                best_pixel = winner.0;
            }

            final_img.put_pixel(x_i as u32, y_i as u32, Rgba(best_pixel));
        }
    }
    Ok(final_img)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod cli_tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    #[test]
    fn no_arguments_show_help() {
        assert!(matches!(parse_cli_args(&[]).unwrap(), CliCommand::Help));
    }

    #[test]
    fn help_and_version_flags_are_recognized() {
        assert!(matches!(
            parse_cli_args(&args(&["--help"])).unwrap(),
            CliCommand::Help
        ));
        assert!(matches!(
            parse_cli_args(&args(&["--version"])).unwrap(),
            CliCommand::Version
        ));
    }

    #[test]
    fn output_path_is_required() {
        let error = parse_cli_args(&args(&["input.png"])).unwrap_err();
        assert!(matches!(error, PixelSnapperError::InvalidInput(_)));
        assert!(error.to_string().contains("missing output path"));
    }

    #[test]
    fn parses_all_supported_cli_options() {
        let command = parse_cli_args(&args(&[
            "input.png",
            "output.png",
            "24",
            "--pixel-size",
            "8",
            "--palette",
            "0d2b45,ffecd6",
        ]))
        .unwrap();

        let CliCommand::Run(config) = command else {
            panic!("expected a processing command");
        };

        assert_eq!(config.input_path, "input.png");
        assert_eq!(config.output_path, "output.png");
        assert_eq!(config.k_colors, 24);
        assert_eq!(config.pixel_size_override, Some(8.0));
        assert_eq!(config.palette, Some(vec![[13, 43, 69], [255, 236, 214]]));
    }

    #[test]
    fn rejects_unknown_options() {
        let error = parse_cli_args(&args(&["input.png", "output.png", "--unknown"])).unwrap_err();
        assert!(error.to_string().contains("unknown argument '--unknown'"));
    }

    #[test]
    fn parses_photo_and_svg_options() {
        let command = parse_cli_args(&args(&[
            "photo.jpg",
            "out.svg",
            "12",
            "--size",
            "64",
            "--dither",
            "bayer4",
            "--dither-strength",
            "0.5",
            "--smooth",
            "0.25",
            "--contrast",
            "1.15",
            "--saturation",
            "1.2",
            "--scale",
            "8",
        ]))
        .unwrap();

        let CliCommand::Run(config) = command else {
            panic!("expected a processing command");
        };

        assert!(config.photo_mode);
        assert_eq!(config.k_colors, 12);
        assert_eq!(config.target_size, Some(64));
        assert_eq!(config.dither, DitherMode::Bayer4);
        assert!((config.dither_strength - 0.5).abs() < 1e-6);
        assert!((config.smooth - 0.25).abs() < 1e-6);
        assert!((config.contrast - 1.15).abs() < 1e-6);
        assert!((config.saturation - 1.2).abs() < 1e-6);
        assert_eq!(config.scale, 8);
        assert_eq!(config.output_format, OutputFormat::Auto);
        assert_eq!(config.output_format.resolve(&config.output_path), OutputFormat::Svg);
    }

    #[test]
    fn converts_photo_to_scaled_png_and_vector_svg() {
        let mut src = RgbaImage::new(120, 80);
        for y in 0..80 {
            for x in 0..120 {
                let r = ((x * 255) / 119) as u8;
                let g = ((y * 255) / 79) as u8;
                src.put_pixel(x, y, Rgba([r, g, 128, 255]));
            }
        }
        let mut input_bytes = Vec::new();
        src.write_to(
            &mut std::io::Cursor::new(&mut input_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();

        // Scaled PNG output
        let png_cfg = Config {
            photo_mode: true,
            target_size: Some(30),
            k_colors: 8,
            scale: 4,
            output_path: "out.png".to_string(),
            ..Default::default()
        };
        let png_res = process_image_common(&input_bytes, Some(png_cfg)).unwrap();
        assert_eq!(png_res.output_width, 30);
        assert_eq!(png_res.output_height, 20);
        let decoded = image::load_from_memory(&png_res.output_bytes).unwrap();
        assert_eq!(decoded.dimensions(), (120, 80));

        // Vector SVG output
        let svg_cfg = Config {
            photo_mode: true,
            target_size: Some(30),
            k_colors: 8,
            scale: 4,
            output_path: "out.svg".to_string(),
            ..Default::default()
        };
        let svg_res = process_image_common(&input_bytes, Some(svg_cfg)).unwrap();
        let svg_text = String::from_utf8(svg_res.output_bytes).unwrap();
        assert!(svg_text.starts_with("<svg "));
        assert!(svg_text.contains(r#"viewBox="0 0 30 20""#));
        assert!(svg_text.contains(r#"width="120" height="80""#));
        assert!(svg_text.contains("<path fill=\"#"));
    }

    #[test]
    fn parses_studio_parity_cli_options() {
        assert!(matches!(
            parse_cli_args(&args(&["--list-models"])).unwrap(),
            CliCommand::ListModels
        ));

        let cmd = parse_cli_args(&args(&[
            "in.webp",
            "out.svg",
            "--svg-style",
            "smooth",
            "--svg-smooth-passes",
            "3",
            "--svg-simplify",
            "0.25",
            "--ai-upscale",
            "4x-UltraSharpV2.onnx",
            "--ai-backend",
            "cpu",
            "--ai-tile",
            "128",
            "--ai-overlap",
            "24",
            "--ai-scale",
            "2x",
            "--ai-strength",
            "0.8",
            "--ai-sharpen",
            "1.0",
            "--pattern",
            "both",
            "--pattern-method",
            "mirror",
            "--pattern-offset-x",
            "50",
            "--pattern-offset-y",
            "50",
            "--pattern-light-equalize",
            "0.6",
            "--tile-repeat",
            "2x2",
        ]))
        .unwrap();

        let CliCommand::Run(cfg) = cmd else {
            panic!("expected Run");
        };
        assert_eq!(cfg.svg_style, SvgStyle::SmoothCurves);
        assert_eq!(cfg.svg_smooth_passes, 3);
        assert!((cfg.svg_simplify - 0.25).abs() < 1e-6);
        assert_eq!(cfg.ai_upscale_model.as_deref(), Some("4x-UltraSharpV2.onnx"));
        assert_eq!(cfg.ai_backend, upscale_ai::AiBackend::Cpu);
        assert_eq!(cfg.ai_tile, 128);
        assert_eq!(cfg.ai_overlap, 24);
        assert_eq!(cfg.ai_scale, Some(2));
        assert!((cfg.ai_tone.strength - 0.8).abs() < 1e-6);
        assert!((cfg.ai_tone.sharpen - 1.0).abs() < 1e-6);
        assert_eq!(cfg.pattern.axis, PatternAxis::Both);
        assert_eq!(cfg.pattern.method, PatternMethod::Mirror);
        assert!((cfg.pattern.offset_x_pct - 50.0).abs() < 1e-6);
        assert!((cfg.pattern.light_equalize - 0.6).abs() < 1e-6);
        assert_eq!(cfg.tile_repeat, (2, 2));
    }

    #[test]
    fn tiff_output_roundtrip_and_format_resolution() {
        let mut src = RgbaImage::new(20, 16);
        for p in src.pixels_mut() {
            *p = Rgba([80, 140, 210, 255]);
        }
        let mut input_bytes = Vec::new();
        src.write_to(
            &mut std::io::Cursor::new(&mut input_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();

        let tif_cfg = Config {
            photo_mode: true,
            target_size: Some(10),
            k_colors: 8,
            scale: 2,
            output_path: "out.tif".to_string(),
            ..Default::default()
        };
        let tif_res = process_image_common(&input_bytes, Some(tif_cfg)).unwrap();
        let tif_decoded = image::load_from_memory(&tif_res.output_bytes).unwrap();
        assert_eq!(tif_decoded.dimensions(), (20, 16));
        assert_eq!(OutputFormat::parse("tif").unwrap(), OutputFormat::Tiff);
        assert_eq!(OutputFormat::parse("tiff").unwrap(), OutputFormat::Tiff);
        assert_eq!(OutputFormat::Auto.resolve("poster.tiff"), OutputFormat::Tiff);
    }

    #[test]
    fn cmyk_tiff_cli_pipeline_and_flags() {
        let cmd = parse_cli_args(&args(&[
            "in.png",
            "out.tif",
            "--cmyk",
            "--cmyk-profile",
            "swop",
            "--cmyk-intent",
            "perceptual",
            "--cmyk-no-bpc",
            "--cmyk-paper",
            "f8f6f0",
        ]))
        .unwrap();
        let CliCommand::Run(cfg) = cmd else {
            panic!("expected Run");
        };
        assert_eq!(cfg.color_space, ColorSpaceMode::Cmyk);
        assert_eq!(cfg.cmyk.profile, CmykProfileSpec::SwopV2);
        assert_eq!(cfg.cmyk.intent, CmykIntent::Perceptual);
        assert!(!cfg.cmyk.black_point_compensation);
        assert_eq!(cfg.cmyk.paper_color, [0xf8, 0xf6, 0xf0]);

        let mut src = RgbaImage::new(16, 16);
        for p in src.pixels_mut() {
            *p = Rgba([20, 180, 140, 255]);
        }
        let mut input_bytes = Vec::new();
        src.write_to(
            &mut std::io::Cursor::new(&mut input_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();

        let res = process_image_common(
            &input_bytes,
            Some(Config {
                photo_mode: true,
                target_size: Some(8),
                scale: 2,
                color_space: ColorSpaceMode::Cmyk,
                output_path: "cmyk_out.tif".to_string(),
                ..Default::default()
            }),
        )
        .unwrap();
        let mut dec = tiff::decoder::Decoder::new(std::io::Cursor::new(&res.output_bytes)).unwrap();
        assert_eq!(dec.colortype().unwrap(), tiff::ColorType::CMYK(8));
        assert_eq!(dec.dimensions().unwrap(), (16, 16));
        let reopened = load_dynamic_image_from_memory(&res.output_bytes).unwrap();
        assert_eq!(reopened.dimensions(), (16, 16));
    }

    #[test]
    fn unsharp_cli_outputs_1x_jpeg_without_pixelization() {
        let mut src = RgbaImage::from_pixel(24, 24, Rgba([90, 110, 130, 255]));
        for y in 0..24 {
            for x in 12..24 {
                src.put_pixel(x, y, Rgba([180, 190, 200, 255]));
            }
        }
        let mut input_bytes = Vec::new();
        src.write_to(
            &mut std::io::Cursor::new(&mut input_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();

        let cmd = parse_cli_args(&args(&[
            "in.png",
            "out.jpg",
            "--unsharp",
            "--unsharp-radius",
            "1.5",
            "--unsharp-percent",
            "160",
            "--unsharp-threshold",
            "1",
            "--jpeg-quality",
            "92",
        ]))
        .unwrap();
        let CliCommand::Run(cfg) = cmd else {
            panic!("expected Run");
        };
        assert!(cfg.unsharp);
        assert!((cfg.unsharp_radius - 1.5).abs() < 1e-6);
        assert!((cfg.unsharp_percent - 160.0).abs() < 1e-6);
        assert_eq!(cfg.unsharp_threshold, 1);
        assert_eq!(cfg.jpeg_quality, 92);

        let res = process_image_common(&input_bytes, Some(cfg)).unwrap();
        assert_eq!((res.output_width, res.output_height), (24, 24));
        assert_eq!(OutputFormat::Auto.resolve("out.jpg"), OutputFormat::Jpg);
        let decoded = image::load_from_memory(&res.output_bytes).unwrap();
        assert_eq!(decoded.dimensions(), (24, 24));
    }
}
