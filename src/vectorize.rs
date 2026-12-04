use image::{imageops::FilterType, Rgba, RgbaImage};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write as _;
use std::time::Instant;

use crate::{PixelSnapperError, Result};

/// High-level vectorization strategy selected by the user or inferred automatically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VectorPreset {
    /// Analyzes the image and picks the best preprocessing + color + curve settings.
    #[default]
    Auto,
    /// Clean logos, icons, badges and flat vector graphics.
    LogoFlat,
    /// Detailed illustrations, stickers and patterns.
    Illustration,
    /// Black & white or duotone line drawings / ink art.
    LineArt,
    /// Rich photos or painted artwork converted into stylized vector posters.
    PhotoPoster,
}

impl VectorPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Melhor Caminho)",
            Self::LogoFlat => "Logo / Flat",
            Self::Illustration => "Ilustração / Estampa",
            Self::LineArt => "Traço / Line Art",
            Self::PhotoPoster => "Foto / Poster",
        }
    }

    pub const ALL: [Self; 5] = [
        Self::Auto,
        Self::LogoFlat,
        Self::Illustration,
        Self::LineArt,
        Self::PhotoPoster,
    ];
}

/// User-facing controls for the Pro Vectorizer tab.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VectorProOptions {
    pub preset: VectorPreset,
    /// `None` lets the Auto analyzer choose the optimal color count.
    pub colors: Option<usize>,
    /// 0.0 (ultra-compact / smooth) .. 1.0 (ultra-faithful). Default 0.65.
    pub curve_precision: f32,
    /// 0.0 (very round) .. 1.0 (very sharp corners). Default 0.65.
    pub corner_sharpness: f32,
    /// Minimum connected-region area in working pixels (`0` = automatic).
    pub speckle_cleanup: u32,
    /// Flood-fills dominant border color to transparent before tracing.
    pub remove_background: bool,
}

impl Default for VectorProOptions {
    fn default() -> Self {
        Self {
            preset: VectorPreset::Auto,
            colors: None,
            curve_precision: 0.65,
            corner_sharpness: 0.65,
            speckle_cleanup: 0,
            remove_background: false,
        }
    }
}

/// Diagnostic summary of the automatic path selected for the input image.
#[derive(Debug, Clone)]
pub struct AutoPlan {
    pub detected_kind: &'static str,
    pub resolved_preset: VectorPreset,
    pub resolved_colors: usize,
    pub work_dims: (u32, u32),
    pub bilateral_passes: u32,
    pub bilateral_sigma_color: f32,
    pub speckle_min_area: usize,
    pub corner_threshold_deg: f64,
    pub curve_error: f64,
    pub line_error: f64,
    pub summary: String,
}

/// Vector path operation supporting exact lines and cubic Bézier curves.
#[derive(Debug, Clone, Copy)]
pub enum CubicOp {
    MoveTo(f64, f64),
    LineTo(f64, f64),
    CubicTo(f64, f64, f64, f64, f64, f64),
    Close,
}

/// Complete result of a Pro vectorization run.
#[derive(Debug, Clone)]
pub struct VectorProResult {
    pub svg: String,
    pub preview_rgba: RgbaImage,
    pub layers: Vec<([u8; 4], Vec<CubicOp>)>,
    pub work_dims: (u32, u32),
    pub orig_dims: (u32, u32),
    pub plan: AutoPlan,
    pub color_count: usize,
    pub path_count: usize,
    pub node_count: usize,
    pub cubic_count: usize,
    pub line_count: usize,
    pub svg_bytes: usize,
    pub elapsed_ms: u128,
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Runs the full "best path" vectorization pipeline:
/// 1) Image analysis -> optimal plan
/// 2) Working resize + edge-preserving bilateral denoise
/// 3) Perceptual Oklab K-Means++ quantization
/// 4) Connected-component speckle & AA-halo absorption
/// 5) Optional background removal
/// 6) Crack-free shared-boundary tracing + corner detection + Schneider cubic Bézier fitting
/// 7) High-res `tiny-skia` preview rasterization + clean SVG output
pub fn vectorize_pro(src: &RgbaImage, options: VectorProOptions) -> Result<VectorProResult> {
    let t0 = Instant::now();
    let (ow, oh) = src.dimensions();
    if ow == 0 || oh == 0 {
        return Err(PixelSnapperError::InvalidInput(
            "Imagem vazia para vetorização.".to_string(),
        ));
    }

    let plan = analyze_and_plan(src, options);

    // 1. Resize to working dimensions
    let (ww, wh) = plan.work_dims;
    let mut work = if ww != ow || wh != oh {
        let filter = if ww > ow {
            FilterType::CatmullRom
        } else {
            FilterType::Lanczos3
        };
        image::imageops::resize(src, ww, wh, filter)
    } else {
        src.clone()
    };

    // Normalize near-transparent fringes so alpha edges stay crisp
    for p in work.pixels_mut() {
        if p[3] < 96 {
            *p = Rgba([0, 0, 0, 0]);
        } else {
            p[3] = 255;
        }
    }

    // 2. Edge-preserving bilateral denoise (cleans JPEG ringing & micro-grain)
    for _ in 0..plan.bilateral_passes {
        work = bilateral_filter_rgba(&work, 2, plan.bilateral_sigma_color);
    }

    // 3. Perceptual Oklab K-Means++ quantization
    let quantized = quantize_oklab_kmeans(&work, plan.resolved_colors);

    // 4. Connected-component speckle & anti-aliasing halo cleanup
    let mut cleaned = if plan.speckle_min_area > 1 {
        remove_small_regions(&quantized, plan.speckle_min_area)
    } else {
        quantized
    };

    // 5. Optional border background removal
    if options.remove_background {
        remove_border_background(&mut cleaned);
    }

    // 6. Shared-boundary cubic Bézier vectorization
    let layers = build_cubic_vector_layers(
        &cleaned,
        plan.corner_threshold_deg,
        plan.curve_error,
        plan.line_error,
    );

    // Stats
    let color_count = layers.len();
    let mut path_count = 0usize;
    let mut node_count = 0usize;
    let mut cubic_count = 0usize;
    let mut line_count = 0usize;
    for (_, ops) in &layers {
        for op in ops {
            match op {
                CubicOp::MoveTo(_, _) => {
                    path_count += 1;
                    node_count += 1;
                }
                CubicOp::LineTo(_, _) => {
                    line_count += 1;
                    node_count += 1;
                }
                CubicOp::CubicTo(_, _, _, _, _, _) => {
                    cubic_count += 1;
                    node_count += 1;
                }
                CubicOp::Close => {}
            }
        }
    }

    // 7. Emit clean SVG scaled to original image dimensions
    let svg = emit_cubic_svg(&layers, ww, wh, ow, oh);
    let svg_bytes = svg.len();

    // 8. Render crisp HD preview (up to 1600 px max side so zooming stays razor-sharp)
    let preview_max = 1600u32;
    let preview_scale = (preview_max as f32 / ww.max(wh) as f32).clamp(1.0, 4.0);
    let pw = ((ww as f32 * preview_scale).round() as u32).max(1);
    let ph = ((wh as f32 * preview_scale).round() as u32).max(1);
    let preview_rgba = render_cubic_layers_rgba(&layers, ww, wh, pw, ph, false)?;

    Ok(VectorProResult {
        svg,
        preview_rgba,
        layers,
        work_dims: (ww, wh),
        orig_dims: (ow, oh),
        plan,
        color_count,
        path_count,
        node_count,
        cubic_count,
        line_count,
        svg_bytes,
        elapsed_ms: t0.elapsed().as_millis(),
    })
}

/// Renders either the filled vector preview or an Illustrator-style wireframe outline preview.
pub fn render_cubic_layers_rgba(
    layers: &[([u8; 4], Vec<CubicOp>)],
    work_w: u32,
    work_h: u32,
    out_w: u32,
    out_h: u32,
    wireframe: bool,
) -> Result<RgbaImage> {
    let mut pixmap = tiny_skia::Pixmap::new(out_w, out_h).ok_or_else(|| {
        PixelSnapperError::ProcessingError(format!(
            "Falha ao alocar buffer {}x{} para preview vetorial.",
            out_w, out_h
        ))
    })?;

    let sx = out_w as f32 / work_w.max(1) as f32;
    let sy = out_h as f32 / work_h.max(1) as f32;
    let transform = tiny_skia::Transform::from_scale(sx, sy);

    if wireframe {
        // Dark studio backdrop for crisp outline inspection
        pixmap.fill(tiny_skia::Color::from_rgba8(22, 24, 30, 255));
        let mut stroke_paint = tiny_skia::Paint::default();
        stroke_paint.set_color_rgba8(72, 210, 255, 235);
        stroke_paint.anti_alias = true;
        let stroke = tiny_skia::Stroke {
            width: (1.15 / sx.min(sy)).max(0.15),
            line_join: tiny_skia::LineJoin::Round,
            line_cap: tiny_skia::LineCap::Round,
            ..Default::default()
        };

        let mut node_paint = tiny_skia::Paint::default();
        node_paint.set_color_rgba8(255, 196, 64, 245);
        node_paint.anti_alias = true;
        let dot_r = (2.1 / sx.min(sy)).max(0.35);

        for (rgba, ops) in layers {
            let Some(sk_path) = build_skia_path(ops) else {
                continue;
            };
            // Subtle ghost fill so shapes remain legible
            let mut ghost = tiny_skia::Paint::default();
            ghost.set_color_rgba8(rgba[0], rgba[1], rgba[2], 55);
            ghost.anti_alias = true;
            pixmap.fill_path(
                &sk_path,
                &ghost,
                tiny_skia::FillRule::EvenOdd,
                transform,
                None,
            );
            pixmap.stroke_path(&sk_path, &stroke_paint, &stroke, transform, None);

            // Draw anchor dots (capped so ultra-dense posters stay fast)
            if ops.len() <= 2000 {
                for op in ops {
                    let pt = match *op {
                        CubicOp::MoveTo(x, y)
                        | CubicOp::LineTo(x, y)
                        | CubicOp::CubicTo(_, _, _, _, x, y) => Some((x as f32, y as f32)),
                        CubicOp::Close => None,
                    };
                    if let Some((nx, ny)) = pt {
                        if let Some(dot) = tiny_skia::PathBuilder::from_circle(nx, ny, dot_r) {
                            pixmap.fill_path(
                                &dot,
                                &node_paint,
                                tiny_skia::FillRule::Winding,
                                transform,
                                None,
                            );
                        }
                    }
                }
            }
        }
    } else {
        for (rgba, ops) in layers {
            let Some(sk_path) = build_skia_path(ops) else {
                continue;
            };
            let mut paint = tiny_skia::Paint::default();
            paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
            paint.anti_alias = true;
            // Additive premultiplied fill seals adjacent shared boundaries cleanly
            paint.blend_mode = tiny_skia::BlendMode::Plus;
            pixmap.fill_path(
                &sk_path,
                &paint,
                tiny_skia::FillRule::EvenOdd,
                transform,
                None,
            );
        }
    }

    let mut out = RgbaImage::new(out_w, out_h);
    let data = pixmap.data();
    for y in 0..out_h as usize {
        for x in 0..out_w as usize {
            let idx = (y * out_w as usize + x) * 4;
            let pr = data[idx];
            let pg = data[idx + 1];
            let pb = data[idx + 2];
            let pa = data[idx + 3];
            if pa == 0 {
                continue;
            }
            if pa == 255 {
                out.put_pixel(x as u32, y as u32, Rgba([pr, pg, pb, 255]));
            } else {
                let a = pa as f32 / 255.0;
                let r = (pr as f32 / a).round().clamp(0.0, 255.0) as u8;
                let g = (pg as f32 / a).round().clamp(0.0, 255.0) as u8;
                let b = (pb as f32 / a).round().clamp(0.0, 255.0) as u8;
                let final_a = if pa >= 246 { 255 } else { pa };
                out.put_pixel(x as u32, y as u32, Rgba([r, g, b, final_a]));
            }
        }
    }
    Ok(out)
}

/// Exports the cubic Bézier vector layers as a standalone PDF 1.4 vector document.
pub fn build_vector_pro_pdf(res: &VectorProResult) -> Vec<u8> {
    let (ww, wh) = res.work_dims;
    let (ow, oh) = res.orig_dims;
    let sx = ow as f64 / ww.max(1) as f64;
    let sy = oh as f64 / wh.max(1) as f64;
    let page_w = ow as f64;
    let page_h = oh as f64;

    let mut content = String::with_capacity(16384);
    let to_pdf_y = |y: f64| -> f64 { (wh as f64 - y) * sy };
    let stroke_w = (sx.min(sy) * 0.18).max(0.08);
    let _ = writeln!(content, "1 J 1 j {:.3} w", stroke_w);

    for (rgba, ops) in &res.layers {
        let r = rgba[0] as f64 / 255.0;
        let g = rgba[1] as f64 / 255.0;
        let b = rgba[2] as f64 / 255.0;
        let _ = writeln!(
            content,
            "{:.4} {:.4} {:.4} rg {:.4} {:.4} {:.4} RG",
            r, g, b, r, g, b
        );
        for op in ops {
            match *op {
                CubicOp::MoveTo(x, y) => {
                    let _ = writeln!(content, "{:.3} {:.3} m", x * sx, to_pdf_y(y));
                }
                CubicOp::LineTo(x, y) => {
                    let _ = writeln!(content, "{:.3} {:.3} l", x * sx, to_pdf_y(y));
                }
                CubicOp::CubicTo(x1, y1, x2, y2, x3, y3) => {
                    let _ = writeln!(
                        content,
                        "{:.3} {:.3} {:.3} {:.3} {:.3} {:.3} c",
                        x1 * sx,
                        to_pdf_y(y1),
                        x2 * sx,
                        to_pdf_y(y2),
                        x3 * sx,
                        to_pdf_y(y3)
                    );
                }
                CubicOp::Close => {
                    content.push_str("h\n");
                }
            }
        }
        content.push_str("B*\n");
    }

    let content_bytes = content.as_bytes();
    let mut pdf = Vec::with_capacity(content_bytes.len() + 1024);
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    let mut offsets = Vec::with_capacity(6);
    offsets.push(0usize);

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    offsets.push(pdf.len());
    let page_obj = format!(
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {:.3} {:.3}] /Contents 4 0 R /Resources << >> >>\nendobj\n",
        page_w, page_h
    );
    pdf.extend_from_slice(page_obj.as_bytes());

    offsets.push(pdf.len());
    let stream_hdr = format!("4 0 obj\n<< /Length {} >>\nstream\n", content_bytes.len());
    pdf.extend_from_slice(stream_hdr.as_bytes());
    pdf.extend_from_slice(content_bytes);
    pdf.extend_from_slice(b"endstream\nendobj\n");

    let xref_offset = pdf.len();
    let xref_hdr = format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len());
    pdf.extend_from_slice(xref_hdr.as_bytes());
    for &off in &offsets[1..] {
        let entry = format!("{:010} 00000 n \n", off);
        pdf.extend_from_slice(entry.as_bytes());
    }
    let trailer = format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
        offsets.len(),
        xref_offset
    );
    pdf.extend_from_slice(trailer.as_bytes());
    pdf
}

// ============================================================================
// 1. Smart Image Analyzer ("Melhor Caminho")
// ============================================================================

fn analyze_and_plan(src: &RgbaImage, options: VectorProOptions) -> AutoPlan {
    let (ow, oh) = src.dimensions();
    let max_dim = ow.max(oh).max(1);

    // Sample up to ~20k pixels to characterize image content fast
    let step = ((ow as u64 * oh as u64) / 20_000).max(1);
    let stride = (step as f64).sqrt().round().max(1.0) as u32;

    let mut coarse_buckets: HashMap<(u8, u8, u8), usize> = HashMap::new();
    let mut total_opaque = 0usize;
    let mut neutral_count = 0usize;
    let mut extreme_bw_count = 0usize;
    let mut flat_pairs = 0usize;
    let mut total_pairs = 0usize;

    let mut y = 0u32;
    while y < oh {
        let mut x = 0u32;
        while x < ow {
            let p = src.get_pixel(x, y).0;
            if p[3] >= 128 {
                total_opaque += 1;
                let b = (p[0] >> 4, p[1] >> 4, p[2] >> 4);
                *coarse_buckets.entry(b).or_insert(0) += 1;

                let max_c = p[0].max(p[1]).max(p[2]);
                let min_c = p[0].min(p[1]).min(p[2]);
                let chroma = max_c - min_c;
                if chroma <= 18 {
                    neutral_count += 1;
                    if max_c <= 55 || min_c >= 200 {
                        extreme_bw_count += 1;
                    }
                }
                if x + stride < ow {
                    let q = src.get_pixel(x + stride, y).0;
                    if q[3] >= 128 {
                        total_pairs += 1;
                        let diff = (p[0] as i32 - q[0] as i32).abs()
                            + (p[1] as i32 - q[1] as i32).abs()
                            + (p[2] as i32 - q[2] as i32).abs();
                        if diff <= 12 {
                            flat_pairs += 1;
                        }
                    }
                }
            }
            x += stride;
        }
        y += stride;
    }

    let total_f = total_opaque.max(1) as f32;
    let neutral_ratio = neutral_count as f32 / total_f;
    let bw_ratio = extreme_bw_count as f32 / total_f;
    let flat_ratio = flat_pairs as f32 / total_pairs.max(1) as f32;

    // Count significant color buckets (> 0.25% of opaque area)
    let min_bucket = (total_opaque as f32 * 0.0025).max(3.0) as usize;
    let significant_buckets = coarse_buckets
        .values()
        .filter(|&&c| c >= min_bucket)
        .count();

    let (resolved_preset, detected_kind) = match options.preset {
        VectorPreset::Auto => {
            if neutral_ratio > 0.88 && bw_ratio > 0.72 && significant_buckets <= 8 {
                (VectorPreset::LineArt, "Traço / Line Art")
            } else if significant_buckets <= 14 && flat_ratio > 0.62 {
                (VectorPreset::LogoFlat, "Logo / Arte Flat")
            } else if significant_buckets <= 42 && flat_ratio > 0.40 {
                (VectorPreset::Illustration, "Ilustração / Estampa")
            } else {
                (VectorPreset::PhotoPoster, "Foto / Arte Complexa")
            }
        }
        VectorPreset::LogoFlat => (VectorPreset::LogoFlat, "Logo / Arte Flat (Manual)"),
        VectorPreset::Illustration => (VectorPreset::Illustration, "Ilustração (Manual)"),
        VectorPreset::LineArt => (VectorPreset::LineArt, "Traço / Line Art (Manual)"),
        VectorPreset::PhotoPoster => (VectorPreset::PhotoPoster, "Foto / Poster (Manual)"),
    };

    let auto_colors = match resolved_preset {
        VectorPreset::LineArt => {
            if neutral_ratio > 0.94 {
                2
            } else {
                4
            }
        }
        VectorPreset::LogoFlat => significant_buckets.clamp(4, 12),
        VectorPreset::Illustration => (significant_buckets.clamp(10, 24)).max(12),
        VectorPreset::PhotoPoster => 28,
        VectorPreset::Auto => 12,
    };
    let resolved_colors = options.colors.unwrap_or(auto_colors).clamp(2, 64);

    // Working resolution: upscale tiny inputs for cleaner curves, cap huge photos for speed & clean nodes
    let target_max = match resolved_preset {
        VectorPreset::LineArt | VectorPreset::LogoFlat => 960u32,
        VectorPreset::Illustration => 920u32,
        VectorPreset::PhotoPoster => 760u32,
        VectorPreset::Auto => 920u32,
    };
    let work_dims = if max_dim > target_max {
        let scale = target_max as f32 / max_dim as f32;
        (
            ((ow as f32 * scale).round() as u32).max(16),
            ((oh as f32 * scale).round() as u32).max(16),
        )
    } else if max_dim < 320 {
        let scale = (640.0 / max_dim as f32).min(3.0);
        (
            ((ow as f32 * scale).round() as u32).max(16),
            ((oh as f32 * scale).round() as u32).max(16),
        )
    } else {
        (ow, oh)
    };

    let (bilateral_passes, bilateral_sigma_color, auto_speckle) = match resolved_preset {
        VectorPreset::LineArt => (1, 24.0, 8),
        VectorPreset::LogoFlat => (2, 28.0, 12),
        VectorPreset::Illustration => (2, 22.0, 10),
        VectorPreset::PhotoPoster => (3, 30.0, 18),
        VectorPreset::Auto => (2, 24.0, 10),
    };

    let speckle_min_area = if options.speckle_cleanup == 0 {
        auto_speckle
    } else {
        options.speckle_cleanup as usize
    };

    // Map precision (0..1) -> Schneider max squared error in working pixels
    let prec = options.curve_precision.clamp(0.0, 1.0) as f64;
    let curve_error = 3.2 - prec * 2.55; // 3.2 (smooth/compact) .. 0.65 (high fidelity)
    let line_error = (curve_error * 0.65).max(0.35);

    // Map corner_sharpness (0..1) -> angle threshold (degrees)
    // Larger threshold detects more corners as sharp; smaller rounds more corners.
    let sharp = options.corner_sharpness.clamp(0.0, 1.0) as f64;
    let corner_threshold_deg = 65.0 + sharp * 68.0; // 65° .. 133°

    let summary = format!(
        "{} • {} cores • {}×{} px • filtro bilateral {}x • despeckle {} px² • Bézier Cúbica (C)",
        detected_kind,
        resolved_colors,
        work_dims.0,
        work_dims.1,
        bilateral_passes,
        speckle_min_area
    );

    AutoPlan {
        detected_kind,
        resolved_preset,
        resolved_colors,
        work_dims,
        bilateral_passes,
        bilateral_sigma_color,
        speckle_min_area,
        corner_threshold_deg,
        curve_error,
        line_error,
        summary,
    }
}

// ============================================================================
// 2. Edge-Preserving Bilateral Filter (Parallel)
// ============================================================================

fn bilateral_filter_rgba(img: &RgbaImage, radius: i32, sigma_color: f32) -> RgbaImage {
    let (w, h) = img.dimensions();
    let w_i = w as i32;
    let h_i = h as i32;
    let inv_2_sigma_c2 = 1.0 / (2.0 * sigma_color * sigma_color);
    let sigma_s = (radius as f32).max(1.0);
    let inv_2_sigma_s2 = 1.0 / (2.0 * sigma_s * sigma_s);

    let src = img.as_raw();
    let row_bytes = w as usize * 4;

    let out_rows: Vec<Vec<u8>> = (0..h_i)
        .into_par_iter()
        .map(|y| {
            let mut row = vec![0u8; row_bytes];
            for x in 0..w_i {
                let c_idx = (y as usize * w as usize + x as usize) * 4;
                let ca = src[c_idx + 3];
                if ca == 0 {
                    continue;
                }
                let cr = src[c_idx] as f32;
                let cg = src[c_idx + 1] as f32;
                let cb = src[c_idx + 2] as f32;

                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut sw = 0.0f32;

                let y0 = (y - radius).max(0);
                let y1 = (y + radius).min(h_i - 1);
                let x0 = (x - radius).max(0);
                let x1 = (x + radius).min(w_i - 1);

                for ny in y0..=y1 {
                    let dy = (ny - y) as f32;
                    for nx in x0..=x1 {
                        let n_idx = (ny as usize * w as usize + nx as usize) * 4;
                        if src[n_idx + 3] == 0 {
                            continue;
                        }
                        let nr = src[n_idx] as f32;
                        let ng = src[n_idx + 1] as f32;
                        let nb = src[n_idx + 2] as f32;

                        let dx = (nx - x) as f32;
                        let d2_s = dx * dx + dy * dy;
                        let dr = nr - cr;
                        let dg = ng - cg;
                        let db = nb - cb;
                        let d2_c = (dr * dr + dg * dg + db * db) / 3.0;

                        let weight = (-d2_s * inv_2_sigma_s2 - d2_c * inv_2_sigma_c2).exp();
                        sr += nr * weight;
                        sg += ng * weight;
                        sb += nb * weight;
                        sw += weight;
                    }
                }

                let dst_x = x as usize * 4;
                if sw > 1e-6 {
                    row[dst_x] = (sr / sw).round().clamp(0.0, 255.0) as u8;
                    row[dst_x + 1] = (sg / sw).round().clamp(0.0, 255.0) as u8;
                    row[dst_x + 2] = (sb / sw).round().clamp(0.0, 255.0) as u8;
                    row[dst_x + 3] = 255;
                } else {
                    row[dst_x] = src[c_idx];
                    row[dst_x + 1] = src[c_idx + 1];
                    row[dst_x + 2] = src[c_idx + 2];
                    row[dst_x + 3] = 255;
                }
            }
            row
        })
        .collect();

    let mut raw = Vec::with_capacity(row_bytes * h as usize);
    for r in out_rows {
        raw.extend_from_slice(&r);
    }
    RgbaImage::from_raw(w, h, raw).expect("valid bilateral buffer")
}

// ============================================================================
// 3. Perceptual Oklab K-Means++ Quantization
// ============================================================================

#[inline]
fn srgb_to_linear(c: u8) -> f32 {
    let v = c as f32 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let s = if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn rgb_to_oklab(r: u8, g: u8, b: u8) -> [f32; 3] {
    let lr = srgb_to_linear(r);
    let lg = srgb_to_linear(g);
    let lb = srgb_to_linear(b);

    let l = (0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb).cbrt();
    let m = (0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb).cbrt();
    let s = (0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb).cbrt();

    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

#[inline]
fn oklab_to_rgb(lab: [f32; 3]) -> [u8; 3] {
    let l_ = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
    let m_ = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
    let s_ = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    let b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;

    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b)]
}

#[inline]
fn oklab_dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

fn quantize_oklab_kmeans(img: &RgbaImage, k: usize) -> RgbaImage {
    let (w, h) = img.dimensions();
    let total = (w as usize) * (h as usize);
    let raw = img.as_raw();

    // Sample up to 24,000 opaque pixels deterministically
    let stride = (total / 24_000).max(1);
    let mut samples: Vec<[f32; 3]> = Vec::with_capacity(24_000);
    let mut i = 0usize;
    while i < total {
        let idx = i * 4;
        if raw[idx + 3] >= 128 {
            samples.push(rgb_to_oklab(raw[idx], raw[idx + 1], raw[idx + 2]));
        }
        i += stride;
    }

    if samples.is_empty() {
        return img.clone();
    }

    let k = k.clamp(2, 64).min(samples.len());

    // Deterministic farthest-point K-Means++ initialization (reproducible, sharp separation of accents)
    let mut centroids: Vec<[f32; 3]> = Vec::with_capacity(k);
    // Start from sample closest to mean
    let mut mean = [0.0f32; 3];
    for s in &samples {
        mean[0] += s[0];
        mean[1] += s[1];
        mean[2] += s[2];
    }
    let inv_n = 1.0 / samples.len() as f32;
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;

    let first = samples
        .iter()
        .min_by(|a, b| {
            oklab_dist2(**a, mean)
                .partial_cmp(&oklab_dist2(**b, mean))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .copied()
        .unwrap_or(samples[0]);
    centroids.push(first);

    let mut min_d2 = vec![f32::MAX; samples.len()];
    for _ in 1..k {
        let last = *centroids.last().unwrap();
        let mut best_idx = 0usize;
        let mut best_d2 = -1.0f32;
        for (idx, &s) in samples.iter().enumerate() {
            let d = oklab_dist2(s, last);
            if d < min_d2[idx] {
                min_d2[idx] = d;
            }
            if min_d2[idx] > best_d2 {
                best_d2 = min_d2[idx];
                best_idx = idx;
            }
        }
        if best_d2 <= 1e-6 {
            break;
        }
        centroids.push(samples[best_idx]);
    }

    // Lloyd iterations
    let actual_k = centroids.len();
    for _ in 0..12 {
        let mut sums = vec![[0.0f64; 3]; actual_k];
        let mut counts = vec![0usize; actual_k];

        for &s in &samples {
            let mut best_c = 0usize;
            let mut best_d = f32::MAX;
            for (ci, &c) in centroids.iter().enumerate() {
                let d = oklab_dist2(s, c);
                if d < best_d {
                    best_d = d;
                    best_c = ci;
                }
            }
            sums[best_c][0] += s[0] as f64;
            sums[best_c][1] += s[1] as f64;
            sums[best_c][2] += s[2] as f64;
            counts[best_c] += 1;
        }

        let mut moved = 0.0f32;
        for ci in 0..actual_k {
            if counts[ci] > 0 {
                let nc = [
                    (sums[ci][0] / counts[ci] as f64) as f32,
                    (sums[ci][1] / counts[ci] as f64) as f32,
                    (sums[ci][2] / counts[ci] as f64) as f32,
                ];
                moved = moved.max(oklab_dist2(centroids[ci], nc));
                centroids[ci] = nc;
            }
        }
        if moved < 1e-6 {
            break;
        }
    }

    let palette_rgb: Vec<[u8; 3]> = centroids.iter().map(|&c| oklab_to_rgb(c)).collect();

    // Assign all pixels in parallel
    let out_raw: Vec<u8> = (0..h as usize)
        .into_par_iter()
        .flat_map(|y| {
            let mut row = vec![0u8; w as usize * 4];
            for x in 0..w as usize {
                let idx = (y * w as usize + x) * 4;
                if raw[idx + 3] < 128 {
                    continue;
                }
                let lab = rgb_to_oklab(raw[idx], raw[idx + 1], raw[idx + 2]);
                let mut best_c = 0usize;
                let mut best_d = f32::MAX;
                for (ci, &c) in centroids.iter().enumerate() {
                    let d = oklab_dist2(lab, c);
                    if d < best_d {
                        best_d = d;
                        best_c = ci;
                    }
                }
                let rgb = palette_rgb[best_c];
                row[x * 4] = rgb[0];
                row[x * 4 + 1] = rgb[1];
                row[x * 4 + 2] = rgb[2];
                row[x * 4 + 3] = 255;
            }
            row
        })
        .collect();

    RgbaImage::from_raw(w, h, out_raw).expect("valid quantized buffer")
}

// ============================================================================
// 4. Connected-Component Speckle & Anti-Aliasing Halo Cleanup
// ============================================================================

fn remove_small_regions(img: &RgbaImage, min_area: usize) -> RgbaImage {
    let (w, h) = img.dimensions();
    let wu = w as usize;
    let hu = h as usize;
    let mut out = img.clone();
    let mut visited = vec![false; wu * hu];
    let mut queue = VecDeque::new();
    let mut region = Vec::new();
    let mut neighbor_counts: HashMap<[u8; 4], usize> = HashMap::new();

    for sy in 0..hu {
        for sx in 0..wu {
            let s_idx = sy * wu + sx;
            if visited[s_idx] {
                continue;
            }
            let target = out.get_pixel(sx as u32, sy as u32).0;
            visited[s_idx] = true;
            region.clear();
            neighbor_counts.clear();
            queue.clear();
            queue.push_back((sx, sy));

            while let Some((cx, cy)) = queue.pop_front() {
                region.push((cx, cy));
                let dirs: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
                for (dx, dy) in dirs {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx < 0 || ny < 0 || nx >= wu as isize || ny >= hu as isize {
                        continue;
                    }
                    let nxu = nx as usize;
                    let nyu = ny as usize;
                    let n_col = out.get_pixel(nxu as u32, nyu as u32).0;
                    if n_col == target {
                        let n_idx = nyu * wu + nxu;
                        if !visited[n_idx] {
                            visited[n_idx] = true;
                            queue.push_back((nxu, nyu));
                        }
                    } else {
                        *neighbor_counts.entry(n_col).or_insert(0) += 1;
                    }
                }
            }

            if region.len() < min_area {
                if let Some((&best_col, _)) = neighbor_counts.iter().max_by_key(|&(_, &c)| c) {
                    for &(rx, ry) in &region {
                        out.put_pixel(rx as u32, ry as u32, Rgba(best_col));
                    }
                }
            }
        }
    }

    out
}

fn remove_border_background(img: &mut RgbaImage) {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return;
    }
    let mut border_counts: HashMap<[u8; 4], usize> = HashMap::new();
    for x in 0..w {
        let top = img.get_pixel(x, 0).0;
        let bot = img.get_pixel(x, h - 1).0;
        if top[3] > 0 {
            *border_counts.entry(top).or_insert(0) += 1;
        }
        if bot[3] > 0 {
            *border_counts.entry(bot).or_insert(0) += 1;
        }
    }
    for y in 0..h {
        let left = img.get_pixel(0, y).0;
        let right = img.get_pixel(w - 1, y).0;
        if left[3] > 0 {
            *border_counts.entry(left).or_insert(0) += 1;
        }
        if right[3] > 0 {
            *border_counts.entry(right).or_insert(0) += 1;
        }
    }
    let Some((&bg_col, _)) = border_counts.iter().max_by_key(|&(_, &c)| c) else {
        return;
    };

    let wu = w as usize;
    let hu = h as usize;
    let mut visited = vec![false; wu * hu];
    let mut queue = VecDeque::new();

    let try_seed = |x: usize, y: usize, img: &RgbaImage, visited: &mut [bool], queue: &mut VecDeque<(usize, usize)>| {
        let idx = y * wu + x;
        if !visited[idx] && img.get_pixel(x as u32, y as u32).0 == bg_col {
            visited[idx] = true;
            queue.push_back((x, y));
        }
    };

    for x in 0..wu {
        try_seed(x, 0, img, &mut visited, &mut queue);
        try_seed(x, hu - 1, img, &mut visited, &mut queue);
    }
    for y in 0..hu {
        try_seed(0, y, img, &mut visited, &mut queue);
        try_seed(wu - 1, y, img, &mut visited, &mut queue);
    }

    while let Some((cx, cy)) = queue.pop_front() {
        img.put_pixel(cx as u32, cy as u32, Rgba([0, 0, 0, 0]));
        for (dx, dy) in [(1isize, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || nx >= wu as isize || ny >= hu as isize {
                continue;
            }
            let nxu = nx as usize;
            let nyu = ny as usize;
            let idx = nyu * wu + nxu;
            if !visited[idx] && img.get_pixel(nxu as u32, nyu as u32).0 == bg_col {
                visited[idx] = true;
                queue.push_back((nxu, nyu));
            }
        }
    }
}

// ============================================================================
// 5. Shared-Boundary Topology + Corner Detection + Schneider Cubic Fitting
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Dir {
    East = 0,
    South = 1,
    West = 2,
    North = 3,
}

impl Dir {
    #[inline]
    fn bit(self) -> u8 {
        1 << (self as u8)
    }
    #[inline]
    fn turn_right(self) -> Self {
        match self {
            Self::East => Self::South,
            Self::South => Self::West,
            Self::West => Self::North,
            Self::North => Self::East,
        }
    }
    #[inline]
    fn turn_left(self) -> Self {
        match self {
            Self::East => Self::North,
            Self::South => Self::East,
            Self::West => Self::South,
            Self::North => Self::West,
        }
    }
    #[inline]
    fn opposite(self) -> Self {
        self.turn_right().turn_right()
    }
    #[inline]
    fn delta(self) -> (isize, isize) {
        match self {
            Self::East => (1, 0),
            Self::South => (0, 1),
            Self::West => (-1, 0),
            Self::North => (0, -1),
        }
    }
}

#[derive(Clone)]
enum Seg {
    Line((f64, f64), (f64, f64)),
    Cubic((f64, f64), (f64, f64), (f64, f64), (f64, f64)),
}

#[derive(Clone)]
struct FittedChain {
    segments: Vec<Seg>,
    is_closed: bool,
    right_color: [u8; 4],
    left_color: [u8; 4],
    start_vertex: (usize, usize),
    end_vertex: (usize, usize),
    start_dir: Dir,
    end_dir: Dir,
}

fn color_at(img: &RgbaImage, x: isize, y: isize) -> [u8; 4] {
    let (w, h) = img.dimensions();
    if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
        return [0, 0, 0, 0];
    }
    let p = img.get_pixel(x as u32, y as u32).0;
    if p[3] == 0 {
        [0, 0, 0, 0]
    } else {
        p
    }
}

fn edge_colors(img: &RgbaImage, vx: usize, vy: usize, dir: Dir) -> ([u8; 4], [u8; 4]) {
    let x = vx as isize;
    let y = vy as isize;
    match dir {
        Dir::East => (color_at(img, x, y), color_at(img, x, y - 1)),
        Dir::South => (color_at(img, x - 1, y), color_at(img, x, y)),
        Dir::West => (color_at(img, x - 1, y - 1), color_at(img, x - 1, y)),
        Dir::North => (color_at(img, x, y - 1), color_at(img, x - 1, y - 1)),
    }
}

fn is_junction_vertex(img: &RgbaImage, vx: usize, vy: usize, w: usize, h: usize) -> bool {
    if (vx == 0 || vx == w) && (vy == 0 || vy == h) {
        return true;
    }
    let x = vx as isize;
    let y = vy as isize;
    let tl = color_at(img, x - 1, y - 1);
    let tr = color_at(img, x, y - 1);
    let bl = color_at(img, x - 1, y);
    let br = color_at(img, x, y);

    if tl == br && tr == bl && tl != tr {
        return true;
    }

    let mut colors = [tl, tr, bl, br];
    colors.sort_unstable();
    let mut distinct = 1usize;
    for i in 1..4 {
        if colors[i] != colors[i - 1] {
            distinct += 1;
        }
    }
    distinct >= 3
}

fn build_cubic_vector_layers(
    img: &RgbaImage,
    corner_threshold_deg: f64,
    curve_error: f64,
    line_error: f64,
) -> Vec<([u8; 4], Vec<CubicOp>)> {
    let (w, h) = img.dimensions();
    let wu = w as usize;
    let hu = h as usize;
    let v_stride = wu + 1;

    let mut visited = vec![0u8; (wu + 1) * (hu + 1)];
    let mut is_junction = vec![false; (wu + 1) * (hu + 1)];
    for vy in 0..=hu {
        for vx in 0..=wu {
            is_junction[vy * v_stride + vx] = is_junction_vertex(img, vx, vy, wu, hu);
        }
    }

    let mark_pair = |visited: &mut [u8], vx: usize, vy: usize, dir: Dir| {
        visited[vy * v_stride + vx] |= dir.bit();
        let (dx, dy) = dir.delta();
        let nx = (vx as isize + dx) as usize;
        let ny = (vy as isize + dy) as usize;
        visited[ny * v_stride + nx] |= dir.opposite().bit();
    };

    let mut raw_chains: Vec<(
        Vec<(f64, f64)>,
        bool,
        [u8; 4],
        [u8; 4],
        (usize, usize),
        (usize, usize),
        Dir,
        Dir,
    )> = Vec::new();

    let mut trace_from = |visited: &mut [u8],
                          sx: usize,
                          sy: usize,
                          start_dir: Dir,
                          stop_at_junction: bool| {
        let (r_col, l_col) = edge_colors(img, sx, sy, start_dir);
        let mut pts = vec![(sx as f64, sy as f64)];
        let mut cx = sx;
        let mut cy = sy;
        let mut dir = start_dir;
        let mut is_closed = false;

        loop {
            mark_pair(visited, cx, cy, dir);
            let (dx, dy) = dir.delta();
            let nx = (cx as isize + dx) as usize;
            let ny = (cy as isize + dy) as usize;

            if stop_at_junction && is_junction[ny * v_stride + nx] {
                pts.push((nx as f64, ny as f64));
                cx = nx;
                cy = ny;
                break;
            }
            if !stop_at_junction && nx == sx && ny == sy {
                is_closed = true;
                break;
            }

            pts.push((nx as f64, ny as f64));
            let candidates = [dir.turn_right(), dir, dir.turn_left()];
            let next_dir = candidates
                .into_iter()
                .find(|&d| edge_colors(img, nx, ny, d) == (r_col, l_col))
                .expect("non-junction 2-color boundary must continue uniquely");

            cx = nx;
            cy = ny;
            dir = next_dir;
        }

        raw_chains.push((
            pts,
            is_closed,
            r_col,
            l_col,
            (sx, sy),
            (cx, cy),
            start_dir,
            dir,
        ));
    };

    // Pass 1: open chains between junctions
    for vy in 0..=hu {
        for vx in 0..=wu {
            if !is_junction[vy * v_stride + vx] {
                continue;
            }
            for dir in [Dir::East, Dir::South, Dir::West, Dir::North] {
                if (visited[vy * v_stride + vx] & dir.bit()) != 0 {
                    continue;
                }
                let (r_col, l_col) = edge_colors(img, vx, vy, dir);
                if r_col == l_col {
                    continue;
                }
                let (dx, dy) = dir.delta();
                let nx = vx as isize + dx;
                let ny = vy as isize + dy;
                if nx < 0 || ny < 0 || nx > wu as isize || ny > hu as isize {
                    continue;
                }
                trace_from(&mut visited, vx, vy, dir, true);
            }
        }
    }

    // Pass 2: isolated closed loops without junctions
    for vy in 0..=hu {
        for vx in 0..=wu {
            for dir in [Dir::East, Dir::South, Dir::West, Dir::North] {
                if (visited[vy * v_stride + vx] & dir.bit()) != 0 {
                    continue;
                }
                let (r_col, l_col) = edge_colors(img, vx, vy, dir);
                if r_col == l_col {
                    continue;
                }
                let (dx, dy) = dir.delta();
                let nx = vx as isize + dx;
                let ny = vy as isize + dy;
                if nx < 0 || ny < 0 || nx > wu as isize || ny > hu as isize {
                    continue;
                }
                trace_from(&mut visited, vx, vy, dir, false);
            }
        }
    }

    // Fit all chains in parallel with corner detection + Schneider cubic Bézier
    let chains: Vec<FittedChain> = raw_chains
        .into_par_iter()
        .map(
            |(pts, is_closed, r_col, l_col, sv, ev, sd, ed)| {
                let segments = fit_chain_to_cubics(
                    &pts,
                    is_closed,
                    corner_threshold_deg,
                    curve_error,
                    line_error,
                );
                FittedChain {
                    segments,
                    is_closed,
                    right_color: r_col,
                    left_color: l_col,
                    start_vertex: sv,
                    end_vertex: ev,
                    start_dir: sd,
                    end_dir: ed,
                }
            },
        )
        .collect();

    // Stitch chains per color into closed paths (identical curves on both sides -> 0% cracks!)
    #[derive(Clone, Copy)]
    struct DirectedRef {
        chain_idx: usize,
        forward: bool,
        start_vertex: (usize, usize),
        start_dir: Dir,
        end_vertex: (usize, usize),
        end_dir: Dir,
    }

    let mut color_chains: BTreeMap<[u8; 4], Vec<DirectedRef>> = BTreeMap::new();
    for (idx, chain) in chains.iter().enumerate() {
        if chain.right_color[3] != 0 {
            color_chains
                .entry(chain.right_color)
                .or_default()
                .push(DirectedRef {
                    chain_idx: idx,
                    forward: true,
                    start_vertex: chain.start_vertex,
                    start_dir: chain.start_dir,
                    end_vertex: chain.end_vertex,
                    end_dir: chain.end_dir,
                });
        }
        if chain.left_color[3] != 0 {
            color_chains
                .entry(chain.left_color)
                .or_default()
                .push(DirectedRef {
                    chain_idx: idx,
                    forward: false,
                    start_vertex: chain.end_vertex,
                    start_dir: chain.end_dir.opposite(),
                    end_vertex: chain.start_vertex,
                    end_dir: chain.start_dir.opposite(),
                });
        }
    }

    let mut layers = Vec::with_capacity(color_chains.len());
    for (rgba, refs) in color_chains {
        let mut ops: Vec<CubicOp> = Vec::new();
        let mut by_start: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        let mut used = vec![false; refs.len()];

        for (i, r) in refs.iter().enumerate() {
            if chains[r.chain_idx].is_closed {
                used[i] = true;
                push_chain_segments(&mut ops, &chains[r.chain_idx].segments, r.forward, true);
                ops.push(CubicOp::Close);
            } else {
                by_start.entry(r.start_vertex).or_default().push(i);
            }
        }

        for start_i in 0..refs.len() {
            if used[start_i] {
                continue;
            }
            used[start_i] = true;
            let first = refs[start_i];
            let loop_start = first.start_vertex;

            let mut cur = first;
            push_chain_segments(&mut ops, &chains[cur.chain_idx].segments, cur.forward, true);

            while cur.end_vertex != loop_start {
                let candidates = [cur.end_dir.turn_right(), cur.end_dir, cur.end_dir.turn_left()];
                let list = by_start
                    .get(&cur.end_vertex)
                    .expect("open boundary chain must continue at junction");
                let next_idx = candidates
                    .into_iter()
                    .find_map(|d| {
                        list.iter()
                            .copied()
                            .find(|&idx| !used[idx] && refs[idx].start_dir == d)
                    })
                    .or_else(|| list.iter().copied().find(|&idx| !used[idx]))
                    .expect("color boundary must close at junction");

                used[next_idx] = true;
                cur = refs[next_idx];
                push_chain_segments(&mut ops, &chains[cur.chain_idx].segments, cur.forward, false);
            }

            ops.push(CubicOp::Close);
        }

        if !ops.is_empty() {
            layers.push((rgba, ops));
        }
    }

    layers
}

fn push_chain_segments(ops: &mut Vec<CubicOp>, segs: &[Seg], forward: bool, emit_move: bool) {
    if segs.is_empty() {
        return;
    }
    if forward {
        if emit_move {
            let p0 = match segs[0] {
                Seg::Line(a, _) | Seg::Cubic(a, _, _, _) => a,
            };
            ops.push(CubicOp::MoveTo(p0.0, p0.1));
        }
        for seg in segs {
            match *seg {
                Seg::Line(_, b) => ops.push(CubicOp::LineTo(b.0, b.1)),
                Seg::Cubic(_, c1, c2, p3) => {
                    ops.push(CubicOp::CubicTo(c1.0, c1.1, c2.0, c2.1, p3.0, p3.1))
                }
            }
        }
    } else {
        if emit_move {
            let p_end = match segs[segs.len() - 1] {
                Seg::Line(_, b) | Seg::Cubic(_, _, _, b) => b,
            };
            ops.push(CubicOp::MoveTo(p_end.0, p_end.1));
        }
        for seg in segs.iter().rev() {
            match *seg {
                Seg::Line(a, _) => ops.push(CubicOp::LineTo(a.0, a.1)),
                Seg::Cubic(p0, c1, c2, _) => {
                    ops.push(CubicOp::CubicTo(c2.0, c2.1, c1.0, c1.1, p0.0, p0.1))
                }
            }
        }
    }
}

// ============================================================================
// 6. Staircase De-aliasing, Corner Detection & Schneider Cubic Fitting
// ============================================================================

fn fit_chain_to_cubics(
    raw_pts: &[(f64, f64)],
    is_closed: bool,
    corner_threshold_deg: f64,
    curve_error: f64,
    line_error: f64,
) -> Vec<Seg> {
    if raw_pts.len() < 2 {
        return Vec::new();
    }
    if !is_closed && raw_pts.len() == 2 {
        return vec![Seg::Line(raw_pts[0], raw_pts[1])];
    }

    // Light Chaikin / midpoint de-staircasing (1 pass) preserving endpoints
    let pts = destaircase_points(raw_pts, is_closed);

    if is_closed {
        let n = pts.len();
        if n < 3 {
            return Vec::new();
        }
        let corners = detect_corners_closed(&pts, corner_threshold_deg);
        if corners.is_empty() {
            // Smooth closed loop: split at two opposite extremes for clean C1 fit
            let mid = n / 2;
            let mut seg1: Vec<(f64, f64)> = pts[0..=mid].to_vec();
            let mut seg2: Vec<(f64, f64)> = pts[mid..].to_vec();
            seg2.push(pts[0]);

            let t0 = loop_tangent(&pts, 0);
            let tm = loop_tangent(&pts, mid);
            let mut out = Vec::new();
            fit_span_with_tangents(&mut seg1, t0, (-tm.0, -tm.1), curve_error, line_error, &mut out);
            fit_span_with_tangents(&mut seg2, tm, (-t0.0, -t0.1), curve_error, line_error, &mut out);
            return out;
        }

        let mut out = Vec::new();
        for ci in 0..corners.len() {
            let a = corners[ci];
            let b = corners[(ci + 1) % corners.len()];
            let mut span = Vec::new();
            let mut idx = a;
            loop {
                span.push(pts[idx]);
                if idx == b {
                    break;
                }
                idx = (idx + 1) % n;
            }
            fit_open_span(&span, curve_error, line_error, &mut out);
        }
        out
    } else {
        let corners = detect_corners_open(&pts, corner_threshold_deg);
        let mut out = Vec::new();
        let mut prev = 0usize;
        for c in corners {
            if c > prev {
                fit_open_span(&pts[prev..=c], curve_error, line_error, &mut out);
                prev = c;
            }
        }
        if prev < pts.len() - 1 {
            fit_open_span(&pts[prev..], curve_error, line_error, &mut out);
        }
        out
    }
}

/// Gently removes 1px grid staircases while keeping endpoints pinned and preserving straight runs.
fn destaircase_points(pts: &[(f64, f64)], is_closed: bool) -> Vec<(f64, f64)> {
    let n = pts.len();
    if n < 4 {
        return pts.to_vec();
    }
    let mut cur = pts.to_vec();
    for _ in 0..2 {
        let mut next = cur.clone();
        if is_closed {
            for i in 0..n {
                let prev = cur[(i + n - 1) % n];
                let p = cur[i];
                let nxt = cur[(i + 1) % n];
                next[i] = (
                    0.25 * prev.0 + 0.5 * p.0 + 0.25 * nxt.0,
                    0.25 * prev.1 + 0.5 * p.1 + 0.25 * nxt.1,
                );
            }
        } else {
            for i in 1..(n - 1) {
                let prev = cur[i - 1];
                let p = cur[i];
                let nxt = cur[i + 1];
                next[i] = (
                    0.25 * prev.0 + 0.5 * p.0 + 0.25 * nxt.0,
                    0.25 * prev.1 + 0.5 * p.1 + 0.25 * nxt.1,
                );
            }
        }
        cur = next;
    }
    cur
}

fn detect_corners_open(pts: &[(f64, f64)], threshold_deg: f64) -> Vec<usize> {
    let n = pts.len();
    if n < 7 {
        return Vec::new();
    }
    let k = 3usize.min(n / 3);
    let mut angles = vec![180.0f64; n];
    for i in k..(n - k) {
        angles[i] = corner_angle_deg(pts[i - k], pts[i], pts[i + k]);
    }
    let mut corners = Vec::new();
    let mut i = k;
    while i < n - k {
        if angles[i] < threshold_deg {
            // Find sharpest local minimum in neighborhood
            let mut best = i;
            let end = (i + k + 1).min(n - k);
            for j in (i + 1)..end {
                if angles[j] < angles[best] {
                    best = j;
                }
            }
            if corners.last().map_or(true, |&last| best > last + k) {
                corners.push(best);
            }
            i = best + k;
        } else {
            i += 1;
        }
    }
    corners
}

fn detect_corners_closed(pts: &[(f64, f64)], threshold_deg: f64) -> Vec<usize> {
    let n = pts.len();
    if n < 8 {
        return Vec::new();
    }
    let k = 3usize.min(n / 4).max(2);
    let mut angles = vec![180.0f64; n];
    for i in 0..n {
        let a = pts[(i + n - k) % n];
        let b = pts[i];
        let c = pts[(i + k) % n];
        angles[i] = corner_angle_deg(a, b, c);
    }

    let mut corners = Vec::new();
    for i in 0..n {
        if angles[i] >= threshold_deg {
            continue;
        }
        let mut is_min = true;
        for d in 1..=k {
            if angles[(i + n - d) % n] < angles[i] || angles[(i + d) % n] <= angles[i] {
                is_min = false;
                break;
            }
        }
        if is_min {
            corners.push(i);
        }
    }
    corners
}

fn corner_angle_deg(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    let v1 = (a.0 - b.0, a.1 - b.1);
    let v2 = (c.0 - b.0, c.1 - b.1);
    let l1 = (v1.0 * v1.0 + v1.1 * v1.1).sqrt();
    let l2 = (v2.0 * v2.0 + v2.1 * v2.1).sqrt();
    if l1 < 1e-6 || l2 < 1e-6 {
        return 180.0;
    }
    let cos_a = ((v1.0 * v2.0 + v1.1 * v2.1) / (l1 * l2)).clamp(-1.0, 1.0);
    cos_a.acos().to_degrees()
}

fn loop_tangent(pts: &[(f64, f64)], idx: usize) -> (f64, f64) {
    let n = pts.len();
    let prev = pts[(idx + n - 2) % n];
    let next = pts[(idx + 2) % n];
    normalize((next.0 - prev.0, next.1 - prev.1))
}

fn fit_open_span(pts: &[(f64, f64)], curve_error: f64, line_error: f64, out: &mut Vec<Seg>) {
    if pts.len() < 2 {
        return;
    }
    let p0 = pts[0];
    let p_last = pts[pts.len() - 1];
    if pts.len() == 2 || max_line_deviation(pts) <= line_error {
        out.push(Seg::Line(p0, p_last));
        return;
    }

    let t_left = left_tangent(pts);
    let t_right = right_tangent(pts);
    fit_span_with_tangents(pts, t_left, t_right, curve_error, line_error, out);
}

fn max_line_deviation(pts: &[(f64, f64)]) -> f64 {
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len2 = dx * dx + dy * dy;
    let mut max_d = 0.0f64;
    for &p in &pts[1..pts.len() - 1] {
        let d = if len2 < 1e-9 {
            dist(p, a)
        } else {
            let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0);
            dist(p, (a.0 + t * dx, a.1 + t * dy))
        };
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

/// Philip J. Schneider's Cubic Bézier Curve Fitting algorithm (Graphics Gems, 1990).
fn fit_span_with_tangents(
    pts: &[(f64, f64)],
    t_hat1: (f64, f64),
    t_hat2: (f64, f64),
    error: f64,
    line_error: f64,
    out: &mut Vec<Seg>,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    if n == 2 || max_line_deviation(pts) <= line_error {
        out.push(Seg::Line(pts[0], pts[n - 1]));
        return;
    }

    let mut u = chord_length_parameterize(pts);
    let mut bez = generate_bezier(pts, &u, t_hat1, t_hat2);
    let (mut max_err, mut split_idx) = compute_max_error(pts, &bez, &u);

    let err_sq = error * error;
    if max_err < err_sq {
        out.push(Seg::Cubic(bez[0], bez[1], bez[2], bez[3]));
        return;
    }

    // Try Newton-Raphson reparameterization if close to tolerance
    let iter_err = err_sq * 4.0;
    if max_err < iter_err {
        for _ in 0..4 {
            reparameterize(pts, &mut u, &bez);
            bez = generate_bezier(pts, &u, t_hat1, t_hat2);
            let (e, sp) = compute_max_error(pts, &bez, &u);
            max_err = e;
            split_idx = sp;
            if max_err < err_sq {
                out.push(Seg::Cubic(bez[0], bez[1], bez[2], bez[3]));
                return;
            }
        }
    }

    // Subdivide at point of maximum error with C1 center tangent
    let split = split_idx.clamp(1, n - 2);
    if n <= 4 {
        out.push(Seg::Cubic(bez[0], bez[1], bez[2], bez[3]));
        return;
    }
    let t_center = center_tangent(pts, split);
    fit_span_with_tangents(&pts[..=split], t_hat1, t_center, error, line_error, out);
    fit_span_with_tangents(
        &pts[split..],
        (-t_center.0, -t_center.1),
        t_hat2,
        error,
        line_error,
        out,
    );
}

fn chord_length_parameterize(pts: &[(f64, f64)]) -> Vec<f64> {
    let mut u = vec![0.0f64; pts.len()];
    for i in 1..pts.len() {
        u[i] = u[i - 1] + dist(pts[i], pts[i - 1]);
    }
    let total = u[pts.len() - 1];
    if total > 1e-9 {
        for v in &mut u {
            *v /= total;
        }
    }
    u
}

fn generate_bezier(
    pts: &[(f64, f64)],
    u: &[f64],
    t_hat1: (f64, f64),
    t_hat2: (f64, f64),
) -> [(f64, f64); 4] {
    let p0 = pts[0];
    let p3 = pts[pts.len() - 1];

    let mut c00 = 0.0f64;
    let mut c01 = 0.0f64;
    let mut c11 = 0.0f64;
    let mut x0 = 0.0f64;
    let mut x1 = 0.0f64;

    for i in 0..pts.len() {
        let t = u[i];
        let mt = 1.0 - t;
        let b0 = mt * mt * mt;
        let b1 = 3.0 * t * mt * mt;
        let b2 = 3.0 * t * t * mt;
        let b3 = t * t * t;

        let a1 = (t_hat1.0 * b1, t_hat1.1 * b1);
        let a2 = (t_hat2.0 * b2, t_hat2.1 * b2);

        c00 += dot(a1, a1);
        c01 += dot(a1, a2);
        c11 += dot(a2, a2);

        let tmp = (
            pts[i].0 - (p0.0 * (b0 + b1) + p3.0 * (b2 + b3)),
            pts[i].1 - (p0.1 * (b0 + b1) + p3.1 * (b2 + b3)),
        );
        x0 += dot(a1, tmp);
        x1 += dot(a2, tmp);
    }

    let det_c0_c1 = c00 * c11 - c01 * c01;
    let (alpha_l, alpha_r) = if det_c0_c1.abs() > 1e-9 {
        (
            (c11 * x0 - c01 * x1) / det_c0_c1,
            (c00 * x1 - c01 * x0) / det_c0_c1,
        )
    } else {
        (0.0, 0.0)
    };

    let seg_len = dist(p0, p3);
    let eps = 1e-6 * seg_len;
    let (al, ar) = if alpha_l < eps || alpha_r < eps {
        let d = seg_len / 3.0;
        (d, d)
    } else {
        // Clamp extreme handles to avoid loops/cusps
        let max_h = seg_len * 1.35;
        (alpha_l.min(max_h), alpha_r.min(max_h))
    };

    let p1 = (p0.0 + t_hat1.0 * al, p0.1 + t_hat1.1 * al);
    let p2 = (p3.0 + t_hat2.0 * ar, p3.1 + t_hat2.1 * ar);
    [p0, p1, p2, p3]
}

fn eval_cubic(b: &[(f64, f64); 4], t: f64) -> (f64, f64) {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let t2 = t * t;
    let a = mt2 * mt;
    let b1 = 3.0 * mt2 * t;
    let b2 = 3.0 * mt * t2;
    let c = t2 * t;
    (
        a * b[0].0 + b1 * b[1].0 + b2 * b[2].0 + c * b[3].0,
        a * b[0].1 + b1 * b[1].1 + b2 * b[2].1 + c * b[3].1,
    )
}

fn eval_cubic_d1(b: &[(f64, f64); 4], t: f64) -> (f64, f64) {
    let mt = 1.0 - t;
    let k0 = 3.0 * mt * mt;
    let k1 = 6.0 * mt * t;
    let k2 = 3.0 * t * t;
    (
        k0 * (b[1].0 - b[0].0) + k1 * (b[2].0 - b[1].0) + k2 * (b[3].0 - b[2].0),
        k0 * (b[1].1 - b[0].1) + k1 * (b[2].1 - b[1].1) + k2 * (b[3].1 - b[2].1),
    )
}

fn eval_cubic_d2(b: &[(f64, f64); 4], t: f64) -> (f64, f64) {
    let mt = 1.0 - t;
    let k0 = 6.0 * mt;
    let k1 = 6.0 * t;
    (
        k0 * (b[2].0 - 2.0 * b[1].0 + b[0].0) + k1 * (b[3].0 - 2.0 * b[2].0 + b[1].0),
        k0 * (b[2].1 - 2.0 * b[1].1 + b[0].1) + k1 * (b[3].1 - 2.0 * b[2].1 + b[1].1),
    )
}

fn reparameterize(pts: &[(f64, f64)], u: &mut [f64], bez: &[(f64, f64); 4]) {
    for i in 1..(pts.len() - 1) {
        let t = u[i];
        let q = eval_cubic(bez, t);
        let q1 = eval_cubic_d1(bez, t);
        let q2 = eval_cubic_d2(bez, t);
        let diff = (q.0 - pts[i].0, q.1 - pts[i].1);
        let num = dot(diff, q1);
        let den = dot(q1, q1) + dot(diff, q2);
        if den.abs() > 1e-9 {
            u[i] = (t - num / den).clamp(0.0, 1.0);
        }
    }
}

fn compute_max_error(pts: &[(f64, f64)], bez: &[(f64, f64); 4], u: &[f64]) -> (f64, usize) {
    let mut max_d2 = 0.0f64;
    let mut split = pts.len() / 2;
    for i in 1..(pts.len() - 1) {
        let q = eval_cubic(bez, u[i]);
        let dx = q.0 - pts[i].0;
        let dy = q.1 - pts[i].1;
        let d2 = dx * dx + dy * dy;
        if d2 > max_d2 {
            max_d2 = d2;
            split = i;
        }
    }
    (max_d2, split)
}

fn left_tangent(pts: &[(f64, f64)]) -> (f64, f64) {
    let step = 2usize.min(pts.len() - 1);
    normalize((pts[step].0 - pts[0].0, pts[step].1 - pts[0].1))
}

fn right_tangent(pts: &[(f64, f64)]) -> (f64, f64) {
    let n = pts.len();
    let step = 2usize.min(n - 1);
    normalize((pts[n - 1 - step].0 - pts[n - 1].0, pts[n - 1 - step].1 - pts[n - 1].1))
}

fn center_tangent(pts: &[(f64, f64)], center: usize) -> (f64, f64) {
    let v1 = (pts[center - 1].0 - pts[center].0, pts[center - 1].1 - pts[center].1);
    let v2 = (pts[center].0 - pts[center + 1].0, pts[center].1 - pts[center + 1].1);
    let avg = ((v1.0 + v2.0) * 0.5, (v1.1 + v2.1) * 0.5);
    let n = normalize(avg);
    if n.0 == 0.0 && n.1 == 0.0 {
        normalize(v1)
    } else {
        n
    }
}

#[inline]
fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

#[inline]
fn dot(a: (f64, f64), b: (f64, f64)) -> f64 {
    a.0 * b.0 + a.1 * b.1
}

#[inline]
fn normalize(v: (f64, f64)) -> (f64, f64) {
    let l = (v.0 * v.0 + v.1 * v.1).sqrt();
    if l < 1e-9 {
        (0.0, 0.0)
    } else {
        (v.0 / l, v.1 / l)
    }
}

// ============================================================================
// 7. Clean SVG & Skia Path Helpers
// ============================================================================

fn build_skia_path(ops: &[CubicOp]) -> Option<tiny_skia::Path> {
    let mut pb = tiny_skia::PathBuilder::new();
    for &op in ops {
        match op {
            CubicOp::MoveTo(x, y) => pb.move_to(x as f32, y as f32),
            CubicOp::LineTo(x, y) => pb.line_to(x as f32, y as f32),
            CubicOp::CubicTo(x1, y1, x2, y2, x3, y3) => {
                pb.cubic_to(x1 as f32, y1 as f32, x2 as f32, y2 as f32, x3 as f32, y3 as f32)
            }
            CubicOp::Close => pb.close(),
        }
    }
    pb.finish()
}

fn fmt_num(out: &mut String, v: f64) {
    let r = (v * 100.0).round() / 100.0;
    if (r - r.round()).abs() < 1e-4 {
        let _ = write!(out, "{}", r.round() as i64);
    } else {
        let s = format!("{:.2}", r);
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        out.push_str(trimmed);
    }
}

fn emit_cubic_svg(
    layers: &[([u8; 4], Vec<CubicOp>)],
    work_w: u32,
    work_h: u32,
    out_w: u32,
    out_h: u32,
) -> String {
    let mut svg = String::with_capacity(16384);
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" width="{}" height="{}">"#,
        work_w, work_h, out_w, out_h
    );

    for (rgba, ops) in layers {
        let mut d = String::new();
        for &op in ops {
            match op {
                CubicOp::MoveTo(x, y) => {
                    d.push('M');
                    fmt_num(&mut d, x);
                    d.push(' ');
                    fmt_num(&mut d, y);
                }
                CubicOp::LineTo(x, y) => {
                    d.push('L');
                    fmt_num(&mut d, x);
                    d.push(' ');
                    fmt_num(&mut d, y);
                }
                CubicOp::CubicTo(x1, y1, x2, y2, x3, y3) => {
                    d.push('C');
                    fmt_num(&mut d, x1);
                    d.push(' ');
                    fmt_num(&mut d, y1);
                    d.push(' ');
                    fmt_num(&mut d, x2);
                    d.push(' ');
                    fmt_num(&mut d, y2);
                    d.push(' ');
                    fmt_num(&mut d, x3);
                    d.push(' ');
                    fmt_num(&mut d, y3);
                }
                CubicOp::Close => d.push('Z'),
            }
        }

        if rgba[3] == 255 {
            let _ = writeln!(
                svg,
                r##"  <path fill="#{:02x}{:02x}{:02x}" stroke="#{:02x}{:02x}{:02x}" stroke-width="0.14" stroke-linejoin="round" fill-rule="evenodd" d="{}"/>"##,
                rgba[0], rgba[1], rgba[2], rgba[0], rgba[1], rgba[2], d
            );
        } else {
            let opacity = rgba[3] as f32 / 255.0;
            let _ = writeln!(
                svg,
                r##"  <path fill="#{:02x}{:02x}{:02x}" fill-opacity="{:.3}" fill-rule="evenodd" d="{}"/>"##,
                rgba[0], rgba[1], rgba[2], opacity, d
            );
        }
    }

    svg.push_str("</svg>\n");
    svg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectorize_pro_handles_logo_shapes_with_cubics_and_corners() {
        let mut img = RgbaImage::from_pixel(120, 120, Rgba([255, 255, 255, 255]));
        // Draw a sharp blue square and a smooth red circle
        for y in 15..55 {
            for x in 15..55 {
                img.put_pixel(x, y, Rgba([20, 90, 220, 255]));
            }
        }
        for y in 60..110 {
            for x in 60..110 {
                let dx = x as f32 - 85.0;
                let dy = y as f32 - 85.0;
                if dx * dx + dy * dy <= 22.0 * 22.0 {
                    img.put_pixel(x, y, Rgba([220, 40, 60, 255]));
                }
            }
        }

        let res = vectorize_pro(&img, VectorProOptions::default()).expect("vectorize ok");
        assert!(res.svg.starts_with("<svg"));
        assert!(res.svg.contains("C"), "expected cubic curves for circle");
        assert!(res.color_count >= 2);
        assert!(res.preview_rgba.width() >= 120);

        let pdf = build_vector_pro_pdf(&res);
        assert!(pdf.starts_with(b"%PDF-1.4"));
    }
}
