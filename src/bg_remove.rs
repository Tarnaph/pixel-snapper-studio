use image::{imageops::FilterType, GrayImage, Luma, RgbaImage};
use ndarray::Array4;
use ort::{session::Session, value::Tensor};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

use crate::upscale_ai::{
    app_local_models_dir, build_session, dir_is_writable, discover_onnx_in_subdir,
    download_file_to, get_ort_env,
};
use crate::{PixelSnapperError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BgNormKind {
    /// ImageNet mean/std (BiRefNet Lite & Full)
    ImageNet,
    /// Mean 0.5 / Std 1.0 (RMBG-1.4)
    CenteredHalf,
}

#[derive(Debug, Clone, Copy)]
pub struct CuratedBgModel {
    pub filename: &'static str,
    pub label: &'static str,
    pub badge: &'static str,
    pub description: &'static str,
    pub approx_size: &'static str,
    pub url: &'static str,
    pub norm: BgNormKind,
}

/// Verified FP32 1024x1024 ONNX background removal models compatible with DirectML & CPU.
pub const CURATED_BG_MODELS: &[CuratedBgModel] = &[
    CuratedBgModel {
        filename: "birefnet-lite.onnx",
        label: "BiRefNet Lite (Recomendado • Rápido & Fino)",
        badge: "★★★ Tier 1",
        description: "Recorte fino em cabelo, folhas, pelúcia e estampas. Rápido na GPU (~214 MB, licença MIT).",
        approx_size: "213.6 MB",
        url: "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model.onnx",
        norm: BgNormKind::ImageNet,
    },
    CuratedBgModel {
        filename: "rmbg-1.4.onnx",
        label: "RMBG 1.4 (Produtos & Ilustrações)",
        badge: "★★ Tier 2",
        description: "Ótimo para móveis, produtos de loja e elementos isolados (~168 MB).",
        approx_size: "168.0 MB",
        url: "https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model.onnx",
        norm: BgNormKind::CenteredHalf,
    },
    CuratedBgModel {
        filename: "birefnet-full.onnx",
        label: "BiRefNet Full (Máxima Precisão)",
        badge: "★★★ Pro",
        description: "Versão completa para recortes complexos (aquarela, rendas, pelos finos). Mais pesada (~928 MB).",
        approx_size: "927.6 MB",
        url: "https://huggingface.co/onnx-community/BiRefNet-ONNX/resolve/main/onnx/model.onnx",
        norm: BgNormKind::ImageNet,
    },
];

pub fn find_curated_bg_model(path: &Path) -> Option<&'static CuratedBgModel> {
    let fname = path.file_name()?.to_str()?;
    CURATED_BG_MODELS
        .iter()
        .find(|m| m.filename.eq_ignore_ascii_case(fname))
}

pub fn default_bg_models_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let candidate = exe_dir.join("models").join("bg_remove");
            if dir_is_writable(&candidate) {
                return candidate;
            }
        }
    }
    if let Some(local_dir) = app_local_models_dir().map(|d| d.join("bg_remove")) {
        let _ = std::fs::create_dir_all(&local_dir);
        return local_dir;
    }
    PathBuf::from("models").join("bg_remove")
}

pub fn discover_bg_models() -> Vec<PathBuf> {
    discover_onnx_in_subdir(Some("bg_remove"), |name| {
        CURATED_BG_MODELS
            .iter()
            .position(|m| m.filename.eq_ignore_ascii_case(name))
            .unwrap_or(usize::MAX)
    })
}

pub fn download_bg_model(model: &CuratedBgModel, dest_dir: &Path) -> Result<PathBuf> {
    download_file_to(model.url, model.filename, dest_dir, 10_000_000)
}

/// Runs a 1024x1024 ONNX background removal model (BiRefNet / RMBG-1.4) and returns
/// an 8-bit alpha mask matching `image.dimensions()`, plus the backend label ("GPU DirectML" or "CPU").
pub fn predict_bg_mask(image: &RgbaImage, model_path: &Path) -> Result<(GrayImage, String)> {
    let (orig_w, orig_h) = image.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return Err(PixelSnapperError::InvalidInput("Imagem vazia".into()));
    }

    let norm = find_curated_bg_model(model_path)
        .map(|m| m.norm)
        .unwrap_or_else(|| {
            let name = model_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if name.contains("rmbg") {
                BgNormKind::CenteredHalf
            } else {
                BgNormKind::ImageNet
            }
        });

    let (mean, std) = match norm {
        BgNormKind::ImageNet => ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]),
        BgNormKind::CenteredHalf => ([0.5f32, 0.5, 0.5], [1.0f32, 1.0, 1.0]),
    };

    const MODEL_SIZE: u32 = 1024;
    let resized = image::imageops::resize(image, MODEL_SIZE, MODEL_SIZE, FilterType::Triangle);

    let mut input = Array4::<f32>::zeros((1, 3, MODEL_SIZE as usize, MODEL_SIZE as usize));
    for y in 0..MODEL_SIZE as usize {
        for x in 0..MODEL_SIZE as usize {
            let p = resized.get_pixel(x as u32, y as u32);
            // Flatten any existing alpha over white so transparent borders don't turn black
            let a = p[3] as f32 / 255.0;
            let r = (p[0] as f32 / 255.0) * a + (1.0 - a);
            let g = (p[1] as f32 / 255.0) * a + (1.0 - a);
            let b = (p[2] as f32 / 255.0) * a + (1.0 - a);
            input[[0, 0, y, x]] = (r - mean[0]) / std[0];
            input[[0, 1, y, x]] = (g - mean[1]) / std[1];
            input[[0, 2, y, x]] = (b - mean[2]) / std[2];
        }
    }

    let env = get_ort_env()?;
    let (mut session, backend) = match build_session(env, model_path, true) {
        Ok(s) => (s, "GPU DirectML".to_string()),
        Err(_) => {
            let s = build_session(env, model_path, false).map_err(|e| {
                PixelSnapperError::ProcessingError(format!(
                    "Falha ao carregar modelo {}: {}",
                    model_path.display(),
                    e
                ))
            })?;
            (s, "CPU".to_string())
        }
    };

    let run_once = |sess: &mut Session| -> std::result::Result<(usize, usize, Vec<f32>), String> {
        let input_name = sess
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input".to_string());
        let tensor = Tensor::from_array(input.clone()).map_err(|e| e.to_string())?;
        let outputs = sess
            .run(ort::inputs![input_name.as_str() => tensor])
            .map_err(|e| e.to_string())?;
        let out_val = outputs
            .values()
            .next()
            .ok_or_else(|| "Modelo ONNX não retornou saída".to_string())?;
        let (shape, data) = out_val
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let (oh, ow) = match dims.len() {
            4 => (dims[2], dims[3]),
            3 => (dims[1], dims[2]),
            2 => (dims[0], dims[1]),
            _ => (MODEL_SIZE as usize, MODEL_SIZE as usize),
        };
        Ok((ow, oh, data.to_vec()))
    };

    let (mw, mh, raw_out) = match run_once(&mut session) {
        Ok(res) => res,
        Err(_) if backend == "GPU DirectML" => {
            let mut cpu_sess = build_session(env, model_path, false).map_err(|e| {
                PixelSnapperError::ProcessingError(format!("Falha no fallback CPU: {}", e))
            })?;
            let res = run_once(&mut cpu_sess).map_err(|e| {
                PixelSnapperError::ProcessingError(format!("Falha na inferência CPU: {}", e))
            })?;
            return finalize_mask(res.0, res.1, &res.2, orig_w, orig_h, norm, "CPU (fallback)".into());
        }
        Err(e) => {
            return Err(PixelSnapperError::ProcessingError(format!(
                "Falha na inferência ONNX: {}",
                e
            )));
        }
    };

    finalize_mask(mw, mh, &raw_out, orig_w, orig_h, norm, backend)
}

fn finalize_mask(
    mw: usize,
    mh: usize,
    raw_out: &[f32],
    orig_w: u32,
    orig_h: u32,
    norm: BgNormKind,
    backend: String,
) -> Result<(GrayImage, String)> {
    let n = mw * mh;
    if raw_out.len() < n {
        return Err(PixelSnapperError::ProcessingError(format!(
            "Tamanho de máscara inesperado: {} < {}x{}",
            raw_out.len(),
            mw,
            mh
        )));
    }
    let slice = &raw_out[..n];

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in slice {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    let is_logits = min_v < -0.05 || max_v > 1.05;

    let mut mask_small = GrayImage::new(mw as u32, mh as u32);
    if is_logits {
        for (idx, &v) in slice.iter().enumerate() {
            let prob = 1.0 / (1.0 + (-v.clamp(-20.0, 20.0)).exp());
            let x = (idx % mw) as u32;
            let y = (idx / mw) as u32;
            mask_small.put_pixel(x, y, Luma([(prob.clamp(0.0, 1.0) * 255.0).round() as u8]));
        }
    } else if norm == BgNormKind::CenteredHalf && (max_v - min_v) > 1e-5 {
        let span = max_v - min_v;
        for (idx, &v) in slice.iter().enumerate() {
            let prob = ((v - min_v) / span).clamp(0.0, 1.0);
            let x = (idx % mw) as u32;
            let y = (idx / mw) as u32;
            mask_small.put_pixel(x, y, Luma([(prob * 255.0).round() as u8]));
        }
    } else {
        for (idx, &v) in slice.iter().enumerate() {
            let x = (idx % mw) as u32;
            let y = (idx / mw) as u32;
            mask_small.put_pixel(x, y, Luma([(v.clamp(0.0, 1.0) * 255.0).round() as u8]));
        }
    }

    let mask_full = if mw as u32 == orig_w && mh as u32 == orig_h {
        mask_small
    } else {
        image::imageops::resize(&mask_small, orig_w, orig_h, FilterType::Triangle)
    };
    Ok((mask_full, backend))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BgRefineParams {
    /// Negative shrinks mask (removes white halo), positive expands mask. Range: -6..=6 px.
    pub edge_shift: i32,
    /// Softness / feather radius in pixels. Range: 0.0..=6.0.
    pub feather: f32,
    /// Alpha contrast / firmness (0.0 = natural soft matting, 1.0 = crisp cutout).
    pub contrast: f32,
    /// Decontaminate semi-transparent edge colors from background fringe (0.0..=1.0).
    pub defringe: f32,
    /// Invert mask (keep background instead of foreground).
    pub invert: bool,
}

impl Default for BgRefineParams {
    fn default() -> Self {
        Self {
            edge_shift: 0,
            feather: 0.5,
            contrast: 0.15,
            defringe: 0.40,
            invert: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BgPreviewBackdrop {
    Checkerboard,
    Dark,
    Light,
    ChromaGreen,
}

/// Applies real-time mask refinement (edge shift, feather, contrast, defringe) to `image`.
pub fn apply_bg_mask(image: &RgbaImage, mask: &GrayImage, params: BgRefineParams) -> RgbaImage {
    let (w, h) = image.dimensions();
    let uw = w as usize;
    let uh = h as usize;

    // Ensure mask matches image dimensions (e.g. preview vs full-res)
    let owned_mask;
    let mask_ref = if mask.dimensions() == (w, h) {
        mask
    } else {
        owned_mask = image::imageops::resize(mask, w, h, FilterType::Triangle);
        &owned_mask
    };

    let mut alpha: Vec<f32> = mask_ref
        .as_raw()
        .iter()
        .map(|&v| {
            let a = v as f32 / 255.0;
            if params.invert { 1.0 - a } else { a }
        })
        .collect();

    // 1. Morphological erode/dilate (separable 1D min/max passes)
    let shift = params.edge_shift.clamp(-8, 8);
    if shift != 0 {
        let radius = shift.unsigned_abs() as usize;
        let is_erode = shift < 0;
        let mut tmp = vec![0.0f32; uw * uh];
        // Horizontal
        tmp.par_chunks_mut(uw).enumerate().for_each(|(y, out_row)| {
            let row = y * uw;
            for x in 0..uw {
                let x0 = x.saturating_sub(radius);
                let x1 = (x + radius).min(uw - 1);
                let mut acc = alpha[row + x];
                for xx in x0..=x1 {
                    let v = alpha[row + xx];
                    acc = if is_erode { acc.min(v) } else { acc.max(v) };
                }
                out_row[x] = acc;
            }
        });
        // Vertical
        alpha.par_chunks_mut(uw).enumerate().for_each(|(y, out_row)| {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(uh - 1);
            for x in 0..uw {
                let mut acc = tmp[y * uw + x];
                for yy in y0..=y1 {
                    let v = tmp[yy * uw + x];
                    acc = if is_erode { acc.min(v) } else { acc.max(v) };
                }
                out_row[x] = acc;
            }
        });
    }

    // 2. Separable box blur for feathering
    let feather_r = params.feather.clamp(0.0, 8.0).round() as usize;
    if feather_r > 0 {
        box_blur_f32(&mut alpha, uw, uh, feather_r);
    }

    // 3. Alpha contrast (firmness around 0.5)
    let contrast = params.contrast.clamp(0.0, 1.0);
    if contrast > 0.001 {
        let gain = 1.0 + contrast * 9.0; // 1x..10x slope
        alpha.par_iter_mut().for_each(|a| {
            *a = ((*a - 0.5) * gain + 0.5).clamp(0.0, 1.0);
        });
    }

    let defringe = params.defringe.clamp(0.0, 1.0);
    let mut out = RgbaImage::new(w, h);
    let src_raw = image.as_raw();

    out.as_mut()
        .par_chunks_mut(uw * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            for x in 0..uw {
                let idx = y * uw + x;
                let src_a = src_raw[idx * 4 + 3] as f32 / 255.0;
                let a = (alpha[idx] * src_a).clamp(0.0, 1.0);
                let mut r = src_raw[idx * 4] as f32;
                let mut g = src_raw[idx * 4 + 1] as f32;
                let mut b = src_raw[idx * 4 + 2] as f32;

                // 4. Edge color decontamination (pull RGB from nearest opaque foreground pixels)
                if defringe > 0.01 && a > 0.01 && a < 0.96 {
                    let mut wr = 0.0f32;
                    let mut wg = 0.0f32;
                    let mut wb = 0.0f32;
                    let mut wsum = 0.0f32;
                    let rad: isize = 3;
                    for dy in -rad..=rad {
                        let ny = y as isize + dy;
                        if ny < 0 || ny >= uh as isize {
                            continue;
                        }
                        for dx in -rad..=rad {
                            let nx = x as isize + dx;
                            if nx < 0 || nx >= uw as isize {
                                continue;
                            }
                            let nidx = ny as usize * uw + nx as usize;
                            let na = alpha[nidx];
                            if na > 0.85 {
                                let weight = na * na;
                                wr += src_raw[nidx * 4] as f32 * weight;
                                wg += src_raw[nidx * 4 + 1] as f32 * weight;
                                wb += src_raw[nidx * 4 + 2] as f32 * weight;
                                wsum += weight;
                            }
                        }
                    }
                    if wsum > 0.0 {
                        let strength = defringe * (1.0 - a).min(0.95);
                        r = r * (1.0 - strength) + (wr / wsum) * strength;
                        g = g * (1.0 - strength) + (wg / wsum) * strength;
                        b = b * (1.0 - strength) + (wb / wsum) * strength;
                    }
                }

                let dst = x * 4;
                out_row[dst] = r.round().clamp(0.0, 255.0) as u8;
                out_row[dst + 1] = g.round().clamp(0.0, 255.0) as u8;
                out_row[dst + 2] = b.round().clamp(0.0, 255.0) as u8;
                out_row[dst + 3] = (a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        });

    out
}

/// Composites a transparent RGBA image over a visual preview backdrop (checkerboard, dark, light, or chroma green).
pub fn composite_preview_backdrop(image: &RgbaImage, backdrop: BgPreviewBackdrop) -> RgbaImage {
    let (w, h) = image.dimensions();
    let uw = w as usize;
    let mut out = RgbaImage::new(w, h);
    let src_raw = image.as_raw();
    let tile: usize = ((w.max(h) / 48).clamp(8, 24)) as usize;

    out.as_mut()
        .par_chunks_mut(uw * 4)
        .enumerate()
        .for_each(|(y, out_row)| {
            let row = y * uw * 4;
            let ty = y / tile;
            for x in 0..uw {
                let s = row + x * 4;
                let a = src_raw[s + 3] as f32 / 255.0;
                let inv_a = 1.0 - a;
                let bg = match backdrop {
                    BgPreviewBackdrop::Checkerboard => {
                        if ((x / tile) + ty) % 2 == 0 {
                            [210.0f32, 214.0, 220.0]
                        } else {
                            [165.0f32, 170.0, 178.0]
                        }
                    }
                    BgPreviewBackdrop::Dark => [24.0f32, 26.0, 32.0],
                    BgPreviewBackdrop::Light => [255.0f32, 255.0, 255.0],
                    BgPreviewBackdrop::ChromaGreen => [34.0f32, 200.0, 90.0],
                };
                let d = x * 4;
                out_row[d] = (src_raw[s] as f32 * a + bg[0] * inv_a).round().clamp(0.0, 255.0) as u8;
                out_row[d + 1] = (src_raw[s + 1] as f32 * a + bg[1] * inv_a).round().clamp(0.0, 255.0) as u8;
                out_row[d + 2] = (src_raw[s + 2] as f32 * a + bg[2] * inv_a).round().clamp(0.0, 255.0) as u8;
                out_row[d + 3] = 255;
            }
        });
    out
}

fn box_blur_f32(data: &mut [f32], w: usize, h: usize, radius: usize) {
    if radius == 0 || w == 0 || h == 0 {
        return;
    }
    let mut tmp = vec![0.0f32; w * h];
    let diam = (radius * 2 + 1) as f32;
    // Horizontal pass with sliding sum
    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0f32;
        for dx in -(radius as isize)..=(radius as isize) {
            let x = dx.clamp(0, (w - 1) as isize) as usize;
            sum += data[row + x];
        }
        tmp[row] = sum / diam;
        for x in 1..w {
            let sub_x = (x as isize - radius as isize - 1).clamp(0, (w - 1) as isize) as usize;
            let add_x = (x as isize + radius as isize).clamp(0, (w - 1) as isize) as usize;
            sum += data[row + add_x] - data[row + sub_x];
            tmp[row + x] = sum / diam;
        }
    }
    // Vertical pass with sliding sum
    for x in 0..w {
        let mut sum = 0.0f32;
        for dy in -(radius as isize)..=(radius as isize) {
            let y = dy.clamp(0, (h - 1) as isize) as usize;
            sum += tmp[y * w + x];
        }
        data[x] = sum / diam;
        for y in 1..h {
            let sub_y = (y as isize - radius as isize - 1).clamp(0, (h - 1) as isize) as usize;
            let add_y = (y as isize + radius as isize).clamp(0, (h - 1) as isize) as usize;
            sum += tmp[add_y * w + x] - tmp[sub_y * w + x];
            data[y * w + x] = sum / diam;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn bg_mask_refine_and_backdrop_smoke() {
        let mut img = RgbaImage::from_pixel(12, 12, Rgba([200, 40, 20, 255]));
        let mut mask = GrayImage::from_pixel(12, 12, Luma([0]));
        for y in 3..9 {
            for x in 3..9 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        // Semi-transparent border pixel contaminated with white background
        img.put_pixel(2, 5, Rgba([255, 255, 255, 255]));
        mask.put_pixel(2, 5, Luma([128]));

        let eroded = apply_bg_mask(&img, &mask, BgRefineParams { edge_shift: -1, feather: 0.0, contrast: 0.0, defringe: 0.0, invert: false });
        assert_eq!(eroded.get_pixel(3, 5)[3], 0);
        assert_eq!(eroded.get_pixel(6, 6)[3], 255);

        let inverted = apply_bg_mask(&img, &mask, BgRefineParams { edge_shift: 0, feather: 0.0, contrast: 0.0, defringe: 0.0, invert: true });
        assert_eq!(inverted.get_pixel(0, 0)[3], 255);
        assert_eq!(inverted.get_pixel(6, 6)[3], 0);

        let defringed = apply_bg_mask(&img, &mask, BgRefineParams { edge_shift: 0, feather: 0.0, contrast: 0.0, defringe: 1.0, invert: false });
        assert!(defringed.get_pixel(2, 5)[2] < 200);

        let comp = composite_preview_backdrop(&eroded, BgPreviewBackdrop::Light);
        assert_eq!(comp.get_pixel(0, 0), &Rgba([255, 255, 255, 255]));
        assert_eq!(comp.get_pixel(6, 6), &Rgba([200, 40, 20, 255]));

        // 1x1 edge case with blur + erode
        let tiny_img = RgbaImage::from_pixel(1, 1, Rgba([10, 20, 30, 255]));
        let tiny_mask = GrayImage::from_pixel(1, 1, Luma([255]));
        let tiny_out = apply_bg_mask(&tiny_img, &tiny_mask, BgRefineParams { edge_shift: -2, feather: 2.0, contrast: 0.5, defringe: 0.5, invert: false });
        assert_eq!(tiny_out.dimensions(), (1, 1));
    }
}
