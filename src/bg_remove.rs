use image::{imageops::FilterType, GrayImage, Luma, Rgba, RgbaImage};
use ndarray::Array4;
use ort::{environment::Environment, ep, session::Session, value::Tensor};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::{PixelSnapperError, Result};

static BG_ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn get_ort_env() -> Result<&'static Environment> {
    if let Some(env) = BG_ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("pixel-snapper-studio-bg")
        .build()
        .map_err(|e| {
            PixelSnapperError::ProcessingError(format!(
                "Failed to initialize ONNX Runtime: {}",
                e
            ))
        })?;
    let _ = BG_ORT_ENV.set(env);
    Ok(BG_ORT_ENV.get().expect("BG_ORT_ENV initialized"))
}

fn build_session(
    env: &Environment,
    model_path: &Path,
    use_directml: bool,
) -> std::result::Result<Session, String> {
    let builder = Session::builder(env).map_err(|e| e.to_string())?;
    if use_directml {
        builder
            .with_memory_pattern(false)
            .map_err(|e| e.to_string())?
            .with_parallel_execution(false)
            .map_err(|e| e.to_string())?
            .with_execution_providers([ep::DirectML::default().build()])
            .map_err(|e| e.to_string())?
            .commit_from_file(model_path)
            .map_err(|e| e.to_string())
    } else {
        builder
            .with_execution_providers([ep::CPU::default().build()])
            .map_err(|e| e.to_string())?
            .commit_from_file(model_path)
            .map_err(|e| e.to_string())
    }
}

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

fn dir_is_writable(dir: &Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(".write_probe_{}", std::process::id()));
    if std::fs::write(&probe, b"ok").is_ok() {
        let _ = std::fs::remove_file(&probe);
        true
    } else {
        false
    }
}

fn app_local_bg_models_dir() -> Option<PathBuf> {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let trimmed = local.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join("PixelSnapperStudio")
                    .join("models")
                    .join("bg_remove"),
            );
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("PixelSnapperStudio")
                    .join("models")
                    .join("bg_remove"),
            );
        }
    }
    None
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
    if let Some(local_dir) = app_local_bg_models_dir() {
        let _ = std::fs::create_dir_all(&local_dir);
        return local_dir;
    }
    PathBuf::from("models").join("bg_remove")
}

pub fn discover_bg_models() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            dirs.push(exe_dir.join("models").join("bg_remove"));
            if let Some(p1) = exe_dir.parent() {
                if let Some(p2) = p1.parent() {
                    dirs.push(p2.join("models").join("bg_remove"));
                }
            }
        }
    }
    if let Some(local_dir) = app_local_bg_models_dir() {
        dirs.push(local_dir);
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("models").join("bg_remove"));
    }

    let mut found = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("onnx"))
                        .unwrap_or(false)
                {
                    let key = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or_default()
                        .to_ascii_lowercase();
                    if seen.insert(key) {
                        found.push(p);
                    }
                }
            }
        }
    }
    found.sort_by(|a, b| {
        let rank = |p: &Path| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            CURATED_BG_MODELS
                .iter()
                .position(|m| m.filename.eq_ignore_ascii_case(name))
                .unwrap_or(999)
        };
        rank(a).cmp(&rank(b)).then_with(|| a.cmp(b))
    });
    found
}

pub fn download_bg_model(model: &CuratedBgModel, dest_dir: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(dest_dir).map_err(|e| {
        PixelSnapperError::ProcessingError(format!("Failed to create bg_remove dir: {}", e))
    })?;
    let final_path = dest_dir.join(model.filename);
    let tmp_path = dest_dir.join(format!("{}.downloading", model.filename));
    let _ = std::fs::remove_file(&tmp_path);

    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let status = std::process::Command::new(curl_bin)
        .args([
            "-fL",
            "--retry",
            "2",
            "--connect-timeout",
            "20",
            "-o",
            &tmp_path.to_string_lossy(),
            model.url,
        ])
        .status()
        .map_err(|e| {
            PixelSnapperError::ProcessingError(format!("Failed to run {}: {}", curl_bin, e))
        })?;

    if !status.success() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(PixelSnapperError::ProcessingError(format!(
            "Download de {} falhou (código {:?}). Verifique sua conexão.",
            model.filename,
            status.code()
        )));
    }
    let meta = std::fs::metadata(&tmp_path).map_err(|e| {
        PixelSnapperError::ProcessingError(format!("Downloaded file unreadable: {}", e))
    })?;
    if meta.len() < 10_000_000 {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(PixelSnapperError::ProcessingError(format!(
            "Arquivo baixado para {} parece incompleto ({} bytes).",
            model.filename,
            meta.len()
        )));
    }
    let _ = std::fs::remove_file(&final_path);
    std::fs::rename(&tmp_path, &final_path).map_err(|e| {
        PixelSnapperError::ProcessingError(format!("Failed to finalize model file: {}", e))
    })?;
    Ok(final_path)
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
        for y in 0..uh {
            let row = y * uw;
            for x in 0..uw {
                let x0 = x.saturating_sub(radius);
                let x1 = (x + radius).min(uw - 1);
                let mut acc = alpha[row + x];
                for xx in x0..=x1 {
                    let v = alpha[row + xx];
                    acc = if is_erode { acc.min(v) } else { acc.max(v) };
                }
                tmp[row + x] = acc;
            }
        }
        // Vertical
        for y in 0..uh {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(uh - 1);
            for x in 0..uw {
                let mut acc = tmp[y * uw + x];
                for yy in y0..=y1 {
                    let v = tmp[yy * uw + x];
                    acc = if is_erode { acc.min(v) } else { acc.max(v) };
                }
                alpha[y * uw + x] = acc;
            }
        }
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
        for a in &mut alpha {
            *a = ((*a - 0.5) * gain + 0.5).clamp(0.0, 1.0);
        }
    }

    let defringe = params.defringe.clamp(0.0, 1.0);
    let mut out = RgbaImage::new(w, h);
    let src_raw = image.as_raw();

    for y in 0..uh {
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

            let out_a = (a * 255.0).round().clamp(0.0, 255.0) as u8;
            out.put_pixel(
                x as u32,
                y as u32,
                Rgba([
                    r.round().clamp(0.0, 255.0) as u8,
                    g.round().clamp(0.0, 255.0) as u8,
                    b.round().clamp(0.0, 255.0) as u8,
                    out_a,
                ]),
            );
        }
    }

    out
}

/// Composites a transparent RGBA image over a visual preview backdrop (checkerboard, dark, light, or chroma green).
pub fn composite_preview_backdrop(image: &RgbaImage, backdrop: BgPreviewBackdrop) -> RgbaImage {
    let (w, h) = image.dimensions();
    let mut out = RgbaImage::new(w, h);
    let tile: u32 = ((w.max(h) / 48).clamp(8, 24)) as u32;

    for y in 0..h {
        for x in 0..w {
            let p = image.get_pixel(x, y);
            let a = p[3] as f32 / 255.0;
            let bg = match backdrop {
                BgPreviewBackdrop::Checkerboard => {
                    if ((x / tile) + (y / tile)) % 2 == 0 {
                        [210u8, 214, 220]
                    } else {
                        [165u8, 170, 178]
                    }
                }
                BgPreviewBackdrop::Dark => [24u8, 26, 32],
                BgPreviewBackdrop::Light => [255u8, 255, 255],
                BgPreviewBackdrop::ChromaGreen => [34u8, 200, 90],
            };
            let r = (p[0] as f32 * a + bg[0] as f32 * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
            let g = (p[1] as f32 * a + bg[1] as f32 * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
            let b = (p[2] as f32 * a + bg[2] as f32 * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
            out.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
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
