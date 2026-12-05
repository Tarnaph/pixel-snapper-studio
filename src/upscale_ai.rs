use image::{imageops::FilterType, DynamicImage, GenericImageView, Rgba, RgbaImage};
use ndarray::Array4;
use ort::{environment::Environment, ep, session::Session, value::Tensor};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use crate::{PixelSnapperError, Result};

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

pub(crate) fn get_ort_env() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("pixel-snapper-studio")
        .build()
        .map_err(|e| {
            PixelSnapperError::ProcessingError(format!(
                "Failed to initialize ONNX Runtime: {}",
                e
            ))
        })?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
}

pub(crate) fn build_session(env: &Environment, model_path: &Path, use_directml: bool) -> std::result::Result<Session, String> {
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

pub(crate) fn app_local_models_dir() -> Option<PathBuf> {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let trimmed = local.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("PixelSnapperStudio").join("models"));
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
                    .join("models"),
            );
        }
    }
    None
}

pub(crate) fn dir_is_writable(dir: &Path) -> bool {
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

pub(crate) fn discover_onnx_in_subdir(subdir: Option<&str>, rank_fn: impl Fn(&str) -> usize) -> Vec<PathBuf> {
    let join_sub = |base: PathBuf| match subdir {
        Some(sub) => base.join(sub),
        None => base,
    };
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            dirs.push(join_sub(exe_dir.join("models")));
            if let Some(parent1) = exe_dir.parent() {
                if let Some(parent2) = parent1.parent() {
                    dirs.push(join_sub(parent2.join("models")));
                }
            }
        }
    }
    if let Some(user_models) = app_local_models_dir() {
        dirs.push(join_sub(user_models));
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(join_sub(cwd.join("models")));
    }

    let mut found = Vec::new();
    let mut seen_names = std::collections::HashSet::new();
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
                        .map(|n| n.to_ascii_lowercase())
                        .unwrap_or_default();
                    if seen_names.insert(key) {
                        found.push(p.canonicalize().unwrap_or(p));
                    }
                }
            }
        }
    }
    found.sort_by(|a, b| {
        let rank = |p: &PathBuf| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(&rank_fn)
                .unwrap_or(usize::MAX)
        };
        rank(a).cmp(&rank(b)).then_with(|| a.file_name().cmp(&b.file_name()))
    });
    found
}

/// Discovers `.onnx` super-resolution models in standard `models/` locations
/// (executable dir, user AppData dir, repo root above `target/`, and current working directory).
pub fn discover_onnx_models() -> Vec<PathBuf> {
    discover_onnx_in_subdir(None, |name| {
        CURATED_ONNX_MODELS
            .iter()
            .position(|m| m.filename.eq_ignore_ascii_case(name))
            .unwrap_or(usize::MAX)
    })
}

/// Returns the default writable `models/` directory, falling back to `%LOCALAPPDATA%\PixelSnapperStudio\models`
/// if the executable directory (e.g. `Program Files`) is read-only.
pub fn default_models_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            if let Some(p1) = exe_dir.parent() {
                if let Some(p2) = p1.parent() {
                    let repo_models = p2.join("models");
                    if repo_models.exists() && dir_is_writable(&repo_models) {
                        return repo_models;
                    }
                }
            }
            let exe_models = exe_dir.join("models");
            if dir_is_writable(&exe_models) {
                return exe_models;
            }
        }
    }
    if let Some(user_models) = app_local_models_dir() {
        return user_models;
    }
    PathBuf::from("models")
}

/// Execution backend preference for ONNX super-resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AiBackend {
    #[default]
    Auto,
    DirectML,
    Cpu,
}

impl AiBackend {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "directml" | "dml" | "gpu" => Ok(Self::DirectML),
            "cpu" => Ok(Self::Cpu),
            _ => Err(PixelSnapperError::InvalidInput(format!(
                "invalid --ai-backend '{}': expected auto, directml, or cpu",
                value
            ))),
        }
    }
}

/// Information about a completed AI super-resolution pass.
pub struct AiUpscaleResult {
    pub image: DynamicImage,
    pub scale_factor: u32,
    pub backend: &'static str,
}

/// Runs tiled ONNX super-resolution on `img` using DirectML GPU (with CPU fallback).
/// Supports arbitrary NCHW FP32 image-to-image models (Real-ESRGAN, UltraSharp, SPAN, SwinIR).
pub fn upscale_image_onnx<F>(
    img: &DynamicImage,
    model_path: &Path,
    tile_size: u32,
    overlap: u32,
    on_progress: F,
) -> Result<AiUpscaleResult>
where
    F: FnMut(usize, usize),
{
    upscale_image_onnx_with_backend(img, model_path, tile_size, overlap, AiBackend::Auto, on_progress)
}

/// Metadata for a curated open-source ONNX super-resolution model.
#[derive(Debug, Clone, Copy)]
pub struct CuratedOnnxModel {
    pub filename: &'static str,
    pub label: &'static str,
    pub tier: &'static str,
    pub is_texture: bool,
    pub description: &'static str,
    pub approx_size: &'static str,
    pub url: &'static str,
}

/// Verified FP32 NCHW models compatible with Pixel Snapper Studio, ordered by recommendation tier.
pub const CURATED_ONNX_MODELS: &[CuratedOnnxModel] = &[
    // --- Recuperar & Preservar Texturas ---
    CuratedOnnxModel {
        filename: "4xNomos2_hq_dat2_fp32.onnx",
        label: "Nomos2 HQ DAT2 (Micro-Textura / 8K)",
        tier: "★★★ Tier 1",
        is_texture: true,
        description: "Arquitetura DAT2 HQ: preserva e recupera micro-textura (linho, papel, madeira, grão) sem plastificar.",
        approx_size: "50.4 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4xNomos2_hq_dat2_fp32.onnx",
    },
    CuratedOnnxModel {
        filename: "4x_NMKD-Siax_200k.onnx",
        label: "NMKD Siax 200k (Textura & Grão)",
        tier: "★★★ Tier 1",
        is_texture: true,
        description: "Clássico para recuperar textura natural e grão em tecidos, estampas e fotos sem efeito plástico.",
        approx_size: "64.1 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4x_NMKD-Siax_200k.onnx",
    },
    CuratedOnnxModel {
        filename: "4xSPANkendata_fp32.onnx",
        label: "SPANkendata (Textura Fiel • Ultraleve)",
        tier: "★★ Tier 2",
        is_texture: true,
        description: "Ultrarrápido (1.6 MB) e fiel à textura original: amplia mantendo grão e tramas sem alisar.",
        approx_size: "1.6 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4xSPANkendata_fp32.onnx",
    },
    CuratedOnnxModel {
        filename: "4x_foolhardy_Remacri.onnx",
        label: "Remacri (Textura Orgânica / Tecidos)",
        tier: "★★ Tier 2",
        is_texture: true,
        description: "Clássico com grão orgânico natural; ótimo para recuperar textura em cabelo, papel e tecidos.",
        approx_size: "64.1 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4x_foolhardy_Remacri.onnx",
    },
    CuratedOnnxModel {
        filename: "1x-ITF-SkinDiffDetail-Lite-v1.onnx",
        label: "SkinDiffDetail 1x (Textura de Pele • Encadear)",
        tier: "★ 1x Pele",
        is_texture: true,
        description: "Mantém o tamanho 1x recuperando micro-textura de pele; ideal para encadear antes de um 4x.",
        approx_size: "19.3 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/1x-ITF-SkinDiffDetail-Lite-v1.onnx",
    },
    // --- Upscale (Ampliar & Limpar) ---
    CuratedOnnxModel {
        filename: "4x-UltraSharpV2.onnx",
        label: "UltraSharp V2 (Uso Geral)",
        tier: "★★★ Tier 1",
        is_texture: false,
        description: "Padrão ouro para ampliar com máximo detalhe e nitidez limpa em fotos e ilustrações.",
        approx_size: "49.4 MB",
        url: "https://huggingface.co/yuvraj108c/ComfyUI-Upscaler-Onnx/resolve/main/4x-UltraSharpV2.onnx",
    },
    CuratedOnnxModel {
        filename: "4xPurePhoto-RealPLSKR.onnx",
        label: "PurePhoto RealPLSKR (Retratos/Fotos)",
        tier: "★★★ Tier 1",
        is_texture: false,
        description: "Especialista em fotos reais e pele humana; limpa ruído mantendo aparência natural.",
        approx_size: "28.6 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4xPurePhoto-RealPLSKR.onnx",
    },
    CuratedOnnxModel {
        filename: "4x-ClearRealityV1-fp32-opset17.onnx",
        label: "ClearReality V1 (Leve & Nítido)",
        tier: "★★★ Tier 1",
        is_texture: false,
        description: "Levíssimo e rápido na GPU com ótima nitidez para ampliar fotos e artes (limpa ruído).",
        approx_size: "1.6 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4x-ClearRealityV1-fp32-opset17.onnx",
    },
    CuratedOnnxModel {
        filename: "4xPurePhoto-Span.onnx",
        label: "PurePhoto SPAN (Ultrarrápido)",
        tier: "★★ Tier 2",
        is_texture: false,
        description: "Compacto e muito veloz para ampliar fotos reais em lote ou testes rápidos.",
        approx_size: "1.6 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/4xPurePhoto-Span.onnx",
    },
    CuratedOnnxModel {
        filename: "realesr-general-x4v3.onnx",
        label: "Real-ESRGAN v3 (Geral Compacto)",
        tier: "★ Tier 3",
        is_texture: false,
        description: "Equilibrado e leve (~4.6 MB) para ampliação e remoção de ruído JPEG em uso geral.",
        approx_size: "4.6 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/realesr-general-x4v3.onnx",
    },
    CuratedOnnxModel {
        filename: "upscayl-digital-art-4x.onnx",
        label: "Digital Art (Ilustração / Vetor)",
        tier: "★ Especialista",
        is_texture: false,
        description: "Ideal para desenhos, anime, pintura digital e linhas limpas antes de vetorizar em SVG.",
        approx_size: "17.1 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/upscayl-digital-art-4x.onnx",
    },
    CuratedOnnxModel {
        filename: "2xNomosUni_compact_otf_medium.onnx",
        label: "NomosUni 2x Nativo (Fotos Reais)",
        tier: "★★ 2x Nativo",
        is_texture: false,
        description: "Amplia 2x direto na GPU bem mais rápido que modelos 4x; ótimo em fotos de web.",
        approx_size: "2.3 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/2xNomosUni_compact_otf_medium.onnx",
    },
    CuratedOnnxModel {
        filename: "2x-spanx2-ch48.onnx",
        label: "SPAN 2x Nativo (Ultrarrápido)",
        tier: "★ 2x Nativo",
        is_texture: false,
        description: "2x nativo ultraleve para pré-ampliação rápida ou imagens já grandes.",
        approx_size: "1.6 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/2x-spanx2-ch48.onnx",
    },
    CuratedOnnxModel {
        filename: "2x-realesrgan-x2plus.onnx",
        label: "Real-ESRGAN 2x+ Nativo (Suave)",
        tier: "★ 2x Nativo",
        is_texture: false,
        description: "Modelo 2x clássico robusto para ampliação moderada com suavização de ruído.",
        approx_size: "64.1 MB",
        url: "https://huggingface.co/huggingworld/onnx-image-models/resolve/main/2x-realesrgan-x2plus.onnx",
    },
];

/// Looks up curated tier & usage metadata for an ONNX file by filename.
pub fn find_curated_model_info(path: &Path) -> Option<&'static CuratedOnnxModel> {
    let fname = path.file_name()?.to_str()?;
    CURATED_ONNX_MODELS
        .iter()
        .find(|m| m.filename.eq_ignore_ascii_case(fname))
}

/// Downloads a curated `.onnx` model into `dest_dir` via system `curl`, writing to a temp file first.
pub(crate) fn download_file_to(url: &str, filename: &str, dest_dir: &Path, min_bytes: u64) -> Result<PathBuf> {
    std::fs::create_dir_all(dest_dir).map_err(|e| {
        PixelSnapperError::ProcessingError(format!("Failed to create models dir: {}", e))
    })?;
    let final_path = dest_dir.join(filename);
    let tmp_path = dest_dir.join(format!("{}.downloading", filename));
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
            url,
        ])
        .status()
        .map_err(|e| {
            PixelSnapperError::ProcessingError(format!(
                "Falha ao executar {} para baixar modelo: {}",
                curl_bin, e
            ))
        })?;

    if !status.success() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(PixelSnapperError::ProcessingError(format!(
            "Download falhou ({:?}) para {}. Verifique sua conexão.",
            status.code(),
            filename
        )));
    }

    let size = std::fs::metadata(&tmp_path).map(|m| m.len()).unwrap_or(0);
    if size < min_bytes {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(PixelSnapperError::ProcessingError(format!(
            "Arquivo baixado incompleto ({} bytes) para {}",
            size, filename
        )));
    }

    if final_path.exists() {
        let _ = std::fs::remove_file(&final_path);
    }
    std::fs::rename(&tmp_path, &final_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        PixelSnapperError::ProcessingError(format!("Falha ao salvar modelo em disco: {}", e))
    })?;

    Ok(final_path)
}

pub fn download_curated_model(model: &CuratedOnnxModel, dest_dir: &Path) -> Result<PathBuf> {
    download_file_to(model.url, model.filename, dest_dir, 100_000)
}

/// Runs tiled ONNX super-resolution on `img` with explicit backend selection.
pub fn upscale_image_onnx_with_backend<F>(
    img: &DynamicImage,
    model_path: &Path,
    tile_size: u32,
    overlap: u32,
    backend: AiBackend,
    on_progress: F,
) -> Result<AiUpscaleResult>
where
    F: FnMut(usize, usize),
{
    upscale_image_onnx_with_cancel(
        img,
        model_path,
        tile_size,
        overlap,
        backend,
        None,
        on_progress,
    )
}

/// Runs tiled ONNX super-resolution on `img` with explicit backend selection and optional cancellation.
pub fn upscale_image_onnx_with_cancel<F>(
    img: &DynamicImage,
    model_path: &Path,
    tile_size: u32,
    overlap: u32,
    backend: AiBackend,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<AiUpscaleResult>
where
    F: FnMut(usize, usize),
{
    if !model_path.exists() {
        return Err(PixelSnapperError::InvalidInput(format!(
            "ONNX model not found: {}",
            model_path.display()
        )));
    }

    let env = get_ort_env()?;

    let (mut session, mut used_directml) = match backend {
        AiBackend::Auto => match build_session(env, model_path, true) {
            Ok(sess) => (sess, true),
            Err(_) => {
                let sess = build_session(env, model_path, false).map_err(|e| {
                    PixelSnapperError::ProcessingError(format!(
                        "Failed to load ONNX model '{}': {}",
                        model_path.display(),
                        e
                    ))
                })?;
                (sess, false)
            }
        },
        AiBackend::DirectML => {
            let sess = build_session(env, model_path, true).map_err(|e| {
                PixelSnapperError::ProcessingError(format!(
                    "DirectML failed for '{}': {}",
                    model_path.display(),
                    e
                ))
            })?;
            (sess, true)
        }
        AiBackend::Cpu => {
            let sess = build_session(env, model_path, false).map_err(|e| {
                PixelSnapperError::ProcessingError(format!(
                    "CPU ONNX failed for '{}': {}",
                    model_path.display(),
                    e
                ))
            })?;
            (sess, false)
        }
    };

    let (src_w, src_h) = img.dimensions();
    if src_w == 0 || src_h == 0 {
        return Err(PixelSnapperError::InvalidInput(
            "Cannot upscale an empty image".to_string(),
        ));
    }

    let rgba = img.to_rgba8();
    let has_alpha = rgba.pixels().any(|p| p[3] < 255);

    let tile_size = tile_size.max(64);
    let overlap = overlap.min(tile_size / 4);

    let cols = ((src_w + tile_size - 1) / tile_size) as usize;
    let rows = ((src_h + tile_size - 1) / tile_size) as usize;
    let total_tiles = cols * rows;

    let mut out_img: Option<RgbaImage> = None;
    let mut detected_scale = 0u32;
    let mut done_tiles = 0usize;

    on_progress(0, total_tiles);

    for ty in 0..rows {
        if cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false) {
            return Err(PixelSnapperError::ProcessingError(
                "Upscale IA cancelado pelo usuário.".to_string(),
            ));
        }
        let y0 = (ty as u32) * tile_size;
        let y1 = (y0 + tile_size).min(src_h);
        let pad_top = y0.min(overlap);
        let pad_bottom = (src_h - y1).min(overlap);
        let in_y0 = y0 - pad_top;
        let in_y1 = y1 + pad_bottom;
        let in_h = in_y1 - in_y0;

        for tx in 0..cols {
            if cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false) {
                return Err(PixelSnapperError::ProcessingError(
                    "Upscale IA cancelado pelo usuário.".to_string(),
                ));
            }
            let x0 = (tx as u32) * tile_size;
            let x1 = (x0 + tile_size).min(src_w);
            let pad_left = x0.min(overlap);
            let pad_right = (src_w - x1).min(overlap);
            let in_x0 = x0 - pad_left;
            let in_x1 = x1 + pad_right;
            let in_w = in_x1 - in_x0;

            // Pad tile dimensions up to a multiple of 16 via edge-clamping so models
            // using PixelUnshuffle (Real-ESRGAN x2plus) or SwinIR window attention (w=8)
            // work cleanly on arbitrary edge tiles and odd image dimensions.
            let padded_w = ((in_w + 15) / 16) * 16;
            let padded_h = ((in_h + 15) / 16) * 16;

            let mut tensor = Array4::<f32>::zeros((1, 3, padded_h as usize, padded_w as usize));
            for py in 0..padded_h {
                let sy = (in_y0 + py).min(in_y1 - 1);
                for px in 0..padded_w {
                    let sx = (in_x0 + px).min(in_x1 - 1);
                    let p = rgba.get_pixel(sx, sy).0;
                    tensor[[0, 0, py as usize, px as usize]] = p[0] as f32 / 255.0;
                    tensor[[0, 1, py as usize, px as usize]] = p[1] as f32 / 255.0;
                    tensor[[0, 2, py as usize, px as usize]] = p[2] as f32 / 255.0;
                }
            }

            let retry_tensor = if used_directml && backend == AiBackend::Auto && done_tiles == 0 {
                Some(tensor.clone())
            } else {
                None
            };
            let input_val = Tensor::from_array(tensor).map_err(|e| {
                PixelSnapperError::ProcessingError(format!("Failed to build ONNX tensor: {}", e))
            })?;

            let (out_w, out_h, out_data): (u32, u32, Vec<f32>) = {
                let dml_attempt: std::result::Result<(u32, u32, Vec<f32>), String> =
                    match session.run(ort::inputs![input_val]) {
                        Ok(outputs) => {
                            let (out_shape, slice) = outputs[0]
                                .try_extract_tensor::<f32>()
                                .map_err(|e| {
                                    format!(
                                        "Unexpected ONNX output tensor type (expected float32): {}",
                                        e
                                    )
                                })
                                .map_err(PixelSnapperError::ProcessingError)?;
                            if out_shape.len() != 4 || out_shape[1] < 3 {
                                return Err(PixelSnapperError::ProcessingError(format!(
                                    "Unexpected ONNX output shape: {:?}",
                                    out_shape
                                )));
                            }
                            Ok((out_shape[3] as u32, out_shape[2] as u32, slice.to_vec()))
                        }
                        Err(e) => Err(e.to_string()),
                    };

                match dml_attempt {
                    Ok(vals) => vals,
                    Err(dml_err) if used_directml && backend == AiBackend::Auto => {
                        let Some(backup_tensor) = retry_tensor else {
                            return Err(PixelSnapperError::ProcessingError(format!(
                                "ONNX inference failed: {}",
                                dml_err
                            )));
                        };
                        // DirectML failed mid-graph (e.g., Transformer/SwinIR MatMul): fall back to CPU automatically.
                        session = build_session(env, model_path, false).map_err(|cpu_err| {
                            PixelSnapperError::ProcessingError(format!(
                                "DirectML failed ({}) and CPU fallback failed ({})",
                                dml_err, cpu_err
                            ))
                        })?;
                        used_directml = false;
                        let cpu_input = Tensor::from_array(backup_tensor).map_err(|e| {
                            PixelSnapperError::ProcessingError(format!(
                                "Failed to build CPU fallback ONNX tensor: {}",
                                e
                            ))
                        })?;
                        let cpu_outputs = session.run(ort::inputs![cpu_input]).map_err(|e| {
                            PixelSnapperError::ProcessingError(format!(
                                "ONNX CPU fallback inference failed: {}",
                                e
                            ))
                        })?;
                        let (out_shape, slice) = cpu_outputs[0]
                            .try_extract_tensor::<f32>()
                            .map_err(|e| {
                                PixelSnapperError::ProcessingError(format!(
                                    "Unexpected ONNX output tensor type (expected float32): {}",
                                    e
                                ))
                            })?;
                        if out_shape.len() != 4 || out_shape[1] < 3 {
                            return Err(PixelSnapperError::ProcessingError(format!(
                                "Unexpected ONNX output shape: {:?}",
                                out_shape
                            )));
                        }
                        (out_shape[3] as u32, out_shape[2] as u32, slice.to_vec())
                    }
                    Err(e) => {
                        return Err(PixelSnapperError::ProcessingError(format!(
                            "ONNX inference failed: {}",
                            e
                        )));
                    }
                }
            };

            if out_h == 0 || out_w == 0 || out_h % padded_h != 0 {
                return Err(PixelSnapperError::ProcessingError(format!(
                    "Invalid scale ratio from input {}x{} to output {}x{}",
                    padded_w, padded_h, out_w, out_h
                )));
            }

            let scale = out_h / padded_h;
            if detected_scale == 0 {
                detected_scale = scale;
                out_img = Some(RgbaImage::new(src_w * scale, src_h * scale));
            }

            let target = out_img.as_mut().unwrap();
            let plane_stride = (out_w * out_h) as usize;

            let crop_x0 = pad_left * scale;
            let crop_y0 = pad_top * scale;
            let crop_w = (x1 - x0) * scale;
            let crop_h = (y1 - y0) * scale;

            let dst_x0 = x0 * scale;
            let dst_y0 = y0 * scale;

            for dy in 0..crop_h {
                let sy = (crop_y0 + dy) as usize;
                let row_off = sy * (out_w as usize);
                for dx in 0..crop_w {
                    let sx = (crop_x0 + dx) as usize;
                    let idx = row_off + sx;
                    let r = (out_data[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let g = (out_data[plane_stride + idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let b =
                        (out_data[2 * plane_stride + idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                    target.put_pixel(dst_x0 + dx, dst_y0 + dy, Rgba([r, g, b, 255]));
                }
            }

            done_tiles += 1;
            on_progress(done_tiles, total_tiles);
        }
    }

    let mut final_rgba = out_img.ok_or_else(|| {
        PixelSnapperError::ProcessingError("No tiles were processed during AI upscale".to_string())
    })?;

    if has_alpha && detected_scale > 1 {
        let mut alpha_only = RgbaImage::new(src_w, src_h);
        for (x, y, p) in rgba.enumerate_pixels() {
            alpha_only.put_pixel(x, y, Rgba([p[3], p[3], p[3], 255]));
        }
        let upscaled_alpha = image::imageops::resize(
            &alpha_only,
            src_w * detected_scale,
            src_h * detected_scale,
            FilterType::CatmullRom,
        );
        for (x, y, p) in final_rgba.pixels_mut().enumerate().map(|(i, p)| {
            let w = src_w * detected_scale;
            ((i as u32) % w, (i as u32) / w, p)
        }) {
            p[3] = upscaled_alpha.get_pixel(x, y)[0];
        }
    }

    Ok(AiUpscaleResult {
        image: DynamicImage::ImageRgba8(final_rgba),
        scale_factor: detected_scale.max(1),
        backend: if used_directml {
            "DirectML GPU"
        } else {
            "CPU"
        },
    })
}

/// Post-AI real-time tone and sharpening adjustments (applied after ONNX without re-running inference).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiToneParams {
    /// Blend between upscaled original (`0.0`) and AI output (`1.0`).
    pub strength: f32,
    /// Edge sharpen intensity (`0.0..=1.5`).
    pub sharpen: f32,
    /// Additive brightness offset (`-0.5..=0.5`).
    pub brightness: f32,
    /// Contrast multiplier around mid-gray (`0.5..=2.0`).
    pub contrast: f32,
    /// Color saturation multiplier (`0.0..=2.0`).
    pub saturation: f32,
}

impl Default for AiToneParams {
    fn default() -> Self {
        Self {
            strength: 1.0,
            sharpen: 0.0,
            brightness: 0.0,
            contrast: 1.0,
            saturation: 1.0,
        }
    }
}

/// Blends `base_resized` (0%) with `ai_img` (100%) and applies optional crisp post-sharpening.
pub fn blend_ai_output(
    base_resized: &RgbaImage,
    ai_img: &RgbaImage,
    strength: f32,
    sharpen: f32,
) -> RgbaImage {
    blend_ai_output_tuned(
        base_resized,
        ai_img,
        AiToneParams {
            strength,
            sharpen,
            ..Default::default()
        },
    )
}

/// Blends `base_resized` with `ai_img` and applies tone (brightness, contrast, saturation) + sharpening.
pub fn blend_ai_output_tuned(
    base_resized: &RgbaImage,
    ai_img: &RgbaImage,
    tone: AiToneParams,
) -> RgbaImage {
    let strength = tone.strength.clamp(0.0, 1.0);
    let sharpen = tone.sharpen.clamp(0.0, 1.5);
    let brightness_off = tone.brightness.clamp(-0.5, 0.5) * 255.0;
    let contrast = tone.contrast.clamp(0.5, 2.0);
    let saturation = tone.saturation.clamp(0.0, 2.0);
    let has_tone = brightness_off.abs() > 0.5
        || (contrast - 1.0).abs() > 1e-3
        || (saturation - 1.0).abs() > 1e-3;
    let (w, h) = ai_img.dimensions();

    let mut blended = if (strength - 1.0).abs() < 1e-3 && !has_tone {
        ai_img.clone()
    } else if strength <= 1e-3 && base_resized.dimensions() == (w, h) && !has_tone {
        base_resized.clone()
    } else {
        let same_dims = base_resized.dimensions() == (w, h);
        let mut out = RgbaImage::new(w, h);
        let inv = 1.0 - strength;
        let base_raw = base_resized.as_raw();
        let ai_raw = ai_img.as_raw();
        for (i, (dst, ap)) in out
            .as_mut()
            .chunks_exact_mut(4)
            .zip(ai_raw.chunks_exact(4))
            .enumerate()
        {
            let (mut r, mut g, mut b) = if same_dims && strength < 0.999 {
                let off = i * 4;
                (
                    base_raw[off] as f32 * inv + ap[0] as f32 * strength,
                    base_raw[off + 1] as f32 * inv + ap[1] as f32 * strength,
                    base_raw[off + 2] as f32 * inv + ap[2] as f32 * strength,
                )
            } else {
                (ap[0] as f32, ap[1] as f32, ap[2] as f32)
            };

            if has_tone {
                r = (r + brightness_off - 128.0) * contrast + 128.0;
                g = (g + brightness_off - 128.0) * contrast + 128.0;
                b = (b + brightness_off - 128.0) * contrast + 128.0;
                if (saturation - 1.0).abs() > 1e-3 {
                    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    r = luma + (r - luma) * saturation;
                    g = luma + (g - luma) * saturation;
                    b = luma + (b - luma) * saturation;
                }
            }

            dst[0] = r.round().clamp(0.0, 255.0) as u8;
            dst[1] = g.round().clamp(0.0, 255.0) as u8;
            dst[2] = b.round().clamp(0.0, 255.0) as u8;
            dst[3] = ap[3];
        }
        out
    };

    if sharpen > 0.01 && w >= 3 && h >= 3 {
        let src = blended.clone();
        let src_raw = src.as_raw();
        let stride = (w * 4) as usize;
        let out_raw = blended.as_mut();
        for y in 1..h as usize - 1 {
            for x in 1..w as usize - 1 {
                let idx = y * stride + x * 4;
                if src_raw[idx + 3] == 0 {
                    continue;
                }
                for c in 0..3 {
                    let center = src_raw[idx + c] as f32;
                    let avg = (src_raw[idx - 4 + c] as f32
                        + src_raw[idx + 4 + c] as f32
                        + src_raw[idx - stride + c] as f32
                        + src_raw[idx + stride + c] as f32)
                        * 0.25;
                    let val = center + sharpen * (center - avg);
                    out_raw[idx + c] = val.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    blended
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_ai_output_tuned_mixes_and_desaturates() {
        let mut base = RgbaImage::new(2, 2);
        let mut ai = RgbaImage::new(2, 2);
        for p in base.pixels_mut() {
            *p = Rgba([0, 0, 0, 255]);
        }
        for p in ai.pixels_mut() {
            *p = Rgba([200, 100, 100, 255]);
        }

        let half = blend_ai_output_tuned(
            &base,
            &ai,
            AiToneParams {
                strength: 0.5,
                sharpen: 0.0,
                brightness: 0.0,
                contrast: 1.0,
                saturation: 1.0,
            },
        );
        assert_eq!(half.get_pixel(0, 0).0, [100, 50, 50, 255]);

        let mono = blend_ai_output_tuned(
            &base,
            &ai,
            AiToneParams {
                strength: 1.0,
                sharpen: 0.0,
                brightness: 0.0,
                contrast: 1.0,
                saturation: 0.0,
            },
        );
        let p = mono.get_pixel(0, 0).0;
        assert_eq!(p[0], p[1]);
        assert_eq!(p[1], p[2]);
    }
}
