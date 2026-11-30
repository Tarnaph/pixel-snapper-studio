use image::{DynamicImage, RgbaImage};
use moxcms::{
    ColorProfile, DataColorSpace, InterpolationMethod, Layout, RenderingIntent, Transform8BitExecutor,
    TransformOptions,
};
use std::borrow::Cow;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use tiff::encoder::compression::Lzw;
use tiff::encoder::{colortype, Rational, TiffEncoder, TiffValue};
use tiff::tags::{ResolutionUnit, Tag, Type};

const FOGRA39_ICC: &[u8] = include_bytes!("../assets/icc/ISOcoated_v2_300_eci.icc");
const SWOP_V2_ICC: &[u8] = include_bytes!("../assets/icc/us_swop_coated.icc");
const TAG_ICC_PROFILE: u16 = 34675;

/// Selection of CMYK output ICC profile.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CmykProfileSpec {
    /// Coated FOGRA39 / ISO Coated v2 300% (standard European/Brazilian offset).
    #[default]
    Fogra39,
    /// U.S. Web Coated SWOP v2 compatible (CGATS TR 001).
    SwopV2,
    /// User-supplied `.icc` or `.icm` CMYK profile path.
    CustomPath(String),
}

impl CmykProfileSpec {
    pub fn parse(value: &str) -> Result<Self, String> {
        let trimmed = value.trim();
        match trimmed.to_ascii_lowercase().as_str() {
            "fogra39" | "fogra" | "isocoated" | "isocoated_v2" | "coated" => Ok(Self::Fogra39),
            "swop" | "swopv2" | "swop_v2" | "cgats001" => Ok(Self::SwopV2),
            _ => {
                if trimmed.is_empty() {
                    return Err("CMYK profile specification cannot be empty".to_string());
                }
                #[cfg(not(target_arch = "wasm32"))]
                if !Path::new(trimmed).is_file() {
                    return Err(format!(
                        "CMYK profile '{}' not recognized (use fogra39, swop, or a valid .icc/.icm path)",
                        trimmed
                    ));
                }
                Ok(Self::CustomPath(trimmed.to_string()))
            }
        }
    }

    pub fn display_name(&self) -> String {
        match self {
            Self::Fogra39 => "FOGRA39 (ISO Coated v2 300%)".to_string(),
            Self::SwopV2 => "SWOP v2 (CGATS001)".to_string(),
            Self::CustomPath(p) => Path::new(p)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(p.as_str())
                .to_string(),
        }
    }

    pub fn load_icc_bytes(&self) -> Result<Cow<'static, [u8]>, String> {
        match self {
            Self::Fogra39 => Ok(Cow::Borrowed(FOGRA39_ICC)),
            Self::SwopV2 => Ok(Cow::Borrowed(SWOP_V2_ICC)),
            #[cfg(not(target_arch = "wasm32"))]
            Self::CustomPath(path) => std::fs::read(path)
                .map(Cow::Owned)
                .map_err(|e| format!("Falha ao ler perfil ICC '{}': {}", path, e)),
            #[cfg(target_arch = "wasm32")]
            Self::CustomPath(_) => {
                Err("Perfis ICC externos por caminho não são suportados em WASM".to_string())
            }
        }
    }

    /// Validates that the profile exists and represents a valid CMYK ICC profile.
    pub fn validate_cmyk(&self) -> Result<(), String> {
        let bytes = self.load_icc_bytes()?;
        parse_cmyk_profile(&bytes).map(|_| ())
    }
}

/// ICC rendering intent for RGB -> CMYK conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CmykIntent {
    #[default]
    RelativeColorimetric,
    Perceptual,
}

impl CmykIntent {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "relative" | "rel" | "relative-colorimetric" | "colorimetric" => {
                Ok(Self::RelativeColorimetric)
            }
            "perceptual" | "perc" => Ok(Self::Perceptual),
            _ => Err(format!(
                "invalid --cmyk-intent '{}': expected relative or perceptual",
                value
            )),
        }
    }

    pub fn to_moxcms(self) -> RenderingIntent {
        match self {
            Self::RelativeColorimetric => RenderingIntent::RelativeColorimetric,
            Self::Perceptual => RenderingIntent::Perceptual,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::RelativeColorimetric => "Colorimétrico Relativo",
            Self::Perceptual => "Perceptual",
        }
    }
}

/// Color mode selection for TIFF export and Studio soft-proofing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorSpaceMode {
    #[default]
    Rgb,
    Cmyk,
}

/// Parameters controlling ICC CMYK conversion and alpha flattening.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CmykOptions {
    pub profile: CmykProfileSpec,
    pub intent: CmykIntent,
    pub black_point_compensation: bool,
    pub paper_color: [u8; 3],
}

impl Default for CmykOptions {
    fn default() -> Self {
        Self {
            profile: CmykProfileSpec::Fogra39,
            intent: CmykIntent::RelativeColorimetric,
            black_point_compensation: true,
            paper_color: [255, 255, 255],
        }
    }
}

/// Wrapper to encode ICC profile bytes with TIFF tag type `UNDEFINED` (7), per ICC spec.
struct IccProfileTag<'a>(&'a [u8]);

impl TiffValue for IccProfileTag<'_> {
    const BYTE_LEN: u8 = 1;
    const FIELD_TYPE: Type = Type::UNDEFINED;

    fn count(&self) -> usize {
        self.0.len()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(self.0)
    }
}

/// Cached bidirectional sRGB <-> CMYK ICC transform executor with optional Adobe-style BPC curve.
pub struct CmykConverter {
    icc_bytes: Cow<'static, [u8]>,
    srgb_to_cmyk: Arc<Transform8BitExecutor>,
    cmyk_to_srgb: Arc<Transform8BitExecutor>,
    bpc_lut: Option<[u8; 256]>,
    paper_color: [u8; 3],
}

impl CmykConverter {
    pub fn new(opts: &CmykOptions) -> Result<Self, String> {
        let icc_bytes = opts.profile.load_icc_bytes()?;
        let cmyk_profile = parse_cmyk_profile(&icc_bytes)?;
        let srgb_profile = ColorProfile::new_srgb();

        let forward_opts = TransformOptions {
            rendering_intent: opts.intent.to_moxcms(),
            interpolation_method: InterpolationMethod::Tetrahedral,
            prefer_fixed_point: false,
            ..TransformOptions::default()
        };
        let reverse_opts = TransformOptions {
            rendering_intent: RenderingIntent::RelativeColorimetric,
            interpolation_method: InterpolationMethod::Tetrahedral,
            prefer_fixed_point: false,
            ..TransformOptions::default()
        };

        let srgb_to_cmyk = srgb_profile
            .create_transform_8bit(Layout::Rgb, &cmyk_profile, Layout::Rgba, forward_opts)
            .map_err(|e| format!("Falha ao criar transform RGB->CMYK: {:?}", e))?;
        let cmyk_to_srgb = cmyk_profile
            .create_transform_8bit(Layout::Rgba, &srgb_profile, Layout::Rgb, reverse_opts)
            .map_err(|e| format!("Falha ao criar transform CMYK->RGB: {:?}", e))?;

        let bpc_lut = if opts.black_point_compensation
            && opts.intent == CmykIntent::RelativeColorimetric
        {
            Some(build_bpc_lut(&srgb_profile, &cmyk_profile)?)
        } else {
            None
        };

        Ok(Self {
            icc_bytes,
            srgb_to_cmyk,
            cmyk_to_srgb,
            bpc_lut,
            paper_color: opts.paper_color,
        })
    }

    pub fn icc_bytes(&self) -> &[u8] {
        &self.icc_bytes
    }

    /// Converts an RGBA sRGB image to tightly packed 4-channel CMYK8 bytes (`[C, M, Y, K, ...]`),
    /// flattening transparent regions over `paper_color`.
    pub fn rgba_to_cmyk_bytes(&self, rgba: &RgbaImage) -> Result<Vec<u8>, String> {
        let rgb = flatten_rgba_to_rgb(rgba, self.paper_color, self.bpc_lut.as_ref());
        let pixel_count = (rgba.width() as usize) * (rgba.height() as usize);
        let mut cmyk = vec![0u8; pixel_count * 4];
        self.srgb_to_cmyk
            .transform(&rgb, &mut cmyk)
            .map_err(|e| format!("Falha na conversão RGB->CMYK: {:?}", e))?;
        Ok(cmyk)
    }

    /// Generates an on-screen soft-proof RGBA image (`sRGB -> CMYK -> sRGB`), preserving alpha
    /// and optionally highlighting out-of-gamut pixels. Returns `(proofed, out_of_gamut_percent)`.
    pub fn soft_proof_rgba(
        &self,
        rgba: &RgbaImage,
        highlight_gamut: bool,
    ) -> Result<(RgbaImage, f32), String> {
        let (w, h) = rgba.dimensions();
        let rgb_in = flatten_rgba_to_rgb(rgba, self.paper_color, self.bpc_lut.as_ref());
        let pixel_count = (w as usize) * (h as usize);
        let mut cmyk = vec![0u8; pixel_count * 4];
        self.srgb_to_cmyk
            .transform(&rgb_in, &mut cmyk)
            .map_err(|e| format!("Falha no soft-proof RGB->CMYK: {:?}", e))?;

        let mut rgb_out = vec![0u8; pixel_count * 3];
        self.cmyk_to_srgb
            .transform(&cmyk, &mut rgb_out)
            .map_err(|e| format!("Falha no soft-proof CMYK->RGB: {:?}", e))?;

        let raw_rgba = rgba.as_raw();
        let mut proof_rgba = vec![0u8; pixel_count * 4];
        let mut oog_count = 0usize;
        let mut opaque_count = 0usize;

        for idx in 0..pixel_count {
            let i3 = idx * 3;
            let i4 = idx * 4;
            let alpha = raw_rgba[i4 + 3];
            let pr = rgb_out[i3];
            let pg = rgb_out[i3 + 1];
            let pb = rgb_out[i3 + 2];

            if alpha > 0 {
                opaque_count += 1;
            }

            let is_oog = alpha > 16
                && perceptual_rgb_distance(
                    [rgb_in[i3], rgb_in[i3 + 1], rgb_in[i3 + 2]],
                    [pr, pg, pb],
                ) > 30.0;
            if is_oog {
                oog_count += 1;
            }

            if highlight_gamut && is_oog {
                // Classic bright magenta gamut warning blended over the proofed pixel.
                proof_rgba[i4] = ((pr as u16 * 30 + 255 * 70) / 100) as u8;
                proof_rgba[i4 + 1] = ((pg as u16 * 30) / 100) as u8;
                proof_rgba[i4 + 2] = ((pb as u16 * 30 + 220 * 70) / 100) as u8;
            } else {
                proof_rgba[i4] = pr;
                proof_rgba[i4 + 1] = pg;
                proof_rgba[i4 + 2] = pb;
            }
            proof_rgba[i4 + 3] = alpha;
        }

        let oog_pct = if opaque_count > 0 {
            (oog_count as f32 / opaque_count as f32) * 100.0
        } else {
            0.0
        };

        let out_img = RgbaImage::from_raw(w, h, proof_rgba)
            .ok_or_else(|| "Falha ao montar buffer de soft-proof RGBA".to_string())?;
        Ok((out_img, oog_pct))
    }
}

fn parse_cmyk_profile(icc_bytes: &[u8]) -> Result<ColorProfile, String> {
    let profile = ColorProfile::new_from_slice(icc_bytes)
        .map_err(|e| format!("Perfil ICC inválido: {:?}", e))?;
    if profile.color_space != DataColorSpace::Cmyk {
        return Err(format!(
            "O perfil ICC selecionado não é CMYK (espaço encontrado: {:?})",
            profile.color_space
        ));
    }
    Ok(profile)
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_u8(l: f32) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let s = if l <= 0.0031308 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Builds a 256-entry Adobe-style Black Point Compensation curve mapping `sRGB 0` cleanly to
/// the destination CMYK profile's neutral black luminance so shadow detail is preserved.
fn build_bpc_lut(srgb: &ColorProfile, cmyk: &ColorProfile) -> Result<[u8; 256], String> {
    let rel_opts = TransformOptions {
        rendering_intent: RenderingIntent::RelativeColorimetric,
        interpolation_method: InterpolationMethod::Tetrahedral,
        prefer_fixed_point: false,
        ..TransformOptions::default()
    };
    let fwd = srgb
        .create_transform_8bit(Layout::Rgb, cmyk, Layout::Rgba, rel_opts)
        .map_err(|e| format!("Falha BPC fwd: {:?}", e))?;
    let rev = cmyk
        .create_transform_8bit(Layout::Rgba, srgb, Layout::Rgb, rel_opts)
        .map_err(|e| format!("Falha BPC rev: {:?}", e))?;

    let mut bp_cmyk = [0u8; 4];
    fwd.transform(&[0u8, 0, 0], &mut bp_cmyk)
        .map_err(|e| format!("Falha BPC sample fwd: {:?}", e))?;
    let mut bp_rgb = [0u8; 3];
    rev.transform(&bp_cmyk, &mut bp_rgb)
        .map_err(|e| format!("Falha BPC sample rev: {:?}", e))?;

    let y_bp = (0.2126 * srgb_u8_to_linear(bp_rgb[0])
        + 0.7152 * srgb_u8_to_linear(bp_rgb[1])
        + 0.0722 * srgb_u8_to_linear(bp_rgb[2]))
    .clamp(0.0, 0.08);

    let mut lut = [0u8; 256];
    for (idx, slot) in lut.iter_mut().enumerate() {
        let lin = srgb_u8_to_linear(idx as u8);
        *slot = linear_to_srgb_u8(y_bp + (1.0 - y_bp) * lin);
    }
    Ok(lut)
}

#[inline]
fn perceptual_rgb_distance(a: [u8; 3], b: [u8; 3]) -> f32 {
    let rmean = (a[0] as f32 + b[0] as f32) * 0.5;
    let dr = a[0] as f32 - b[0] as f32;
    let dg = a[1] as f32 - b[1] as f32;
    let db = a[2] as f32 - b[2] as f32;
    (((2.0 + rmean / 256.0) * dr * dr)
        + (4.0 * dg * dg)
        + ((2.0 + (255.0 - rmean) / 256.0) * db * db))
        .sqrt()
}

fn flatten_rgba_to_rgb(
    rgba: &RgbaImage,
    paper: [u8; 3],
    bpc_lut: Option<&[u8; 256]>,
) -> Vec<u8> {
    let raw = rgba.as_raw();
    let mut rgb = Vec::with_capacity((rgba.width() as usize) * (rgba.height() as usize) * 3);
    let (pr, pg, pb) = (paper[0] as u16, paper[1] as u16, paper[2] as u16);

    for px in raw.chunks_exact(4) {
        let a = px[3] as u16;
        let (r, g, b) = if a == 255 {
            (px[0], px[1], px[2])
        } else if a == 0 {
            (paper[0], paper[1], paper[2])
        } else {
            let inv = 255 - a;
            (
                ((px[0] as u16 * a + pr * inv + 127) / 255) as u8,
                ((px[1] as u16 * a + pg * inv + 127) / 255) as u8,
                ((px[2] as u16 * a + pb * inv + 127) / 255) as u8,
            )
        };

        if let Some(lut) = bpc_lut {
            rgb.push(lut[r as usize]);
            rgb.push(lut[g as usize]);
            rgb.push(lut[b as usize]);
        } else {
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }
    rgb
}

/// Encodes an RGBA sRGB image as a lossless LZW-compressed 8-bit CMYK TIFF with embedded ICC profile.
pub fn encode_cmyk_tiff(rgba: &RgbaImage, opts: &CmykOptions) -> Result<Vec<u8>, String> {
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        return Err("Dimensões de imagem inválidas para TIFF CMYK".to_string());
    }

    let converter = CmykConverter::new(opts)?;
    let cmyk = converter.rgba_to_cmyk_bytes(rgba)?;

    let mut out = Vec::new();
    {
        let mut cursor = Cursor::new(&mut out);
        let mut tiff = TiffEncoder::new(&mut cursor)
            .map_err(|e| format!("Erro ao iniciar encoder TIFF: {}", e))?;
        let mut img = tiff
            .new_image_with_compression::<colortype::CMYK8, Lzw>(w, h, Lzw)
            .map_err(|e| format!("Erro ao configurar TIFF CMYK8: {}", e))?;

        img.resolution(ResolutionUnit::Inch, Rational { n: 300, d: 1 });
        img.encoder()
            .write_tag(Tag::Unknown(TAG_ICC_PROFILE), IccProfileTag(converter.icc_bytes()))
            .map_err(|e| format!("Erro ao embutir perfil ICC no TIFF: {}", e))?;
        img.write_data(&cmyk)
            .map_err(|e| format!("Erro ao gravar dados CMYK TIFF: {}", e))?;
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn save_cmyk_tiff_file(
    img: &DynamicImage,
    path: &Path,
    opts: &CmykOptions,
) -> Result<(), String> {
    let bytes = encode_cmyk_tiff(&img.to_rgba8(), opts)?;
    std::fs::write(path, bytes).map_err(|e| format!("Erro ao gravar '{}': {}", path.display(), e))
}

fn looks_like_tiff(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && ((bytes[0] == b'I' && bytes[1] == b'I' && bytes[2] == 42 && bytes[3] == 0)
            || (bytes[0] == b'M' && bytes[1] == b'M' && bytes[2] == 0 && bytes[3] == 42))
}

/// Decodes any supported image from memory, converting CMYK TIFFs via their embedded ICC profile
/// (or FOGRA39 fallback) into sRGB RGBA8 so `image::load_from_memory` failures on CMYK TIFFs are handled.
pub fn load_dynamic_image_from_memory(bytes: &[u8]) -> Result<DynamicImage, String> {
    if looks_like_tiff(bytes) {
        if let Some(decoded) = try_decode_cmyk_tiff(bytes)? {
            return Ok(decoded);
        }
    }
    image::load_from_memory(bytes).map_err(|e| e.to_string())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn load_dynamic_image_from_path(path: &Path) -> Result<DynamicImage, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("Erro ao ler '{}': {}", path.display(), e))?;
    load_dynamic_image_from_memory(&bytes)
}

fn try_decode_cmyk_tiff(bytes: &[u8]) -> Result<Option<DynamicImage>, String> {
    let mut decoder = match tiff::decoder::Decoder::new(Cursor::new(bytes)) {
        Ok(d) => d,
        Err(_) => return Ok(None),
    };
    let colortype = match decoder.colortype() {
        Ok(ct) => ct,
        Err(_) => return Ok(None),
    };
    let bits = match colortype {
        tiff::ColorType::CMYK(b) => b,
        _ => return Ok(None),
    };

    let (w, h) = decoder
        .dimensions()
        .map_err(|e| format!("Erro ao ler dimensões do TIFF CMYK: {}", e))?;

    let embedded_icc = decoder
        .find_tag(Tag::Unknown(TAG_ICC_PROFILE))
        .ok()
        .flatten()
        .and_then(|v| v.into_u8_vec().ok());

    let raw_cmyk: Vec<u8> = match decoder.read_image() {
        Ok(tiff::decoder::DecodingResult::U8(v)) => v,
        Ok(tiff::decoder::DecodingResult::U16(v)) => v.into_iter().map(|x| (x >> 8) as u8).collect(),
        Ok(_) => {
            return Err(format!(
                "Profundidade de bits TIFF CMYK ({}-bit) não suportada",
                bits
            ))
        }
        Err(e) => return Err(format!("Erro ao decodificar pixels CMYK do TIFF: {}", e)),
    };

    let pixel_count = (w as usize) * (h as usize);
    if raw_cmyk.len() < pixel_count * 4 {
        return Err("Dados CMYK do TIFF incompletos".to_string());
    }

    let cmyk_profile = embedded_icc
        .as_deref()
        .and_then(|icc| parse_cmyk_profile(icc).ok())
        .unwrap_or_else(|| parse_cmyk_profile(FOGRA39_ICC).expect("bundled FOGRA39 valid"));
    let srgb_profile = ColorProfile::new_srgb();
    let transform = cmyk_profile
        .create_transform_8bit(
            Layout::Rgba,
            &srgb_profile,
            Layout::Rgba,
            TransformOptions {
                rendering_intent: RenderingIntent::RelativeColorimetric,
                interpolation_method: InterpolationMethod::Tetrahedral,
                prefer_fixed_point: false,
                ..TransformOptions::default()
            },
        )
        .map_err(|e| format!("Falha ao converter CMYK->sRGB na abertura: {:?}", e))?;

    let mut rgba = vec![255u8; pixel_count * 4];
    transform
        .transform(&raw_cmyk[..pixel_count * 4], &mut rgba)
        .map_err(|e| format!("Erro na conversão CMYK->sRGB: {:?}", e))?;
    // Ensure opaque alpha on converted CMYK TIFFs
    for px in rgba.chunks_exact_mut(4) {
        px[3] = 255;
    }

    let img = RgbaImage::from_raw(w, h, rgba)
        .ok_or_else(|| "Falha ao construir RgbaImage a partir do TIFF CMYK".to_string())?;
    Ok(Some(DynamicImage::ImageRgba8(img)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn bundled_fogra39_and_swop_roundtrip_cmyk_tiff() {
        let mut img = RgbaImage::new(4, 2);
        img.put_pixel(0, 0, Rgba([0, 0, 0, 255]));
        img.put_pixel(1, 0, Rgba([255, 255, 255, 255]));
        img.put_pixel(2, 0, Rgba([220, 40, 40, 255]));
        img.put_pixel(3, 0, Rgba([0, 120, 210, 255]));
        img.put_pixel(0, 1, Rgba([0, 0, 0, 0])); // transparent -> flattened to paper white
        img.put_pixel(1, 1, Rgba([128, 128, 128, 255]));
        img.put_pixel(2, 1, Rgba([0, 255, 160, 255])); // vibrant out-of-gamut mint
        img.put_pixel(3, 1, Rgba([240, 210, 30, 255]));

        for profile in [CmykProfileSpec::Fogra39, CmykProfileSpec::SwopV2] {
            let opts = CmykOptions {
                profile,
                intent: CmykIntent::RelativeColorimetric,
                black_point_compensation: true,
                paper_color: [255, 255, 255],
            };
            let tiff_bytes = encode_cmyk_tiff(&img, &opts).expect("encode CMYK TIFF");

            let mut dec = tiff::decoder::Decoder::new(Cursor::new(&tiff_bytes)).unwrap();
            assert_eq!(dec.colortype().unwrap(), tiff::ColorType::CMYK(8));
            let icc_tag = dec
                .find_tag(Tag::Unknown(TAG_ICC_PROFILE))
                .unwrap()
                .and_then(|v| v.into_u8_vec().ok());
            assert!(icc_tag.is_some());

            let decoded = load_dynamic_image_from_memory(&tiff_bytes)
                .expect("decode CMYK TIFF back to RGB")
                .to_rgba8();
            assert_eq!(decoded.dimensions(), (4, 2));

            // Paper white and flattened transparent pixel should decode near white
            let p_white = decoded.get_pixel(1, 0);
            let p_trans = decoded.get_pixel(0, 1);
            assert!(p_white[0] > 240 && p_white[1] > 240 && p_white[2] > 240);
            assert!(p_trans[0] > 240 && p_trans[1] > 240 && p_trans[2] > 240);
            // Dark pixel should stay very dark
            let p_black = decoded.get_pixel(0, 0);
            assert!(p_black[0] < 45 && p_black[1] < 45 && p_black[2] < 45);
        }
    }

    #[test]
    fn soft_proof_flags_out_of_gamut_neon_and_preserves_alpha() {
        let mut img = RgbaImage::new(2, 1);
        img.put_pixel(0, 0, Rgba([128, 128, 128, 255])); // neutral gray: in gamut
        img.put_pixel(1, 0, Rgba([0, 255, 160, 120])); // vibrant mint with semi-alpha

        let conv = CmykConverter::new(&CmykOptions::default()).unwrap();
        let (proofed, oog_pct) = conv.soft_proof_rgba(&img, true).unwrap();
        assert_eq!(proofed.get_pixel(1, 0)[3], 120);
        assert!(oog_pct > 20.0, "expected neon pixel flagged out of gamut, got {oog_pct}");
    }
}
