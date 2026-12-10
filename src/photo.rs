use image::{imageops::FilterType, DynamicImage, GenericImageView, ImageBuffer, Rgba, RgbaImage};
use rand::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, WeightedIndex};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::HashMap;

use crate::{PixelSnapperError, Result};

/// Dithering strategy used when mapping colors in photo-to-pixel-art mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DitherMode {
    /// Uses `Bayer4` for raster (PNG) outputs and `None` for vector (SVG) outputs.
    #[default]
    Auto,
    None,
    Bayer2,
    Bayer4,
    Bayer8,
    FloydSteinberg,
}

impl DitherMode {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "none" | "off" => Ok(Self::None),
            "bayer2" | "2x2" => Ok(Self::Bayer2),
            "bayer4" | "bayer" | "4x4" => Ok(Self::Bayer4),
            "bayer8" | "8x8" => Ok(Self::Bayer8),
            "floyd" | "floyd-steinberg" | "fs" => Ok(Self::FloydSteinberg),
            _ => Err(PixelSnapperError::InvalidInput(format!(
                "invalid --dither '{}': expected auto, none, bayer2, bayer4, bayer8, or floyd",
                value
            ))),
        }
    }
}

/// Configuration for converting an ordinary photograph into pixel art.
#[derive(Debug, Clone)]
pub struct PhotoOptions {
    pub k_colors: usize,
    pub unlimited_colors: bool,
    pub k_seed: u64,
    pub max_kmeans_iterations: usize,
    pub target_size: Option<u32>,
    pub target_width: Option<u32>,
    pub target_height: Option<u32>,
    pub pixel_size_override: Option<f64>,
    pub palette: Option<Vec<[u8; 3]>>,
    pub dither: DitherMode,
    pub dither_strength: f32,
    pub smooth: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub sharpness: f32,
    pub despeckle: u32,
}

impl Default for PhotoOptions {
    fn default() -> Self {
        Self {
            k_colors: 16,
            unlimited_colors: false,
            k_seed: 42,
            max_kmeans_iterations: 20,
            target_size: Some(96),
            target_width: None,
            target_height: None,
            pixel_size_override: None,
            palette: None,
            dither: DitherMode::Auto,
            dither_strength: 0.35,
            smooth: 0.25,
            contrast: 1.08,
            saturation: 1.12,
            sharpness: 0.35,
            despeckle: 0,
        }
    }
}

/// Result of converting a photo to pixel art, including the resolved grid step.
pub struct PhotoResult {
    pub image: RgbaImage,
    pub effective_pixel_size: f64,
}

#[derive(Debug, Clone, Copy)]
struct Oklab {
    l: f32,
    a: f32,
    b: f32,
}

impl Oklab {
    #[inline]
    fn dist_sq(self, other: Self) -> f32 {
        let dl = self.l - other.l;
        let da = self.a - other.a;
        let db = self.b - other.b;
        dl * dl + da * da + db * db
    }
}

#[inline]
fn srgb_to_linear(channel: u8) -> f32 {
    let c = channel as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> u8 {
    let clamped = c.clamp(0.0, 1.0);
    let s = if clamped <= 0.0031308 {
        12.92 * clamped
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Converts sRGB `[u8; 3]` to perceptual Oklab color space (Björn Ottosson).
#[inline]
fn rgb_to_oklab(rgb: [u8; 3]) -> Oklab {
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);

    let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    Oklab {
        l: 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        a: 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        b: 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    }
}

#[inline]
fn oklab_to_rgb(lab: Oklab) -> [u8; 3] {
    let l_ = lab.l + 0.3963377774 * lab.a + 0.2158037573 * lab.b;
    let m_ = lab.l - 0.1055613458 * lab.a - 0.0638541728 * lab.b;
    let s_ = lab.l - 0.0894841775 * lab.a - 1.2914855480 * lab.b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
    let g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
    let b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;

    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b)]
}

/// Converts a normal photograph into quantized, grid-aligned pixel art.
pub fn process_photo(img: &DynamicImage, options: &PhotoOptions) -> Result<PhotoResult> {
    if options.k_colors == 0 && !options.unlimited_colors && options.palette.is_none() {
        return Err(PixelSnapperError::InvalidInput(
            "Number of colors must be greater than 0".to_string(),
        ));
    }

    let (src_w, src_h) = img.dimensions();
    let (target_w, target_h) = resolve_target_dimensions(src_w, src_h, options)?;

    // Downsample to an intermediate working resolution first so bilateral smoothing
    // stays fast even on 12MP+ camera photos while still preserving crisp edges.
    let pre_scale = 2u32;
    let work_w = (target_w.saturating_mul(pre_scale)).min(src_w).max(target_w);
    let work_h = (target_h.saturating_mul(pre_scale)).min(src_h).max(target_h);

    let rgba_src = img.to_rgba8();
    let mut working = if work_w < src_w || work_h < src_h {
        image::imageops::resize(&rgba_src, work_w, work_h, FilterType::Triangle)
    } else {
        rgba_src
    };

    if options.smooth > 0.0 {
        working = bilateral_smooth(&working, options.smooth);
    }

    let mut small = if working.width() != target_w || working.height() != target_h {
        image::imageops::resize(&working, target_w, target_h, FilterType::CatmullRom)
    } else {
        working
    };

    // Snap alpha cleanly so pixel art has crisp transparency rather than fuzzy fringes.
    for pixel in small.pixels_mut() {
        pixel[3] = if pixel[3] >= 128 { 255 } else { 0 };
    }

    if (options.contrast - 1.0).abs() > 1e-3 || (options.saturation - 1.0).abs() > 1e-3 {
        adjust_contrast_saturation(&mut small, options.contrast, options.saturation);
    }

    if options.sharpness > 0.0 {
        small = apply_sharpen(&small, options.sharpness);
    }

    let effective_pixel_size = (src_w as f64 / target_w as f64).max(1.0);
    if options.unlimited_colors && options.palette.is_none() {
        let out = if options.despeckle > 0 {
            despeckle_image(&small, options.despeckle)
        } else {
            small
        };
        return Ok(PhotoResult {
            image: out,
            effective_pixel_size,
        });
    }

    let edge_map = compute_edge_map(&small);

    let palette = match options.palette.as_deref() {
        Some(fixed) => {
            if fixed.is_empty() {
                return Err(PixelSnapperError::InvalidInput(
                    "Palette must contain at least one RGB color".to_string(),
                ));
            }
            fixed.to_vec()
        }
        None => extract_oklab_palette(
            &small,
            &edge_map,
            options.k_colors,
            options.k_seed,
            options.max_kmeans_iterations,
        )?,
    };

    let mut quantized = apply_palette_with_dither(
        &small,
        &edge_map,
        &palette,
        options.dither,
        options.dither_strength,
    );

    if options.despeckle > 0 {
        quantized = despeckle_image(&quantized, options.despeckle);
    }

    Ok(PhotoResult {
        image: quantized,
        effective_pixel_size,
    })
}

fn resolve_target_dimensions(src_w: u32, src_h: u32, options: &PhotoOptions) -> Result<(u32, u32)> {
    let aspect = src_w as f64 / src_h as f64;

    let (w, h) = match (options.target_width, options.target_height) {
        (Some(w), Some(h)) => (w, h),
        (Some(w), None) => {
            let h = ((w as f64) / aspect).round().max(1.0) as u32;
            (w, h)
        }
        (None, Some(h)) => {
            let w = ((h as f64) * aspect).round().max(1.0) as u32;
            (w, h)
        }
        (None, None) => {
            if let Some(px) = options.pixel_size_override {
                let w = ((src_w as f64) / px).round().max(1.0) as u32;
                let h = ((src_h as f64) / px).round().max(1.0) as u32;
                (w, h)
            } else {
                let max_side = options.target_size.unwrap_or(96).max(1);
                if src_w >= src_h {
                    let w = max_side.min(src_w);
                    let h = ((w as f64) / aspect).round().max(1.0) as u32;
                    (w, h)
                } else {
                    let h = max_side.min(src_h);
                    let w = ((h as f64) * aspect).round().max(1.0) as u32;
                    (w, h)
                }
            }
        }
    };

    if w == 0 || h == 0 {
        return Err(PixelSnapperError::InvalidInput(
            "Target pixel art dimensions must be at least 1x1".to_string(),
        ));
    }
    Ok((w, h))
}

/// Edge-preserving 5x5 bilateral filter to clean photographic texture/noise before quantization.
fn bilateral_smooth(img: &RgbaImage, strength: f32) -> RgbaImage {
    let strength = strength.clamp(0.0, 1.0);
    let (w, h) = img.dimensions();
    if w < 3 || h < 3 || strength <= 0.0 {
        return img.clone();
    }

    let sigma_space = 1.0 + strength * 1.5;
    let sigma_color = 12.0 + strength * 38.0;
    let inv_two_sigma_space_sq = 1.0 / (2.0 * sigma_space * sigma_space);
    let inv_two_sigma_color_sq = 1.0 / (2.0 * sigma_color * sigma_color);
    let radius: i32 = 2;

    let mut out: RgbaImage = ImageBuffer::new(w, h);
    let src_raw = img.as_raw();
    let stride = (w * 4) as usize;

    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let center_idx = (y as usize) * stride + (x as usize) * 4;
            let cr = src_raw[center_idx] as f32;
            let cg = src_raw[center_idx + 1] as f32;
            let cb = src_raw[center_idx + 2] as f32;
            let ca = src_raw[center_idx + 3];

            if ca == 0 {
                out.put_pixel(x as u32, y as u32, Rgba([0, 0, 0, 0]));
                continue;
            }

            let mut sum_r = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut sum_w = 0.0f32;

            let y_min = (y - radius).max(0);
            let y_max = (y + radius).min(h as i32 - 1);
            let x_min = (x - radius).max(0);
            let x_max = (x + radius).min(w as i32 - 1);

            for ny in y_min..=y_max {
                let dy = (ny - y) as f32;
                let row_offset = (ny as usize) * stride;
                for nx in x_min..=x_max {
                    let idx = row_offset + (nx as usize) * 4;
                    if src_raw[idx + 3] == 0 {
                        continue;
                    }
                    let nr = src_raw[idx] as f32;
                    let ng = src_raw[idx + 1] as f32;
                    let nb = src_raw[idx + 2] as f32;

                    let dx = (nx - x) as f32;
                    let spatial_d2 = dx * dx + dy * dy;
                    let dr = nr - cr;
                    let dg = ng - cg;
                    let db = nb - cb;
                    let color_d2 = dr * dr + dg * dg + db * db;

                    let weight = (-spatial_d2 * inv_two_sigma_space_sq
                        - color_d2 * inv_two_sigma_color_sq)
                        .exp();
                    sum_r += nr * weight;
                    sum_g += ng * weight;
                    sum_b += nb * weight;
                    sum_w += weight;
                }
            }

            if sum_w > 0.0 {
                out.put_pixel(
                    x as u32,
                    y as u32,
                    Rgba([
                        (sum_r / sum_w).round().clamp(0.0, 255.0) as u8,
                        (sum_g / sum_w).round().clamp(0.0, 255.0) as u8,
                        (sum_b / sum_w).round().clamp(0.0, 255.0) as u8,
                        ca,
                    ]),
                );
            } else {
                out.put_pixel(x as u32, y as u32, Rgba([cr as u8, cg as u8, cb as u8, ca]));
            }
        }
    }

    out
}

fn adjust_contrast_saturation(img: &mut RgbaImage, contrast: f32, saturation: f32) {
    let contrast = contrast.clamp(0.2, 3.0);
    let saturation = saturation.clamp(0.0, 3.0);

    for pixel in img.pixels_mut() {
        if pixel[3] == 0 {
            continue;
        }
        let mut r = ((pixel[0] as f32 / 255.0 - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
        let mut g = ((pixel[1] as f32 / 255.0 - 0.5) * contrast + 0.5).clamp(0.0, 1.0);
        let mut b = ((pixel[2] as f32 / 255.0 - 0.5) * contrast + 0.5).clamp(0.0, 1.0);

        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        r = (luma + (r - luma) * saturation).clamp(0.0, 1.0);
        g = (luma + (g - luma) * saturation).clamp(0.0, 1.0);
        b = (luma + (b - luma) * saturation).clamp(0.0, 1.0);

        pixel[0] = (r * 255.0).round() as u8;
        pixel[1] = (g * 255.0).round() as u8;
        pixel[2] = (b * 255.0).round() as u8;
    }
}

fn apply_sharpen(img: &RgbaImage, strength: f32) -> RgbaImage {
    let strength = strength.clamp(0.0, 2.0);
    let (w, h) = img.dimensions();
    if w < 3 || h < 3 || strength <= 0.0 {
        return img.clone();
    }

    let mut out = img.clone();
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let center = img.get_pixel(x as u32, y as u32);
            if center[3] == 0 {
                continue;
            }
            let mut sum = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nx = (x + dx).clamp(0, w as i32 - 1) as u32;
                    let ny = (y + dy).clamp(0, h as i32 - 1) as u32;
                    let p = img.get_pixel(nx, ny);
                    if p[3] == 0 {
                        continue;
                    }
                    let weight = match (dx.abs(), dy.abs()) {
                        (0, 0) => 4.0,
                        (1, 0) | (0, 1) => 2.0,
                        _ => 1.0,
                    };
                    sum[0] += p[0] as f32 * weight;
                    sum[1] += p[1] as f32 * weight;
                    sum[2] += p[2] as f32 * weight;
                    w_sum += weight;
                }
            }
            if w_sum > 0.0 {
                let mut sharpened = [0u8; 4];
                sharpened[3] = center[3];
                for c in 0..3 {
                    let blur = sum[c] / w_sum;
                    let val = center[c] as f32 + strength * (center[c] as f32 - blur);
                    sharpened[c] = val.round().clamp(0.0, 255.0) as u8;
                }
                out.put_pixel(x as u32, y as u32, Rgba(sharpened));
            }
        }
    }
    out
}

/// Computes normalized local luminance edge strength in `[0.0, 1.0]` per pixel.
fn compute_edge_map(img: &RgbaImage) -> Vec<f32> {
    let (w, h) = img.dimensions();
    let mut edges = vec![0.0f32; (w * h) as usize];
    if w < 2 || h < 2 {
        return edges;
    }

    let luma_at = |x: i32, y: i32| -> f32 {
        let p = img.get_pixel(x.clamp(0, w as i32 - 1) as u32, y.clamp(0, h as i32 - 1) as u32);
        if p[3] == 0 {
            0.0
        } else {
            (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0
        }
    };

    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let gx = luma_at(x + 1, y) - luma_at(x - 1, y);
            let gy = luma_at(x, y + 1) - luma_at(x, y - 1);
            let mag = (gx * gx + gy * gy).sqrt();
            // Clamp typical edge contrast (~0.35+) to 1.0
            edges[(y as u32 * w + x as u32) as usize] = (mag * 3.0).clamp(0.0, 1.0);
        }
    }
    edges
}

fn extract_oklab_palette(
    img: &RgbaImage,
    edge_map: &[f32],
    k_colors: usize,
    seed: u64,
    max_iterations: usize,
) -> Result<Vec<[u8; 3]>> {
    struct WeightedSample {
        lab: Oklab,
        weight: f32,
    }

    // Group pixels into fine Oklab buckets with sublinear count + salience weighting.
    // This prevents large dark/flat backgrounds from monopolizing the palette and
    // preserves distinctive accents (eyes, skin highlights, small colorful objects).
    let mut buckets: HashMap<[i16; 3], (Oklab, f32, f32, u32)> = HashMap::new();
    let (w, _) = img.dimensions();

    for (x, y, p) in img.enumerate_pixels() {
        if p[3] == 0 {
            continue;
        }
        let lab = rgb_to_oklab([p[0], p[1], p[2]]);
        let chroma = (lab.a * lab.a + lab.b * lab.b).sqrt();
        let edge = edge_map.get((y * w + x) as usize).copied().unwrap_or(0.0);
        let salience = 1.0 + 1.2 * chroma + 0.35 * edge;

        let key = [
            (lab.l * 64.0).round() as i16,
            (lab.a * 64.0).round() as i16,
            (lab.b * 64.0).round() as i16,
        ];
        let entry = buckets.entry(key).or_insert((
            Oklab {
                l: 0.0,
                a: 0.0,
                b: 0.0,
            },
            0.0,
            0.0,
            0,
        ));
        entry.0.l += lab.l;
        entry.0.a += lab.a;
        entry.0.b += lab.b;
        entry.1 += salience;
        entry.2 = entry.2.max(salience);
        entry.3 += 1;
    }

    let mut samples: Vec<WeightedSample> = buckets
        .into_values()
        .map(|(sum_lab, sum_sal, max_sal, count)| {
            let fc = count as f32;
            let avg_lab = Oklab {
                l: sum_lab.l / fc,
                a: sum_lab.a / fc,
                b: sum_lab.b / fc,
            };
            let avg_sal = sum_sal / fc;
            let weight = fc.powf(0.55) * (0.75 * avg_sal + 0.25 * max_sal);
            WeightedSample {
                lab: avg_lab,
                weight,
            }
        })
        .collect();

    if samples.is_empty() {
        return Ok(vec![[0, 0, 0]]);
    }

    // Deterministic order before seeded RNG sampling
    samples.sort_by(|a, b| {
        a.lab
            .l
            .total_cmp(&b.lab.l)
            .then_with(|| a.lab.a.total_cmp(&b.lab.a))
            .then_with(|| a.lab.b.total_cmp(&b.lab.b))
    });

    let n_samples = samples.len();
    if k_colors >= n_samples {
        let mut palette: Vec<[u8; 3]> = samples.into_iter().map(|s| oklab_to_rgb(s.lab)).collect();
        palette.sort_unstable();
        palette.dedup();
        return Ok(palette);
    }
    let k = k_colors.min(n_samples).max(1);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let init_weights: Vec<f32> = samples.iter().map(|s| s.weight.max(1e-4)).collect();
    let first_dist = WeightedIndex::new(&init_weights).map_err(|e| {
        PixelSnapperError::ProcessingError(format!("Failed to sample initial centroid: {}", e))
    })?;

    let mut centroids: Vec<Oklab> = Vec::with_capacity(k);
    centroids.push(samples[first_dist.sample(&mut rng)].lab);
    let mut distances = vec![f32::MAX; n_samples];

    for _ in 1..k {
        let last_c = *centroids.last().unwrap();
        let mut sum_weighted_dist = 0.0f32;
        for (i, s) in samples.iter().enumerate() {
            let d = s.lab.dist_sq(last_c) * s.weight;
            if d < distances[i] {
                distances[i] = d;
            }
            sum_weighted_dist += distances[i];
        }
        if sum_weighted_dist <= 0.0 || !sum_weighted_dist.is_finite() {
            centroids.push(samples[rng.gen_range(0..n_samples)].lab);
        } else {
            let dist = WeightedIndex::new(&distances).map_err(|e| {
                PixelSnapperError::ProcessingError(format!("Failed to sample centroid: {}", e))
            })?;
            centroids.push(samples[dist.sample(&mut rng)].lab);
        }
    }

    let mut prev = centroids.clone();
    for iter in 0..max_iterations {
        let mut sums = vec![[0.0f32; 3]; k];
        let mut w_sums = vec![0.0f32; k];

        for s in &samples {
            let mut min_d = f32::MAX;
            let mut best = 0;
            for (i, &c) in centroids.iter().enumerate() {
                let d = s.lab.dist_sq(c);
                if d < min_d {
                    min_d = d;
                    best = i;
                }
            }
            sums[best][0] += s.lab.l * s.weight;
            sums[best][1] += s.lab.a * s.weight;
            sums[best][2] += s.lab.b * s.weight;
            w_sums[best] += s.weight;
        }

        for i in 0..k {
            if w_sums[i] > 0.0 {
                let fw = w_sums[i];
                centroids[i] = Oklab {
                    l: sums[i][0] / fw,
                    a: sums[i][1] / fw,
                    b: sums[i][2] / fw,
                };
            }
        }

        if iter > 0 {
            let max_move = centroids
                .iter()
                .zip(prev.iter())
                .map(|(a, b)| a.dist_sq(*b))
                .fold(0.0f32, f32::max);
            if max_move < 1e-6 {
                break;
            }
        }
        prev.copy_from_slice(&centroids);
    }

    let mut palette: Vec<[u8; 3]> = centroids.into_iter().map(oklab_to_rgb).collect();
    palette.sort_unstable();
    palette.dedup();
    Ok(palette)
}

fn nearest_oklab_color(target: Oklab, palette: &[(Oklab, [u8; 3])]) -> (Oklab, [u8; 3]) {
    let mut best = palette[0];
    let mut best_d = f32::MAX;
    for &(lab, rgb) in palette {
        let d = target.dist_sq(lab);
        if d < best_d {
            best_d = d;
            best = (lab, rgb);
        }
    }
    best
}

fn estimate_palette_spread(palette: &[(Oklab, [u8; 3])]) -> f32 {
    if palette.len() <= 1 {
        return 0.0;
    }
    let mut sum_nn = 0.0f32;
    for (i, &(lab_i, _)) in palette.iter().enumerate() {
        let mut min_d = f32::MAX;
        for (j, &(lab_j, _)) in palette.iter().enumerate() {
            if i == j {
                continue;
            }
            let d = lab_i.dist_sq(lab_j).sqrt();
            if d < min_d {
                min_d = d;
            }
        }
        if min_d.is_finite() {
            sum_nn += min_d;
        }
    }
    sum_nn / palette.len() as f32
}

#[inline]
fn bayer_threshold(x: u32, y: u32, size: u32) -> f32 {
    const BAYER_2X2: [[u8; 2]; 2] = [[0, 2], [3, 1]];
    const BAYER_4X4: [[u8; 4]; 4] = [
        [0, 8, 2, 10],
        [12, 4, 14, 6],
        [3, 11, 1, 9],
        [15, 7, 13, 5],
    ];
    const BAYER_8X8: [[u8; 8]; 8] = [
        [0, 32, 8, 40, 2, 34, 10, 42],
        [48, 16, 56, 24, 50, 18, 58, 26],
        [12, 44, 4, 36, 14, 46, 6, 38],
        [60, 28, 52, 20, 62, 30, 54, 22],
        [3, 35, 11, 43, 1, 33, 9, 41],
        [51, 19, 59, 27, 49, 17, 57, 25],
        [15, 47, 7, 39, 13, 45, 5, 37],
        [63, 31, 55, 23, 61, 29, 53, 21],
    ];

    match size {
        2 => (BAYER_2X2[(y % 2) as usize][(x % 2) as usize] as f32 + 0.5) / 4.0 - 0.5,
        4 => (BAYER_4X4[(y % 4) as usize][(x % 4) as usize] as f32 + 0.5) / 16.0 - 0.5,
        _ => (BAYER_8X8[(y % 8) as usize][(x % 8) as usize] as f32 + 0.5) / 64.0 - 0.5,
    }
}

fn apply_palette_with_dither(
    img: &RgbaImage,
    edge_map: &[f32],
    palette_rgb: &[[u8; 3]],
    dither: DitherMode,
    strength: f32,
) -> RgbaImage {
    let palette_lab: Vec<(Oklab, [u8; 3])> = palette_rgb
        .iter()
        .map(|&rgb| (rgb_to_oklab(rgb), rgb))
        .collect();
    let (w, h) = img.dimensions();
    let mut out = RgbaImage::new(w, h);
    let strength = strength.clamp(0.0, 1.0);

    match dither {
        DitherMode::None | DitherMode::Auto => {
            let mut cache: HashMap<[u8; 3], [u8; 3]> = HashMap::new();
            for (x, y, pixel) in img.enumerate_pixels() {
                if pixel[3] == 0 {
                    out.put_pixel(x, y, *pixel);
                    continue;
                }
                let key = [pixel[0], pixel[1], pixel[2]];
                let mapped = *cache
                    .entry(key)
                    .or_insert_with(|| nearest_oklab_color(rgb_to_oklab(key), &palette_lab).1);
                out.put_pixel(x, y, Rgba([mapped[0], mapped[1], mapped[2], pixel[3]]));
            }
        }
        DitherMode::Bayer2 | DitherMode::Bayer4 | DitherMode::Bayer8 => {
            let matrix_size = match dither {
                DitherMode::Bayer2 => 2,
                DitherMode::Bayer4 => 4,
                _ => 8,
            };
            let spread = estimate_palette_spread(&palette_lab) * strength * 0.9;
            for (x, y, pixel) in img.enumerate_pixels() {
                if pixel[3] == 0 {
                    out.put_pixel(x, y, *pixel);
                    continue;
                }
                let edge = edge_map.get((y * w + x) as usize).copied().unwrap_or(0.0);
                // Keep sharp details (eyes, outlines) crisp while dithering smooth gradients.
                let edge_attenuation = 1.0 - 0.75 * edge;
                let mut lab = rgb_to_oklab([pixel[0], pixel[1], pixel[2]]);
                let bias = bayer_threshold(x, y, matrix_size) * spread * edge_attenuation;
                lab.l = (lab.l + bias).clamp(0.0, 1.0);
                lab.a += bias * 0.2;
                lab.b += bias * 0.2;

                let (_, mapped) = nearest_oklab_color(lab, &palette_lab);
                out.put_pixel(x, y, Rgba([mapped[0], mapped[1], mapped[2], pixel[3]]));
            }
        }
        DitherMode::FloydSteinberg => {
            let mut grid: Vec<Oklab> = img
                .pixels()
                .map(|p| rgb_to_oklab([p[0], p[1], p[2]]))
                .collect();

            for y in 0..h {
                for x in 0..w {
                    let p = img.get_pixel(x, y);
                    if p[3] == 0 {
                        out.put_pixel(x, y, *p);
                        continue;
                    }
                    let idx = (y * w + x) as usize;
                    let old_lab = grid[idx];
                    let (new_lab, mapped) = nearest_oklab_color(old_lab, &palette_lab);
                    out.put_pixel(x, y, Rgba([mapped[0], mapped[1], mapped[2], p[3]]));

                    let edge = edge_map.get(idx).copied().unwrap_or(0.0);
                    let local_strength = strength * (1.0 - 0.65 * edge);
                    let err_l = (old_lab.l - new_lab.l) * local_strength;
                    let err_a = (old_lab.a - new_lab.a) * local_strength;
                    let err_b = (old_lab.b - new_lab.b) * local_strength;

                    let diffuse = |grid: &mut [Oklab], nx: i32, ny: i32, factor: f32| {
                        if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                            let n_alpha = img.get_pixel(nx as u32, ny as u32)[3];
                            if n_alpha > 0 {
                                let n_idx = (ny as u32 * w + nx as u32) as usize;
                                grid[n_idx].l = (grid[n_idx].l + err_l * factor).clamp(0.0, 1.0);
                                grid[n_idx].a += err_a * factor;
                                grid[n_idx].b += err_b * factor;
                            }
                        }
                    };

                    let ix = x as i32;
                    let iy = y as i32;
                    diffuse(&mut grid, ix + 1, iy, 7.0 / 16.0);
                    diffuse(&mut grid, ix - 1, iy + 1, 3.0 / 16.0);
                    diffuse(&mut grid, ix, iy + 1, 5.0 / 16.0);
                    diffuse(&mut grid, ix + 1, iy + 1, 1.0 / 16.0);
                }
            }
        }
    }

    out
}

/// Removes isolated 4-connected color islands with `<= max_island_size` pixels by
/// absorbing them into their dominant adjacent opaque color.
pub fn despeckle_image(img: &RgbaImage, max_island_size: u32) -> RgbaImage {
    let max_size = max_island_size as usize;
    let (w, h) = img.dimensions();
    if max_size == 0 || w == 0 || h == 0 {
        return img.clone();
    }

    let w_usize = w as usize;
    let h_usize = h as usize;
    let mut out = img.clone();
    let mut visited = vec![false; w_usize * h_usize];
    let mut queue: Vec<(usize, usize)> = Vec::new();

    for sy in 0..h_usize {
        for sx in 0..w_usize {
            let start_idx = sy * w_usize + sx;
            if visited[start_idx] {
                continue;
            }
            let target_col = out.get_pixel(sx as u32, sy as u32).0;
            if target_col[3] == 0 {
                visited[start_idx] = true;
                continue;
            }

            queue.clear();
            queue.push((sx, sy));
            visited[start_idx] = true;
            let mut head = 0;

            while head < queue.len() {
                let (cx, cy) = queue[head];
                head += 1;

                let neighbors = [
                    cx.checked_sub(1).map(|nx| (nx, cy)),
                    (cx + 1 < w_usize).then_some((cx + 1, cy)),
                    cy.checked_sub(1).map(|ny| (cx, ny)),
                    (cy + 1 < h_usize).then_some((cx, cy + 1)),
                ];
                for (nx, ny) in neighbors.into_iter().flatten() {
                    let n_idx = ny * w_usize + nx;
                    if !visited[n_idx] && out.get_pixel(nx as u32, ny as u32).0 == target_col {
                        visited[n_idx] = true;
                        queue.push((nx, ny));
                    }
                }
            }

            if queue.len() <= max_size {
                let mut border_counts: HashMap<[u8; 4], usize> = HashMap::new();
                for &(cx, cy) in &queue {
                    let neighbors = [
                        cx.checked_sub(1).map(|nx| (nx, cy)),
                        (cx + 1 < w_usize).then_some((cx + 1, cy)),
                        cy.checked_sub(1).map(|ny| (cx, ny)),
                        (cy + 1 < h_usize).then_some((cx, cy + 1)),
                    ];
                    for (nx, ny) in neighbors.into_iter().flatten() {
                        let ncol = out.get_pixel(nx as u32, ny as u32).0;
                        if ncol != target_col && ncol[3] > 0 {
                            *border_counts.entry(ncol).or_insert(0) += 1;
                        }
                    }
                }

                let target_lab = rgb_to_oklab([target_col[0], target_col[1], target_col[2]]);
                if let Some((best_col, _)) = border_counts.into_iter().max_by(|a, b| {
                    a.1.cmp(&b.1).then_with(|| {
                        let da = target_lab.dist_sq(rgb_to_oklab([a.0[0], a.0[1], a.0[2]]));
                        let db = target_lab.dist_sq(rgb_to_oklab([b.0[0], b.0[1], b.0[2]]));
                        db.total_cmp(&da)
                    })
                }) {
                    for &(cx, cy) in &queue {
                        out.put_pixel(cx as u32, cy as u32, Rgba(best_col));
                    }
                }
            }
        }
    }

    out
}

/// Upscales a pixel-art image cleanly using nearest-neighbor interpolation.
pub fn upscale_nearest(img: &RgbaImage, scale: u32) -> RgbaImage {
    if scale <= 1 {
        return img.clone();
    }
    let (w, h) = img.dimensions();
    image::imageops::resize(img, w * scale, h * scale, FilterType::Nearest)
}

fn scale2x_epx(img: &RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return img.clone();
    }
    let mut out = RgbaImage::new(w * 2, h * 2);
    let get = |x: i32, y: i32| -> [u8; 4] {
        img.get_pixel(x.clamp(0, w as i32 - 1) as u32, y.clamp(0, h as i32 - 1) as u32)
            .0
    };

    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let e = get(x, y);
            let b = get(x, y - 1);
            let d = get(x - 1, y);
            let f = get(x + 1, y);
            let h_px = get(x, y + 1);

            let (e0, e1, e2, e3) = if b != h_px && d != f {
                (
                    if d == b { d } else { e },
                    if b == f { f } else { e },
                    if d == h_px { d } else { e },
                    if h_px == f { f } else { e },
                )
            } else {
                (e, e, e, e)
            };

            let ox = (x as u32) * 2;
            let oy = (y as u32) * 2;
            out.put_pixel(ox, oy, Rgba(e0));
            out.put_pixel(ox + 1, oy, Rgba(e1));
            out.put_pixel(ox, oy + 1, Rgba(e2));
            out.put_pixel(ox + 1, oy + 1, Rgba(e3));
        }
    }
    out
}

/// Parameters for fast native Gaussian Unsharp Mask sharpening (1x, no AI).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnsharpMaskParams {
    /// Gaussian blur radius in pixels (`0.1..=10.0`).
    pub radius: f32,
    /// Sharpening strength percentage (`0.0..=500.0`, e.g. `140.0` = `140%`).
    pub percent: f32,
    /// Minimum pixel difference (`0..=255`) before sharpening is applied.
    pub threshold: u8,
}

impl Default for UnsharpMaskParams {
    fn default() -> Self {
        Self {
            radius: 2.0,
            percent: 140.0,
            threshold: 2,
        }
    }
}

/// Applies a fast, multi-threaded separable Gaussian Unsharp Mask to `img`,
/// preserving the original alpha channel and dimensions.
pub fn unsharp_mask_rgba(img: &RgbaImage, params: UnsharpMaskParams) -> RgbaImage {
    let (w, h) = img.dimensions();
    let percent = if params.percent.is_finite() {
        params.percent.clamp(0.0, 500.0)
    } else {
        0.0
    };
    if w < 2 || h < 2 || percent <= 0.01 {
        return img.clone();
    }

    let sigma = if params.radius.is_finite() {
        params.radius.clamp(0.1, 10.0)
    } else {
        2.0
    };
    let half_k = ((sigma * 2.5).ceil() as usize).max(1);
    let k_len = half_k * 2 + 1;
    let denom = 2.0f64 * (sigma as f64) * (sigma as f64);
    let mut raw_w = Vec::with_capacity(k_len);
    let mut sum_w = 0.0f64;
    for d in -(half_k as isize)..=(half_k as isize) {
        let weight = (-((d * d) as f64) / denom).exp();
        raw_w.push(weight);
        sum_w += weight;
    }

    const KERNEL_SCALE: i32 = 1 << 14;
    let mut weights: Vec<i32> = raw_w
        .iter()
        .map(|&wt| ((wt / sum_w) * KERNEL_SCALE as f64).round() as i32)
        .collect();
    let actual_sum: i32 = weights.iter().sum();
    weights[half_k] += KERNEL_SCALE - actual_sum;

    let wu = w as usize;
    let hu = h as usize;
    let src_raw = img.as_raw();
    let src_stride = wu * 4;
    let rgb_stride = wu * 3;
    let mut h_buf = vec![0u16; hu * rgb_stride];

    let process_h_row = |y: usize, h_row: &mut [u16]| {
        let src_row = &src_raw[y * src_stride..(y + 1) * src_stride];
        for x in 0..wu {
            let mut ar = 0i32;
            let mut ag = 0i32;
            let mut ab = 0i32;
            if x >= half_k && x + half_k < wu {
                let start = (x - half_k) * 4;
                for (k, &wt) in weights.iter().enumerate() {
                    let off = start + k * 4;
                    ar += src_row[off] as i32 * wt;
                    ag += src_row[off + 1] as i32 * wt;
                    ab += src_row[off + 2] as i32 * wt;
                }
            } else {
                for (k, &wt) in weights.iter().enumerate() {
                    let sx = (x as isize + k as isize - half_k as isize).clamp(0, wu as isize - 1)
                        as usize;
                    let off = sx * 4;
                    ar += src_row[off] as i32 * wt;
                    ag += src_row[off + 1] as i32 * wt;
                    ab += src_row[off + 2] as i32 * wt;
                }
            }
            let dst_off = x * 3;
            h_row[dst_off] = ((ar + (1 << 9)) >> 10).clamp(0, 4080) as u16;
            h_row[dst_off + 1] = ((ag + (1 << 9)) >> 10).clamp(0, 4080) as u16;
            h_row[dst_off + 2] = ((ab + (1 << 9)) >> 10).clamp(0, 4080) as u16;
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    h_buf
        .par_chunks_exact_mut(rgb_stride)
        .enumerate()
        .for_each(|(y, h_row)| process_h_row(y, h_row));
    #[cfg(target_arch = "wasm32")]
    h_buf
        .chunks_exact_mut(rgb_stride)
        .enumerate()
        .for_each(|(y, h_row)| process_h_row(y, h_row));

    let factor = (percent / 100.0 * 1024.0).round() as i32;
    let thresh_16 = (params.threshold as i32) << 4;
    let mut out = RgbaImage::new(w, h);

    let process_v_row = |y: usize, dst_row: &mut [u8]| {
        let src_row = &src_raw[y * src_stride..(y + 1) * src_stride];
        let mut row_bases = [0usize; 64];
        let small_k = k_len <= row_bases.len();
        let mut heap_bases = Vec::new();
        let bases: &mut [usize] = if small_k {
            &mut row_bases[..k_len]
        } else {
            heap_bases.resize(k_len, 0);
            &mut heap_bases
        };
        for (k, base) in bases.iter_mut().enumerate() {
            let sy = (y as isize + k as isize - half_k as isize).clamp(0, hu as isize - 1) as usize;
            *base = sy * rgb_stride;
        }

        for x in 0..wu {
            let mut ar = 0i32;
            let mut ag = 0i32;
            let mut ab = 0i32;
            let h_col = x * 3;
            for (k, &wt) in weights.iter().enumerate() {
                let off = bases[k] + h_col;
                ar += h_buf[off] as i32 * wt;
                ag += h_buf[off + 1] as i32 * wt;
                ab += h_buf[off + 2] as i32 * wt;
            }
            let px_off = x * 4;
            let blurs = [
                (ar + (1 << 13)) >> 14,
                (ag + (1 << 13)) >> 14,
                (ab + (1 << 13)) >> 14,
            ];
            for c in 0..3 {
                let orig = src_row[px_off + c];
                let orig_16 = (orig as i32) << 4;
                let diff_16 = orig_16 - blurs[c];
                dst_row[px_off + c] = if diff_16.abs() >= thresh_16 {
                    let round_bias = if diff_16 >= 0 { 512 } else { -512 };
                    let delta = (diff_16 * factor + round_bias) >> 10;
                    ((orig_16 + delta + 8) >> 4).clamp(0, 255) as u8
                } else {
                    orig
                };
            }
            dst_row[px_off + 3] = src_row[px_off + 3];
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    out.as_mut()
        .par_chunks_exact_mut(src_stride)
        .enumerate()
        .for_each(|(y, dst_row)| process_v_row(y, dst_row));
    #[cfg(target_arch = "wasm32")]
    out.as_mut()
        .chunks_exact_mut(src_stride)
        .enumerate()
        .for_each(|(y, dst_row)| process_v_row(y, dst_row));

    out
}

/// Upscales pixel art with edge-directed diagonal smoothing (EPX / Scale2x passes),
/// eliminating jagged staircases while keeping exact palette colors and crisp edges.
pub fn upscale_smooth_hd(img: &RgbaImage, scale: u32) -> RgbaImage {
    if scale <= 1 {
        return img.clone();
    }
    let (orig_w, orig_h) = img.dimensions();
    let mut current = img.clone();
    let mut cur_scale = 1u32;

    // Apply up to 3 Scale2x passes (up to 8x) as long as we don't exceed target scale.
    // If target scale isn't a power of 2 (e.g. 6x), go to nearest power of 2 >= scale
    // (capped at 4x/8x) then resize cleanly.
    while cur_scale < scale && cur_scale < 8 {
        current = scale2x_epx(&current);
        cur_scale *= 2;
    }

    let target_w = orig_w * scale;
    let target_h = orig_h * scale;
    if current.width() == target_w && current.height() == target_h {
        current
    } else if target_w > current.width() {
        image::imageops::resize(&current, target_w, target_h, FilterType::Nearest)
    } else {
        image::imageops::resize(&current, target_w, target_h, FilterType::Triangle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oklab_roundtrip_preserves_colors() {
        for rgb in [[0, 0, 0], [255, 255, 255], [220, 65, 45], [32, 140, 210]] {
            let back = oklab_to_rgb(rgb_to_oklab(rgb));
            for i in 0..3 {
                assert!(
                    (back[i] as i16 - rgb[i] as i16).abs() <= 1,
                    "channel {} mismatch for {:?}: got {:?}",
                    i,
                    rgb,
                    back
                );
            }
        }
    }

    #[test]
    fn photo_pipeline_resizes_and_quantizes_gradient_photo() {
        let mut src = RgbaImage::new(240, 160);
        for y in 0..160 {
            for x in 0..240 {
                let r = ((x * 255) / 239) as u8;
                let g = ((y * 255) / 159) as u8;
                let b = (((x + y) * 127) / 398) as u8;
                src.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }

        let dyn_img = DynamicImage::ImageRgba8(src);
        let opts = PhotoOptions {
            target_size: Some(48),
            k_colors: 8,
            dither: DitherMode::Bayer4,
            ..Default::default()
        };

        let result = process_photo(&dyn_img, &opts).unwrap();
        assert_eq!(result.image.dimensions(), (48, 32));

        let mut unique_colors = std::collections::HashSet::new();
        for p in result.image.pixels() {
            unique_colors.insert(p.0);
        }
        assert!(unique_colors.len() <= 8);
        assert!(unique_colors.len() >= 2);
    }

    #[test]
    fn despeckle_absorbs_isolated_1px_speckles() {
        let mut img = RgbaImage::from_pixel(5, 5, Rgba([20, 40, 80, 255]));
        img.put_pixel(2, 2, Rgba([250, 200, 50, 255]));
        let cleaned = despeckle_image(&img, 1);
        assert_eq!(cleaned.get_pixel(2, 2).0, [20, 40, 80, 255]);
    }

    #[test]
    fn unsharp_mask_enhances_edge_and_preserves_flat_and_alpha() {
        let mut img = RgbaImage::from_pixel(16, 16, Rgba([100, 100, 100, 180]));
        for y in 0..16 {
            for x in 8..16 {
                img.put_pixel(x, y, Rgba([160, 160, 160, 220]));
            }
        }
        let sharp = unsharp_mask_rgba(
            &img,
            UnsharpMaskParams {
                radius: 1.5,
                percent: 150.0,
                threshold: 2,
            },
        );
        assert_eq!(sharp.dimensions(), (16, 16));
        assert_eq!(sharp.get_pixel(0, 0).0, [100, 100, 100, 180]);
        assert_eq!(sharp.get_pixel(15, 0).0, [160, 160, 160, 220]);
        // Edge pixels should increase contrast while preserving alpha
        assert!(sharp.get_pixel(7, 8).0[0] < 100);
        assert_eq!(sharp.get_pixel(7, 8).0[3], 180);
        assert!(sharp.get_pixel(8, 8).0[0] > 160);
        assert_eq!(sharp.get_pixel(8, 8).0[3], 220);
    }
}
