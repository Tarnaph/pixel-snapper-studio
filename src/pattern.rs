use image::{imageops, DynamicImage, Rgba, RgbaImage};
use std::f32::consts::PI;

/// Seamless repeat axes supported by the Pattern Builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PatternAxis {
    #[default]
    Off,
    Horizontal,
    Vertical,
    Both,
}

impl PatternAxis {
    pub fn has_x(self) -> bool {
        matches!(self, Self::Horizontal | Self::Both)
    }

    pub fn has_y(self) -> bool {
        matches!(self, Self::Vertical | Self::Both)
    }
}

/// 100% offline seamless tile synthesis and inspection methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PatternMethod {
    /// Min-cut dynamic programming quilting along wrapped overlaps (sharp textures, no straight smear).
    #[default]
    SmartQuilt,
    /// Raised-cosine cross-fade right across the wrapped seam (keeps exact WxH dimensions).
    CrossBlend,
    /// Symmetrical reflection tiling (zero mathematical seam).
    Mirror,
    /// Horizontal staggered brick layout (W x 2H, 50% X offset on alternating rows).
    BrickH,
    /// Vertical staggered half-drop layout (2W x H, 50% Y offset on alternating columns).
    HalfDropV,
    /// Circular quadrant wrap only (inspect or tile images that already wrap cleanly).
    OffsetOnly,
}

/// Parameters controlling circular quadrant wrapping, lighting balance, and offline seam synthesis.
#[derive(Debug, Clone, PartialEq)]
pub struct PatternParams {
    pub axis: PatternAxis,
    pub method: PatternMethod,
    /// Circular offset on X in percent (0..=100; 50 swaps left and right halves).
    pub offset_x_pct: f32,
    /// Circular offset on Y in percent (0..=100; 50 swaps top and bottom halves).
    pub offset_y_pct: f32,
    /// Width ratio (0.0..=0.45) for seam blend or SmartQuilt overlap region.
    pub seam_blend: f32,
    /// Flat-field illumination equalization strength (0.0..=1.0) to remove brightness banding.
    pub light_equalize: f32,
}

impl Default for PatternParams {
    fn default() -> Self {
        Self {
            axis: PatternAxis::Off,
            method: PatternMethod::SmartQuilt,
            offset_x_pct: 0.0,
            offset_y_pct: 0.0,
            seam_blend: 0.18,
            light_equalize: 0.35,
        }
    }
}

/// Returns predicted output dimensions `(w, h)` for a given cropped input size `(pw, ph)`.
pub fn estimate_pattern_dims(pw: u32, ph: u32, params: &PatternParams) -> (u32, u32) {
    if pw == 0 || ph == 0 || params.axis == PatternAxis::Off {
        return (pw, ph);
    }
    match params.method {
        PatternMethod::OffsetOnly | PatternMethod::CrossBlend => (pw, ph),
        PatternMethod::Mirror => (
            if params.axis.has_x() { pw.saturating_mul(2) } else { pw },
            if params.axis.has_y() { ph.saturating_mul(2) } else { ph },
        ),
        PatternMethod::BrickH => (pw, ph.saturating_mul(2)),
        PatternMethod::HalfDropV => (pw.saturating_mul(2), ph),
        PatternMethod::SmartQuilt => {
            let ratio = params.seam_blend.clamp(0.04, 0.38);
            let ow = if params.axis.has_x() {
                let m = ((ratio * pw as f32).round() as u32).clamp(2, (pw / 3).max(2));
                if pw >= 8 && m < pw { pw - m } else { pw }
            } else {
                pw
            };
            let oh = if params.axis.has_y() {
                let m = ((ratio * ph as f32).round() as u32).clamp(2, (ph / 3).max(2));
                if ph >= 8 && m < ph { ph - m } else { ph }
            } else {
                ph
            };
            (ow, oh)
        }
    }
}

/// Applies the selected offline Pattern pipeline (`light_equalize`, seam synthesis, circular offset).
pub fn apply_pattern_rgba(src: &RgbaImage, params: &PatternParams) -> RgbaImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    if w == 0 || h == 0 || params.axis == PatternAxis::Off {
        return src.clone();
    }

    let mut work = if params.light_equalize > 0.01 && params.method != PatternMethod::OffsetOnly {
        equalize_lighting_rgba(src, params.light_equalize.clamp(0.0, 1.0))
    } else {
        src.clone()
    };

    let dx_for = |cw: usize| -> usize {
        if params.axis.has_x() && cw > 0 {
            ((params.offset_x_pct.rem_euclid(100.0) / 100.0) * cw as f32).round() as usize % cw
        } else {
            0
        }
    };
    let dy_for = |ch: usize| -> usize {
        if params.axis.has_y() && ch > 0 {
            ((params.offset_y_pct.rem_euclid(100.0) / 100.0) * ch as f32).round() as usize % ch
        } else {
            0
        }
    };

    match params.method {
        PatternMethod::OffsetOnly => {
            let dx = dx_for(work.width() as usize);
            let dy = dy_for(work.height() as usize);
            shift_rgba(&work, dx, dy)
        }
        PatternMethod::CrossBlend => {
            let cw = work.width() as usize;
            let ch = work.height() as usize;
            let dx = dx_for(cw);
            let dy = dy_for(ch);
            work = shift_rgba(&work, dx, dy);
            let blend = params.seam_blend.clamp(0.0, 0.45);
            if blend > 0.001 {
                if params.axis.has_x() {
                    let margin = ((blend * cw as f32 * 0.5).round() as usize).min(cw / 2);
                    if margin >= 1 {
                        work = heal_seam_horizontal(&work, dx, margin);
                    }
                }
                if params.axis.has_y() {
                    let margin = ((blend * ch as f32 * 0.5).round() as usize).min(ch / 2);
                    if margin >= 1 {
                        work = heal_seam_vertical(&work, dy, margin);
                    }
                }
            }
            work
        }
        PatternMethod::SmartQuilt => {
            let ratio = params.seam_blend.clamp(0.04, 0.38);
            if params.axis.has_x() {
                let cw = work.width() as usize;
                let m = ((ratio * cw as f32).round() as usize).clamp(2, (cw / 3).max(2));
                if cw >= 8 && m < cw {
                    work = quilt_seam_horizontal(&work, m);
                }
            }
            if params.axis.has_y() {
                let ch = work.height() as usize;
                let m = ((ratio * ch as f32).round() as usize).clamp(2, (ch / 3).max(2));
                if ch >= 8 && m < ch {
                    work = quilt_seam_vertical(&work, m);
                }
            }
            let dx = dx_for(work.width() as usize);
            let dy = dy_for(work.height() as usize);
            shift_rgba(&work, dx, dy)
        }
        PatternMethod::Mirror => {
            let dx = dx_for(work.width() as usize);
            let dy = dy_for(work.height() as usize);
            let shifted = shift_rgba(&work, dx, dy);
            mirror_tile_rgba(&shifted, params.axis)
        }
        PatternMethod::BrickH => {
            let dx = dx_for(work.width() as usize);
            let dy = dy_for(work.height() as usize);
            let mut base = shift_rgba(&work, dx, dy);
            let blend = params.seam_blend.clamp(0.0, 0.40);
            if blend > 0.001 {
                let margin = ((blend * base.width() as f32 * 0.25).round() as usize)
                    .min(base.width() as usize / 2);
                if margin >= 1 {
                    base = heal_seam_horizontal(&base, 0, margin);
                }
                let v_margin = ((blend * base.height() as f32 * 0.25).round() as usize)
                    .min(base.height() as usize / 2);
                if v_margin >= 1 {
                    base = heal_seam_vertical(&base, 0, v_margin);
                }
            }
            let bw = base.width() as usize;
            let bh = base.height() as usize;
            let row2 = shift_rgba(&base, bw / 2, 0);
            let mut out = RgbaImage::new(bw as u32, (bh * 2) as u32);
            imageops::replace(&mut out, &base, 0, 0);
            imageops::replace(&mut out, &row2, 0, bh as i64);
            out
        }
        PatternMethod::HalfDropV => {
            let dx = dx_for(work.width() as usize);
            let dy = dy_for(work.height() as usize);
            let mut base = shift_rgba(&work, dx, dy);
            let blend = params.seam_blend.clamp(0.0, 0.40);
            if blend > 0.001 {
                let margin = ((blend * base.width() as f32 * 0.25).round() as usize)
                    .min(base.width() as usize / 2);
                if margin >= 1 {
                    base = heal_seam_horizontal(&base, 0, margin);
                }
                let v_margin = ((blend * base.height() as f32 * 0.25).round() as usize)
                    .min(base.height() as usize / 2);
                if v_margin >= 1 {
                    base = heal_seam_vertical(&base, 0, v_margin);
                }
            }
            let bw = base.width() as usize;
            let bh = base.height() as usize;
            let col2 = shift_rgba(&base, 0, bh / 2);
            let mut out = RgbaImage::new((bw * 2) as u32, bh as u32);
            imageops::replace(&mut out, &base, 0, 0);
            imageops::replace(&mut out, &col2, bw as i64, 0);
            out
        }
    }
}

/// Applies `apply_pattern_rgba` to a `DynamicImage`.
pub fn apply_pattern(src: &DynamicImage, params: &PatternParams) -> DynamicImage {
    if params.axis == PatternAxis::Off {
        return src.clone();
    }
    DynamicImage::ImageRgba8(apply_pattern_rgba(&src.to_rgba8(), params))
}

/// Repeats `src` into a `cols x rows` seamless mosaic preview or export grid.
pub fn tile_rgba(src: &RgbaImage, cols: u32, rows: u32) -> RgbaImage {
    let cols = cols.max(1);
    let rows = rows.max(1);
    if cols == 1 && rows == 1 {
        return src.clone();
    }
    let w = src.width();
    let h = src.height();
    let mut out = RgbaImage::new(w.saturating_mul(cols), h.saturating_mul(rows));
    for r in 0..rows {
        for c in 0..cols {
            imageops::replace(&mut out, src, (c * w) as i64, (r * h) as i64);
        }
    }
    out
}

fn shift_rgba(src: &RgbaImage, dx: usize, dy: usize) -> RgbaImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    if w == 0 || h == 0 {
        return src.clone();
    }
    let dx = dx % w;
    let dy = dy % h;
    if dx == 0 && dy == 0 {
        return src.clone();
    }
    let src_raw = src.as_raw();
    let mut dst_raw = vec![0u8; src_raw.len()];
    for sy in 0..h {
        let ty = (sy + dy) % h;
        let src_row = sy * w * 4;
        let dst_row = ty * w * 4;
        if dx == 0 {
            dst_raw[dst_row..dst_row + w * 4]
                .copy_from_slice(&src_raw[src_row..src_row + w * 4]);
        } else {
            let split = w - dx;
            dst_raw[dst_row + dx * 4..dst_row + w * 4]
                .copy_from_slice(&src_raw[src_row..src_row + split * 4]);
            dst_raw[dst_row..dst_row + dx * 4]
                .copy_from_slice(&src_raw[src_row + split * 4..src_row + w * 4]);
        }
    }
    RgbaImage::from_raw(w as u32, h as u32, dst_raw).unwrap_or_else(|| src.clone())
}

/// Removes low-frequency uneven illumination / color gradients across the tile using a separable box blur.
fn equalize_lighting_rgba(src: &RgbaImage, strength: f32) -> RgbaImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    if w < 4 || h < 4 || strength <= 0.001 {
        return src.clone();
    }
    let radius = (w.min(h) / 5).max(4);
    let raw = src.as_raw();
    let n = w * h;

    // Separable clamped box blur on RGB channels
    let mut horiz = vec![0.0f32; n * 3];
    for y in 0..h {
        let row = y * w;
        let mut pref_r = vec![0.0f32; w + 1];
        let mut pref_g = vec![0.0f32; w + 1];
        let mut pref_b = vec![0.0f32; w + 1];
        for x in 0..w {
            let p = (row + x) * 4;
            pref_r[x + 1] = pref_r[x] + raw[p] as f32;
            pref_g[x + 1] = pref_g[x] + raw[p + 1] as f32;
            pref_b[x + 1] = pref_b[x] + raw[p + 2] as f32;
        }
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            let inv = 1.0 / (x1 - x0) as f32;
            let o = (row + x) * 3;
            horiz[o] = (pref_r[x1] - pref_r[x0]) * inv;
            horiz[o + 1] = (pref_g[x1] - pref_g[x0]) * inv;
            horiz[o + 2] = (pref_b[x1] - pref_b[x0]) * inv;
        }
    }

    let mut blur = vec![0.0f32; n * 3];
    let mut sum_mean = [0.0f64; 3];
    for x in 0..w {
        let mut pref_r = vec![0.0f32; h + 1];
        let mut pref_g = vec![0.0f32; h + 1];
        let mut pref_b = vec![0.0f32; h + 1];
        for y in 0..h {
            let o = (y * w + x) * 3;
            pref_r[y + 1] = pref_r[y] + horiz[o];
            pref_g[y + 1] = pref_g[y] + horiz[o + 1];
            pref_b[y + 1] = pref_b[y] + horiz[o + 2];
        }
        for y in 0..h {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius + 1).min(h);
            let inv = 1.0 / (y1 - y0) as f32;
            let o = (y * w + x) * 3;
            let br = (pref_r[y1] - pref_r[y0]) * inv;
            let bg = (pref_g[y1] - pref_g[y0]) * inv;
            let bb = (pref_b[y1] - pref_b[y0]) * inv;
            blur[o] = br;
            blur[o + 1] = bg;
            blur[o + 2] = bb;
            sum_mean[0] += br as f64;
            sum_mean[1] += bg as f64;
            sum_mean[2] += bb as f64;
        }
    }

    let mean = [
        (sum_mean[0] / n as f64) as f32,
        (sum_mean[1] / n as f64) as f32,
        (sum_mean[2] / n as f64) as f32,
    ];

    let mut out = vec![0u8; raw.len()];
    for i in 0..n {
        let p4 = i * 4;
        let p3 = i * 3;
        out[p4] = (raw[p4] as f32 + strength * (mean[0] - blur[p3])).round().clamp(0.0, 255.0) as u8;
        out[p4 + 1] =
            (raw[p4 + 1] as f32 + strength * (mean[1] - blur[p3 + 1])).round().clamp(0.0, 255.0) as u8;
        out[p4 + 2] =
            (raw[p4 + 2] as f32 + strength * (mean[2] - blur[p3 + 2])).round().clamp(0.0, 255.0) as u8;
        out[p4 + 3] = raw[p4 + 3];
    }

    RgbaImage::from_raw(w as u32, h as u32, out).unwrap_or_else(|| src.clone())
}

#[inline]
fn rgb_sq_err(a: Rgba<u8>, b: Rgba<u8>) -> u64 {
    let dr = a[0] as i64 - b[0] as i64;
    let dg = a[1] as i64 - b[1] as i64;
    let db = a[2] as i64 - b[2] as i64;
    let da = a[3] as i64 - b[3] as i64;
    (dr * dr + dg * dg + db * db + da * da) as u64
}

/// Stitches the horizontal wrap seam via Efros-Freeman min-cut DP over an `m`-column overlap.
fn quilt_seam_horizontal(src: &RgbaImage, overlap: usize) -> RgbaImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let m = overlap.clamp(2, w / 3);
    let cx = w / 2;
    let rotated = shift_rgba(src, cx, 0);
    let w_out = w - m;

    // DP error array over overlap columns t in 0..m and rows y in 0..h
    let mut dp = vec![0u64; h * m];
    for y in 0..h {
        let prev_base = if y > 0 { (y - 1) * m } else { 0 };
        let cur_base = y * m;
        for t in 0..m {
            let a = *rotated.get_pixel((cx - m + t) as u32, y as u32);
            let b = *rotated.get_pixel((cx + t) as u32, y as u32);
            let err = rgb_sq_err(a, b);
            if y == 0 {
                dp[cur_base + t] = err;
            } else {
                let mut best = dp[prev_base + t];
                if t > 0 {
                    best = best.min(dp[prev_base + t - 1]);
                }
                if t + 1 < m {
                    best = best.min(dp[prev_base + t + 1]);
                }
                dp[cur_base + t] = err.saturating_add(best);
            }
        }
    }

    // Backtrack minimum-error cut column per row
    let mut cut = vec![0usize; h];
    let mut best_t = 0usize;
    let last_base = (h - 1) * m;
    for t in 1..m {
        if dp[last_base + t] < dp[last_base + best_t] {
            best_t = t;
        }
    }
    cut[h - 1] = best_t;
    for y in (0..h - 1).rev() {
        let cur_base = y * m;
        let next_t = cut[y + 1];
        let mut chosen = next_t;
        if next_t > 0 && dp[cur_base + next_t - 1] < dp[cur_base + chosen] {
            chosen = next_t - 1;
        }
        if next_t + 1 < m && dp[cur_base + next_t + 1] < dp[cur_base + chosen] {
            chosen = next_t + 1;
        }
        cut[y] = chosen;
    }

    let mut out_rot = RgbaImage::new(w_out as u32, h as u32);
    for y in 0..h {
        let yu = y as u32;
        for x in 0..(cx - m) {
            out_rot.put_pixel(x as u32, yu, *rotated.get_pixel(x as u32, yu));
        }
        let c = cut[y] as f32;
        for t in 0..m {
            let a = *rotated.get_pixel((cx - m + t) as u32, yu);
            let b = *rotated.get_pixel((cx + t) as u32, yu);
            let alpha = ((t as f32 - c + 1.5) / 3.0).clamp(0.0, 1.0);
            out_rot.put_pixel((cx - m + t) as u32, yu, lerp_rgba(a, b, alpha));
        }
        for x in (cx + m)..w {
            out_rot.put_pixel((x - m) as u32, yu, *rotated.get_pixel(x as u32, yu));
        }
    }

    // Shift back so the center of the input stays centered and the stitched join forms the seamless outer border
    shift_rgba(&out_rot, w_out / 2, 0)
}

/// Stitches the vertical wrap seam via Efros-Freeman min-cut DP over an `m`-row overlap.
fn quilt_seam_vertical(src: &RgbaImage, overlap: usize) -> RgbaImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let m = overlap.clamp(2, h / 3);
    let cy = h / 2;
    let rotated = shift_rgba(src, 0, cy);
    let h_out = h - m;

    // DP left-to-right across x in 0..w, t in 0..m
    let mut dp = vec![0u64; w * m];
    for x in 0..w {
        let prev_base = if x > 0 { (x - 1) * m } else { 0 };
        let cur_base = x * m;
        for t in 0..m {
            let a = *rotated.get_pixel(x as u32, (cy - m + t) as u32);
            let b = *rotated.get_pixel(x as u32, (cy + t) as u32);
            let err = rgb_sq_err(a, b);
            if x == 0 {
                dp[cur_base + t] = err;
            } else {
                let mut best = dp[prev_base + t];
                if t > 0 {
                    best = best.min(dp[prev_base + t - 1]);
                }
                if t + 1 < m {
                    best = best.min(dp[prev_base + t + 1]);
                }
                dp[cur_base + t] = err.saturating_add(best);
            }
        }
    }

    let mut cut = vec![0usize; w];
    let mut best_t = 0usize;
    let last_base = (w - 1) * m;
    for t in 1..m {
        if dp[last_base + t] < dp[last_base + best_t] {
            best_t = t;
        }
    }
    cut[w - 1] = best_t;
    for x in (0..w - 1).rev() {
        let cur_base = x * m;
        let next_t = cut[x + 1];
        let mut chosen = next_t;
        if next_t > 0 && dp[cur_base + next_t - 1] < dp[cur_base + chosen] {
            chosen = next_t - 1;
        }
        if next_t + 1 < m && dp[cur_base + next_t + 1] < dp[cur_base + chosen] {
            chosen = next_t + 1;
        }
        cut[x] = chosen;
    }

    let mut out_rot = RgbaImage::new(w as u32, h_out as u32);
    for x in 0..w {
        let xu = x as u32;
        for y in 0..(cy - m) {
            out_rot.put_pixel(xu, y as u32, *rotated.get_pixel(xu, y as u32));
        }
        let c = cut[x] as f32;
        for t in 0..m {
            let a = *rotated.get_pixel(xu, (cy - m + t) as u32);
            let b = *rotated.get_pixel(xu, (cy + t) as u32);
            let alpha = ((t as f32 - c + 1.5) / 3.0).clamp(0.0, 1.0);
            out_rot.put_pixel(xu, (cy - m + t) as u32, lerp_rgba(a, b, alpha));
        }
        for y in (cy + m)..h {
            out_rot.put_pixel(xu, (y - m) as u32, *rotated.get_pixel(xu, y as u32));
        }
    }

    shift_rgba(&out_rot, 0, h_out / 2)
}

fn heal_seam_horizontal(img: &RgbaImage, seam_x: usize, margin: usize) -> RgbaImage {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let mut out = img.clone();
    for y in 0..h as u32 {
        for t in 0..margin {
            let xr = ((seam_x + t) % w) as u32;
            let xl = ((seam_x + w - 1 - t) % w) as u32;
            let alpha = seam_alpha(t, margin);
            let pl = *img.get_pixel(xl, y);
            let pr = *img.get_pixel(xr, y);
            out.put_pixel(xl, y, lerp_rgba(pl, pr, alpha));
            out.put_pixel(xr, y, lerp_rgba(pr, pl, alpha));
        }
    }
    out
}

fn heal_seam_vertical(img: &RgbaImage, seam_y: usize, margin: usize) -> RgbaImage {
    let w = img.width();
    let h = img.height() as usize;
    let mut out = img.clone();
    for t in 0..margin {
        let yb = ((seam_y + t) % h) as u32;
        let yt = ((seam_y + h - 1 - t) % h) as u32;
        let alpha = seam_alpha(t, margin);
        for x in 0..w {
            let pt = *img.get_pixel(x, yt);
            let pb = *img.get_pixel(x, yb);
            out.put_pixel(x, yt, lerp_rgba(pt, pb, alpha));
            out.put_pixel(x, yb, lerp_rgba(pb, pt, alpha));
        }
    }
    out
}

#[inline]
fn seam_alpha(dist_idx: usize, margin: usize) -> f32 {
    let u = (dist_idx as f32) / (margin.max(1) as f32);
    0.5 * 0.5 * (1.0 + (PI * u).cos())
}

#[inline]
fn lerp_rgba(a: Rgba<u8>, b: Rgba<u8>, t: f32) -> Rgba<u8> {
    let inv = 1.0 - t;
    Rgba([
        (a[0] as f32 * inv + b[0] as f32 * t).round().clamp(0.0, 255.0) as u8,
        (a[1] as f32 * inv + b[1] as f32 * t).round().clamp(0.0, 255.0) as u8,
        (a[2] as f32 * inv + b[2] as f32 * t).round().clamp(0.0, 255.0) as u8,
        (a[3] as f32 * inv + b[3] as f32 * t).round().clamp(0.0, 255.0) as u8,
    ])
}

fn mirror_tile_rgba(img: &RgbaImage, axis: PatternAxis) -> RgbaImage {
    let w = img.width();
    let h = img.height();
    match axis {
        PatternAxis::Off => img.clone(),
        PatternAxis::Horizontal => {
            let flipped = imageops::flip_horizontal(img);
            let mut out = RgbaImage::new(w.saturating_mul(2), h);
            imageops::replace(&mut out, img, 0, 0);
            imageops::replace(&mut out, &flipped, w as i64, 0);
            out
        }
        PatternAxis::Vertical => {
            let flipped = imageops::flip_vertical(img);
            let mut out = RgbaImage::new(w, h.saturating_mul(2));
            imageops::replace(&mut out, img, 0, 0);
            imageops::replace(&mut out, &flipped, 0, h as i64);
            out
        }
        PatternAxis::Both => {
            let fh = imageops::flip_horizontal(img);
            let fv = imageops::flip_vertical(img);
            let fhv = imageops::flip_vertical(&fh);
            let mut out = RgbaImage::new(w.saturating_mul(2), h.saturating_mul(2));
            imageops::replace(&mut out, img, 0, 0);
            imageops::replace(&mut out, &fh, w as i64, 0);
            imageops::replace(&mut out, &fv, 0, h as i64);
            imageops::replace(&mut out, &fhv, w as i64, h as i64);
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offset_50_swaps_quadrants_diagonally() {
        let mut img = RgbaImage::new(4, 4);
        for y in 0..4u32 {
            for x in 0..4u32 {
                let q = match (x < 2, y < 2) {
                    (true, true) => 10,
                    (false, true) => 20,
                    (true, false) => 30,
                    (false, false) => 40,
                };
                img.put_pixel(x, y, Rgba([q, q, q, 255]));
            }
        }
        let params = PatternParams {
            axis: PatternAxis::Both,
            method: PatternMethod::OffsetOnly,
            offset_x_pct: 50.0,
            offset_y_pct: 50.0,
            seam_blend: 0.0,
            light_equalize: 0.0,
        };
        let out = apply_pattern_rgba(&img, &params);
        assert_eq!(out.get_pixel(0, 0)[0], 40);
        assert_eq!(out.get_pixel(3, 0)[0], 30);
        assert_eq!(out.get_pixel(0, 3)[0], 20);
        assert_eq!(out.get_pixel(3, 3)[0], 10);
    }

    #[test]
    fn seam_blend_eliminates_jump_at_quadrant_cross_while_preserving_far_pixels() {
        let mut img = RgbaImage::new(16, 4);
        for y in 0..4 {
            for x in 0..16 {
                let v = if x < 8 { 20 } else { 220 };
                img.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        let params = PatternParams {
            axis: PatternAxis::Horizontal,
            method: PatternMethod::CrossBlend,
            offset_x_pct: 50.0,
            offset_y_pct: 0.0,
            seam_blend: 0.25,
            light_equalize: 0.0,
        };
        let out = apply_pattern_rgba(&img, &params);
        let left_edge = out.get_pixel(7, 0)[0] as i32;
        let right_edge = out.get_pixel(8, 0)[0] as i32;
        assert!((left_edge - right_edge).abs() <= 4);
        assert_eq!(out.get_pixel(0, 0)[0], 220);
        assert_eq!(out.get_pixel(15, 0)[0], 20);
    }

    #[test]
    fn smart_quilt_finds_exact_matching_cut_without_blurring_matching_overlap() {
        // Construct a 20x6 image whose outer 4px edges repeat identically: col[16..20] == col[0..4]
        let mut img = RgbaImage::new(20, 6);
        for y in 0..6 {
            for x in 0..20 {
                let val = if x < 4 {
                    30 + (x as u8) * 10
                } else if x >= 16 {
                    30 + ((x - 16) as u8) * 10
                } else {
                    180
                };
                img.put_pixel(x, y, Rgba([val, val, val, 255]));
            }
        }
        let params = PatternParams {
            axis: PatternAxis::Horizontal,
            method: PatternMethod::SmartQuilt,
            offset_x_pct: 0.0,
            offset_y_pct: 0.0,
            seam_blend: 0.20, // m = 4 -> overlaps col[16..20] against col[0..4] -> output width 16
            light_equalize: 0.0,
        };
        let out = apply_pattern_rgba(&img, &params);
        assert_eq!(out.dimensions(), (16, 6));
        assert_eq!(estimate_pattern_dims(20, 6, &params), (16, 6));
        // Wrap boundary col 15 -> col 0 must transition seamlessly without a jump
        let wrap_diff = (out.get_pixel(15, 2)[0] as i32 - out.get_pixel(0, 2)[0] as i32).abs();
        assert!(wrap_diff <= 15, "wrap_diff={}", wrap_diff);
    }

    #[test]
    fn brick_h_and_mirror_both_produce_expected_tiles() {
        let mut img = RgbaImage::new(4, 3);
        for y in 0..3u32 {
            for x in 0..4u32 {
                img.put_pixel(x, y, Rgba([(x * 50 + y * 20) as u8, 100, 150, 255]));
            }
        }
        let mirror_params = PatternParams {
            axis: PatternAxis::Both,
            method: PatternMethod::Mirror,
            offset_x_pct: 0.0,
            offset_y_pct: 0.0,
            seam_blend: 0.0,
            light_equalize: 0.0,
        };
        let out_m = apply_pattern_rgba(&img, &mirror_params);
        assert_eq!(out_m.dimensions(), (8, 6));
        for y in 0..6 {
            assert_eq!(out_m.get_pixel(0, y), out_m.get_pixel(7, y));
        }

        let brick_params = PatternParams {
            axis: PatternAxis::Both,
            method: PatternMethod::BrickH,
            offset_x_pct: 0.0,
            offset_y_pct: 0.0,
            seam_blend: 0.0,
            light_equalize: 0.0,
        };
        let out_b = apply_pattern_rgba(&img, &brick_params);
        assert_eq!(out_b.dimensions(), (4, 6));
        // Row y=3 should be row y=0 shifted horizontally by 2
        assert_eq!(out_b.get_pixel(2, 3), img.get_pixel(0, 0));
    }

    #[test]
    fn tile_rgba_repeats_dimensions_and_corners() {
        let mut img = RgbaImage::new(2, 2);
        img.put_pixel(0, 0, Rgba([11, 22, 33, 255]));
        img.put_pixel(1, 1, Rgba([44, 55, 66, 255]));
        let tiled = tile_rgba(&img, 3, 2);
        assert_eq!(tiled.dimensions(), (6, 4));
        assert_eq!(tiled.get_pixel(4, 2), &Rgba([11, 22, 33, 255]));
        assert_eq!(tiled.get_pixel(5, 3), &Rgba([44, 55, 66, 255]));
    }
}
