use image::RgbaImage;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[derive(Debug, Clone, PartialEq)]
pub struct RecolorGroup {
    pub src: [u8; 3],
    pub dst: [u8; 3],
    pub locked: bool,
    pub area_pct: f32,
    pub manual: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecolorParams {
    pub enabled: bool,
    pub groups: Vec<RecolorGroup>,
    pub strength: f32,
    pub lightness_follow: f32,
    pub softness: f32,
}

impl Default for RecolorParams {
    fn default() -> Self {
        Self {
            enabled: false,
            groups: Vec::new(),
            strength: 1.0,
            lightness_follow: 0.35,
            softness: 0.22,
        }
    }
}

impl RecolorParams {
    pub fn has_active_changes(&self) -> bool {
        self.enabled
            && self.strength > 0.001
            && self.groups.iter().any(|g| !g.locked && g.src != g.dst)
    }

    pub fn reset_targets(&mut self) {
        for g in &mut self.groups {
            g.dst = g.src;
        }
    }

    /// Aplica uma lista de cores (ex: combinação Sanzo Wada) nos grupos destravados.
    /// Se houver mais grupos destravados que cores, cicla com leve deslocamento de ordem.
    pub fn apply_palette_to_unlocked(&mut self, palette: &[[u8; 3]], rotation: usize) {
        if palette.is_empty() {
            return;
        }
        let mut unlocked_indices: Vec<usize> = self
            .groups
            .iter()
            .enumerate()
            .filter(|(_, g)| !g.locked)
            .map(|(i, _)| i)
            .collect();
        if unlocked_indices.is_empty() {
            return;
        }
        // Ordena os grupos destravados por croma/área para priorizar cores principais
        unlocked_indices.sort_by(|&a, &b| {
            let score_a = group_prominence(&self.groups[a]);
            let score_b = group_prominence(&self.groups[b]);
            score_b.total_cmp(&score_a)
        });

        for (slot, &grp_idx) in unlocked_indices.iter().enumerate() {
            let pal_idx = (slot + rotation) % palette.len();
            self.groups[grp_idx].dst = palette[pal_idx];
        }
        self.enabled = true;
    }

    /// Rotaciona as cores destino entre todos os grupos destravados (1 clique = nova combinação).
    pub fn rotate_unlocked_targets(&mut self) {
        let unlocked_indices: Vec<usize> = self
            .groups
            .iter()
            .enumerate()
            .filter(|(_, g)| !g.locked)
            .map(|(i, _)| i)
            .collect();
        if unlocked_indices.len() < 2 {
            return;
        }
        let first_dst = self.groups[unlocked_indices[0]].dst;
        for w in unlocked_indices.windows(2) {
            self.groups[w[0]].dst = self.groups[w[1]].dst;
        }
        if let Some(&last) = unlocked_indices.last() {
            self.groups[last].dst = first_dst;
        }
        self.enabled = true;
    }
}

fn group_prominence(g: &RecolorGroup) -> f32 {
    let [_, a, b] = rgb_to_oklab(g.src);
    let chroma = (a * a + b * b).sqrt();
    // Cores cromáticas têm prioridade sobre neutros, ponderadas pela área
    (chroma + 0.03) * (g.area_pct.max(1.0).sqrt())
}

#[inline]
fn srgb_to_linear(c: u8) -> f32 {
    let x = c as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
pub fn rgb_to_oklab(rgb: [u8; 3]) -> [f32; 3] {
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);

    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();

    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

#[inline]
pub fn oklab_to_rgb(lab: [f32; 3]) -> [u8; 3] {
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
fn oklab_dist_sq(p: [f32; 3], q: [f32; 3]) -> f32 {
    // Dá um peso um pouco maior à cromaticidade (a, b) vs luminosidade (L)
    // para que sombras e luzes da mesma cor caiam no mesmo grupo!
    let dl = (p[0] - q[0]) * 0.55;
    let da = p[1] - q[1];
    let db = p[2] - q[2];
    dl * dl + da * da + db * db
}

/// Extrai `k` grupos principais de cor em Oklab, travando automaticamente
/// neutros de fundo claro (papel/branco) para proteger o fundo da ilustração.
pub fn extract_recolor_groups(img: &RgbaImage, k: usize) -> Vec<RecolorGroup> {
    let k = k.clamp(2, 10);
    let (w, h) = img.dimensions();
    let total = (w as usize).saturating_mul(h as usize);
    if total == 0 {
        return Vec::new();
    }

    // Amostragem uniforme rápida (~25k pixels no máximo)
    let stride = ((total / 25_000).max(1) as f32).sqrt().ceil() as u32;
    let stride = stride.max(1);

    let mut samples: Vec<[f32; 3]> = Vec::with_capacity(26_000);
    for y in (0..h).step_by(stride as usize) {
        for x in (0..w).step_by(stride as usize) {
            let p = img.get_pixel(x, y);
            if p[3] < 24 {
                continue;
            }
            samples.push(rgb_to_oklab([p[0], p[1], p[2]]));
        }
    }

    if samples.is_empty() {
        return Vec::new();
    }

    // Inicialização determinística tipo K-means++ (farthest-point em Oklab)
    let mut centroids: Vec<[f32; 3]> = Vec::with_capacity(k);
    // Primeiro centroide: pixel mais representativo (mediana simples pelo índice médio ou mais cromático)
    let first = samples
        .iter()
        .copied()
        .max_by(|a, b| {
            let ca = a[1] * a[1] + a[2] * a[2];
            let cb = b[1] * b[1] + b[2] * b[2];
            ca.total_cmp(&cb)
        })
        .unwrap_or(samples[0]);
    centroids.push(first);

    let mut min_dists = vec![f32::MAX; samples.len()];
    while centroids.len() < k {
        let last = *centroids.last().unwrap();
        let mut best_idx = 0usize;
        let mut best_d = -1.0_f32;
        for (i, &s) in samples.iter().enumerate() {
            let d = oklab_dist_sq(s, last);
            if d < min_dists[i] {
                min_dists[i] = d;
            }
            if min_dists[i] > best_d {
                best_d = min_dists[i];
                best_idx = i;
            }
        }
        if best_d <= 1e-6 {
            break;
        }
        centroids.push(samples[best_idx]);
    }

    // 10 iterações de K-means em Oklab (rápido e estável)
    let mut counts = vec![0usize; centroids.len()];
    let mut sums = vec![[0.0_f32; 3]; centroids.len()];
    for _ in 0..10 {
        counts.fill(0);
        sums.fill([0.0; 3]);
        for &s in &samples {
            let mut best = 0usize;
            let mut best_d = f32::MAX;
            for (ci, &c) in centroids.iter().enumerate() {
                let d = oklab_dist_sq(s, c);
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            counts[best] += 1;
            sums[best][0] += s[0];
            sums[best][1] += s[1];
            sums[best][2] += s[2];
        }
        for ci in 0..centroids.len() {
            if counts[ci] > 0 {
                let n = counts[ci] as f32;
                centroids[ci] = [sums[ci][0] / n, sums[ci][1] / n, sums[ci][2] / n];
            }
        }
    }

    let sample_total = samples.len().max(1) as f32;
    let mut groups: Vec<RecolorGroup> = centroids
        .into_iter()
        .zip(counts.into_iter())
        .filter(|(_, cnt)| *cnt > 0)
        .map(|(lab, cnt)| {
            let rgb = oklab_to_rgb(lab);
            let chroma = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
            let area_pct = (cnt as f32 / sample_total) * 100.0;
            // Trava automaticamente fundos muito claros e quase neutros (ex: branco/papel)
            // ou traços quase pretos neutros
            let is_paper_bg = chroma < 0.032 && lab[0] > 0.86;
            let is_ink_black = chroma < 0.025 && lab[0] < 0.22;
            RecolorGroup {
                src: rgb,
                dst: rgb,
                locked: is_paper_bg || is_ink_black,
                area_pct,
                manual: false,
            }
        })
        .collect();

    // Ordena: destravados primeiro (por área decrescente), travados por último
    groups.sort_by(|a, b| {
        a.locked
            .cmp(&b.locked)
            .then_with(|| b.area_pct.total_cmp(&a.area_pct))
    });

    groups
}

/// Recolore suavemente a imagem em Oklab usando pesos RBF em torno de todos os grupos
/// (inclusive grupos travados, que servem como âncoras para proteger o fundo e áreas vizinhas).
pub fn apply_recolor_rgba(img: &RgbaImage, params: &RecolorParams) -> RgbaImage {
    if !params.has_active_changes() || params.groups.is_empty() {
        return img.clone();
    }

    let strength = params.strength.clamp(0.0, 1.0);
    let l_follow = params.lightness_follow.clamp(0.0, 1.0);
    let sigma = params.softness.clamp(0.04, 0.60);
    let inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma);

    struct GroupLab {
        src: [f32; 3],
        delta: [f32; 3],
    }

    let groups_lab: Vec<GroupLab> = params
        .groups
        .iter()
        .map(|g| {
            let src = rgb_to_oklab(g.src);
            let delta = if g.locked || g.src == g.dst {
                [0.0, 0.0, 0.0]
            } else {
                let dst = rgb_to_oklab(g.dst);
                [
                    (dst[0] - src[0]) * l_follow,
                    dst[1] - src[1],
                    dst[2] - src[2],
                ]
            };
            GroupLab { src, delta }
        })
        .collect();

    let (w, h) = img.dimensions();
    let src_raw = img.as_raw();
    let mut dst_raw = vec![0u8; src_raw.len()];

    let process_pixel = |sp: &[u8], dp: &mut [u8]| {
        let a = sp[3];
        if a == 0 {
            dp.copy_from_slice(sp);
            return;
        }
        let lab = rgb_to_oklab([sp[0], sp[1], sp[2]]);

        let mut w_sum = 0.0_f32;
        let mut dl = 0.0_f32;
        let mut da = 0.0_f32;
        let mut db = 0.0_f32;

        for g in &groups_lab {
            let dist_sq = oklab_dist_sq(lab, g.src);
            let weight = (-dist_sq * inv_two_sigma_sq).exp();
            w_sum += weight;
            dl += weight * g.delta[0];
            da += weight * g.delta[1];
            db += weight * g.delta[2];
        }

        if w_sum > 1e-7 {
            let inv = strength / w_sum;
            let out_lab = [
                (lab[0] + dl * inv).clamp(0.0, 1.0),
                lab[1] + da * inv,
                lab[2] + db * inv,
            ];
            let out_rgb = oklab_to_rgb(out_lab);
            dp[0] = out_rgb[0];
            dp[1] = out_rgb[1];
            dp[2] = out_rgb[2];
            dp[3] = a;
        } else {
            dp.copy_from_slice(sp);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        dst_raw
            .par_chunks_exact_mut(4)
            .zip(src_raw.par_chunks_exact(4))
            .for_each(|(dp, sp)| process_pixel(sp, dp));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (dp, sp) in dst_raw.chunks_exact_mut(4).zip(src_raw.chunks_exact(4)) {
            process_pixel(sp, dp);
        }
    }

    RgbaImage::from_raw(w, h, dst_raw).unwrap_or_else(|| img.clone())
}
