use image::{Rgba, RgbaImage};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use crate::{PixelSnapperError, Result};

/// Geometry style for SVG vector output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SvgStyle {
    /// Exact orthogonal pixel squares (`M/H/V/Z`).
    #[default]
    Orthogonal,
    /// Shared-boundary smoothed diagonals & quadratic Bézier curves (crack-free HD print style).
    SmoothCurves,
}

/// Options controlling SVG vector generation from a pixel-art grid.
#[derive(Debug, Clone, Copy)]
pub struct SvgOptions {
    /// Display scale multiplier applied to the SVG `width` and `height` attributes.
    /// The internal `viewBox` remains in native pixel-grid units (`0 0 W H`).
    pub scale: u32,
    /// Adds `shape-rendering="crispEdges"` on the root `<svg>` element when using
    /// orthogonal squares. Automatically omitted for `SmoothCurves`.
    pub crisp_edges: bool,
    /// Vector contour style (`Orthogonal` squares vs `SmoothCurves`).
    pub style: SvgStyle,
    /// Number of Laplacian smoothing passes on shared boundary chains (`0..=4`, default `1`).
    pub smooth_passes: u32,
    /// Ramer-Douglas-Peucker node simplification tolerance in pixel-grid units (`0.0` = disabled).
    pub simplify_tolerance: f64,
}

impl Default for SvgOptions {
    fn default() -> Self {
        Self {
            scale: 1,
            crisp_edges: true,
            style: SvgStyle::Orthogonal,
            smooth_passes: 1,
            simplify_tolerance: 0.0,
        }
    }
}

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
    fn delta(self) -> (isize, isize) {
        match self {
            Self::East => (1, 0),
            Self::South => (0, 1),
            Self::West => (-1, 0),
            Self::North => (0, -1),
        }
    }

    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::East,
            1 => Self::South,
            2 => Self::West,
            _ => Self::North,
        }
    }
}

/// Converts a pixel-art `RgbaImage` into an optimized vector SVG where adjacent pixels
/// of the same color are merged into continuous, gap-free `<path>` contours.
pub fn image_to_svg(img: &RgbaImage, options: SvgOptions) -> String {
    match options.style {
        SvgStyle::Orthogonal => image_to_orthogonal_svg(img, options),
        SvgStyle::SmoothCurves => image_to_smooth_svg(img, options),
    }
}

fn image_to_orthogonal_svg(img: &RgbaImage, options: SvgOptions) -> String {
    let (w, h) = img.dimensions();
    let scale = options.scale.max(1);
    let out_w = w.saturating_mul(scale);
    let out_h = h.saturating_mul(scale);

    // Group pixel coordinates by exact RGBA color in deterministic order.
    let mut color_pixels: BTreeMap<[u8; 4], Vec<(usize, usize)>> = BTreeMap::new();
    for (x, y, pixel) in img.enumerate_pixels() {
        if pixel[3] == 0 {
            continue;
        }
        color_pixels
            .entry(pixel.0)
            .or_default()
            .push((x as usize, y as usize));
    }

    let mut svg = String::with_capacity(4096);
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" width="{}" height="{}"{}>"#,
        w,
        h,
        out_w,
        out_h,
        if options.crisp_edges {
            r#" shape-rendering="crispEdges""#
        } else {
            ""
        }
    );

    let w_usize = w as usize;
    let h_usize = h as usize;
    let mut mask_grid = vec![false; w_usize * h_usize];
    let mut out_edges = vec![0u8; (w_usize + 1) * (h_usize + 1)];

    for (rgba, coords) in color_pixels {
        for &(x, y) in &coords {
            mask_grid[y * w_usize + x] = true;
        }

        let path_data = trace_color_contours(&mask_grid, &mut out_edges, w_usize, h_usize, &coords);

        for &(x, y) in &coords {
            mask_grid[y * w_usize + x] = false;
        }

        if path_data.is_empty() {
            continue;
        }

        if rgba[3] == 255 {
            let _ = writeln!(
                svg,
                r##"  <path fill="#{:02x}{:02x}{:02x}" fill-rule="evenodd" d="{}"/>"##,
                rgba[0], rgba[1], rgba[2], path_data
            );
        } else {
            let opacity = rgba[3] as f32 / 255.0;
            let _ = writeln!(
                svg,
                r##"  <path fill="#{:02x}{:02x}{:02x}" fill-opacity="{:.3}" fill-rule="evenodd" d="{}"/>"##,
                rgba[0], rgba[1], rgba[2], opacity, path_data
            );
        }
    }

    svg.push_str("</svg>\n");
    svg
}

fn trace_color_contours(
    mask_grid: &[bool],
    out_edges: &mut [u8],
    w: usize,
    h: usize,
    coords: &[(usize, usize)],
) -> String {
    let v_stride = w + 1;
    let has = |x: isize, y: isize| -> bool {
        x >= 0
            && y >= 0
            && (x as usize) < w
            && (y as usize) < h
            && mask_grid[(y as usize) * w + (x as usize)]
    };

    // Populate directed boundary edges keeping filled interior to the RIGHT of each edge.
    let mut min_vx = w;
    let mut max_vx = 0usize;
    let mut min_vy = h;
    let mut max_vy = 0usize;

    for &(px, py) in coords {
        let ix = px as isize;
        let iy = py as isize;
        if !has(ix, iy - 1) {
            out_edges[py * v_stride + px] |= Dir::East.bit();
            min_vx = min_vx.min(px);
            max_vx = max_vx.max(px);
            min_vy = min_vy.min(py);
            max_vy = max_vy.max(py);
        }
        if !has(ix + 1, iy) {
            out_edges[py * v_stride + (px + 1)] |= Dir::South.bit();
            min_vx = min_vx.min(px + 1);
            max_vx = max_vx.max(px + 1);
            min_vy = min_vy.min(py);
            max_vy = max_vy.max(py);
        }
        if !has(ix, iy + 1) {
            out_edges[(py + 1) * v_stride + (px + 1)] |= Dir::West.bit();
            min_vx = min_vx.min(px + 1);
            max_vx = max_vx.max(px + 1);
            min_vy = min_vy.min(py + 1);
            max_vy = max_vy.max(py + 1);
        }
        if !has(ix - 1, iy) {
            out_edges[(py + 1) * v_stride + px] |= Dir::North.bit();
            min_vx = min_vx.min(px);
            max_vx = max_vx.max(px);
            min_vy = min_vy.min(py + 1);
            max_vy = max_vy.max(py + 1);
        }
    }

    if min_vx > max_vx || min_vy > max_vy {
        return String::new();
    }

    let mut path = String::new();

    for sy in min_vy..=max_vy {
        for sx in min_vx..=max_vx {
            loop {
                let start_idx = sy * v_stride + sx;
                let mask = out_edges[start_idx];
                if mask == 0 {
                    break;
                }

                let start_dir = Dir::from_u8(mask.trailing_zeros() as u8);
                let mut cx = sx;
                let mut cy = sy;
                let mut dir = start_dir;

                let mut vertices: Vec<(usize, usize)> = Vec::new();
                vertices.push((cx, cy));

                loop {
                    let c_idx = cy * v_stride + cx;
                    out_edges[c_idx] &= !dir.bit();

                    let (dx, dy) = dir.delta();
                    let nx = (cx as isize + dx) as usize;
                    let ny = (cy as isize + dy) as usize;

                    if nx == sx && ny == sy {
                        let n_mask = out_edges[ny * v_stride + nx];
                        if n_mask == 0 || dir.turn_right() == start_dir {
                            break;
                        }
                    }

                    let n_mask = out_edges[ny * v_stride + nx];
                    let candidates = [dir.turn_right(), dir, dir.turn_left()];
                    let next_dir = candidates
                        .into_iter()
                        .find(|d| (n_mask & d.bit()) != 0)
                        .expect("closed orthogonal boundary must have a continuing edge");

                    if next_dir != dir {
                        vertices.push((nx, ny));
                    }

                    cx = nx;
                    cy = ny;
                    dir = next_dir;
                }

                append_svg_polygon(&mut path, &vertices);
            }
        }
    }

    path
}

fn append_svg_polygon(path: &mut String, vertices: &[(usize, usize)]) {
    if vertices.len() < 3 {
        return;
    }

    let (x0, y0) = vertices[0];
    let _ = write!(path, "M{} {}", x0, y0);

    let mut prev = (x0, y0);
    for &(x, y) in &vertices[1..] {
        if x != prev.0 {
            let _ = write!(path, "H{}", x);
        } else if y != prev.1 {
            let _ = write!(path, "V{}", y);
        }
        prev = (x, y);
    }

    path.push('Z');
}

// ============================================================================
// Shared-Boundary Smooth Curve Vectorizer (Crack-Free HD Vector)
// ============================================================================

#[derive(Clone)]
struct SmoothChain {
    points: Vec<(f64, f64)>,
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

/// Returns `(right_color, left_color)` when looking along `dir` from vertex `(vx, vy)`.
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

    // Checkerboard saddle (two diagonally opposite pairs) is always a junction.
    if tl == br && tr == bl && tl != tr {
        return true;
    }

    // Count distinct colors in 2x2 neighborhood; >= 3 means a T-junction or 4-way corner.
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

#[derive(Debug, Clone, Copy)]
enum VectorOp {
    MoveTo(f64, f64),
    LineTo(f64, f64),
    QuadTo(f64, f64, f64, f64),
    Close,
}

fn build_smooth_vector_layers_with_options(
    img: &RgbaImage,
    options: SvgOptions,
) -> Vec<([u8; 4], Vec<VectorOp>)> {
    let smooth_passes = options.smooth_passes.min(6);
    let simplify_tol = options.simplify_tolerance.max(0.0);
    let (w, h) = img.dimensions();
    let w_usize = w as usize;
    let h_usize = h as usize;

    let v_stride = w_usize + 1;
    let mut visited = vec![0u8; (w_usize + 1) * (h_usize + 1)];
    let mut is_junction = vec![false; (w_usize + 1) * (h_usize + 1)];

    for vy in 0..=h_usize {
        for vx in 0..=w_usize {
            is_junction[vy * v_stride + vx] = is_junction_vertex(img, vx, vy, w_usize, h_usize);
        }
    }

    let mut chains: Vec<SmoothChain> = Vec::new();

    let mark_pair_visited = |visited: &mut [u8], vx: usize, vy: usize, dir: Dir| {
        visited[vy * v_stride + vx] |= dir.bit();
        let (dx, dy) = dir.delta();
        let nx = (vx as isize + dx) as usize;
        let ny = (vy as isize + dy) as usize;
        let opp = dir.turn_right().turn_right();
        visited[ny * v_stride + nx] |= opp.bit();
    };

    let trace_chain = |visited: &mut [u8],
                       sx: usize,
                       sy: usize,
                       start_dir: Dir,
                       stop_at_junction: bool|
     -> SmoothChain {
        let (r_col, l_col) = edge_colors(img, sx, sy, start_dir);
        let mut pts = vec![(sx as f64, sy as f64)];
        let mut cx = sx;
        let mut cy = sy;
        let mut dir = start_dir;
        let mut is_closed = false;

        loop {
            mark_pair_visited(visited, cx, cy, dir);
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

        let mut smoothed = pts;
        for _ in 0..smooth_passes {
            smoothed = smooth_chain_points(&smoothed, is_closed);
        }
        if simplify_tol > 1e-4 {
            smoothed = if is_closed {
                simplify_closed_chain(&smoothed, simplify_tol)
            } else {
                rdp_simplify(&smoothed, simplify_tol)
            };
        }
        SmoothChain {
            points: smoothed,
            is_closed,
            right_color: r_col,
            left_color: l_col,
            start_vertex: (sx, sy),
            end_vertex: (cx, cy),
            start_dir,
            end_dir: dir,
        }
    };

    for vy in 0..=h_usize {
        for vx in 0..=w_usize {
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
                if nx < 0 || ny < 0 || nx > w_usize as isize || ny > h_usize as isize {
                    continue;
                }
                chains.push(trace_chain(&mut visited, vx, vy, dir, true));
            }
        }
    }

    for vy in 0..=h_usize {
        for vx in 0..=w_usize {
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
                if nx < 0 || ny < 0 || nx > w_usize as isize || ny > h_usize as isize {
                    continue;
                }
                chains.push(trace_chain(&mut visited, vx, vy, dir, false));
            }
        }
    }

    #[derive(Clone, Copy)]
    struct DirectedChainRef {
        chain_idx: usize,
        forward: bool,
        start_vertex: (usize, usize),
        start_dir: Dir,
        end_vertex: (usize, usize),
        end_dir: Dir,
    }

    let mut color_chains: BTreeMap<[u8; 4], Vec<DirectedChainRef>> = BTreeMap::new();
    for (idx, chain) in chains.iter().enumerate() {
        if chain.right_color[3] != 0 {
            color_chains
                .entry(chain.right_color)
                .or_default()
                .push(DirectedChainRef {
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
                .push(DirectedChainRef {
                    chain_idx: idx,
                    forward: false,
                    start_vertex: chain.end_vertex,
                    start_dir: chain.end_dir.turn_right().turn_right(),
                    end_vertex: chain.start_vertex,
                    end_dir: chain.start_dir.turn_right().turn_right(),
                });
        }
    }

    let mut layers = Vec::with_capacity(color_chains.len());
    for (rgba, refs) in color_chains {
        let mut ops: Vec<VectorOp> = Vec::new();
        let mut by_start: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        let mut used = vec![false; refs.len()];

        for (i, r) in refs.iter().enumerate() {
            if chains[r.chain_idx].is_closed {
                used[i] = true;
                push_smooth_closed_loop(&mut ops, &chains[r.chain_idx].points, r.forward);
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
            let mut is_first_seg = true;
            push_smooth_open_chain(
                &mut ops,
                &chains[cur.chain_idx].points,
                cur.forward,
                is_first_seg,
            );
            is_first_seg = false;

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
                push_smooth_open_chain(
                    &mut ops,
                    &chains[cur.chain_idx].points,
                    cur.forward,
                    is_first_seg,
                );
            }

            ops.push(VectorOp::Close);
        }

        if !ops.is_empty() {
            layers.push((rgba, ops));
        }
    }

    layers
}

fn build_orthogonal_vector_layers(img: &RgbaImage) -> Vec<([u8; 4], Vec<VectorOp>)> {
    let (w, h) = img.dimensions();
    let w_usize = w as usize;
    let h_usize = h as usize;

    let mut color_pixels: BTreeMap<[u8; 4], Vec<(usize, usize)>> = BTreeMap::new();
    for (x, y, pixel) in img.enumerate_pixels() {
        if pixel[3] == 0 {
            continue;
        }
        color_pixels
            .entry(pixel.0)
            .or_default()
            .push((x as usize, y as usize));
    }

    let mut mask_grid = vec![false; w_usize * h_usize];
    let mut out_edges = vec![0u8; (w_usize + 1) * (h_usize + 1)];
    let v_stride = w_usize + 1;
    let mut layers = Vec::with_capacity(color_pixels.len());

    for (rgba, coords) in color_pixels {
        for &(x, y) in &coords {
            mask_grid[y * w_usize + x] = true;
        }

        let has = |x: isize, y: isize| -> bool {
            x >= 0
                && y >= 0
                && (x as usize) < w_usize
                && (y as usize) < h_usize
                && mask_grid[(y as usize) * w_usize + (x as usize)]
        };

        let mut min_vx = w_usize;
        let mut max_vx = 0usize;
        let mut min_vy = h_usize;
        let mut max_vy = 0usize;

        for &(px, py) in &coords {
            let ix = px as isize;
            let iy = py as isize;
            if !has(ix, iy - 1) {
                out_edges[py * v_stride + px] |= Dir::East.bit();
                min_vx = min_vx.min(px);
                max_vx = max_vx.max(px);
                min_vy = min_vy.min(py);
                max_vy = max_vy.max(py);
            }
            if !has(ix + 1, iy) {
                out_edges[py * v_stride + (px + 1)] |= Dir::South.bit();
                min_vx = min_vx.min(px + 1);
                max_vx = max_vx.max(px + 1);
                min_vy = min_vy.min(py);
                max_vy = max_vy.max(py);
            }
            if !has(ix, iy + 1) {
                out_edges[(py + 1) * v_stride + (px + 1)] |= Dir::West.bit();
                min_vx = min_vx.min(px + 1);
                max_vx = max_vx.max(px + 1);
                min_vy = min_vy.min(py + 1);
                max_vy = max_vy.max(py + 1);
            }
            if !has(ix - 1, iy) {
                out_edges[(py + 1) * v_stride + px] |= Dir::North.bit();
                min_vx = min_vx.min(px);
                max_vx = max_vx.max(px);
                min_vy = min_vy.min(py + 1);
                max_vy = max_vy.max(py + 1);
            }
        }

        let mut ops = Vec::new();
        if min_vx <= max_vx && min_vy <= max_vy {
            for sy in min_vy..=max_vy {
                for sx in min_vx..=max_vx {
                    loop {
                        let start_idx = sy * v_stride + sx;
                        let mask = out_edges[start_idx];
                        if mask == 0 {
                            break;
                        }
                        let start_dir = Dir::from_u8(mask.trailing_zeros() as u8);
                        let mut cx = sx;
                        let mut cy = sy;
                        let mut dir = start_dir;
                        let mut vertices = vec![(cx, cy)];

                        loop {
                            out_edges[cy * v_stride + cx] &= !dir.bit();
                            let (dx, dy) = dir.delta();
                            let nx = (cx as isize + dx) as usize;
                            let ny = (cy as isize + dy) as usize;
                            if nx == sx && ny == sy {
                                let n_mask = out_edges[ny * v_stride + nx];
                                if n_mask == 0 || dir.turn_right() == start_dir {
                                    break;
                                }
                            }
                            let n_mask = out_edges[ny * v_stride + nx];
                            let candidates = [dir.turn_right(), dir, dir.turn_left()];
                            let next_dir = candidates
                                .into_iter()
                                .find(|d| (n_mask & d.bit()) != 0)
                                .expect("closed orthogonal boundary must have a continuing edge");
                            if next_dir != dir {
                                vertices.push((nx, ny));
                            }
                            cx = nx;
                            cy = ny;
                            dir = next_dir;
                        }

                        if vertices.len() >= 3 {
                            ops.push(VectorOp::MoveTo(vertices[0].0 as f64, vertices[0].1 as f64));
                            for &(vx, vy) in &vertices[1..] {
                                ops.push(VectorOp::LineTo(vx as f64, vy as f64));
                            }
                            ops.push(VectorOp::Close);
                        }
                    }
                }
            }
        }

        for &(x, y) in &coords {
            mask_grid[y * w_usize + x] = false;
        }
        if !ops.is_empty() {
            layers.push((rgba, ops));
        }
    }

    layers
}

fn image_to_smooth_svg(img: &RgbaImage, options: SvgOptions) -> String {
    let (w, h) = img.dimensions();
    let scale = options.scale.max(1);
    let out_w = w.saturating_mul(scale);
    let out_h = h.saturating_mul(scale);
    let layers = build_smooth_vector_layers_with_options(img, options);

    let mut svg = String::with_capacity(8192);
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" width="{}" height="{}">"#,
        w, h, out_w, out_h
    );

    for (rgba, ops) in layers {
        let mut path = String::new();
        for op in ops {
            match op {
                VectorOp::MoveTo(x, y) => {
                    path.push('M');
                    fmt_coord(&mut path, x);
                    path.push(' ');
                    fmt_coord(&mut path, y);
                }
                VectorOp::LineTo(x, y) => {
                    path.push('L');
                    fmt_coord(&mut path, x);
                    path.push(' ');
                    fmt_coord(&mut path, y);
                }
                VectorOp::QuadTo(cx, cy, x, y) => {
                    path.push('Q');
                    fmt_coord(&mut path, cx);
                    path.push(' ');
                    fmt_coord(&mut path, cy);
                    path.push(' ');
                    fmt_coord(&mut path, x);
                    path.push(' ');
                    fmt_coord(&mut path, y);
                }
                VectorOp::Close => path.push('Z'),
            }
        }

        if rgba[3] == 255 {
            let _ = writeln!(
                svg,
                r##"  <path fill="#{:02x}{:02x}{:02x}" stroke="#{:02x}{:02x}{:02x}" stroke-width="0.16" stroke-linejoin="round" fill-rule="evenodd" d="{}"/>"##,
                rgba[0], rgba[1], rgba[2], rgba[0], rgba[1], rgba[2], path
            );
        } else {
            let opacity = rgba[3] as f32 / 255.0;
            let _ = writeln!(
                svg,
                r##"  <path fill="#{:02x}{:02x}{:02x}" fill-opacity="{:.3}" fill-rule="evenodd" d="{}"/>"##,
                rgba[0], rgba[1], rgba[2], opacity, path
            );
        }
    }

    svg.push_str("</svg>\n");
    svg
}

/// Counts total path anchor/curve nodes emitted for the given vector style & options.
pub fn count_vector_nodes(img: &RgbaImage, options: SvgOptions) -> usize {
    let layers = match options.style {
        SvgStyle::Orthogonal => build_orthogonal_vector_layers(img),
        SvgStyle::SmoothCurves => build_smooth_vector_layers_with_options(img, options),
    };
    layers
        .iter()
        .map(|(_, ops)| {
            ops.iter()
                .filter(|op| !matches!(op, VectorOp::Close))
                .count()
        })
        .sum()
}

/// Rasterizes the smooth Bézier vector curves directly to a high-resolution PNG-ready
/// `RgbaImage` using `tiny-skia`, producing giant prints as smooth as the SVG itself.
pub fn render_smooth_vector_png(img: &RgbaImage, scale: u32) -> Result<RgbaImage> {
    render_smooth_vector_png_with_options(
        img,
        SvgOptions {
            scale,
            crisp_edges: false,
            style: SvgStyle::SmoothCurves,
            ..Default::default()
        },
    )
}

/// Rasterizes smooth Bézier vector curves with full curve smoothing & node simplification options.
pub fn render_smooth_vector_png_with_options(
    img: &RgbaImage,
    options: SvgOptions,
) -> Result<RgbaImage> {
    let scale = options.scale.max(1);
    if scale == 1 && options.smooth_passes == 0 && options.simplify_tolerance <= 1e-4 {
        return Ok(img.clone());
    }
    let (w, h) = img.dimensions();
    let out_w = w.checked_mul(scale).ok_or_else(|| {
        PixelSnapperError::InvalidInput("Output PNG width overflows u32".to_string())
    })?;
    let out_h = h.checked_mul(scale).ok_or_else(|| {
        PixelSnapperError::InvalidInput("Output PNG height overflows u32".to_string())
    })?;

    if out_w > 16384 || out_h > 16384 {
        return Err(PixelSnapperError::InvalidInput(format!(
            "Output PNG size {}x{} exceeds safe raster limit (16384x16384); use SVG or PDF vector for huge sizes",
            out_w, out_h
        )));
    }

    let mut pixmap = tiny_skia::Pixmap::new(out_w, out_h).ok_or_else(|| {
        PixelSnapperError::ProcessingError(format!(
            "Failed to allocate {}x{} raster buffer",
            out_w, out_h
        ))
    })?;

    let layers = build_smooth_vector_layers_with_options(img, options);
    let transform = tiny_skia::Transform::from_scale(scale as f32, scale as f32);

    for (rgba, ops) in layers {
        let mut pb = tiny_skia::PathBuilder::new();
        for op in ops {
            match op {
                VectorOp::MoveTo(x, y) => pb.move_to(x as f32, y as f32),
                VectorOp::LineTo(x, y) => pb.line_to(x as f32, y as f32),
                VectorOp::QuadTo(cx, cy, x, y) => {
                    pb.quad_to(cx as f32, cy as f32, x as f32, y as f32)
                }
                VectorOp::Close => pb.close(),
            }
        }
        let Some(sk_path) = pb.finish() else {
            continue;
        };

        let mut paint = tiny_skia::Paint::default();
        paint.set_color_rgba8(rgba[0], rgba[1], rgba[2], rgba[3]);
        paint.anti_alias = true;
        // Additive blending on premultiplied pixels prevents background bleed along shared edges.
        paint.blend_mode = tiny_skia::BlendMode::Plus;

        pixmap.fill_path(
            &sk_path,
            &paint,
            tiny_skia::FillRule::EvenOdd,
            transform,
            None,
        );
    }

    let mut out = RgbaImage::new(out_w, out_h);
    let data = pixmap.data();
    let scale_usize = scale as usize;

    for y in 0..out_h as usize {
        let src_y = (y / scale_usize).min(h as usize - 1) as u32;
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
                let src_x = (x / scale_usize).min(w as usize - 1) as u32;
                let src_opaque = img.get_pixel(src_x, src_y)[3] == 255;
                let alpha = pa as f32 / 255.0;
                let r = (pr as f32 / alpha).round().clamp(0.0, 255.0) as u8;
                let g = (pg as f32 / alpha).round().clamp(0.0, 255.0) as u8;
                let b = (pb as f32 / alpha).round().clamp(0.0, 255.0) as u8;
                let final_a = if src_opaque && pa >= 245 { 255 } else { pa };
                out.put_pixel(x as u32, y as u32, Rgba([r, g, b, final_a]));
            }
        }
    }

    Ok(out)
}

/// Exports the pixel-art vector geometry (either orthogonal squares or smooth Bézier curves)
/// as a standalone, resolution-independent PDF 1.4 vector file ready for print shops.
pub fn image_to_pdf(img: &RgbaImage, options: SvgOptions) -> Vec<u8> {
    let (w, h) = img.dimensions();
    let scale = options.scale.max(1) as f64;
    let page_w = (w as f64) * scale;
    let page_h = (h as f64) * scale;

    let layers = match options.style {
        SvgStyle::Orthogonal => build_orthogonal_vector_layers(img),
        SvgStyle::SmoothCurves => build_smooth_vector_layers_with_options(img, options),
    };

    let mut content = String::with_capacity(16384);
    let to_pdf_y = |y: f64| -> f64 { (h as f64 - y) * scale };

    // Paint dominant opaque color as base background so zoomed-out PDF viewers never
    // bleed white page background through subpixel anti-aliasing seams.
    let mut has_transparency = false;
    let mut color_counts: HashMap<[u8; 3], usize> = HashMap::new();
    for p in img.pixels() {
        if p[3] < 255 {
            has_transparency = true;
        } else {
            *color_counts.entry([p[0], p[1], p[2]]).or_insert(0) += 1;
        }
    }
    if !has_transparency {
        if let Some((dom, _)) = color_counts.into_iter().max_by_key(|&(_, count)| count) {
            let _ = writeln!(
                content,
                "{:.4} {:.4} {:.4} rg\n0 0 {:.3} {:.3} re f",
                dom[0] as f64 / 255.0,
                dom[1] as f64 / 255.0,
                dom[2] as f64 / 255.0,
                page_w,
                page_h
            );
        }
    }

    // Round caps/joins + subtle same-color micro-stroke seal analytical AA seams in PDF viewers.
    let stroke_w = match options.style {
        SvgStyle::Orthogonal => scale * 0.16,
        SvgStyle::SmoothCurves => scale * 0.22,
    };
    let _ = writeln!(content, "1 J 1 j {:.3} w", stroke_w);

    for (rgba, ops) in layers {
        let r = rgba[0] as f64 / 255.0;
        let g = rgba[1] as f64 / 255.0;
        let b = rgba[2] as f64 / 255.0;
        let _ = writeln!(
            content,
            "{:.4} {:.4} {:.4} rg {:.4} {:.4} {:.4} RG",
            r, g, b, r, g, b
        );

        let mut cur = (0.0f64, 0.0f64);
        for op in ops {
            match op {
                VectorOp::MoveTo(x, y) => {
                    cur = (x, y);
                    let _ = writeln!(content, "{:.3} {:.3} m", x * scale, to_pdf_y(y));
                }
                VectorOp::LineTo(x, y) => {
                    cur = (x, y);
                    let _ = writeln!(content, "{:.3} {:.3} l", x * scale, to_pdf_y(y));
                }
                VectorOp::QuadTo(cx, cy, ex, ey) => {
                    // Exact degree elevation from quadratic Bezier (cur, ctrl, end) to PDF cubic Bezier.
                    let c1x = cur.0 + (2.0 / 3.0) * (cx - cur.0);
                    let c1y = cur.1 + (2.0 / 3.0) * (cy - cur.1);
                    let c2x = ex + (2.0 / 3.0) * (cx - ex);
                    let c2y = ey + (2.0 / 3.0) * (cy - ey);
                    cur = (ex, ey);
                    let _ = writeln!(
                        content,
                        "{:.3} {:.3} {:.3} {:.3} {:.3} {:.3} c",
                        c1x * scale,
                        to_pdf_y(c1y),
                        c2x * scale,
                        to_pdf_y(c2y),
                        ex * scale,
                        to_pdf_y(ey)
                    );
                }
                VectorOp::Close => {
                    content.push_str("h\n");
                }
            }
        }
        content.push_str("B*\n");
    }

    let mut pdf = Vec::with_capacity(content.len() + 1024);
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    let mut offsets: Vec<usize> = Vec::with_capacity(4);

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
    let stream_header = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len());
    pdf.extend_from_slice(stream_header.as_bytes());
    pdf.extend_from_slice(content.as_bytes());
    pdf.extend_from_slice(b"endstream\nendobj\n");

    let xref_offset = pdf.len();
    let xref_header = format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1);
    pdf.extend_from_slice(xref_header.as_bytes());
    for off in &offsets {
        let line = format!("{:010} 00000 n \n", off);
        pdf.extend_from_slice(line.as_bytes());
    }
    let trailer = format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
        offsets.len() + 1,
        xref_offset
    );
    pdf.extend_from_slice(trailer.as_bytes());

    pdf
}

/// Applies one symmetric Laplacian pass (`0.25, 0.5, 0.25`) so 1px staircases align
/// onto true diagonals while straight lines stay unchanged and endpoints remain pinned.
fn smooth_chain_points(pts: &[(f64, f64)], is_closed: bool) -> Vec<(f64, f64)> {
    let n = pts.len();
    if n < 3 {
        return pts.to_vec();
    }
    let mut out = pts.to_vec();
    if is_closed {
        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];
            out[i] = (
                0.25 * prev.0 + 0.5 * curr.0 + 0.25 * next.0,
                0.25 * prev.1 + 0.5 * curr.1 + 0.25 * next.1,
            );
        }
    } else {
        for i in 1..n - 1 {
            let prev = pts[i - 1];
            let curr = pts[i];
            let next = pts[i + 1];
            out[i] = (
                0.25 * prev.0 + 0.5 * curr.0 + 0.25 * next.0,
                0.25 * prev.1 + 0.5 * curr.1 + 0.25 * next.1,
            );
        }
    }
    out
}

#[inline]
fn fmt_coord(buf: &mut String, v: f64) {
    // Emit clean compact numbers (integers without ".0", otherwise 2 decimal places).
    let rounded = (v * 100.0).round() / 100.0;
    if (rounded - rounded.round()).abs() < 1e-6 {
        let _ = write!(buf, "{}", rounded.round() as i64);
    } else {
        let s = format!("{:.2}", rounded);
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        buf.push_str(trimmed);
    }
}

#[inline]
fn point_to_segment_distance(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-12 {
        return ((p.0 - a.0).powi(2) + (p.1 - a.1).powi(2)).sqrt();
    }
    ((dy * p.0 - dx * p.1 + b.0 * a.1 - b.1 * a.0).abs()) / len_sq.sqrt()
}

/// Ramer-Douglas-Peucker simplification keeping endpoints `pts[0]` and `pts[last]` pinned.
fn rdp_simplify(pts: &[(f64, f64)], epsilon: f64) -> Vec<(f64, f64)> {
    let n = pts.len();
    if n <= 2 || epsilon <= 0.0 {
        return pts.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;

    let mut stack = vec![(0usize, n - 1)];
    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let a = pts[start];
        let b = pts[end];
        let mut max_dist = 0.0;
        let mut max_idx = start;
        for (i, &p) in pts.iter().enumerate().take(end).skip(start + 1) {
            let d = point_to_segment_distance(p, a, b);
            if d > max_dist {
                max_dist = d;
                max_idx = i;
            }
        }
        if max_dist > epsilon {
            keep[max_idx] = true;
            stack.push((start, max_idx));
            stack.push((max_idx, end));
        }
    }

    pts.iter()
        .enumerate()
        .filter_map(|(i, &p)| if keep[i] { Some(p) } else { None })
        .collect()
}

/// Simplifies a closed chain by pinning two opposite extreme anchors symmetrically so both sides match.
fn simplify_closed_chain(pts: &[(f64, f64)], epsilon: f64) -> Vec<(f64, f64)> {
    let n = pts.len();
    if n <= 4 || epsilon <= 0.0 {
        return pts.to_vec();
    }
    let mut half_a = rdp_simplify(&pts[0..=n / 2], epsilon);
    let mut split_b: Vec<(f64, f64)> = pts[n / 2..n].to_vec();
    split_b.push(pts[0]);
    let half_b = rdp_simplify(&split_b, epsilon);
    half_a.pop();
    half_a.extend_from_slice(&half_b[..half_b.len().saturating_sub(1)]);
    if half_a.len() < 3 {
        pts.to_vec()
    } else {
        half_a
    }
}

#[inline]
fn push_quad_or_line(
    ops: &mut Vec<VectorOp>,
    prev_anchor: (f64, f64),
    ctrl: (f64, f64),
    next_anchor: (f64, f64),
) {
    if point_to_segment_distance(ctrl, prev_anchor, next_anchor) < 0.015 {
        ops.push(VectorOp::LineTo(next_anchor.0, next_anchor.1));
    } else {
        ops.push(VectorOp::QuadTo(ctrl.0, ctrl.1, next_anchor.0, next_anchor.1));
    }
}

#[inline]
fn midpoint(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5)
}

fn push_smooth_open_chain(
    ops: &mut Vec<VectorOp>,
    pts: &[(f64, f64)],
    forward: bool,
    move_to: bool,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }

    let get = |i: usize| -> (f64, f64) {
        if forward {
            pts[i]
        } else {
            pts[n - 1 - i]
        }
    };

    if move_to {
        let p0 = get(0);
        ops.push(VectorOp::MoveTo(p0.0, p0.1));
    }

    if n == 2 {
        let p1 = get(1);
        ops.push(VectorOp::LineTo(p1.0, p1.1));
        return;
    }

    let m0 = midpoint(get(0), get(1));
    ops.push(VectorOp::LineTo(m0.0, m0.1));

    let mut prev = m0;
    for i in 1..n - 1 {
        let ctrl = get(i);
        let m_next = midpoint(ctrl, get(i + 1));
        push_quad_or_line(ops, prev, ctrl, m_next);
        prev = m_next;
    }

    let pn = get(n - 1);
    ops.push(VectorOp::LineTo(pn.0, pn.1));
}

fn push_smooth_closed_loop(ops: &mut Vec<VectorOp>, pts: &[(f64, f64)], forward: bool) {
    let n = pts.len();
    if n < 3 {
        return;
    }

    let get = |i: usize| -> (f64, f64) {
        let idx = i % n;
        if forward {
            pts[idx]
        } else {
            pts[(n - idx) % n]
        }
    };

    let m0 = midpoint(get(0), get(1));
    ops.push(VectorOp::MoveTo(m0.0, m0.1));

    let mut prev = m0;
    for i in 1..=n {
        let ctrl = get(i);
        let m_next = midpoint(ctrl, get(i + 1));
        push_quad_or_line(ops, prev, ctrl, m_next);
        prev = m_next;
    }

    ops.push(VectorOp::Close);
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    fn parse_svg_path_signed_area(d: &str) -> i64 {
        let mut total_area2: i64 = 0;
        for sub in d.split('Z') {
            let sub = sub.trim();
            if sub.is_empty() {
                continue;
            }
            let rest = sub.strip_prefix('M').unwrap();
            let mut pts: Vec<(i64, i64)> = Vec::new();
            let first_end = rest.find(|c: char| c == 'H' || c == 'V').unwrap_or(rest.len());
            let mut coords = rest[..first_end].split(' ');
            let mut cx: i64 = coords.next().unwrap().parse().unwrap();
            let mut cy: i64 = coords.next().unwrap().parse().unwrap();
            pts.push((cx, cy));

            let mut idx = first_end;
            let bytes = rest.as_bytes();
            while idx < bytes.len() {
                let cmd = bytes[idx] as char;
                idx += 1;
                let next_idx = rest[idx..]
                    .find(|c: char| c == 'H' || c == 'V')
                    .map(|p| idx + p)
                    .unwrap_or(rest.len());
                let val: i64 = rest[idx..next_idx].parse().unwrap();
                match cmd {
                    'H' => cx = val,
                    'V' => cy = val,
                    other => panic!("unexpected command {}", other),
                }
                pts.push((cx, cy));
                idx = next_idx;
            }

            let mut area2: i64 = 0;
            for i in 0..pts.len() {
                let (x1, y1) = pts[i];
                let (x2, y2) = pts[(i + 1) % pts.len()];
                area2 += x1 * y2 - x2 * y1;
            }
            total_area2 += area2;
        }
        total_area2 / 2
    }

    fn extract_path_d(svg: &str, hex: &str) -> String {
        let needle = format!(r##"fill="{}" fill-rule="evenodd" d=""##, hex);
        let start = svg.find(&needle).unwrap() + needle.len();
        let end = svg[start..].find('"').unwrap() + start;
        svg[start..end].to_string()
    }

    #[test]
    fn svg_merges_rectangles_holes_and_checkerboard_diagonals_with_exact_area() {
        // 5x5 image with:
        // - Red hollow 3x3 ring (8 pixels) at (0..3, 0..3) with hole at (1,1)
        // - Blue checkerboard diagonal (2 pixels) at (3,3) and (4,4)
        let mut img = RgbaImage::new(5, 5);
        let red = Rgba([255, 0, 0, 255]);
        let blue = Rgba([0, 0, 255, 255]);

        for y in 0..3 {
            for x in 0..3 {
                if !(x == 1 && y == 1) {
                    img.put_pixel(x, y, red);
                }
            }
        }
        img.put_pixel(3, 3, blue);
        img.put_pixel(4, 4, blue);

        let svg = image_to_svg(
            &img,
            SvgOptions {
                scale: 4,
                crisp_edges: true,
                style: SvgStyle::Orthogonal,
                ..Default::default()
            },
        );
        assert!(svg.contains(r#"viewBox="0 0 5 5""#));
        assert!(svg.contains(r#"width="20" height="20""#));

        let red_d = extract_path_d(&svg, "#ff0000");
        let blue_d = extract_path_d(&svg, "#0000ff");

        assert_eq!(parse_svg_path_signed_area(&red_d), 8);
        assert_eq!(parse_svg_path_signed_area(&blue_d), 2);
    }

    #[test]
    fn smooth_svg_handles_junctions_islands_holes_and_diagonals() {
        let mut img = RgbaImage::new(6, 6);
        let red = Rgba([255, 0, 0, 255]);
        let green = Rgba([0, 255, 0, 255]);
        let blue = Rgba([0, 0, 255, 255]);

        // Diagonal staircase + T-junctions + island + hole
        for y in 0..6 {
            for x in 0..6 {
                img.put_pixel(x, y, blue);
            }
        }
        // Red diagonal triangle
        for y in 0..4 {
            for x in 0..=(3 - y) {
                img.put_pixel(x, y, red);
            }
        }
        // Green 2x2 island inside blue with no junctions
        img.put_pixel(4, 4, green);
        img.put_pixel(5, 4, green);
        img.put_pixel(4, 5, green);
        img.put_pixel(5, 5, green);
        // Transparent hole inside red
        img.put_pixel(1, 1, Rgba([0, 0, 0, 0]));

        let svg = image_to_svg(
            &img,
            SvgOptions {
                scale: 8,
                crisp_edges: false,
                style: SvgStyle::SmoothCurves,
                ..Default::default()
            },
        );

        assert!(svg.contains(r#"viewBox="0 0 6 6""#));
        assert!(svg.contains(r#"width="48" height="48""#));
        assert!(!svg.contains("crispEdges"));
        assert!(svg.contains('Q'));
        assert!(svg.contains("#ff0000"));
        assert!(svg.contains("#00ff00"));
        assert!(svg.contains("#0000ff"));

        // Verify smooth vector rasterizer & PDF vector exporter
        let raster = render_smooth_vector_png(&img, 8).unwrap();
        assert_eq!(raster.dimensions(), (48, 48));
        assert_eq!(raster.get_pixel(0, 0).0, [255, 0, 0, 255]);
        assert_eq!(raster.get_pixel(44, 44).0, [0, 255, 0, 255]);

        let pdf = image_to_pdf(
            &img,
            SvgOptions {
                scale: 8,
                crisp_edges: false,
                style: SvgStyle::SmoothCurves,
                ..Default::default()
            },
        );
        let pdf_str = String::from_utf8_lossy(&pdf);
        assert!(pdf_str.starts_with("%PDF-1.4"));
        assert!(pdf_str.contains("/MediaBox [0 0 48.000 48.000]"));
        assert!(pdf_str.contains(" c\n"));
        assert!(pdf_str.ends_with("%%EOF\n"));

        // Verify node simplification cuts node count cleanly while staying valid
        let base_nodes = count_vector_nodes(
            &img,
            SvgOptions {
                style: SvgStyle::SmoothCurves,
                ..Default::default()
            },
        );
        let simplified_nodes = count_vector_nodes(
            &img,
            SvgOptions {
                style: SvgStyle::SmoothCurves,
                simplify_tolerance: 0.35,
                smooth_passes: 2,
                ..Default::default()
            },
        );
        assert!(simplified_nodes < base_nodes);
    }
}
