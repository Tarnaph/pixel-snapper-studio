#!/usr/bin/env python3
"""
Recolorir Vetor CLI (Parra Decor / Dev Rafa)
Converte .eps (Illustrator AGM ou AI8) para .svg puro quando necessario e
recoloriza qualquer .svg/.eps a partir de imagens de referencia usando
ID-buffer rendering + alinhamento individual + trava anti-fundo + borda anti-fresta.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

DEFAULT_BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def find_browser(custom: Optional[str] = None) -> str:
    if custom and os.path.exists(custom):
        return custom
    for p in DEFAULT_BROWSERS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Microsoft Edge ou Google Chrome nao encontrado para renderizacao SVG.")


def render_html(browser: str, html_path: str, out_png: str, width: int, height: int) -> None:
    url = "file:///" + html_path.replace("\\", "/")
    if os.path.exists(out_png):
        os.remove(out_png)
    cmd = [
        browser,
        "--headless",
        "--disable-gpu",
        f"--window-size={width},{height}",
        f"--screenshot={out_png}",
        url,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    for _ in range(40):
        if os.path.exists(out_png) and os.path.getsize(out_png) > 500:
            return
        time.sleep(0.2)
    raise RuntimeError(f"Falha ao renderizar screenshot: {out_png}")


def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32)


def rgb_to_hex(rgb) -> str:
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_to_css(rgb) -> str:
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb]
    return f"rgb({r},{g},{b})"


def slugify(name: str) -> str:
    s = Path(name).stem.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "var"


# ---------------------------------------------------------------------------
# Conversao EPS -> SVG (Illustrator AGM e Illustrator AI8)
# ---------------------------------------------------------------------------
def convert_eps_to_svg(eps_path: str, out_svg_path: str) -> str:
    with open(eps_path, "rb") as f:
        data = f.read()

    head = data[:4096].decode("latin1", errors="replace")
    m_bb = re.search(r"%%HiResBoundingBox:\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", head)
    if not m_bb:
        m_bb = re.search(r"%%BoundingBox:\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", head)
    if not m_bb:
        raise ValueError("BoundingBox nao encontrado no EPS.")
    x0, y0, x1, y1 = [float(v) for v in m_bb.groups()]
    vw, vh = round(x1 - x0, 3), round(y1 - y0, 3)

    # Detectar formato: AGM (%%EndPageSetup + mo/cv/f) vs AI8 (%%EndSetup + m/c/Xa/f)
    if b"%%EndPageSetup" in data and b" mo" in data[: min(len(data), 1500000)]:
        return _convert_eps_agm(data, vw, vh, out_svg_path)
    return _convert_eps_ai8(data, x0, y1, vw, vh, out_svg_path)


def _convert_eps_agm(data: bytes, vw: float, vh: float, out_svg_path: str) -> str:
    idx = data.find(b"%%EndPageSetup")
    end = data.find(b"%%PageTrailer", idx)
    if end == -1:
        end = len(data)
    lines = data[idx:end].decode("latin1", errors="replace").splitlines()

    start_line = 0
    for i, l in enumerate(lines[:300]):
        if "exec grestore" in l or (i > 10 and l.strip() == "np"):
            start_line = i + 1
            if "exec grestore" in l:
                break

    cur_rgb = "#ffffff"
    cur_cmds: List[str] = []
    svg_paths: List[str] = []

    for l in lines[start_line:]:
        ls = l.strip()
        if not ls or ls.startswith("%"):
            continue
        if ls.startswith("userdict"):
            break
        parts = ls.split()
        op = parts[-1]
        if op == "rgb" and len(parts) == 4:
            r = int(round(float(parts[0]) * 255))
            g = int(round(float(parts[1]) * 255))
            b = int(round(float(parts[2]) * 255))
            cur_rgb = f"#{r:02x}{g:02x}{b:02x}"
        elif op == "mo" and len(parts) == 3:
            cur_cmds.append(f"M{parts[0]} {parts[1]}")
        elif op == "li" and len(parts) == 3:
            cur_cmds.append(f"L{parts[0]} {parts[1]}")
        elif op == "cv" and len(parts) == 7:
            cur_cmds.append(f"C{parts[0]} {parts[1]} {parts[2]} {parts[3]} {parts[4]} {parts[5]}")
        elif op == "cp":
            cur_cmds.append("Z")
        elif op in ("f", "f*"):
            if cur_cmds:
                rule = ' fill-rule="evenodd"' if op == "f*" else ""
                svg_paths.append(f'    <path d="{" ".join(cur_cmds)}" fill="{cur_rgb}"{rule}/>')
                cur_cmds = []
        elif op in ("np", "n"):
            cur_cmds = []

    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{vw}" height="{vh}" viewBox="0 0 {vw} {vh}">\n')
        f.write(f'  <defs><clipPath id="c0"><rect x="0" y="0" width="{vw}" height="{vh}"/></clipPath></defs>\n')
        f.write('  <g clip-path="url(#c0)">\n')
        f.write(f'    <rect id="bg" x="0" y="0" width="{vw}" height="{vh}" fill="#bfe4ee"/>\n')
        f.write("\n".join(svg_paths))
        f.write("\n  </g>\n</svg>\n")
    return out_svg_path


def _convert_eps_ai8(data: bytes, x0: float, y_top: float, vw: float, vh: float, out_svg_path: str) -> str:
    idx = data.find(b"%%EndSetup")
    if idx == -1:
        idx = 0
    end = data.find(b"%%PageTrailer", idx)
    if end == -1:
        end = data.find(b"%%Trailer", idx)
    if end == -1:
        end = len(data)
    body = data[idx:end].decode("latin1", errors="replace")

    cur_rgb = "#ffffff"
    cx, cy = 0.0, 0.0
    in_compound = False
    compound_cmds: List[str] = []
    compound_rgb: Optional[str] = None
    cur_cmds: List[str] = []
    svg_paths: List[str] = []

    for line in body.splitlines():
        ls = line.strip()
        if not ls or ls.startswith("%"):
            continue
        parts = ls.split()
        op = parts[-1]
        if op == "Xa" and len(parts) == 8:
            r = int(round(float(parts[4]) * 255))
            g = int(round(float(parts[5]) * 255))
            b = int(round(float(parts[6]) * 255))
            cur_rgb = f"#{r:02x}{g:02x}{b:02x}"
        elif op == "xa" and len(parts) == 4:
            r = int(round(float(parts[0]) * 255))
            g = int(round(float(parts[1]) * 255))
            b = int(round(float(parts[2]) * 255))
            cur_rgb = f"#{r:02x}{g:02x}{b:02x}"
        elif op == "g" and len(parts) == 2:
            v = int(round(float(parts[0]) * 255))
            cur_rgb = f"#{v:02x}{v:02x}{v:02x}"
        elif op == "*u":
            in_compound = True
            compound_cmds = []
            compound_rgb = None
        elif op == "*U":
            if compound_cmds:
                col = compound_rgb or cur_rgb
                svg_paths.append(f'    <path d="{" ".join(compound_cmds)}" fill="{col}" fill-rule="evenodd"/>')
            in_compound = False
            compound_cmds = []
            compound_rgb = None
        elif op == "m" and len(parts) == 3:
            cx, cy = float(parts[0]) - x0, y_top - float(parts[1])
            cur_cmds.append(f"M{cx:.3f} {cy:.3f}")
        elif op in ("l", "L") and len(parts) == 3:
            cx, cy = float(parts[0]) - x0, y_top - float(parts[1])
            cur_cmds.append(f"L{cx:.3f} {cy:.3f}")
        elif op in ("c", "C") and len(parts) == 7:
            x1, y1 = float(parts[0]) - x0, y_top - float(parts[1])
            x2, y2 = float(parts[2]) - x0, y_top - float(parts[3])
            cx, cy = float(parts[4]) - x0, y_top - float(parts[5])
            cur_cmds.append(f"C{x1:.3f} {y1:.3f} {x2:.3f} {y2:.3f} {cx:.3f} {cy:.3f}")
        elif op in ("v", "V") and len(parts) == 5:
            x2, y2 = float(parts[0]) - x0, y_top - float(parts[1])
            nx, ny = float(parts[2]) - x0, y_top - float(parts[3])
            cur_cmds.append(f"C{cx:.3f} {cy:.3f} {x2:.3f} {y2:.3f} {nx:.3f} {ny:.3f}")
            cx, cy = nx, ny
        elif op in ("y", "Y") and len(parts) == 5:
            x1, y1 = float(parts[0]) - x0, y_top - float(parts[1])
            cx, cy = float(parts[2]) - x0, y_top - float(parts[3])
            cur_cmds.append(f"C{x1:.3f} {y1:.3f} {cx:.3f} {cy:.3f} {cx:.3f} {cy:.3f}")
        elif op in ("f", "F", "b", "B"):
            if cur_cmds:
                cur_cmds.append("Z")
                if in_compound:
                    compound_cmds.extend(cur_cmds)
                    compound_rgb = cur_rgb
                else:
                    svg_paths.append(f'    <path d="{" ".join(cur_cmds)}" fill="{cur_rgb}"/>')
                cur_cmds = []
        elif op in ("n", "N"):
            cur_cmds = []

    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{vw}" height="{vh}" viewBox="0 0 {vw} {vh}">\n')
        f.write(f'  <defs><clipPath id="c0"><rect x="0" y="0" width="{vw}" height="{vh}"/></clipPath></defs>\n')
        f.write('  <g clip-path="url(#c0)">\n')
        f.write("\n".join(svg_paths))
        f.write("\n  </g>\n</svg>\n")
    return out_svg_path


# ---------------------------------------------------------------------------
# Alinhamento e ID-Buffer Recoloring
# ---------------------------------------------------------------------------
def edge_map(im: Image.Image) -> np.ndarray:
    g = np.array(im, dtype=np.float32).mean(axis=2)
    gx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
    gy = np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
    e = gx + gy
    return e / (e.std() + 1e-6)


def find_alignment(
    svg_edge_small: np.ndarray,
    ref_im_raw: Image.Image,
    align_bottom: bool,
    full_w: int,
    full_h: int,
) -> Tuple[float, float, int, int, float]:
    sw, sh = full_w // 2, full_h // 2
    if align_bottom:
        rw = sw
        rh = int(round(sw * ref_im_raw.size[1] / ref_im_raw.size[0]))
    else:
        rw, rh = sw, sh
    ref_small = ref_im_raw.resize((rw, rh), Image.Resampling.LANCZOS)
    eb = edge_map(ref_small)

    best = (-1.0, 1.0, 1.0, 0, 0)
    sy_grid = np.linspace(0.92, 1.15, 13) if align_bottom else np.linspace(0.96, 1.05, 7)
    sx_grid = np.linspace(0.96, 1.05, 7)
    dy_range = range(-40, 41, 5) if align_bottom else range(-14, 15, 3)
    dx_range = range(-18, 19, 4) if align_bottom else range(-14, 15, 3)

    for sy in sy_grid:
        for sx in sx_grid:
            nw, nh = int(round(rw * sx)), int(round(rh * sy))
            eb_s = np.array(Image.fromarray(eb).resize((nw, nh), Image.Resampling.BILINEAR))
            for dy in dy_range:
                for dx in dx_range:
                    ox = (sw - nw) // 2 + dx
                    oy = ((sh - nh) if align_bottom else (sh - nh) // 2) + dy
                    ax0, ay0 = max(0, ox), max(0, oy)
                    ax1, ay1 = min(sw, ox + nw), min(sh, oy + nh)
                    bx0, by0 = ax0 - ox, ay0 - oy
                    bx1, by1 = ax1 - ox, ay1 - oy
                    if ax1 <= ax0 or ay1 <= ay0:
                        continue
                    score = float((svg_edge_small[ay0:ay1, ax0:ax1] * eb_s[by0:by1, bx0:bx1]).mean())
                    if score > best[0]:
                        best = (score, float(sx), float(sy), int(dx), int(dy))

    _, bsx, bsy, bdx, bdy = best
    best2 = best
    for sy in np.linspace(bsy - 0.02, bsy + 0.02, 7):
        for sx in np.linspace(bsx - 0.015, bsx + 0.015, 5):
            nw, nh = int(round(rw * sx)), int(round(rh * sy))
            eb_s = np.array(Image.fromarray(eb).resize((nw, nh), Image.Resampling.BILINEAR))
            for dy in range(bdy - 4, bdy + 5, 1):
                for dx in range(bdx - 4, bdx + 5, 1):
                    ox = (sw - nw) // 2 + dx
                    oy = ((sh - nh) if align_bottom else (sh - nh) // 2) + dy
                    ax0, ay0 = max(0, ox), max(0, oy)
                    ax1, ay1 = min(sw, ox + nw), min(sh, oy + nh)
                    bx0, by0 = ax0 - ox, ay0 - oy
                    bx1, by1 = ax1 - ox, ay1 - oy
                    if ax1 <= ax0 or ay1 <= ay0:
                        continue
                    score = float((svg_edge_small[ay0:ay1, ax0:ax1] * eb_s[by0:by1, bx0:bx1]).mean())
                    if score > best2[0]:
                        best2 = (score, float(sx), float(sy), int(dx), int(dy))

    _, sx, sy, dx, dy = best2
    return sx, sy, dx * 2, dy * 2, best2[0]


def parse_viewbox(svg_text: str) -> Tuple[float, float]:
    m = re.search(r'viewBox="[^"]*?([-\d.]+)\s+([-\d.]+)\s+([\d.]+)\s+([\d.]+)"', svg_text)
    if m:
        return float(m.group(3)), float(m.group(4))
    mw = re.search(r'\bwidth="([\d.]+)"', svg_text)
    mh = re.search(r'\bheight="([\d.]+)"', svg_text)
    if mw and mh:
        return float(mw.group(1)), float(mh.group(1))
    return 2000.0, 2000.0


def recolor_batch(
    base_path: str,
    refs_dir: str,
    out_dir: str,
    prefix: Optional[str],
    stroke_ratio: float,
    no_stroke: bool,
    save_previews: bool,
    save_jpg: bool,
    jpg_size: int,
    jpg_quality: int,
    ignore_patterns: List[str],
    browser_path: Optional[str],
    align_mode: str,
) -> List[Dict]:
    browser = find_browser(browser_path)
    os.makedirs(out_dir, exist_ok=True)
    base_stem = Path(base_path).stem
    out_prefix = prefix if prefix is not None else base_stem

    # Listar imagens de referencia
    ref_files = []
    for fn in sorted(os.listdir(refs_dir)):
        fp = os.path.join(refs_dir, fn)
        if not os.path.isfile(fp):
            continue
        ext = Path(fn).suffix.lower()
        if ext not in IMAGE_EXTS:
            continue
        stem_low = Path(fn).stem.lower()
        if stem_low in {"base", "original", base_stem.lower()}:
            continue
        if any(re.search(pat, fn, re.IGNORECASE) for pat in ignore_patterns):
            continue
        ref_files.append(fp)

    if not ref_files:
        raise RuntimeError(f"Nenhuma imagem de referencia valida encontrada em: {refs_dir}")

    results = []
    with tempfile.TemporaryDirectory(prefix="recolor_vec_") as tmp:
        # 1. Se entrada for EPS, converter para SVG primeiro
        if Path(base_path).suffix.lower() == ".eps":
            svg_work = os.path.join(tmp, "converted_base.svg")
            convert_eps_to_svg(base_path, svg_work)
        else:
            svg_work = base_path

        with open(svg_work, "r", encoding="utf-8") as f:
            svg_text = f.read()

        vw, vh = parse_viewbox(svg_text)
        aspect = vw / vh

        # Detectar formato de fill: attr hex vs style rgb (Affinity)
        style_rgb_mode = len(re.findall(r'fill:rgb\(\d+,\d+,\d+\)', svg_text)) > len(
            re.findall(r'\bfill="#[0-9a-fA-F]{6}"', svg_text)
        )

        # Detectar se ha rect de fundo
        bg_rect_hex_re = re.compile(r'(<rect\b[^>]*?\bfill=")(#[0-9a-fA-F]{6})("[^>]*?>)')
        bg_rect_rgb_re = re.compile(r'(<rect\b[^>]*?\bstyle="[^"]*?\bfill:)rgb\((\d+),(\d+),(\d+)\)([^"]*?"[^>]*?>)')
        has_bg_rect = bool(bg_rect_rgb_re.search(svg_text) if style_rgb_mode else bg_rect_hex_re.search(svg_text))

        orig_bg_rgb = None
        if has_bg_rect:
            if style_rgb_mode:
                m = bg_rect_rgb_re.search(svg_text)
                orig_bg_rgb = np.array([int(m.group(2)), int(m.group(3)), int(m.group(4))], dtype=np.float32)
            else:
                m = bg_rect_hex_re.search(svg_text)
                orig_bg_rgb = hex_to_rgb(m.group(2))

        # Determinar modo de enquadramento (bottom_crop para paineis muito altos com ref horizontal)
        first_ref = Image.open(ref_files[0])
        ref_aspect = first_ref.size[0] / first_ref.size[1]
        if align_mode == "auto":
            use_bottom_crop = (aspect < 0.85 and ref_aspect > 1.25)
            align_bottom = use_bottom_crop or (abs(aspect - ref_aspect) > 0.12 and aspect < ref_aspect)
        elif align_mode == "bottom":
            use_bottom_crop = (aspect < 0.85)
            align_bottom = True
        else:
            use_bottom_crop = False
            align_bottom = False

        # Dimensoes do canvas de renderizacao (max 1440px no maior lado)
        if use_bottom_crop:
            render_w = 1376
            render_h = int(round(render_w / ref_aspect))
            full_img_h = round(render_w / aspect, 2)
        else:
            if aspect >= 1.0:
                render_w = 1400
                render_h = max(400, int(round(render_w / aspect)))
            else:
                render_h = 1400
                render_w = max(400, int(round(render_h * aspect)))
            full_img_h = float(render_h)

        # 2. Renderizar base original para alinhamento
        orig_html = os.path.join(tmp, "orig.html")
        svg_url = "file:///" + svg_work.replace("\\", "/")
        if use_bottom_crop:
            img_tag = f'<div style="width:{render_w}px;height:{render_h}px;overflow:hidden;position:relative;"><img src="{svg_url}" style="width:{render_w}px;height:{full_img_h}px;position:absolute;bottom:0;left:0;display:block;"/></div>'
        else:
            img_tag = f'<img src="{svg_url}" style="width:{render_w}px;height:{render_h}px;display:block;"/>'
        with open(orig_html, "w", encoding="utf-8") as f:
            f.write(f'<!DOCTYPE html><html><body style="margin:0;overflow:hidden;">{img_tag}</body></html>')
        orig_png = os.path.join(tmp, "orig.png")
        render_html(browser, orig_html, orig_png, render_w, render_h)

        svg_small = Image.open(orig_png).convert("RGB").resize((render_w // 2, render_h // 2), Image.Resampling.LANCZOS)
        svg_edge_small = edge_map(svg_small)

        # 3. Construir ID-map SVG
        orig_colors: List[Tuple[int, int, int]] = []
        idx_counter = [0]

        if style_rgb_mode:
            path_re = re.compile(r'(<path\b[^>]*?\bstyle="[^"]*?\bfill:)rgb\((\d+),(\d+),(\d+)\)([^"]*?"[^>]*?>)')

            def to_id(m):
                idx_counter[0] += 1
                pid = idx_counter[0]
                orig_colors.append((int(m.group(2)), int(m.group(3)), int(m.group(4))))
                return f"{m.group(1)}rgb({(pid>>16)&255},{(pid>>8)&255},{pid&255}){m.group(5)}"

            id_svg = path_re.sub(to_id, svg_text)
            if has_bg_rect:
                id_svg = bg_rect_rgb_re.sub(r"\g<1>rgb(0,0,0)\g<5>", id_svg, count=1)
        else:
            path_re = re.compile(r'(<path\b[^>]*?\bfill=")(#[0-9a-fA-F]{6})("[^>]*?)(/?)>')

            def to_id(m):
                idx_counter[0] += 1
                pid = idx_counter[0]
                h = m.group(2).lstrip("#")
                orig_colors.append((int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)))
                return f'{m.group(1)}#{pid:06x}{m.group(3)}{m.group(4)}>'

            id_svg = path_re.sub(to_id, svg_text)
            if has_bg_rect:
                id_svg = bg_rect_hex_re.sub(r'\g<1>#000000\g<3>', id_svg, count=1)

        total_paths = idx_counter[0]
        id_svg = id_svg.replace("<svg ", '<svg shape-rendering="crispEdges" ', 1)
        id_svg_path = os.path.join(tmp, "idmap.svg")
        with open(id_svg_path, "w", encoding="utf-8") as f:
            f.write(id_svg)

        id_html = os.path.join(tmp, "idmap.html")
        id_url = "file:///" + id_svg_path.replace("\\", "/")
        if use_bottom_crop:
            id_tag = f'<div style="width:{render_w}px;height:{render_h}px;overflow:hidden;position:relative;"><img src="{id_url}" style="width:{render_w}px;height:{full_img_h}px;position:absolute;bottom:0;left:0;display:block;image-rendering:pixelated;"/></div>'
        else:
            id_tag = f'<img src="{id_url}" style="width:{render_w}px;height:{render_h}px;display:block;image-rendering:pixelated;"/>'
        with open(id_html, "w", encoding="utf-8") as f:
            f.write(f'<!DOCTYPE html><html><body style="margin:0;overflow:hidden;background:#000;">{id_tag}</body></html>')
        id_png = os.path.join(tmp, "idmap.png")
        render_html(browser, id_html, id_png, render_w, render_h)

        id_arr = np.array(Image.open(id_png).convert("RGB"), dtype=np.int32)
        id_map = (id_arr[:, :, 0] << 16) | (id_arr[:, :, 1] << 8) | id_arr[:, :, 2]
        valid_mask = (id_map >= 1) & (id_map <= total_paths)
        ys, xs = np.nonzero(valid_mask)
        pids = id_map[ys, xs]
        order = np.argsort(pids)
        pids_sorted = pids[order]
        ys_sorted = ys[order]
        xs_sorted = xs[order]
        split_ids, split_idx = np.unique(pids_sorted, return_index=True)
        split_ends = np.append(split_idx[1:], len(pids_sorted))
        bg_mask = (id_map == 0)

        # Calcular stroke-width proporcional ao viewBox (ou matrix interna)
        m_mat = re.search(r'transform="matrix\(([-\d.]+),', svg_text)
        mat_scale = abs(float(m_mat.group(1))) if (style_rgb_mode and m_mat) else 1.0
        stroke_w = round((vw * stroke_ratio) / max(mat_scale, 1e-3), 2)

        # 4. Recolorir para cada imagem de referencia
        for idx_ref, ref_path in enumerate(ref_files, start=1):
            ref_name = os.path.basename(ref_path)
            ref_raw = Image.open(ref_path).convert("RGB")
            sx, sy, dx, dy, score = find_alignment(svg_edge_small, ref_raw, align_bottom, render_w, render_h)

            # Estimar cor de fundo
            raw_arr = np.array(ref_raw, dtype=np.float32)
            bg_rgb = np.median(raw_arr[: min(100, raw_arr.shape[0]), :, :].reshape(-1, 3), axis=0)

            if align_bottom:
                rw_full = render_w
                rh_full = int(round(render_w * ref_raw.size[1] / ref_raw.size[0]))
            else:
                rw_full, rh_full = render_w, render_h

            nw, nh = int(round(rw_full * sx)), int(round(rh_full * sy))
            ref_scaled = ref_raw.resize((nw, nh), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (render_w, render_h), tuple(int(round(v)) for v in bg_rgb))
            ox = (render_w - nw) // 2 + dx
            oy = ((render_h - nh) if align_bottom else (render_h - nh) // 2) + dy
            canvas.paste(ref_scaled, (ox, oy))
            ref_arr = np.array(canvas, dtype=np.float32)

            if has_bg_rect and bg_mask.sum() > 200:
                bg_rgb = np.median(ref_arr[bg_mask], axis=0)
            bg_hex = rgb_to_hex(bg_rgb)
            bg_css = rgb_to_css(bg_rgb)

            sampled_rgb: Dict[int, np.ndarray] = {}
            color_bucket: Dict[Tuple[int, int, int], List[Tuple[int, np.ndarray]]] = {}

            for pid, start, end in zip(split_ids.tolist(), split_idx.tolist(), split_ends.tolist()):
                n_px = end - start
                if n_px < 4:
                    continue
                px_rgb = ref_arr[ys_sorted[start:end], xs_sorted[start:end]]
                o_col = orig_colors[pid - 1]
                o_rgb = np.array(o_col, dtype=np.float32)

                if has_bg_rect and orig_bg_rgb is not None:
                    orig_is_bg = float(np.linalg.norm(o_rgb - orig_bg_rgb)) < 24.0
                    if not orig_is_bg:
                        dist_bg = np.linalg.norm(px_rgb - bg_rgb[None, :], axis=1)
                        non_bg = px_rgb[dist_bg > 24.0]
                        if len(non_bg) >= max(4, int(n_px * 0.25)):
                            px_rgb = non_bg
                        else:
                            continue

                med_rgb = np.median(px_rgb, axis=0)
                if has_bg_rect and orig_bg_rgb is not None:
                    if float(np.linalg.norm(o_rgb - orig_bg_rgb)) >= 24.0 and float(np.linalg.norm(med_rgb - bg_rgb)) < 24.0:
                        continue

                if len(px_rgb) >= 6:
                    sampled_rgb[pid] = med_rgb
                    color_bucket.setdefault(o_col, []).append((len(px_rgb), med_rgb))

            # Fallback por cor original
            fallback_rgb: Dict[Tuple[int, int, int], np.ndarray] = {}
            for o_col, entries in color_bucket.items():
                vals = np.array([e[1] for e in entries])
                wts = np.array([np.sqrt(e[0]) for e in entries])
                fallback_rgb[o_col] = np.average(vals, axis=0, weights=wts)

            known_cols = list(fallback_rgb.keys())
            known_rgbs = np.array(known_cols, dtype=np.float32)
            for o_col in set(orig_colors):
                if o_col not in fallback_rgb:
                    o_rgb = np.array(o_col, dtype=np.float32)
                    if has_bg_rect and orig_bg_rgb is not None and float(np.linalg.norm(o_rgb - orig_bg_rgb)) < 24.0:
                        fallback_rgb[o_col] = bg_rgb
                    else:
                        dists = np.linalg.norm(known_rgbs - o_rgb[None, :], axis=1)
                        fallback_rgb[o_col] = fallback_rgb[known_cols[int(np.argmin(dists))]]

            # Montar SVG final
            p_idx = [0]
            if style_rgb_mode:
                def apply_style(m):
                    p_idx[0] += 1
                    pid = p_idx[0]
                    col = sampled_rgb[pid] if pid in sampled_rgb else fallback_rgb[orig_colors[pid - 1]]
                    css = rgb_to_css(col)
                    tail = m.group(5)
                    if not no_stroke:
                        tail = re.sub(r';?\s*stroke(?:-width|-linejoin|-linecap)?:[^;"]*', "", tail)
                        stroke_part = f";stroke:{css};stroke-width:{stroke_w}px;stroke-linejoin:round;stroke-linecap:round"
                        return f"{m.group(1)}{css}{stroke_part}{tail}"
                    return f"{m.group(1)}{css}{tail}"

                new_svg = path_re.sub(apply_style, svg_text)
                if has_bg_rect:
                    new_svg = bg_rect_rgb_re.sub(rf"\g<1>{bg_css}\g<5>", new_svg, count=1)
            else:
                def apply_attr(m):
                    p_idx[0] += 1
                    pid = p_idx[0]
                    col = sampled_rgb[pid] if pid in sampled_rgb else fallback_rgb[orig_colors[pid - 1]]
                    hx = rgb_to_hex(col)
                    rest = m.group(3)
                    slash = m.group(4)
                    if not no_stroke and not (not has_bg_rect and pid == 1):
                        rest = re.sub(r'\s+stroke(?:-width|-linejoin|-linecap)?="[^"]*"', "", rest)
                        return f'{m.group(1)}{hx}{rest} stroke="{hx}" stroke-width="{stroke_w}" stroke-linejoin="round" stroke-linecap="round"{slash}>'
                    return f"{m.group(1)}{hx}{rest}{slash}>"

                new_svg = path_re.sub(apply_attr, svg_text)
                if has_bg_rect:
                    new_svg = bg_rect_hex_re.sub(rf"\g<1>{bg_hex}\g<3>", new_svg, count=1)

            out_name = f"{out_prefix}_cor{idx_ref:02d}_{bg_hex.lstrip('#')}.svg"
            out_svg_path = os.path.join(out_dir, out_name)
            with open(out_svg_path, "w", encoding="utf-8") as f:
                f.write(new_svg)

            jpg_out = None
            if save_jpg:
                jpg_out = os.path.join(out_dir, Path(out_name).stem + ".jpg")
                jw = jpg_size if aspect >= 1.0 else max(200, int(round(jpg_size * aspect)))
                jh = max(200, int(round(jpg_size / aspect))) if aspect >= 1.0 else jpg_size
                jh_html = os.path.join(tmp, f"jpg_{idx_ref}.html")
                tmp_png = os.path.join(tmp, f"jpg_{idx_ref}.png")
                with open(jh_html, "w", encoding="utf-8") as f:
                    f.write(f'<!DOCTYPE html><html><body style="margin:0;overflow:hidden;background:{bg_hex};"><img src="file:///{out_svg_path.replace(chr(92), "/")}" style="width:{jw}px;height:{jh}px;display:block;"/></body></html>')
                render_html(browser, jh_html, tmp_png, jw, jh)
                Image.open(tmp_png).convert("RGB").save(jpg_out, "JPEG", quality=jpg_quality, subsampling=0)

            prev_out = None
            if save_previews:
                prev_dir = os.path.join(out_dir, "previews")
                os.makedirs(prev_dir, exist_ok=True)
                prev_out = os.path.join(prev_dir, Path(out_name).stem + ".png")
                pw = 1000 if aspect >= 1.0 else int(round(1000 * aspect))
                ph = int(round(1000 / aspect)) if aspect >= 1.0 else 1000
                ph_html = os.path.join(tmp, f"prev_{idx_ref}.html")
                with open(ph_html, "w", encoding="utf-8") as f:
                    f.write(f'<!DOCTYPE html><html><body style="margin:0;overflow:hidden;background:{bg_hex};"><img src="file:///{out_svg_path.replace(chr(92), "/")}" style="width:{pw}px;height:{ph}px;display:block;"/></body></html>')
                render_html(browser, ph_html, prev_out, pw, ph)

            results.append({
                "ref": ref_name,
                "svg": out_svg_path,
                "jpg": jpg_out,
                "preview": prev_out,
                "bg_hex": bg_hex,
                "paths_total": total_paths,
                "paths_direct": len(sampled_rgb),
                "align_score": round(score, 3),
                "stroke_width": 0 if no_stroke else stroke_w,
            })

    return results


def main():
    parser = argparse.ArgumentParser(description="Recolorir SVG/EPS a partir de imagens de referencia (ID-buffer).")
    parser.add_argument("--base", required=True, help="Caminho do arquivo vetor base (.svg ou .eps)")
    parser.add_argument("--refs", required=True, help="Pasta contendo as imagens de referencia (.jpg/.png/.webp)")
    parser.add_argument("--out", required=True, help="Pasta de saida para os SVGs gerados")
    parser.add_argument("--prefix", default=None, help="Prefixo dos arquivos gerados (padrao: nome do arquivo base)")
    parser.add_argument("--stroke-ratio", type=float, default=0.00035, help="Espessura da borda anti-fresta proporcional a largura do viewBox (padrao: 0.00035)")
    parser.add_argument("--no-stroke", action="store_true", help="Desativa borda anti-fresta")
    parser.add_argument("--no-jpg", action="store_true", help="Nao gerar versao em JPG junto com o SVG")
    parser.add_argument("--jpg-size", type=int, default=2000, help="Resolucao do maior lado do JPG em pixels (padrao: 2000)")
    parser.add_argument("--jpg-quality", type=int, default=95, help="Qualidade do JPG 1-100 (padrao: 95)")
    parser.add_argument("--previews", action="store_true", help="Gera tambem previews PNG em <out>/previews/")
    parser.add_argument("--align", choices=["auto", "full", "bottom"], default="auto", help="Modo de alinhamento (padrao: auto)")
    parser.add_argument("--ignore", action="append", default=[], help="Regex de nomes de arquivo para ignorar na pasta de referencias")
    parser.add_argument("--browser", default=None, help="Caminho customizado do msedge.exe ou chrome.exe")
    parser.add_argument("--json", action="store_true", help="Imprime resultado em JSON para integracao com bots")
    args = parser.parse_args()

    res = recolor_batch(
        base_path=args.base,
        refs_dir=args.refs,
        out_dir=args.out,
        prefix=args.prefix,
        stroke_ratio=args.stroke_ratio,
        no_stroke=args.no_stroke,
        save_previews=args.previews,
        save_jpg=not args.no_jpg,
        jpg_size=args.jpg_size,
        jpg_quality=args.jpg_quality,
        ignore_patterns=args.ignore,
        browser_path=args.browser,
        align_mode=args.align,
    )

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        for r in res:
            print(f"[OK] {os.path.basename(r['svg'])} | ref={r['ref']} | fundo={r['bg_hex']} | paths={r['paths_direct']}/{r['paths_total']} | score={r['align_score']} | stroke={r['stroke_width']}")


if __name__ == "__main__":
    main()
