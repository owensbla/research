#!/usr/bin/env python3
"""Render crisp, hypothesis-neutral 52-layer X-Ray diagnostic heatmaps from b4d --xray JSONs.

Produces:
  1. visuals/xray_stock_strips.png         — 4 prompts x (entropy + 4 52-layer temporal heatmaps)
  2. visuals/xray_stock_layer_profiles.png — 52x32 head-gate map + layerwise stats (Full vs SWA)

Uses the unified light cream editorial palette matching visuals/wsp_causal_cascade.png.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Unified visual-xray-to-wsp editorial palette (matching figures/render.py & wsp_causal_cascade.png)
BG = (251, 248, 243)          # #fbf8f3 cream canvas
CARD = (255, 255, 255)        # #ffffff panel card
PLOT_BG = (245, 241, 234)     # #f5f1ea subtle plot fill
BORDER = (210, 203, 192)      # #d2cbc0 crisp card outline
GRID = (224, 219, 210)        # #e0dbd2 subtle gridline
NOPE_GUIDE = (196, 226, 221)  # pale teal horizontal guide at Full-Attn NoPE layers
INK = (21, 45, 65)            # #152d41 primary ink
GREY = (72, 94, 105)          # #485e69 secondary text
TEAL = (0, 111, 100)          # #006f64 helium_b5b6_4 & Full-Attn accent
TEAL_BRIGHT = (0, 152, 136)   # high-visibility NoPE marker tick
RED = (182, 59, 33)           # #b63b21 orth_ctrl_11
AMBER = (209, 116, 18)        # #d17412 orth_b5b6_4 (matched 4-site orth control)
BLUE = (56, 91, 156)          # #385b9c thinkingless_11
SLATE = (108, 122, 137)       # #6c7a89 stock baseline
SLATE_BLUE = (74, 124, 155)   # helium_safe_7
STEEL_LIGHT = (118, 150, 178) # helium_no_early_8
PLUM = (138, 86, 126)         # danger_only_4
SWA_ORANGE = (217, 119, 36)   # SWA-2048 RoPE layer dot

# Canonical arm color map shared across all visual-xray-to-wsp figures
ARM_COLORS = {
    "stock": SLATE,
    "orth_ctrl_11": RED,
    "orth_b5b6_4": AMBER,
    "thinkingless_11": BLUE,
    "helium_no_early_8": STEEL_LIGHT,
    "helium_safe_7": SLATE_BLUE,
    "helium_b5b6_4": TEAL,
    "danger_only_4": PLUM,
}


@lru_cache(None)
def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        face = ImageFont.truetype("SFNS.ttf", size)
        face.set_variation_by_name("Bold" if bold else "Medium")
        return face
    except (OSError, ValueError):
        pass
    for name in (
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "Helvetica.ttc",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_lut(stops: List[Tuple[float, Tuple[int, int, int]]]) -> np.ndarray:
    xs = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    s_pos = [s[0] for s in stops]
    for c in range(3):
        s_val = [s[1][c] for s in stops]
        lut[:, c] = np.clip(np.round(np.interp(xs, s_pos, s_val)), 0, 255).astype(np.uint8)
    return lut


LUT_VIRIDIS = make_lut([
    (0.00, (68, 1, 84)),
    (0.25, (59, 82, 139)),
    (0.50, (33, 145, 140)),
    (0.75, (94, 201, 98)),
    (1.00, (253, 231, 37)),
])

LUT_MAGMA = make_lut([
    (0.00, (12, 8, 28)),
    (0.25, (87, 22, 126)),
    (0.50, (183, 55, 121)),
    (0.75, (246, 134, 96)),
    (1.00, (252, 248, 196)),
])

LUT_INFERNO = make_lut([
    (0.00, (10, 6, 20)),
    (0.25, (92, 18, 110)),
    (0.50, (188, 55, 84)),
    (0.75, (245, 140, 18)),
    (1.00, (252, 250, 164)),
])

LUT_PLASMA = make_lut([
    (0.00, (18, 12, 130)),
    (0.25, (126, 12, 166)),
    (0.50, (204, 71, 120)),
    (0.75, (246, 148, 64)),
    (1.00, (240, 246, 42)),
])

LUT_OCEAN = make_lut([
    (0.00, (14, 28, 58)),
    (0.25, (24, 84, 134)),
    (0.50, (44, 152, 162)),
    (0.75, (142, 210, 190)),
    (1.00, (240, 250, 236)),
])

LUT_RDBU = make_lut([
    (0.00, (24, 78, 142)),
    (0.25, (116, 166, 210)),
    (0.50, (247, 244, 238)),
    (0.75, (232, 146, 110)),
    (1.00, (176, 44, 28)),
])


def array_to_rgb(mat: np.ndarray, vmin: float, vmax: float, lut: np.ndarray) -> np.ndarray:
    norm = np.clip((mat - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    idx = np.clip(np.round(norm * 255.0).astype(np.int32), 0, 255)
    return lut[idx]


def load_xray_matrices(xray_path: Path) -> dict:
    if not xray_path.is_file():
        raise FileNotFoundError(f"Required X-Ray trace missing: {xray_path}")
    with open(xray_path, "r") as f:
        d = json.load(f)
    frames = d.get("frames")
    if not isinstance(frames, list) or len(frames) == 0:
        raise ValueError(f"Missing or empty 'frames' in {xray_path}")
    n_layers = d["num_layers"]
    n_heads = d["num_heads"]
    t_len = len(frames)
    layer_is_full = np.array(d["layer_is_full"], dtype=bool)

    cos = np.zeros((n_layers, t_len), dtype=np.float32)
    gate_mean = np.zeros((n_layers, t_len), dtype=np.float32)
    gate_std = np.zeros((n_layers, t_len), dtype=np.float32)
    head_gates_3d = np.zeros((n_layers, n_heads, t_len), dtype=np.float32)
    mlp_pr = np.zeros((n_layers, t_len), dtype=np.float32)
    mlp_k90 = np.zeros((n_layers, t_len), dtype=np.float32)
    attn_rel = np.zeros((n_layers, t_len), dtype=np.float32)
    mlp_rel = np.zeros((n_layers, t_len), dtype=np.float32)
    entropy = np.zeros(t_len, dtype=np.float32)
    token_ids = np.zeros(t_len, dtype=np.int32)

    for ti, fr in enumerate(frames):
        cos[:, ti] = fr["layer_cos"]
        hg = np.array(fr["head_gates"], dtype=np.float32).reshape(n_layers, n_heads)
        head_gates_3d[:, :, ti] = hg
        gate_mean[:, ti] = hg.mean(axis=1)
        gate_std[:, ti] = hg.std(axis=1)
        mlp_pr[:, ti] = fr["mlp_pr"]
        mlp_k90[:, ti] = fr["mlp_k90_frac"]
        h_in = np.maximum(np.array(fr["h_in_norm"], dtype=np.float32), 1e-6)
        attn_rel[:, ti] = np.array(fr["attn_delta_norm"], dtype=np.float32) / h_in
        mlp_rel[:, ti] = np.array(fr["mlp_delta_norm"], dtype=np.float32) / h_in
        entropy[ti] = fr["entropy_h"]
        token_ids[ti] = fr["token_id"]

    return {
        "n_layers": n_layers,
        "n_heads": n_heads,
        "t_len": t_len,
        "layer_is_full": layer_is_full,
        "cos": cos,
        "gate_mean": gate_mean,
        "gate_std": gate_std,
        "head_gates_3d": head_gates_3d,
        "mlp_pr": mlp_pr,
        "mlp_k90": mlp_k90,
        "attn_rel": attn_rel,
        "mlp_rel": mlp_rel,
        "entropy": entropy,
        "token_ids": token_ids,
    }


def _fmt_tick(val: float) -> str:
    if abs(val) < 1e-9:
        return "0"
    if abs(val) < 0.05:
        return f"{val:+.3f}" if val < 0 else f"{val:.3f}"
    if abs(val - round(val, 1)) < 1e-6:
        return f"{val:.1f}"
    if abs(val - round(val, 2)) < 1e-6:
        return f"{val:.2f}"
    return f"{val:.3f}"


def draw_colorbar(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    lut: np.ndarray,
    vmin: float,
    vmax: float,
    font,
    text_color=INK,
    mid_color=GREY,
    fmt: str | None = None,
) -> None:
    grad = np.linspace(1.0, 0.0, h)[:, None]
    idx = np.clip(np.round(grad * 255.0).astype(np.int32), 0, 255)
    rgb = np.repeat(lut[idx], w, axis=1)
    canvas.paste(Image.fromarray(rgb, mode="RGB"), (x, y))
    draw.rectangle([x, y, x + w - 1, y + h - 1], outline=BORDER)

    def _f(v: float) -> str:
        return fmt.format(v) if fmt else _fmt_tick(v)

    draw.text((x + w + 6, y), _f(vmax), fill=text_color, font=font, anchor="lt")
    draw.text((x + w + 6, y + h // 2), _f(0.5 * (vmin + vmax)), fill=mid_color, font=font, anchor="lm")
    draw.text((x + w + 6, y + h), _f(vmin), fill=text_color, font=font, anchor="lb")


def nice_token_ticks(t_len: int) -> list[int]:
    """Consistent round ticks always ending cleanly at exact T-1 without crowding."""
    if t_len >= 750:
        step = 200
    elif t_len >= 500:
        step = 150
    elif t_len >= 200:
        step = 50
    else:
        step = 25
    last = t_len - 1
    ticks = list(range(0, t_len, step))
    if ticks[-1] != last:
        if last - ticks[-1] < step * 0.42 and len(ticks) > 1:
            ticks[-1] = last
        else:
            ticks.append(last)
    return ticks


def render_stock_strips(xray_dir: Path, out_strips: Path, out_profiles: Path) -> None:
    summary_path = xray_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Required summary missing: {summary_path}")
    with open(summary_path, "r") as f:
        summary = json.load(f)

    mats = []
    for rec in summary:
        m = load_xray_matrices(xray_dir / Path(rec["xray_path"]).name)
        m["id"] = rec["id"]
        mats.append(m)

    # ------------------------------------------------------------------
    # Figure 1: 4 prompts in a 2x2 grid, each with Entropy + 4 heatmaps
    # Generous card bottom padding, crisp README typography, zero collisions.
    # ------------------------------------------------------------------
    f_kicker = load_font(20, bold=True)
    f_title = load_font(34, bold=True)
    f_sub = load_font(20, bold=False)
    f_card = load_font(23, bold=True)
    f_lbl = load_font(19, bold=True)
    f_tick = load_font(18, bold=False)
    f_sm = load_font(16, bold=False)

    pad_outer = 36
    pad_bottom = 42
    gap_x = 28
    gap_y = 32
    header_h = 128
    cell_w = 840
    # Compute exact inner layout so card border NEVER touches ticks or axis title:
    # ent_y = 56, ent_h = 56 -> 112; +38 -> row0 = 150; 4 strips of 156 + 3 gaps of 42 = 750 -> bot = 900
    # axis ticks at 906..936, "Decode token index t" at 944..966 -> cell_h = 992 (26 px inner bottom pad!)
    strip_h = 156  # 3 px per layer (52 * 3 = 156)
    strip_gap = 42
    ent_off = 56
    ent_h = 56
    strips_top_off = ent_off + ent_h + 38  # 150
    strips_bot_off = strips_top_off + 4 * strip_h + 3 * strip_gap  # 900
    cell_h = strips_bot_off + 92  # 992

    W = pad_outer * 2 + cell_w * 2 + gap_x
    H = pad_outer + header_h + cell_h * 2 + gap_y + pad_bottom

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.text((pad_outer, 24), "PAPER   /   STOCK ACTIVATION X-RAY", fill=TEAL, font=f_kicker)
    draw.text(
        (pad_outer, 50),
        "52-Layer Per-Token Activation X-Ray (Stock INT4, High Effort, Greedy T = 0)",
        fill=INK,
        font=f_title,
    )
    draw.text(
        (pad_outer, 94),
        "Y-axis: L00 (top) to L51 (bottom); teal ticks = Full-Attn NoPE (L03, L07, ..., L51). H(t) in nats (clamped at 3.0). Independent X-scales.",
        fill=GREY,
        font=f_sub,
    )
    draw.line([(pad_outer, 130), (W - pad_outer, 130)], fill=INK, width=2)

    strip_specs = [
        ("cos(h_in, h_out)  [1.0 = smaller update]", "cos", 0.65, 1.00, LUT_MAGMA),
        ("mean sigmoid(gate_proj)  [32 heads; 0 = closed]", "gate_mean", 0.00, 0.70, LUT_VIRIDIS),
        ("SwiGLU Participation Ratio (mlp_pr)  [higher = denser]", "mlp_pr", 0.05, 0.50, LUT_INFERNO),
        ("Rel. Attn Delta  ||attn|| / ||h_in||  [higher = larger]", "attn_rel", 0.00, 0.80, LUT_OCEAN),
    ]

    for idx, m in enumerate(mats[:4]):
        gx = idx % 2
        gy = idx // 2
        ox = pad_outer + gx * (cell_w + gap_x)
        oy = pad_outer + header_h + gy * (cell_h + gap_y)

        draw.rectangle([ox, oy, ox + cell_w, oy + cell_h], fill=CARD, outline=BORDER, width=2)
        draw.text(
            (ox + 18, oy + 14),
            f"Trace {idx + 1}: {m['id']}",
            fill=INK,
            font=f_card,
        )
        draw.text(
            (ox + cell_w - 18, oy + 18),
            f"T = {m['t_len']} tok (indep. x-scale)",
            fill=TEAL,
            font=f_tick,
            anchor="rt",
        )

        plot_x = ox + 86
        plot_w = cell_w - 86 - 118
        t_len = m["t_len"]

        # Entropy sparkline at top (with explicit nats unit + 3.0 clamp note when > 3.0)
        ent_y = oy + ent_off
        draw.rectangle([plot_x, ent_y, plot_x + plot_w, ent_y + ent_h], fill=PLOT_BG, outline=BORDER)
        draw.text((plot_x - 10, ent_y + 18), "H(t)", fill=INK, font=f_lbl, anchor="rm")
        draw.text((plot_x - 10, ent_y + 40), "(nats)", fill=GREY, font=f_sm, anchor="rm")
        ent = m["entropy"]
        emax = 3.0
        pts = []
        for px in range(plot_w):
            t0 = int(px * t_len / plot_w)
            t1 = max(t0 + 1, int((px + 1) * t_len / plot_w))
            val = float(ent[t0:t1].mean())
            py = ent_y + ent_h - 3 - int(min(val / emax, 1.0) * (ent_h - 6))
            pts.append((plot_x + px, py))
        if len(pts) > 1:
            draw.line(pts, fill=BLUE, width=2)
        draw.text((plot_x + plot_w + 10, ent_y), "3.0", fill=GREY, font=f_tick, anchor="lt")
        draw.text((plot_x + plot_w + 10, ent_y + ent_h), "0.0", fill=GREY, font=f_tick, anchor="lb")
        if float(ent.max()) > emax:
            draw.text((plot_x + plot_w + 10, ent_y + ent_h // 2), "clamp", fill=GREY, font=f_sm, anchor="lm")

        # 4 stacked 52-layer heatmaps
        row_y = oy + strips_top_off
        for title, key, vmin, vmax, lut in strip_specs:
            draw.text((plot_x, row_y - 26), title, fill=INK, font=f_lbl)
            arr = m[key]
            rgb = array_to_rgb(arr, vmin, vmax, lut)
            strip_img = Image.fromarray(rgb, mode="RGB").resize(
                (plot_w, strip_h), resample=Image.Resampling.NEAREST
            )
            img.paste(strip_img, (plot_x, row_y))
            draw.rectangle([plot_x, row_y, plot_x + plot_w - 1, row_y + strip_h - 1], outline=BORDER)

            # Uniform 12-layer spacing on Y labels (L03, L15, L27, L39, L51 — all Full-Attn NoPE)
            for lyr in range(52):
                ly = row_y + lyr * 3 + 1
                if m["layer_is_full"][lyr]:
                    draw.rectangle([plot_x - 13, ly - 1, plot_x - 3, ly + 2], fill=TEAL_BRIGHT)
                elif lyr == 0:
                    draw.rectangle([plot_x - 8, ly, plot_x - 3, ly + 1], fill=GREY)
                if lyr in (3, 15, 27, 39, 51):
                    draw.text((plot_x - 17, ly), f"L{lyr:02d}", fill=TEAL, font=f_tick, anchor="rm")

            draw_colorbar(img, draw, plot_x + plot_w + 10, row_y, 16, strip_h, lut, vmin, vmax, f_tick)
            row_y += strip_h + strip_gap

        # Clean X-axis ticks well inside the card bottom border
        axis_y = oy + strips_bot_off + 6
        ticks = nice_token_ticks(t_len)
        for ti, t_val in enumerate(ticks):
            frac = t_val / max(t_len - 1, 1)
            tx = plot_x + int(round(frac * plot_w))
            draw.line([(tx, axis_y), (tx, axis_y + 7)], fill=GREY, width=2)
            anchor = "lt" if ti == 0 else ("rt" if ti == len(ticks) - 1 else "mt")
            draw.text((tx, axis_y + 11), f"{t_val}", fill=GREY, font=f_tick, anchor=anchor)
        draw.text(
            (plot_x + plot_w // 2, axis_y + 42),
            "Decode token index t",
            fill=INK,
            font=f_lbl,
            anchor="mt",
        )

    out_strips.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_strips)
    print(f"Wrote {out_strips} ({W}x{H})")

    # ------------------------------------------------------------------
    # Figure 2: 52x32 head-gate matrix + per-layer profile summary (Full vs SWA)
    # Aligned 0..0.7 mean sigmoid colorbar, explicit sigmoid(...) titles, honest truncated axis.
    # ------------------------------------------------------------------
    hg_all = np.concatenate([m["head_gates_3d"] for m in mats], axis=2)
    hg_mean = hg_all.mean(axis=2)
    hg_std = hg_all.std(axis=2)

    cos_all = np.concatenate([m["cos"] for m in mats], axis=1)
    pr_all = np.concatenate([m["mlp_pr"] for m in mats], axis=1)
    attn_all = np.concatenate([m["attn_rel"] for m in mats], axis=1)
    mlp_all = np.concatenate([m["mlp_rel"] for m in mats], axis=1)
    is_full = mats[0]["layer_is_full"]

    W2, H2 = 2080, 1080
    img2 = Image.new("RGB", (W2, H2), BG)
    d2 = ImageDraw.Draw(img2)

    d2.text((36, 24), "PAPER   /   POOLED 52-LAYER GEOMETRY", fill=TEAL, font=f_kicker)
    d2.text(
        (36, 50),
        f"52-Layer Architectural & Head-Gate Profile (Pooled Across 4 Stock Traces, N = {hg_all.shape[2]:,} Tokens)",
        fill=INK,
        font=f_title,
    )
    d2.text(
        (36, 94),
        "Left & middle: per-head sigmoid(gate_proj) mean & temporal std [52 × 32]. Right: per-layer pooled profiles.",
        fill=GREY,
        font=f_sub,
    )
    leg_x = 1230
    d2.ellipse([leg_x, 97, leg_x + 14, 111], fill=TEAL_BRIGHT)
    d2.text((leg_x + 20, 104), "Full-Attn NoPE (L03, L07, ..., L51)", fill=TEAL, font=f_lbl, anchor="lm")
    d2.ellipse([leg_x + 410, 97, leg_x + 424, 111], fill=SWA_ORANGE)
    d2.text((leg_x + 430, 104), "SWA-2048 RoPE", fill=GREY, font=f_lbl, anchor="lm")
    d2.line([(36, 128), (W2 - 36, 128)], fill=INK, width=2)

    py = 204
    ph = 780  # 15 px per layer -> bottom at 984, leaving 96 px below for ticks + axis labels

    def draw_52x32(panel_x: int, title_l1: str, title_l2: str, mat: np.ndarray, vmin: float, vmax: float, lut: np.ndarray):
        pw = 352  # 11 px per head
        d2.text((panel_x, py - 56), title_l1, fill=INK, font=f_card)
        d2.text((panel_x, py - 26), title_l2, fill=GREY, font=f_sm)
        rgb = array_to_rgb(mat, vmin, vmax, lut)
        pimg = Image.fromarray(rgb, mode="RGB").resize((pw, ph), resample=Image.Resampling.NEAREST)
        img2.paste(pimg, (panel_x, py))
        d2.rectangle([panel_x, py, panel_x + pw - 1, py + ph - 1], outline=BORDER, width=2)
        for lyr in range(52):
            ly = py + lyr * 15 + 7
            if is_full[lyr]:
                d2.rectangle([panel_x - 13, ly - 2, panel_x - 3, ly + 2], fill=TEAL_BRIGHT)
            elif lyr == 0:
                d2.rectangle([panel_x - 9, ly - 1, panel_x - 3, ly + 1], fill=GREY)
            if lyr % 4 == 3 or lyr == 0:
                d2.text(
                    (panel_x - 17, ly),
                    f"L{lyr:02d}",
                    fill=TEAL if is_full[lyr] else GREY,
                    font=f_tick,
                    anchor="rm",
                )
        for hi, h in enumerate((0, 8, 16, 24, 31)):
            hx = panel_x + h * 11 + 5
            d2.line([(hx, py + ph), (hx, py + ph + 6)], fill=GREY, width=2)
            anc = "lt" if hi == 0 else ("rt" if hi == 4 else "mt")
            d2.text((hx, py + ph + 10), f"H{h}", fill=GREY, font=f_tick, anchor=anc)
        d2.text((panel_x + pw // 2, py + ph + 38), "Head index", fill=INK, font=f_lbl, anchor="mt")
        draw_colorbar(img2, d2, panel_x + pw + 10, py, 16, ph, lut, vmin, vmax, f_tick)

    # Aligned 0..0.70 colorbar matching xray_stock_strips.png and xray_causal_diff.png
    draw_52x32(
        88,
        "Mean sigmoid(gate_proj) [52 × 32]",
        "Scale 0–0.7 (unified across figures)",
        hg_mean,
        0.0,
        0.70,
        LUT_VIRIDIS,
    )
    draw_52x32(
        578,
        "Temporal Std of sigmoid(gate_proj)",
        "[52 layers × 32 heads], scale 0–0.24",
        hg_std,
        0.0,
        0.24,
        LUT_PLASMA,
    )

    # Panel C: 4 per-layer vertical line plots with generous spacing and honest truncated-axis label
    prof_specs = [
        ("cos(h_in, h_out)", "0.6–1.0 (truncated axis)", cos_all.mean(axis=1), 0.60, 1.00, [0.60, 0.80, 1.00], True),
        ("mean(sigmoid(gate_proj))", "pooled 32 heads", hg_mean.mean(axis=1), 0.00, 0.60, [0.00, 0.30, 0.60], False),
        ("||attn|| / ||h_in||", "rel. attention delta", attn_all.mean(axis=1), 0.00, 0.80, [0.00, 0.40, 0.80], False),
        ("||mlp|| / ||h_in||", "rel. MLP delta", mlp_all.mean(axis=1), 0.00, 0.80, [0.00, 0.40, 0.80], False),
    ]
    base_x = 1104
    sub_w = 188
    sub_gap = 52
    for lyr in range(52):
        ly = py + lyr * 15 + 7
        if lyr % 4 == 3 or lyr == 0:
            d2.text(
                (base_x - 14, ly),
                f"L{lyr:02d}",
                fill=TEAL if is_full[lyr] else GREY,
                font=f_tick,
                anchor="rm",
            )

    f_prof_title = load_font(17, bold=True)
    f_prof_sub = load_font(16, bold=False)
    f_prof_sub_bold = load_font(16, bold=True)

    for pi, (ptitle, psub, mean_v, vmin, vmax, ticks, is_trunc) in enumerate(prof_specs):
        sx = base_x + pi * (sub_w + sub_gap)
        d2.text((sx, py - 54), ptitle, fill=INK, font=f_prof_title)
        d2.text(
            (sx, py - 28),
            psub,
            fill=AMBER if is_trunc else GREY,
            font=f_prof_sub_bold if is_trunc else f_prof_sub,
        )
        d2.rectangle([sx, py, sx + sub_w, py + ph], fill=CARD, outline=BORDER, width=2)

        # Horizontal faint teal guides at Full-Attention NoPE layers
        for lyr in range(52):
            if is_full[lyr]:
                ly = py + lyr * 15 + 7
                for dx in range(sx + 4, sx + sub_w - 4, 10):
                    d2.line([(dx, ly), (min(dx + 5, sx + sub_w - 4), ly)], fill=NOPE_GUIDE, width=1)

        # Vertical gridlines + non-colliding edge-aligned X-ticks
        for ti, tval in enumerate(ticks):
            frac = (tval - vmin) / max(vmax - vmin, 1e-9)
            gx = sx + int(round(frac * sub_w))
            if 0.0 < frac < 1.0:
                d2.line([(gx, py + 1), (gx, py + ph - 1)], fill=GRID, width=1)
            d2.line([(gx, py + ph), (gx, py + ph + 6)], fill=GREY, width=2)
            anchor = "lt" if ti == 0 else ("rt" if ti == len(ticks) - 1 else "mt")
            d2.text((gx, py + ph + 10), _fmt_tick(tval), fill=GREY, font=f_tick, anchor=anchor)

        # Curve + Full vs SWA dots
        prev_pt = None
        for lyr in range(52):
            ly = py + lyr * 15 + 7
            norm_x = max(0.0, min(1.0, (float(mean_v[lyr]) - vmin) / max(vmax - vmin, 1e-9)))
            px = sx + int(round(norm_x * sub_w))
            if prev_pt is not None:
                d2.line([prev_pt, (px, ly)], fill=SLATE, width=2)
            prev_pt = (px, ly)
            col = TEAL_BRIGHT if is_full[lyr] else SWA_ORANGE
            r = 5 if is_full[lyr] else 3
            d2.ellipse([px - r, ly - r, px + r, ly + r], fill=col, outline=CARD if is_full[lyr] else None)

    d2.text(
        (base_x + (4 * sub_w + 3 * sub_gap) // 2, py + ph + 38),
        "Pooled layerwise value (N = 2,922 tokens)",
        fill=INK,
        font=f_lbl,
        anchor="mt",
    )

    out_profiles.parent.mkdir(parents=True, exist_ok=True)
    img2.save(out_profiles)
    print(f"Wrote {out_profiles} ({W2}x{H2})")

    # Clean numeric layer stats JSON for repro/
    stats = {
        "n_tokens_total": int(hg_all.shape[2]),
        "per_layer": [],
    }
    for lyr in range(52):
        stats["per_layer"].append({
            "layer": lyr,
            "is_full_attention": bool(is_full[lyr]),
            "cos_mean": round(float(cos_all[lyr].mean()), 4),
            "cos_std": round(float(cos_all[lyr].std()), 4),
            "gate_mean": round(float(hg_mean[lyr].mean()), 4),
            "gate_temporal_std": round(float(hg_std[lyr].mean()), 4),
            "gate_max_head": round(float(hg_mean[lyr].max()), 4),
            "gate_min_head": round(float(hg_mean[lyr].min()), 4),
            "mlp_pr_mean": round(float(pr_all[lyr].mean()), 4),
            "attn_rel_mean": round(float(attn_all[lyr].mean()), 4),
            "mlp_rel_mean": round(float(mlp_all[lyr].mean()), 4),
        })
    stats_path = xray_dir / "layer_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Wrote {stats_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xray-dir", required=True)
    ap.add_argument("--out-strips", required=True)
    ap.add_argument("--out-profiles", required=True)
    args = ap.parse_args()
    render_stock_strips(Path(args.xray_dir), Path(args.out_strips), Path(args.out_profiles))


if __name__ == "__main__":
    main()
