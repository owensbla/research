#!/usr/bin/env python3
"""Render Before-vs-After Causal X-Ray Visual Diff figures (Stock vs WSP vs Orthogonal Controls).

Produces `visuals/xray_causal_diff.png` and `repro/xray/causal_diff_stats.json`:
  - Top: Strictly pixel-aligned shared-X-axis temporal strips (H(t) [0..3 nats] + mean
    sigmoid(gate_proj) [0..0.70]) with high-contrast white-outlined crimson dashed <|eom|>
    markers and a dedicated right-hand colorbar gutter outside the plot track.
  - Bottom: Zero-confound matched-prefix 52x32 signed mean Δ sigmoid(gate_proj) heatmaps
    (tightened symmetric scale ±0.005 with explicit clipped notice and per-panel max |Δ|)
    plus per-layer mean |Δ sigmoid(gate_proj)| cascade curves with inline ratio formula.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render_xray_strips import (
    ARM_COLORS,
    BG,
    BLUE,
    BORDER,
    CARD,
    GRID,
    GREY,
    INK,
    LUT_RDBU,
    LUT_VIRIDIS,
    PLOT_BG,
    TEAL,
    TEAL_BRIGHT,
    array_to_rgb,
    draw_colorbar,
    load_font,
    load_xray_matrices,
    nice_token_ticks,
)

SHORT_ARM_NAMES = {
    "stock": "Stock INT4 (0 sites)",
    "thinkingless_11": "Thinkingless (11 sites)",
    "helium_b5b6_4": "Helium B5+B6 (4 sites)",
    "orth_b5b6_4": "Orth Ctrl 4-site (L27–39)",
    "orth_ctrl_11": "Orth Ctrl 11-site",
}

HEATMAP_ARM_NAMES = {
    "thinkingless_11": "Thinkingless (11)",
    "helium_b5b6_4": "Helium B5+B6 (4)",
    "orth_b5b6_4": "Orth Ctrl (4)",
    "orth_ctrl_11": "Orth Ctrl (11)",
}

EOM_CRIMSON = (224, 24, 72)


def compute_matched_prefix_deltas(
    stock_data: dict, arm_data: dict, prompt_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return (signed_mean_dhg [52,32], abs_mean_dhg [52,32], n_identical_tokens)."""
    dhg_list = []
    n_total = 0
    for pid in prompt_ids:
        sm = stock_data[pid]
        am = arm_data[pid]
        n_min = min(sm["t_len"], am["t_len"])
        t_div = n_min
        for i in range(n_min):
            if int(sm["token_ids"][i]) != int(am["token_ids"][i]):
                t_div = i
                break
        n_ident = min(t_div + 1, n_min)
        dhg = am["head_gates_3d"][:, :, :n_ident] - sm["head_gates_3d"][:, :, :n_ident]
        dhg_list.append(dhg)
        n_total += n_ident
    cat = np.concatenate(dhg_list, axis=2)  # [52, 32, N_ident]
    return cat.mean(axis=2), np.abs(cat).mean(axis=2), n_total


def draw_eom_dashed_marker(draw: ImageDraw.ImageDraw, x: int, y0: int, y1: int) -> None:
    """High-contrast white-outlined crimson dashed vertical marker legible over viridis."""
    dash_len = 8
    gap_len = 5
    y = y0
    while y < y1:
        y_end = min(y + dash_len, y1)
        draw.line([(x, y), (x, y_end)], fill=(255, 255, 255), width=5)
        draw.line([(x, y), (x, y_end)], fill=EOM_CRIMSON, width=3)
        y += dash_len + gap_len


def render_causal_diff(
    stock_dir: Path,
    arm_dirs: list[tuple[str, Path]],
    prompt_ids: list[str],
    out_png: Path,
    out_json: Path,
) -> None:
    all_arms = [("stock", stock_dir)] + arm_dirs
    data: dict[str, dict[str, dict]] = {}
    summaries: dict[str, dict[str, dict]] = {}
    for arm_name, d in all_arms:
        summary_path = d / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Required X-Ray summary missing for {arm_name}: {summary_path}")
        with open(summary_path) as f:
            slist = json.load(f)
        summaries[arm_name] = {r["id"]: r for r in slist}
        data[arm_name] = {}
        for pid in prompt_ids:
            if pid not in summaries[arm_name]:
                raise KeyError(f"Prompt {pid} missing from {summary_path}")
            data[arm_name][pid] = load_xray_matrices(d / f"{pid}_xray.json")

    f_kicker = load_font(22, bold=True)
    f_title = load_font(34, bold=True)
    f_sub = load_font(20, bold=False)
    f_card = load_font(24, bold=True)
    f_lbl = load_font(21, bold=True)
    f_tick = load_font(20, bold=False)
    f_sm = load_font(19, bold=False)

    n_arms = len(all_arms)
    non_stock = [a for a, _ in all_arms if a != "stock"]
    n_non_stock = len(non_stock)
    n_prompts = len(prompt_ids)

    pad = 32
    header_h = 132
    col_gap = 24
    W = 1840
    col_w = (W - 2 * pad - (n_prompts - 1) * col_gap) // n_prompts

    arm_block_h = 172
    top_sec_h = 62 + n_arms * arm_block_h + 72
    bot_sec_h = 780
    H = pad + header_h + top_sec_h + 26 + bot_sec_h + pad

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.text((pad, 20), "PAPER   /   CAUSAL ACTIVATION DIFF & MATCHED-PREFIX CASCADE", fill=TEAL, font=f_kicker)
    draw.text(
        (pad, 48),
        "Before-vs-After 52-Layer X-Ray Diff (Stock vs. WSP vs. 4-Site & 11-Site Controls)",
        fill=INK,
        font=f_title,
    )
    draw.text(
        (pad, 92),
        "Top: shared-X strips (H(t) 0–3 nats clamped + mean σ(gate_proj) 0–0.7; dashed line = <|eom|>). Bottom: matched-prefix Δσ(gate_proj).",
        fill=GREY,
        font=f_sub,
    )
    draw.line([(pad, 130), (W - pad, 130)], fill=INK, width=2)

    # --- Top section: aligned temporal strips with dedicated colorbar gutter ---
    top_y = pad + header_h
    for pi, pid in enumerate(prompt_ids):
        cx = pad + pi * (col_w + col_gap)
        t_max = max(data[a][pid]["t_len"] for a, _ in all_arms)
        draw.rectangle([cx, top_y, cx + col_w, top_y + top_sec_h], fill=CARD, outline=BORDER, width=2)
        draw.text(
            (cx + 18, top_y + 14),
            f"Prompt: {pid}   (shared x: 0..{t_max - 1} tokens)",
            fill=INK,
            font=f_card,
        )

        # Dedicated left label column and right colorbar gutter OUTSIDE plot_w for EVERY arm
        plot_x = cx + 102
        cbar_gutter = 128
        plot_w = col_w - 102 - cbar_gutter

        # Shared vertical colorbar spanning the full strip stack in the dedicated right gutter
        first_gy = top_y + 62 + 30 + 32 + 4
        last_gy_bot = top_y + 62 + (n_arms - 1) * arm_block_h + 30 + 32 + 4 + 94
        cbar_x = plot_x + plot_w + 38
        draw_colorbar(
            img,
            draw,
            cbar_x,
            first_gy,
            16,
            last_gy_bot - first_gy,
            LUT_VIRIDIS,
            0.0,
            0.70,
            f_tick,
        )
        # Place colorbar title cleanly at top of card (above H(t) row, well clear of "3"/"0")
        draw.text((cbar_x + 22, top_y + 62 + 12), "σ(gate)", fill=GREY, font=f_sm, anchor="mm")

        for ai, (arm_name, _) in enumerate(all_arms):
            ay = top_y + 62 + ai * arm_block_h
            m = data[arm_name][pid]
            rec = summaries[arm_name][pid]
            t_len = m["t_len"]
            eom = rec["eom_steps"][0] if rec["eom_steps"] else None
            pass_str = "PASS" if rec["passed"] else "FAIL"
            arm_col = ARM_COLORS.get(arm_name, INK)
            disp_name = SHORT_ARM_NAMES.get(arm_name, arm_name)

            # Swatch + arm header
            draw.rectangle([plot_x, ay + 3, plot_x + 15, ay + 18], fill=arm_col)
            draw.text(
                (plot_x + 22, ay + 11),
                f"{disp_name}:  T = {t_len}  (<|eom|> = {eom}, {pass_str})",
                fill=arm_col if arm_name in ("helium_b5b6_4", "orth_b5b6_4", "orth_ctrl_11") else INK,
                font=f_lbl,
                anchor="lm",
            )

            # Entropy sparkline with explicit nats unit
            ey = ay + 30
            eh = 32
            draw.rectangle([plot_x, ey, plot_x + plot_w, ey + eh], fill=PLOT_BG, outline=BORDER)
            draw.text((plot_x - 8, ey + eh // 2), "H(t) nats", fill=GREY, font=f_sm, anchor="rm")
            if ai == 0:
                draw.text((plot_x + plot_w + 7, ey - 2), "3", fill=GREY, font=f_sm, anchor="lt")
                draw.text((plot_x + plot_w + 7, ey + eh + 2), "0", fill=GREY, font=f_sm, anchor="lb")
            active_w = max(2, int(round(plot_w * t_len / t_max)))
            ent = m["entropy"]
            pts = []
            for px in range(active_w):
                t0 = int(px * t_len / active_w)
                t1 = max(t0 + 1, int((px + 1) * t_len / active_w))
                v = float(ent[t0:t1].mean())
                py = ey + eh - 2 - int(min(v / 3.0, 1.0) * (eh - 4))
                pts.append((plot_x + px, py))
            if len(pts) > 1:
                draw.line(pts, fill=BLUE, width=2)

            # 52-layer gate_mean strip (identical plot_w across every arm!)
            gy = ey + eh + 4
            gh = 94
            draw.rectangle([plot_x, gy, plot_x + plot_w, gy + gh], fill=PLOT_BG, outline=BORDER)
            rgb = array_to_rgb(m["gate_mean"], 0.0, 0.70, LUT_VIRIDIS)
            simg = Image.fromarray(rgb, mode="RGB").resize((active_w, gh), resample=Image.Resampling.NEAREST)
            img.paste(simg, (plot_x, gy))
            draw.line([(plot_x + active_w, ey), (plot_x + active_w, gy + gh)], fill=BORDER, width=1)

            # High-contrast <|eom|> marker (white-outlined crimson dashed line)
            if eom is not None:
                ex = plot_x + int(round(plot_w * eom / t_max))
                draw_eom_dashed_marker(draw, ex, ey, gy + gh)

            for lyr in (0, 27, 51):
                ly = gy + (8 if lyr == 0 else (gh - 8 if lyr == 51 else int(round(lyr * (gh - 1) / 51))))
                draw.text((plot_x - 8, ly), f"L{lyr:02d}", fill=GREY, font=f_sm, anchor="rm")

        # Shared X-axis ticks at bottom of column (consistent end tick on BOTH prompts)
        ax_y = top_y + 62 + n_arms * arm_block_h + 6
        ticks = nice_token_ticks(t_max)
        for ti, tv in enumerate(ticks):
            tx = plot_x + int(round(plot_w * tv / max(t_max - 1, 1)))
            draw.line([(tx, ax_y), (tx, ax_y + 6)], fill=GREY, width=2)
            anchor = "lt" if ti == 0 else ("rt" if ti == len(ticks) - 1 else "mt")
            draw.text((tx, ax_y + 10), f"{tv}", fill=GREY, font=f_tick, anchor=anchor)
        draw.text((plot_x + plot_w // 2, ax_y + 38), "Shared decode token index t", fill=INK, font=f_lbl, anchor="mt")

    # --- Bottom section: ZERO-CONFOUND Matched-Prefix 52x32 Signed Mean Δ sigmoid(gate_proj) + Cascade ---
    bot_y = top_y + top_sec_h + 26
    draw.rectangle([pad, bot_y, W - pad, bot_y + bot_sec_h], fill=CARD, outline=BORDER, width=2)
    draw.text(
        (pad + 18, bot_y + 14),
        "Zero-Confound Matched-Prefix Signed Mean Δ σ(gate_proj)  (Arm − Stock on bit-identical inputs [0..t_diverge])",
        fill=INK,
        font=f_card,
    )
    draw.text(
        (pad + 18, bot_y + 48),
        "Heatmaps: signed mean Δ σ(gate_proj), shared scale clipped at ±0.005 (teal left ticks = Full-Attn NoPE). Right: per-head |Δ| cascade.",
        fill=GREY,
        font=f_tick,
    )

    map_w = 192  # 6 px per head
    map_h = 520  # 10 px per layer
    map_y = bot_y + 166
    map_step = 236 if n_non_stock == 4 else 280
    vlim = 0.005
    diff_stats = {}
    abs_curves = {}

    for i, arm_name in enumerate(non_stock):
        dhg_signed, dhg_abs, n_id = compute_matched_prefix_deltas(data["stock"], data[arm_name], prompt_ids)
        abs_curves[arm_name] = dhg_abs.mean(axis=1)  # [52]
        max_abs_cell = float(np.abs(dhg_signed).max())

        mx = pad + 72 + i * map_step
        arm_col = ARM_COLORS.get(arm_name, INK)
        disp = HEATMAP_ARM_NAMES.get(arm_name, SHORT_ARM_NAMES.get(arm_name, arm_name))
        draw.rectangle([mx, map_y - 78, mx + 14, map_y - 64], fill=arm_col)
        draw.text((mx + 20, map_y - 71), disp, fill=INK, font=f_lbl, anchor="lm")
        draw.text((mx, map_y - 44), f"N = {n_id} ident. inputs", fill=GREY, font=f_sm, anchor="lm")
        clip_tag = " (clip)" if max_abs_cell > vlim else ""
        draw.text(
            (mx, map_y - 18),
            f"max |Δ| = {max_abs_cell:.4f}{clip_tag}",
            fill=TEAL if arm_name == "helium_b5b6_4" else GREY,
            font=f_sm,
            anchor="lm",
        )

        rgb = array_to_rgb(dhg_signed, -vlim, vlim, LUT_RDBU)
        pimg = Image.fromarray(rgb, mode="RGB").resize((map_w, map_h), resample=Image.Resampling.NEAREST)
        img.paste(pimg, (mx, map_y))
        draw.rectangle([mx, map_y, mx + map_w - 1, map_y + map_h - 1], outline=BORDER, width=2)

        for lyr in range(52):
            ly = map_y + lyr * 10 + 5
            if lyr % 4 == 3:
                draw.rectangle([mx - 10, ly - 1, mx - 3, ly + 2], fill=TEAL_BRIGHT)
            elif lyr == 0:
                draw.rectangle([mx - 7, ly, mx - 3, ly + 1], fill=GREY)
            if i == 0 and lyr in (0, 11, 27, 39, 47, 51):
                draw.text(
                    (mx - 14, ly),
                    f"L{lyr:02d}",
                    fill=TEAL if lyr in (27, 39, 47) else GREY,
                    font=f_tick,
                    anchor="rm",
                )
        for hi, h in enumerate((0, 10, 20, 31)):
            hx = mx + h * (map_w // 32) + 3
            draw.line([(hx, map_y + map_h), (hx, map_y + map_h + 6)], fill=GREY, width=2)
            anc = "lt" if hi == 0 else ("rt" if hi == 3 else "mt")
            draw.text((hx, map_y + map_h + 10), f"H{h}", fill=GREY, font=f_sm, anchor=anc)
        draw.text((mx + map_w // 2, map_y + map_h + 38), "Head index", fill=INK, font=f_sm, anchor="mt")

        l_abs = dhg_abs.mean(axis=1)
        l_sgn = dhg_signed.mean(axis=1)
        top_l = np.argsort(l_abs)[::-1][:8]
        diff_stats[arm_name] = {
            "matched_identical_tokens": int(n_id),
            "L00_L26_mean_abs_dgate": round(float(l_abs[:27].mean()), 6),
            "L27_L39_mean_abs_dgate": round(float(l_abs[27:40].mean()), 6),
            "L40_L51_mean_abs_dgate": round(float(l_abs[40:].mean()), 6),
            "L47_mean_abs_dgate": round(float(l_abs[47]), 6),
            "L51_mean_abs_dgate": round(float(l_abs[51]), 6),
            "late_over_core_ratio": round(float(l_abs[40:].mean() / max(l_abs[27:40].mean(), 1e-9)), 4),
            "top_abs_shifted_layers": [
                {
                    "layer": int(l),
                    "is_full": bool(l % 4 == 3),
                    "abs_dgate": round(float(l_abs[l]), 6),
                    "signed_dgate": round(float(l_sgn[l]), 6),
                }
                for l in top_l
            ],
        }

    # Single shared ±0.005 RdBu colorbar to the right of the 4 heatmaps
    last_mx = pad + 72 + (n_non_stock - 1) * map_step
    cbar_mx = last_mx + map_w + 14
    draw.text((cbar_mx + 22, map_y - 18), "Δσ(gate)", fill=GREY, font=f_sm, anchor="mm")
    draw_colorbar(
        img,
        draw,
        cbar_mx,
        map_y,
        16,
        map_h,
        LUT_RDBU,
        -vlim,
        vlim,
        f_sm,
    )

    # Rightmost panel: Per-layer mean |Δ sigmoid(gate_proj)| cascade curve with explicit formula
    curve_x = cbar_mx + 168
    curve_w = W - pad - curve_x - 20
    if curve_w >= 260:
        draw.text((curve_x, map_y - 71), "Per-Layer Mean |Δ σ(gate_proj)| Cascade", fill=INK, font=f_lbl, anchor="lm")
        draw.text((curve_x, map_y - 44), "Ratio = L40–51 / L27–39 mean |Δgate|", fill=TEAL, font=f_sm, anchor="lm")
        draw.text((curve_x, map_y - 18), "(per-head abs delta avoids sign cancellation)", fill=GREY, font=f_sm, anchor="lm")
        draw.rectangle([curve_x, map_y, curve_x + curve_w, map_y + map_h], fill=PLOT_BG, outline=BORDER, width=2)

        # Highlight L27–L39 edited window and L47 unedited peak
        draw.rectangle(
            [curve_x + 2, map_y + 27 * 10, curve_x + curve_w - 2, map_y + 40 * 10],
            fill=(232, 243, 240),
        )
        draw.line(
            [(curve_x + 2, map_y + 47 * 10 + 5), (curve_x + curve_w - 2, map_y + 47 * 10 + 5)],
            fill=TEAL_BRIGHT,
            width=2,
        )

        # Align x=0.000 directly with the inner left spine so L00–L26 zero lines align flush with tick 0.000
        x0 = curve_x + 2
        x_span = curve_w - 10
        lim = 0.008
        for ti, val in enumerate((0.0, 0.002, 0.004, 0.006, 0.008)):
            frac = val / lim
            gx = x0 + int(round(frac * x_span))
            if ti > 0:
                draw.line([(gx, map_y + 2), (gx, map_y + map_h - 2)], fill=GRID, width=1)
            if ti in (0, 2, 4):
                draw.line([(gx, map_y + map_h), (gx, map_y + map_h + 6)], fill=GREY, width=2)
                anchor = "lt" if ti == 0 else ("rt" if ti == 4 else "mt")
                draw.text((gx, map_y + map_h + 10), f"{val:.3f}", fill=GREY, font=f_tick, anchor=anchor)
        draw.text(
            (curve_x + curve_w // 2, map_y + map_h + 38),
            "Mean per-head |Δ σ(gate_proj)|",
            fill=INK,
            font=f_sm,
            anchor="mt",
        )

        # Y-axis labels on left edge of cascade plot
        for lyr in (0, 11, 27, 39, 47, 51):
            ly = map_y + lyr * 10 + 5
            draw.text(
                (curve_x - 10, ly),
                f"L{lyr:02d}",
                fill=TEAL if lyr in (27, 39, 47) else GREY,
                font=f_tick,
                anchor="rm",
            )

        draw.text(
            (curve_x + curve_w - 12, map_y + 27 * 10 + 10),
            "L27–L39 edited band",
            fill=TEAL,
            font=f_sm,
            anchor="rt",
        )
        draw.text(
            (curve_x + curve_w - 12, map_y + 47 * 10 - 12),
            "L47 unedited valve",
            fill=TEAL,
            font=f_sm,
            anchor="rt",
        )

        # Plot cascade curves (canonical arm colors)
        for arm_name in non_stock:
            col = ARM_COLORS.get(arm_name, INK)
            vals = abs_curves[arm_name]
            pts = []
            for lyr in range(52):
                ly = map_y + lyr * 10 + 5
                nx = max(0.0, min(1.0, float(vals[lyr]) / lim))
                px = x0 + int(round(nx * x_span))
                pts.append((px, ly))
            w_line = 4 if arm_name in ("helium_b5b6_4", "orth_b5b6_4") else 3
            draw.line(pts, fill=col, width=w_line)

        # Non-overlapping legend box in empty upper-right corner with explicit ratio definition header
        leg_w = min(352, curve_w - 22)
        leg_h = 48 + n_non_stock * 32
        leg_x = curve_x + curve_w - leg_w - 10
        leg_y = map_y + 10
        draw.rectangle([leg_x, leg_y, leg_x + leg_w, leg_y + leg_h], fill=CARD, outline=BORDER, width=2)
        draw.text((leg_x + 12, leg_y + 18), "Arm  (L40–51 / L27–39 ratio)", fill=GREY, font=f_sm, anchor="lm")
        draw.line([(leg_x + 8, leg_y + 34), (leg_x + leg_w - 8, leg_y + 34)], fill=GRID, width=1)
        for ai, arm_name in enumerate(non_stock):
            col = ARM_COLORS.get(arm_name, INK)
            ly = leg_y + 52 + ai * 32
            draw.line([(leg_x + 12, ly), (leg_x + 36, ly)], fill=col, width=4)
            ratio = diff_stats[arm_name]["late_over_core_ratio"]
            short_lbl = {
                "thinkingless_11": f"Thinkingless 11 ({ratio:.2f}×)",
                "helium_b5b6_4": f"Helium 4-site ({ratio:.2f}×)",
                "orth_b5b6_4": f"Orth 4-site ({ratio:.2f}×)",
                "orth_ctrl_11": f"Orth 11-site ({ratio:.2f}×)",
            }.get(arm_name, f"{arm_name} ({ratio:.2f}×)")
            draw.text((leg_x + 44, ly), short_lbl, fill=INK, font=f_tick, anchor="lm")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    with open(out_json, "w") as f:
        json.dump(diff_stats, f, indent=2)
    print(f"Wrote {out_png} ({W}x{H}) and {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", required=True)
    ap.add_argument("--arm", action="append", required=True, help="name=dir")
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out-png", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    arms = []
    for spec in args.arm:
        n, d = spec.split("=", 1)
        arms.append((n, Path(d)))
    render_causal_diff(Path(args.stock_dir), arms, args.prompts, Path(args.out_png), Path(args.out_json))


if __name__ == "__main__":
    main()
