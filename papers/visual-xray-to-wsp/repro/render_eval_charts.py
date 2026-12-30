#!/usr/bin/env python3
"""Render publication-grade multi-arm causal evaluation chart PNG from wsp_8arm_eval.json (or wsp_7arm_eval.json).

Uses the unified visual-xray-to-wsp light cream editorial palette and canonical arm colors matching
`visuals/wsp_causal_cascade.png`, with explicit X-axis ticks, polarity cues, X-scale
difference callout, accurate stacked-bar + dashed-vertical-line legend swatches, and
self-contained plain-English glosses.
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
from render_xray_strips import (
    ARM_COLORS,
    BG,
    BORDER,
    CARD,
    GRID,
    GREY,
    INK,
    PLOT_BG,
    RED,
    SLATE,
    TEAL,
    load_font,
)


def _lighten(col: tuple[int, int, int], mix: float = 0.52) -> tuple[int, int, int]:
    return tuple(min(255, int(round(c * (1.0 - mix) + 245 * mix))) for c in col)


def render_eval_charts(eval_json: Path, out_png: Path) -> None:
    if not eval_json.is_file():
        raise FileNotFoundError(f"Required evaluation JSON missing: {eval_json}")
    with open(eval_json) as f:
        d = json.load(f)
    summary = d["summary"]
    efforts = d["config"]["efforts"]

    arm_order = [
        ("stock", "Stock INT4 (0 sites)", ARM_COLORS["stock"]),
        ("orth_ctrl_11", "Orthogonal Ctrl (11 sites)", ARM_COLORS["orth_ctrl_11"]),
        ("orth_b5b6_4", "Orthogonal Ctrl (4 sites, L27–39)*", ARM_COLORS["orth_b5b6_4"]),
        ("thinkingless_11", "Thinkingless Full (11 sites)", ARM_COLORS["thinkingless_11"]),
        ("helium_no_early_8", "Helium No-Early (8 sites)", ARM_COLORS["helium_no_early_8"]),
        ("helium_safe_7", "Helium Safe Core (7 sites)", ARM_COLORS["helium_safe_7"]),
        ("helium_b5b6_4", "Helium B5+B6 Core (4 sites, L27–39)", ARM_COLORS["helium_b5b6_4"]),
        ("danger_only_4", "Danger Complement (4 sites, L3,7,11,51)", ARM_COLORS["danger_only_4"]),
    ]
    arms = [(k, lbl, col) for k, lbl, col in arm_order if k in summary[efforts[0]]]
    n_arms = len(arms)

    f_kicker = load_font(20, bold=True)
    f_title = load_font(33, bold=True)
    f_sub = load_font(19, bold=False)
    f_card = load_font(23, bold=True)
    f_lbl = load_font(18, bold=True)
    f_body = load_font(18, bold=False)
    f_sm = load_font(16, bold=False)

    pad = 36
    header_h = 148
    row_h = 84
    col_w = 924
    col_gap = 32
    W = pad * 2 + col_w * 2 + col_gap
    box_h = 114 + n_arms * row_h + 68
    footer_h = 98  # Generous room for two-line footnote (>= 32 px bottom margin)
    H = pad + header_h + box_h + footer_h

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.text((pad, 22), f"PAPER   /   {n_arms}-ARM CAUSAL ABLATION", fill=TEAL, font=f_kicker)
    draw.text(
        (pad, 48),
        f"{n_arms}-Arm Causal WSP Ablation on Muse-Glimmer-1.5-30B-INT4 (12-Prompt Oracle Suite)",
        fill=INK,
        font=f_title,
    )
    draw.text(
        (pad, 92),
        "Greedy T = 0, seed = 42, max_tokens = 2048, DFlash-2 (block-diffusion speculative decoding). All 12 prompts (9 multi-step + 3 short direct-answer canaries).",
        fill=GREY,
        font=f_sub,
    )

    # Compact visual legend swatches (including an actual dashed vertical line swatch!)
    ly_leg = 124
    draw.rectangle([pad, ly_leg, pad + 24, ly_leg + 16], fill=SLATE)
    draw.text((pad + 32, ly_leg + 8), "Solid bar (arm color) = thinking tokens", fill=INK, font=f_body, anchor="lm")

    cap_x = pad + 392
    draw.rectangle([cap_x, ly_leg, cap_x + 24, ly_leg + 16], fill=_lighten(SLATE), outline=SLATE)
    draw.text((cap_x + 32, ly_leg + 8), "Light cap = final answer tokens", fill=INK, font=f_body, anchor="lm")

    # Actual dashed vertical line swatch matching the vertical dashed baseline in both panels
    dash_x = pad + 724
    for dy in (ly_leg - 3, ly_leg + 5, ly_leg + 13):
        draw.line([(dash_x, dy), (dash_x, dy + 4)], fill=SLATE, width=3)
    draw.text((dash_x + 14, ly_leg + 8), "Dashed vertical line = Stock INT4 baseline", fill=GREY, font=f_body, anchor="lm")
    draw.line([(pad, 154), (W - pad, 154)], fill=INK, width=2)

    panel_scales = {
        "high": (800, [0, 200, 400, 600, 800], None),
        "low": (300, [0, 100, 200, 300], "Note: ~2.7× zoomed x-axis (0–300 vs 0–800)"),
    }

    for ei, eff in enumerate(efforts[:2]):
        ox = pad + ei * (col_w + col_gap)
        oy = pad + header_h
        draw.rectangle([ox, oy, ox + col_w, oy + box_h], fill=CARD, outline=BORDER, width=2)

        s_eff = summary[eff]
        stock_tot = s_eff["stock"]["mean_total_tokens"]
        max_observed = max(s_eff[k]["mean_total_tokens"] for k, _, _ in arms)
        x_max_default, x_ticks, scale_note = panel_scales.get(eff, (800, [0, 200, 400, 600, 800], None))
        x_max = max(x_max_default, int((max_observed + 99) // 100 * 100))
        if x_max > x_max_default:
            step = 200 if x_max >= 600 else 100
            x_ticks = list(range(0, x_max + 1, step))

        draw.text(
            (ox + 20, oy + 16),
            f'reasoning_effort = "{eff}"  (all 12 prompts)',
            fill=INK,
            font=f_card,
        )
        draw.text(
            (ox + col_w - 20, oy + 20),
            "← fewer tokens is better",
            fill=TEAL,
            font=f_lbl,
            anchor="rt",
        )
        if scale_note:
            badge_x0 = ox + 20
            badge_y0 = oy + 48
            draw.rectangle([badge_x0, badge_y0, badge_x0 + 402, badge_y0 + 28], fill=(253, 240, 232), outline=RED)
            draw.text((badge_x0 + 10, badge_y0 + 14), scale_note, fill=RED, font=f_sm, anchor="lm")
        else:
            draw.text(
                (ox + 20, oy + 62),
                "Full reasoning budget (0–800 mean tokens/prompt)",
                fill=GREY,
                font=f_sm,
                anchor="lm",
            )

        label_w = 342
        readout_w = 248
        bar_x = ox + label_w
        bar_max_w = col_w - label_w - readout_w - 16
        top_bars_y = oy + 108
        bot_bars_y = top_bars_y + n_arms * row_h

        # Vertical X-axis gridlines & explicit numeric ticks
        for ti, tv in enumerate(x_ticks):
            gx = bar_x + int(round((tv / x_max) * bar_max_w))
            draw.line([(gx, top_bars_y - 6), (gx, bot_bars_y - 10)], fill=GRID, width=1)
            draw.line([(gx, bot_bars_y - 10), (gx, bot_bars_y - 3)], fill=GREY, width=2)
            anchor = "lt" if ti == 0 else ("rt" if ti == len(x_ticks) - 1 else "mt")
            draw.text((gx, bot_bars_y + 2), f"{tv}", fill=GREY, font=f_sm, anchor=anchor)
        draw.text(
            (bar_x + bar_max_w // 2, bot_bars_y + 28),
            "Mean generated tokens per prompt",
            fill=INK,
            font=f_lbl,
            anchor="mt",
        )

        # Stock reference vertical dashed line
        stock_x = bar_x + int(round((stock_tot / x_max) * bar_max_w))
        for dy in range(top_bars_y - 12, bot_bars_y - 10, 10):
            draw.line([(stock_x, dy), (stock_x, min(dy + 5, bot_bars_y - 10))], fill=SLATE, width=2)
        draw.text((stock_x, top_bars_y - 18), f"Stock {stock_tot:.0f}", fill=SLATE, font=f_sm, anchor="mb")

        row_y = top_bars_y
        stock_tot_sum = s_eff["stock"]["total_gen_tokens"]
        for k, lbl, col in arms:
            st = s_eff[k]
            think_t = st["mean_think_tokens"]
            tot_t = st["mean_total_tokens"]
            delta_pct = (st["total_gen_tokens"] - stock_tot_sum) / max(stock_tot_sum, 1) * 100.0
            w_think = int(round((think_t / x_max) * bar_max_w))
            w_tot = int(round((tot_t / x_max) * bar_max_w))

            is_highlight = k in ("helium_b5b6_4", "orth_b5b6_4", "orth_ctrl_11")
            draw.text(
                (ox + 20, row_y + 12),
                lbl,
                fill=col if is_highlight else INK,
                font=f_lbl if is_highlight else f_body,
            )

            acc_ok = st["passed"] == st["n"]
            acc_col = TEAL if acc_ok else RED
            trunc_str = "0 truncations" if st["trunc_count"] == 0 else f"{st['trunc_count']} trunc"
            acc_txt = f"acc {st['passed']}/{st['n']} ({st['accuracy']*100:.0f}%) · {trunc_str}"
            draw.text((ox + 20, row_y + 38), acc_txt, fill=acc_col, font=f_sm)

            # Bar track
            bar_top = row_y + 12
            bar_bot = row_y + 54
            draw.rectangle([bar_x, bar_top, bar_x + bar_max_w, bar_bot], fill=PLOT_BG, outline=BORDER)
            if w_think > 0:
                draw.rectangle([bar_x, bar_top, bar_x + w_think, bar_bot], fill=col)
            if w_tot > w_think:
                draw.rectangle([bar_x + w_think, bar_top, bar_x + w_tot, bar_bot], fill=_lighten(col))

            # Right-side metric readout (neutral ink on low-effort near-zero deltas to avoid polarity friction)
            tx = bar_x + bar_max_w + 14
            delta_str = "baseline" if k == "stock" else f"{delta_pct:+.1f}%"
            readout_col = (col if is_highlight else INK) if eff == "high" else INK
            draw.text(
                (tx, row_y + 12),
                f"{tot_t:.1f} tok  ({delta_str})",
                fill=readout_col,
                font=f_lbl if (is_highlight and eff == "high") else f_body,
            )
            draw.text(
                (tx, row_y + 38),
                f"DFlash-2: {st['dflash_avg_emit']:.2f} tok/step",
                fill=GREY,
                font=f_sm,
            )

            row_y += row_h

    # Generous outer bottom margin (>= 32 px from canvas edge) with explicit separate-session footnote
    same_sess = d.get("same_session_4site_wall_s", {}).get("high", {})
    if same_sess and "helium_b5b6_4" in same_sess and "orth_b5b6_4" in same_sess and "stock" in same_sess:
        h_s, o_s, s_s = same_sess["helium_b5b6_4"], same_sess["orth_b5b6_4"], same_sess["stock"]
        sess_note = (
            f"* Orthogonal Ctrl (4 sites, L27–39) ran in a separate interleaved follow-up session "
            f"(same-session high-effort wall time: Helium {h_s:.2f} s vs Orth 4 {o_s:.2f} s [{(h_s/o_s-1)*100:+.1f}%] "
            f"and Stock {s_s:.2f} s; greedy T = 0 token counts matched Session 1 48/48 exactly)."
        )
    else:
        sess_note = (
            "* Orthogonal Ctrl (4 sites, L27–39) ran in a separate interleaved follow-up session "
            "(greedy T = 0 token counts matched Session 1 controls 48/48 exactly; compare wall times within session only)."
        )
    draw.text(
        (pad, pad + header_h + box_h + 24),
        sess_note,
        fill=INK,
        font=f_sm,
        anchor="lm",
    )
    draw.text(
        (pad, pad + header_h + box_h + 52),
        "At low effort, all 8 arms stay within ±1.3% of Stock; Helium B5+B6 Core and Danger Complement reach 12/12 (vs 11/12 Stock; single-item flip reported as zero regression). DFlash-2 tok/step: higher = faster.",
        fill=GREY,
        font=f_sm,
        anchor="lm",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    print(f"Wrote {out_png} ({W}x{H})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()
    render_eval_charts(Path(args.eval_json), Path(args.out_png))


if __name__ == "__main__":
    main()
