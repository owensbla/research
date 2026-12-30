#!/usr/bin/env python3
"""Zero-confound matched-prefix causal check on X-Ray JSON traces.

For each (prompt, arm), finds the exact longest identical generated token prefix
[0 .. t_div] (0-based indices; 1-based steps 1 .. t_div + 1) shared with Stock
(steps where the input token to the transformer is bit-identical), and reports:
  1. Per-head `mean(|Δgate_h|)` (avoids across-head sign cancellation; matches
     `causal_diff_stats.json` and `figures/render.py`).
  2. Head-averaged `mean(|Δ(mean_h gate_h)|)` (explicitly distinguished).
  3. Common-prefix sensitivity restricting all arms to the exact same token positions
     per prompt (`min(n_ident)` across arms: N = 164 = 114 logic + 50 math).
  4. Unrounded signed `L47 Δgate` and `L51 Δ(||attn||/||h_in||)` operands and ratios
     on BOTH the common N = 164 prefix AND full per-arm prefixes (191 vs 232).

All ratios are computed from unrounded float64 means and return `None` when the
denominator is zero.
"""

import json
from pathlib import Path
import numpy as np

XRAY_ROOT = Path(__file__).resolve().parent / "xray"
PROMPTS = ["logic_01_knights", "math_01_modexp"]
ARMS = ["thinkingless_11", "helium_b5b6_4", "orth_b5b6_4", "orth_ctrl_11"]
FULL_ATTN_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]


def load_frames(arm_dir: str, pid: str) -> list[dict]:
    p = XRAY_ROOT / arm_dir / f"{pid}_xray.json"
    if not p.is_file():
        raise FileNotFoundError(f"Required X-Ray trace missing: {p}")
    with open(p) as f:
        data = json.load(f)
    frames = data.get("frames")
    if not isinstance(frames, list) or len(frames) == 0:
        raise ValueError(f"X-Ray trace has missing or empty 'frames': {p}")
    return frames


def safe_ratio(num: float, den: float, digits: int = 4) -> float | None:
    """Divide unrounded operands; return None instead of 0.0 when denominator is 0."""
    if den == 0.0:
        return None
    return round(float(num / den), digits)


def main() -> None:
    stock_frames = {pid: load_frames("stock_high", pid) for pid in PROMPTS}
    arm_frames = {arm: {pid: load_frames(f"{arm}_high", pid) for pid in PROMPTS} for arm in ARMS}

    # Determine identical-input prefix length per (arm, prompt)
    n_ident_map: dict[str, dict[str, int]] = {arm: {} for arm in ARMS}
    t_div_map: dict[str, dict[str, int]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for pid in PROMPTS:
            sf = stock_frames[pid]
            af = arm_frames[arm][pid]
            n_min = min(len(sf), len(af))
            t_div = n_min
            for i in range(n_min):
                if sf[i]["token_id"] != af[i]["token_id"]:
                    t_div = i
                    break
            t_div_map[arm][pid] = t_div
            # 0-based indices 0..t_div-1 had identical output tokens; index t_div (1-based step t_div+1)
            # ALSO received the identical input token.
            n_ident_map[arm][pid] = min(t_div + 1, n_min)

    common_n = {pid: min(n_ident_map[arm][pid] for arm in ARMS) for pid in PROMPTS}
    common_total = sum(common_n.values())
    if common_total <= 0:
        raise ValueError(f"Invalid common prefix length: {common_n}")

    report: dict = {}
    raw_signed: dict[str, dict[str, dict[str, float]]] = {}

    for arm in ARMS:
        arm_res: dict = {"per_prompt": {}, "pooled_identical_tokens": 0}
        dcos_all, dattn_all, dgate_layer_all, dgate_head_all, dpr_all = [], [], [], [], []
        dgate_head_common_all, dgate_layer_common_all, dattn_common_all = [], [], []

        for pid in PROMPTS:
            sf = stock_frames[pid]
            af = arm_frames[arm][pid]
            t_div = t_div_map[arm][pid]
            n_ident = n_ident_map[arm][pid]
            cn = common_n[pid]
            if cn > n_ident:
                raise ValueError(f"Common prefix {cn} exceeds arm prefix {n_ident} for {arm}/{pid}")

            s_cos = np.array([fr["layer_cos"] for fr in sf[:n_ident]], dtype=np.float64)
            a_cos = np.array([fr["layer_cos"] for fr in af[:n_ident]], dtype=np.float64)
            s_hin = np.maximum(np.array([fr["h_in_norm"] for fr in sf[:n_ident]], dtype=np.float64), 1e-6)
            a_hin = np.maximum(np.array([fr["h_in_norm"] for fr in af[:n_ident]], dtype=np.float64), 1e-6)
            s_attn = np.array([fr["attn_delta_norm"] for fr in sf[:n_ident]], dtype=np.float64) / s_hin
            a_attn = np.array([fr["attn_delta_norm"] for fr in af[:n_ident]], dtype=np.float64) / a_hin

            s_hg = np.array([fr["head_gates"] for fr in sf[:n_ident]], dtype=np.float64).reshape(n_ident, 52, 32)
            a_hg = np.array([fr["head_gates"] for fr in af[:n_ident]], dtype=np.float64).reshape(n_ident, 52, 32)
            dhg = a_hg - s_hg                                    # [n_ident, 52, 32]
            dgate_layer = a_hg.mean(axis=2) - s_hg.mean(axis=2)  # [n_ident, 52]
            dattn_p = a_attn - s_attn                            # [n_ident, 52]

            s_pr = np.array([fr["mlp_pr"] for fr in sf[:n_ident]], dtype=np.float64)
            a_pr = np.array([fr["mlp_pr"] for fr in af[:n_ident]], dtype=np.float64)

            dcos_all.append(a_cos - s_cos)
            dattn_all.append(dattn_p)
            dgate_layer_all.append(dgate_layer)
            dgate_head_all.append(dhg)
            dgate_head_common_all.append(dhg[:cn])
            dgate_layer_common_all.append(dgate_layer[:cn])
            dattn_common_all.append(dattn_p[:cn])
            dpr_all.append(a_pr - s_pr)

            arm_res["per_prompt"][pid] = {
                "first_diverge_index_0based": t_div,
                "first_diverge_step_1based": t_div + 1,
                "first_diverge_step": t_div,
                "identical_input_steps": n_ident,
                "stock_div_tok": sf[t_div]["token_text"] if t_div < len(sf) else "",
                "arm_div_tok": af[t_div]["token_text"] if t_div < len(af) else "",
            }
            arm_res["pooled_identical_tokens"] += n_ident

        dattn = np.concatenate(dattn_all, axis=0)                         # [N_id, 52]
        dgate_layer = np.concatenate(dgate_layer_all, axis=0)             # [N_id, 52]
        dgate_head = np.concatenate(dgate_head_all, axis=0)               # [N_id, 52, 32]
        dgate_common = np.concatenate(dgate_head_common_all, axis=0)      # [N_common, 52, 32]
        dgate_layer_common = np.concatenate(dgate_layer_common_all, axis=0)  # [N_common, 52]
        dattn_common = np.concatenate(dattn_common_all, axis=0)           # [N_common, 52]

        def band_abs_2d_raw(mat: np.ndarray, lo: int, hi: int) -> float:
            return float(np.abs(mat[:, lo:hi + 1]).mean())

        def band_abs_3d_raw(mat: np.ndarray, lo: int, hi: int) -> float:
            return float(np.abs(mat[:, lo:hi + 1, :]).mean())

        # Primary per-head absolute gate shift (computed unrounded before ratio)
        ph_l00_26_raw = band_abs_3d_raw(dgate_head, 0, 26)
        ph_l27_39_raw = band_abs_3d_raw(dgate_head, 27, 39)
        ph_l40_51_raw = band_abs_3d_raw(dgate_head, 40, 51)
        ph_l47_raw = float(np.abs(dgate_head[:, 47, :]).mean())
        ph_l51_raw = float(np.abs(dgate_head[:, 51, :]).mean())
        ph_ratio = safe_ratio(ph_l40_51_raw, ph_l27_39_raw, 4)

        # Common-prefix sensitivity (exact same N=164 token positions across all 4 arms)
        cm_l00_26_raw = band_abs_3d_raw(dgate_common, 0, 26)
        cm_l27_39_raw = band_abs_3d_raw(dgate_common, 27, 39)
        cm_l40_51_raw = band_abs_3d_raw(dgate_common, 40, 51)
        cm_l47_raw = float(np.abs(dgate_common[:, 47, :]).mean())
        cm_ratio = safe_ratio(cm_l40_51_raw, cm_l27_39_raw, 4)

        # Head-averaged absolute gate shift (unrounded ratio)
        la_l27_39_raw = band_abs_2d_raw(dgate_layer, 27, 39)
        la_l40_51_raw = band_abs_2d_raw(dgate_layer, 40, 51)
        la_ratio = safe_ratio(la_l40_51_raw, la_l27_39_raw, 4)

        # Save unrounded L47 signed Δgate and L51 signed Δ(||attn||/||h_in||) for cross-arm ratios
        raw_signed[arm] = {
            "full_prefix": {
                "n_tokens": int(dgate_layer.shape[0]),
                "L47_signed_dgate": float(dgate_layer[:, 47].mean()),
                "L51_signed_dattn_rel": float(dattn[:, 51].mean()),
            },
            "common_prefix": {
                "n_tokens": int(dgate_layer_common.shape[0]),
                "L47_signed_dgate": float(dgate_layer_common[:, 47].mean()),
                "L51_signed_dattn_rel": float(dattn_common[:, 51].mean()),
            },
        }

        arm_res["per_head_mean_abs_dgate"] = {
            "L00_L26": round(ph_l00_26_raw, 6),
            "L27_L39": round(ph_l27_39_raw, 6),
            "L40_L51": round(ph_l40_51_raw, 6),
            "L47": round(ph_l47_raw, 6),
            "L51": round(ph_l51_raw, 6),
            "late_over_core_ratio": ph_ratio,
        }
        arm_res["common_prefix_per_head_mean_abs_dgate"] = {
            "common_steps_per_prompt": common_n,
            "common_total_tokens": common_total,
            "L00_L26": round(cm_l00_26_raw, 6),
            "L27_L39": round(cm_l27_39_raw, 6),
            "L40_L51": round(cm_l40_51_raw, 6),
            "L47": round(cm_l47_raw, 6),
            "late_over_core_ratio": cm_ratio,
        }
        arm_res["identical_input_mean_abs_delta"] = {
            "L00_L02_attn_rel": round(band_abs_2d_raw(dattn, 0, 2), 6),
            "L03_L26_attn_rel": round(band_abs_2d_raw(dattn, 3, 26), 6),
            "L27_L39_attn_rel": round(band_abs_2d_raw(dattn, 27, 39), 6),
            "L40_L51_attn_rel": round(band_abs_2d_raw(dattn, 40, 51), 6),
            "L00_L26_gate": round(band_abs_2d_raw(dgate_layer, 0, 26), 6),
            "L27_L39_gate": round(la_l27_39_raw, 6),
            "L40_L51_gate": round(la_l40_51_raw, 6),
            "L51_gate": round(float(np.abs(dgate_layer[:, 51]).mean()), 6),
            "L47_gate": round(float(np.abs(dgate_layer[:, 47]).mean()), 6),
            "head_averaged_late_over_core_ratio": la_ratio,
        }
        arm_res["per_layer_signed_dattn_mean"] = {
            f"L{l:02d}": round(float(dattn[:, l].mean()), 6) for l in FULL_ATTN_LAYERS
        }
        arm_res["per_layer_signed_dgate_mean"] = {
            f"L{l:02d}": round(float(dgate_layer[:, l].mean()), 6) for l in FULL_ATTN_LAYERS
        }
        arm_res["common_prefix_per_layer_signed_dattn_mean"] = {
            f"L{l:02d}": round(float(dattn_common[:, l].mean()), 6) for l in FULL_ATTN_LAYERS
        }
        arm_res["common_prefix_per_layer_signed_dgate_mean"] = {
            f"L{l:02d}": round(float(dgate_layer_common[:, l].mean()), 6) for l in FULL_ATTN_LAYERS
        }
        report[arm] = arm_res

    # Cross-arm signed comparisons (unrounded operands -> exact ratios) attached under helium_b5b6_4
    h_cm = raw_signed["helium_b5b6_4"]["common_prefix"]
    o_cm = raw_signed["orth_b5b6_4"]["common_prefix"]
    t_cm = raw_signed["thinkingless_11"]["common_prefix"]
    h_fp = raw_signed["helium_b5b6_4"]["full_prefix"]
    o_fp = raw_signed["orth_b5b6_4"]["full_prefix"]
    t_fp = raw_signed["thinkingless_11"]["full_prefix"]

    report["helium_b5b6_4"]["signed_l47_l51_comparison"] = {
        "common_prefix_N164": {
            "common_steps_per_prompt": common_n,
            "n_tokens": common_total,
            "helium_L47_signed_dgate": round(h_cm["L47_signed_dgate"], 9),
            "orth4_L47_signed_dgate": round(o_cm["L47_signed_dgate"], 9),
            "L47_signed_dgate_ratio_helium_over_orth4": safe_ratio(
                h_cm["L47_signed_dgate"], o_cm["L47_signed_dgate"], 2
            ),
            "helium_L51_signed_dattn_rel": round(h_cm["L51_signed_dattn_rel"], 9),
            "orth4_L51_signed_dattn_rel": round(o_cm["L51_signed_dattn_rel"], 9),
            "L51_signed_dattn_rel_ratio_helium_over_orth4": safe_ratio(
                h_cm["L51_signed_dattn_rel"], o_cm["L51_signed_dattn_rel"], 2
            ),
            "thinkingless_L51_signed_dattn_rel": round(t_cm["L51_signed_dattn_rel"], 9),
            "helium_L51_retention_of_thinkingless_pct": safe_ratio(
                h_cm["L51_signed_dattn_rel"] * 100.0, t_cm["L51_signed_dattn_rel"], 2
            ),
        },
        "full_per_arm_prefix": {
            "helium_n_tokens": h_fp["n_tokens"],
            "orth4_n_tokens": o_fp["n_tokens"],
            "helium_L47_signed_dgate": round(h_fp["L47_signed_dgate"], 9),
            "orth4_L47_signed_dgate": round(o_fp["L47_signed_dgate"], 9),
            "L47_signed_dgate_ratio_helium_over_orth4": safe_ratio(
                h_fp["L47_signed_dgate"], o_fp["L47_signed_dgate"], 2
            ),
            "helium_L51_signed_dattn_rel": round(h_fp["L51_signed_dattn_rel"], 9),
            "orth4_L51_signed_dattn_rel": round(o_fp["L51_signed_dattn_rel"], 9),
            "L51_signed_dattn_rel_ratio_helium_over_orth4": safe_ratio(
                h_fp["L51_signed_dattn_rel"], o_fp["L51_signed_dattn_rel"], 2
            ),
            "thinkingless_L51_signed_dattn_rel": round(t_fp["L51_signed_dattn_rel"], 9),
            "helium_L51_retention_of_thinkingless_pct": safe_ratio(
                h_fp["L51_signed_dattn_rel"] * 100.0, t_fp["L51_signed_dattn_rel"], 2
            ),
        },
    }

    out_path = XRAY_ROOT / "matched_prefix_causal.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
