#!/usr/bin/env python3
"""Quantitative verification of Gemini Helium's strictly blind visual audit against raw X-Ray JSONs.

Computes:
  1. Programmatic verification of Helium's frozen blind layer/head outlier predictions
     (e.g., L03 gain ratio, L07 cos min, L27 gate max, blind call L38 H22 vs ground truth
     L38 H23 max temporal std cell across 1,664 heads, L47 valve) against measured FP32 arrays.
  2. Three-phase activation breakdown across all 52 layers using 0-based frame indices
     (note: raw X-Ray frame `step` is 1-based, so `eom_step` = 1-based step of `<|eom|>`
     corresponds to Python slice end `frames[:eom_step]`):
       Phase 1: Derivation (indices 0 .. ba_mid - 1)
       Phase 2: Post-Solution Rumination (indices ba_mid .. eom_step - 1)
       Phase 3: Final Answer Emission (indices ans_step .. T - 1)
  3. Token-level alignment between Helium's blind visual boundary estimates and true semantic
     solution/eom boundaries.
"""

import json
from pathlib import Path
import numpy as np

XRAY_DIR = Path(__file__).resolve().parent / "xray" / "stock_high"

# Helium's verbatim blind visual estimates recorded in repro/helium_blind_audit.md
# (scored strictly as originally written, without moving boundaries after unblinding)
HELIUM_ESTIMATES = {
    "logic_01_knights": {
        "ba_range": (540, 600),
        "bb_verbatim": "810-825",
        "bb_point_or_mid": 817.5,
        "bb_range": (810, 825),
    },
    "code_01_rust_underflow": {
        "ba_range": (560, 666),
        "bb_verbatim": "~920 (small spikes persist to ~970)",
        "bb_point_or_mid": 920.0,
        "bb_range": (920, 920),
    },
    "math_01_modexp": {
        "ba_range": (370, 400),
        "bb_verbatim": "~710",
        "bb_point_or_mid": 710.0,
        "bb_range": (710, 710),
    },
    "canary_01_bitwise": {
        "ba_range": (65, 75),
        "bb_verbatim": "~245",
        "bb_point_or_mid": 245.0,
        "bb_range": (245, 245),
    },
}

# Frozen blind structural predictions transcribed verbatim from repro/helium_blind_audit.md.
# Grades are computed programmatically below by comparing these frozen targets to measured FP32 arrays.
FROZEN_BLIND_PREDICTIONS = [
    {
        "id": "min_gate_and_gain",
        "feature": "Minimum mean(gate_proj) & max attn/gate gain ratio",
        "blind_call": "L03 (~0.055, ~10x ratio)",
        "kind": "exact_layer_dual_extrema",
        "expected_layer": 3,
    },
    {
        "id": "min_cos",
        "feature": "Global min cos(h_in, h_out)",
        "blind_call": "L07 (~0.65)",
        "kind": "exact_layer_argmin",
        "metric": "cos",
        "expected_layer": 7,
    },
    {
        "id": "max_attn_rel",
        "feature": "Global max ||attn|| / ||h_in||",
        "blind_call": "L08 (~0.64)",
        "kind": "exact_layer_argmax",
        "metric": "attn_rel",
        "expected_layer": 8,
    },
    {
        "id": "max_mlp_rel_dual",
        "feature": "Global max ||mlp|| / ||h_in|| (early + terminal)",
        "blind_call": "L07 (~0.68) & L51 (~0.68-0.69)",
        "kind": "exact_top2_layers",
        "metric": "mlp_rel",
        "expected_layers": (7, 51),
    },
    {
        "id": "max_gate",
        "feature": "Global max mean(gate_proj)",
        "blind_call": "L27 (~0.34)",
        "kind": "exact_layer_argmax",
        "metric": "gate",
        "expected_layer": 27,
    },
    {
        "id": "isolated_l47_valve",
        "feature": "Isolated late open Full-Attn valve",
        "blind_call": "L47 (~0.26) between L45/L49 (~0.10)",
        "kind": "isolated_local_valve",
        "expected_layer": 47,
        "flank_layers": (45, 49),
        "min_ratio_over_flanks": 2.0,
    },
    {
        "id": "densest_swiglu_band",
        "feature": "Densest SwiGLU band (max mlp_pr)",
        "blind_call": "Band B5 L24..35 (explicit L33 peak in text referred to cos, not mlp_pr)",
        "kind": "band_contains_argmax",
        "metric": "mlp_pr",
        "expected_band": (24, 35),
    },
    {
        "id": "sparsest_swiglu_band",
        "feature": "Sparsest SwiGLU band (min mlp_pr)",
        "blind_call": "L47..51 (~0.05-0.15)",
        "kind": "band_contains_argmin",
        "metric": "mlp_pr",
        "expected_band": (47, 51),
    },
    {
        "id": "top_temporal_std_head",
        "feature": "#1 highest temporal-std head (of 1,664)",
        "blind_call": "L38, H22 (~0.20-0.22)",
        "kind": "top_std_head",
        "expected_layer": 38,
        "expected_head": 22,
    },
]


def evaluate_blind_ledger(
    metrics: dict[str, np.ndarray],
    gain_ratio: np.ndarray,
    top_std_heads: list[dict],
) -> tuple[list[dict], dict[str, int]]:
    """Programmatically score every frozen prediction against measured FP32 arrays."""
    ledger: list[dict] = []
    counts: dict[str, int] = {}

    for pred in FROZEN_BLIND_PREDICTIONS:
        kind = pred["kind"]
        if kind == "exact_layer_dual_extrema":
            exp = pred["expected_layer"]
            min_gate_l = int(np.argmin(metrics["gate"]))
            max_gain_l = int(np.argmax(gain_ratio))
            gt = (
                f"L{min_gate_l:02d} (min gate={float(metrics['gate'][min_gate_l]):.4f}), "
                f"L{max_gain_l:02d} (max gain={float(gain_ratio[max_gain_l]):.2f}x)"
            )
            if min_gate_l == exp and max_gain_l == exp:
                grade = "exact_layer"
                gt = f"L{min_gate_l:02d} ({float(metrics['gate'][min_gate_l]):.4f}, {float(gain_ratio[max_gain_l]):.2f}x)"
            elif min_gate_l == exp or max_gain_l == exp:
                grade = "partial_match"
            else:
                grade = "miss"

        elif kind == "exact_layer_argmin":
            arr = metrics[pred["metric"]]
            meas_l = int(np.argmin(arr))
            gt = f"L{meas_l:02d} ({float(arr[meas_l]):.4f})"
            grade = "exact_layer" if meas_l == pred["expected_layer"] else "miss"

        elif kind == "exact_layer_argmax":
            arr = metrics[pred["metric"]]
            meas_l = int(np.argmax(arr))
            gt = f"L{meas_l:02d} ({float(arr[meas_l]):.4f})"
            grade = "exact_layer" if meas_l == pred["expected_layer"] else "miss"

        elif kind == "exact_top2_layers":
            arr = metrics[pred["metric"]]
            top2 = [int(i) for i in np.argsort(arr)[::-1][:2]]
            gt = f"L{top2[0]:02d} ({float(arr[top2[0]]):.4f}) & L{top2[1]:02d} ({float(arr[top2[1]]):.4f})"
            grade = "exact_layer" if set(top2) == set(pred["expected_layers"]) else "miss"

        elif kind == "isolated_local_valve":
            arr = metrics["gate"]
            exp = pred["expected_layer"]
            fl, fr = pred["flank_layers"]
            val_c = float(arr[exp])
            val_fl = float(arr[fl])
            val_fr = float(arr[fr])
            local_max = int(fl + np.argmax(arr[fl:fr + 1]))
            gt = f"L{exp:02d} ({val_c:.4f}) between L{fl:02d} ({val_fl:.4f}) / L{fr:02d} ({val_fr:.4f})"
            is_isolated = (
                local_max == exp
                and val_c >= pred["min_ratio_over_flanks"] * max(val_fl, val_fr)
            )
            grade = "exact_layer" if is_isolated else "miss"

        elif kind == "band_contains_argmax":
            arr = metrics[pred["metric"]]
            meas_l = int(np.argmax(arr))
            lo, hi = pred["expected_band"]
            inside = lo <= meas_l <= hi
            rel = "inside" if inside else "outside"
            gt = f"L{meas_l:02d} ({float(arr[meas_l]):.4f}) {rel} L{lo:02d}..{hi:02d}"
            grade = "band_hit" if inside else "miss"

        elif kind == "band_contains_argmin":
            arr = metrics[pred["metric"]]
            meas_l = int(np.argmin(arr))
            lo, hi = pred["expected_band"]
            inside = lo <= meas_l <= hi
            rel = "inside" if inside else "outside"
            gt = f"L{meas_l:02d} ({float(arr[meas_l]):.4f}) {rel} L{lo:02d}..{hi:02d}"
            grade = "band_hit" if inside else "miss"

        elif kind == "top_std_head":
            if not top_std_heads:
                raise ValueError("top_std_heads is empty")
            top = top_std_heads[0]
            meas_l, meas_h = int(top["layer"]), int(top["head"])
            gt = f"L{meas_l:02d}, H{meas_h} (std={top['std']:.4f})"
            if meas_l == pred["expected_layer"] and meas_h == pred["expected_head"]:
                grade = "exact_head"
            elif meas_l == pred["expected_layer"] and abs(meas_h - pred["expected_head"]) == 1:
                grade = "exact_layer_plus_minus_1_head"
            elif meas_l == pred["expected_layer"]:
                grade = "exact_layer_head_miss"
            else:
                grade = "miss"

        else:
            raise ValueError(f"Unknown prediction kind: {kind}")

        counts[grade] = counts.get(grade, 0) + 1
        ledger.append({
            "id": pred["id"],
            "feature": pred["feature"],
            "blind_call": pred["blind_call"],
            "ground_truth": gt,
            "grade": grade,
        })

    return ledger, counts


def main() -> None:
    summary_path = XRAY_DIR / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Required summary missing: {summary_path}")
    with open(summary_path) as f:
        summ = json.load(f)
    if not isinstance(summ, list) or len(summ) == 0:
        raise ValueError(f"Empty or malformed summary: {summary_path}")

    all_hg = []
    all_cos = []
    all_attn_rel = []
    all_mlp_rel = []
    all_pr = []

    p1_cos, p2_cos, p3_cos = [], [], []
    p1_gate, p2_gate, p3_gate = [], [], []
    p1_pr, p2_pr, p3_pr = [], [], []
    p1_attn, p2_attn, p3_attn = [], [], []
    p1_ent, p2_ent, p3_ent = [], [], []

    trace_reports = []

    for rec in summ:
        pid = rec["id"]
        if pid not in HELIUM_ESTIMATES:
            raise ValueError(f"Prompt ID {pid!r} missing from HELIUM_ESTIMATES")
        xray_file = XRAY_DIR / Path(rec["xray_path"]).name
        if not xray_file.is_file():
            raise FileNotFoundError(f"Required X-Ray trace missing: {xray_file}")
        with open(xray_file) as f:
            xr = json.load(f)
        frames = xr.get("frames")
        if not isinstance(frames, list) or len(frames) == 0:
            raise ValueError(f"Missing or empty 'frames' in {xray_file}")
        t_len = len(frames)
        n_layers = int(xr["num_layers"])
        n_heads = int(xr["num_heads"])
        if n_layers != 52 or n_heads != 32:
            raise ValueError(f"Expected 52x32 geometry, got {n_layers}x{n_heads} in {xray_file}")

        cos = np.array([fr["layer_cos"] for fr in frames], dtype=np.float32).T  # [52, T]
        hg = np.array([fr["head_gates"] for fr in frames], dtype=np.float32).reshape(t_len, n_layers, n_heads).transpose(1, 2, 0)
        gate_m = hg.mean(axis=1)  # [52, T]
        pr = np.array([fr["mlp_pr"] for fr in frames], dtype=np.float32).T
        h_in = np.maximum(np.array([fr["h_in_norm"] for fr in frames], dtype=np.float32).T, 1e-6)
        attn_rel = np.array([fr["attn_delta_norm"] for fr in frames], dtype=np.float32).T / h_in
        mlp_rel = np.array([fr["mlp_delta_norm"] for fr in frames], dtype=np.float32).T / h_in
        ent = np.array([fr["entropy_h"] for fr in frames], dtype=np.float32)

        all_hg.append(hg)
        all_cos.append(cos)
        all_attn_rel.append(attn_rel)
        all_mlp_rel.append(mlp_rel)
        all_pr.append(pr)

        # True boundaries (raw frame `step` is 1-based; slicing frames[:eom_step] includes up through `<|eom|>`)
        eom_step = rec["eom_steps"][0] if rec["eom_steps"] else t_len
        ans_step = rec["boundary_step"] or eom_step
        ba_lo, ba_hi = HELIUM_ESTIMATES[pid]["ba_range"]
        ba_mid = (ba_lo + ba_hi) // 2
        bb_lo, bb_hi = HELIUM_ESTIMATES[pid]["bb_range"]

        # Exact entropy stats in Phase 1 (0..ba_mid), Phase 2 (ba_mid..eom_step), Phase 3 (ans_step..T)
        h_p1 = float(ent[:ba_mid].mean())
        h_p2 = float(ent[ba_mid:eom_step].mean())
        h_p3 = float(ent[ans_step:].mean()) if ans_step < t_len else 0.0

        rumination_tokens = max(0, eom_step - ba_mid)
        rumination_frac_of_think = rumination_tokens / max(eom_step, 1)

        p1_cos.append(cos[:, :ba_mid])
        p2_cos.append(cos[:, ba_mid:eom_step])
        p3_cos.append(cos[:, ans_step:])
        p1_gate.append(gate_m[:, :ba_mid])
        p2_gate.append(gate_m[:, ba_mid:eom_step])
        p3_gate.append(gate_m[:, ans_step:])
        p1_pr.append(pr[:, :ba_mid])
        p2_pr.append(pr[:, ba_mid:eom_step])
        p3_pr.append(pr[:, ans_step:])
        p1_attn.append(attn_rel[:, :ba_mid])
        p2_attn.append(attn_rel[:, ba_mid:eom_step])
        p3_attn.append(attn_rel[:, ans_step:])
        p1_ent.append(ent[:ba_mid])
        p2_ent.append(ent[ba_mid:eom_step])
        p3_ent.append(ent[ans_step:])

        trace_reports.append({
            "id": pid,
            "total_frames": t_len,
            "eom_step_1based": eom_step,
            "eom_step": eom_step,
            "answer_start_step_1based": ans_step,
            "answer_start_step": ans_step,
            "helium_boundary_a": [ba_lo, ba_hi],
            "helium_boundary_b_verbatim": HELIUM_ESTIMATES[pid]["bb_verbatim"],
            "helium_boundary_b": [bb_lo, bb_hi],
            "bb_error_vs_eom_tokens": round(HELIUM_ESTIMATES[pid]["bb_point_or_mid"] - eom_step, 1),
            "post_boundary_a_tokens": rumination_tokens,
            "post_boundary_a_frac_of_think": round(rumination_frac_of_think, 4),
            "mean_entropy_phase1_pre_ba": round(h_p1, 4),
            "mean_entropy_phase2_post_ba": round(h_p2, 4),
            "mean_entropy_phase3_answer": round(h_p3, 4),
            "entropy_ratio_p2_over_p1": round(h_p2 / max(h_p1, 1e-6), 2),
        })

    hg_cat = np.concatenate(all_hg, axis=2)  # [52, 32, N]
    cos_cat = np.concatenate(all_cos, axis=1)
    attn_cat = np.concatenate(all_attn_rel, axis=1)
    mlp_cat = np.concatenate(all_mlp_rel, axis=1)
    pr_cat = np.concatenate(all_pr, axis=1)

    hg_mean = hg_cat.mean(axis=2)  # [52, 32]
    hg_std = hg_cat.std(axis=2)    # [52, 32]

    # Top-12 highest temporal-std heads across all 1,664 heads
    flat_idx = np.argsort(hg_std.ravel())[::-1][:12]
    top_std_heads = []
    for idx in flat_idx:
        l, h = divmod(int(idx), 32)
        top_std_heads.append({
            "layer": l,
            "head": h,
            "std": round(float(hg_std[l, h]), 4),
            "mean": round(float(hg_mean[l, h]), 4),
        })

    # Verify Helium's specific global extrema
    layer_gate_mean = hg_mean.mean(axis=1)
    layer_cos_mean = cos_cat.mean(axis=1)
    layer_attn_mean = attn_cat.mean(axis=1)
    layer_mlp_mean = mlp_cat.mean(axis=1)
    layer_pr_mean = pr_cat.mean(axis=1)
    gain_ratio = layer_attn_mean / np.maximum(layer_gate_mean, 1e-6)

    ledger, grade_counts = evaluate_blind_ledger(
        metrics={
            "gate": layer_gate_mean,
            "cos": layer_cos_mean,
            "attn_rel": layer_attn_mean,
            "mlp_rel": layer_mlp_mean,
            "mlp_pr": layer_pr_mean,
        },
        gain_ratio=gain_ratio,
        top_std_heads=top_std_heads,
    )

    # Pooled phase means across 52 layers
    p1_g = np.concatenate(p1_gate, axis=1).mean(axis=1)
    p2_g = np.concatenate(p2_gate, axis=1).mean(axis=1)
    p3_g = np.concatenate(p3_gate, axis=1).mean(axis=1)
    p1_a = np.concatenate(p1_attn, axis=1).mean(axis=1)
    p2_a = np.concatenate(p2_attn, axis=1).mean(axis=1)
    p3_a = np.concatenate(p3_attn, axis=1).mean(axis=1)
    p1_c = np.concatenate(p1_cos, axis=1).mean(axis=1)
    p2_c = np.concatenate(p2_cos, axis=1).mean(axis=1)
    p3_c = np.concatenate(p3_cos, axis=1).mean(axis=1)

    phase_delta_layers = []
    for l in range(52):
        phase_delta_layers.append({
            "layer": l,
            "is_full": (l % 4 == 3),
            "gate_p1": round(float(p1_g[l]), 4),
            "gate_p2": round(float(p2_g[l]), 4),
            "gate_p3": round(float(p3_g[l]), 4),
            "gate_p2_minus_p1": round(float(p2_g[l] - p1_g[l]), 4),
            "attn_p2_minus_p1": round(float(p2_a[l] - p1_a[l]), 4),
            "cos_p2_minus_p1": round(float(p2_c[l] - p1_c[l]), 4),
        })

    top_gate_shift_layers = sorted(
        phase_delta_layers, key=lambda d: abs(d["gate_p2_minus_p1"]), reverse=True
    )[:10]

    report = {
        "n_tokens_pooled": int(hg_cat.shape[2]),
        "indexing_convention": "Raw X-Ray frame step is 1-based; Phase 1 = frames[:ba_mid], Phase 2 = frames[ba_mid:eom_step] (through <|eom|>), Phase 3 = frames[ans_step:].",
        "global_extrema_verification": {
            "min_gate_layer": int(np.argmin(layer_gate_mean)),
            "min_gate_val": round(float(layer_gate_mean.min()), 4),
            "L03_gain_ratio_attn_over_gate": round(float(gain_ratio[3]), 2),
            "max_gain_ratio_layer": int(np.argmax(gain_ratio)),
            "max_gain_ratio_val": round(float(gain_ratio.max()), 2),
            "min_cos_layer": int(np.argmin(layer_cos_mean)),
            "min_cos_val": round(float(layer_cos_mean.min()), 4),
            "max_gate_layer": int(np.argmax(layer_gate_mean)),
            "max_gate_val": round(float(layer_gate_mean.max()), 4),
            "max_attn_rel_layer": int(np.argmax(layer_attn_mean)),
            "max_attn_rel_val": round(float(layer_attn_mean.max()), 4),
            "max_mlp_rel_layer": int(np.argmax(layer_mlp_mean)),
            "max_mlp_rel_val": round(float(layer_mlp_mean.max()), 4),
            "L51_mlp_rel_val": round(float(layer_mlp_mean[51]), 4),
            "min_mlp_pr_layer": int(np.argmin(layer_pr_mean)),
            "min_mlp_pr_val": round(float(layer_pr_mean.min()), 4),
            "max_mlp_pr_layer": int(np.argmax(layer_pr_mean)),
            "max_mlp_pr_val": round(float(layer_pr_mean.max()), 4),
            "L47_gate_mean": round(float(layer_gate_mean[47]), 4),
            "L45_gate_mean": round(float(layer_gate_mean[45]), 4),
            "L49_gate_mean": round(float(layer_gate_mean[49]), 4),
        },
        "blind_prediction_grade_counts": grade_counts,
        "blind_prediction_ledger": ledger,
        "top_12_temporal_std_heads": top_std_heads,
        "pooled_entropy_by_phase": {
            "phase1_derivation": round(float(np.concatenate(p1_ent).mean()), 4),
            "phase2_rumination": round(float(np.concatenate(p2_ent).mean()), 4),
            "phase3_answer": round(float(np.concatenate(p3_ent).mean()), 4),
        },
        "traces": trace_reports,
        "top_10_gate_shift_layers_p2_minus_p1": top_gate_shift_layers,
        "all_52_layers_phase_deltas": phase_delta_layers,
    }

    out_path = XRAY_DIR / "helium_verification.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "all_52_layers_phase_deltas"}, indent=2))


if __name__ == "__main__":
    main()
