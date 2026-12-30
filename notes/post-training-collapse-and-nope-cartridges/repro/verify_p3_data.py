#!/usr/bin/env python3
"""Deterministic CPU audit script for post-training-collapse-and-nope-cartridges:
Post-Training Collapse, Global-NoPE .b4g Cartridges, and Local RLVR.

Usage:
  - Without --runs-dir / B4_RUNS_DIR: verifies all invariants against the
    checked-in repro/audit_summary.json using explicit ValueError checks
    (never Python assert, so python3 -O cannot disable gates).
  - With --runs-dir <path> (or B4_RUNS_DIR): rebuilds a summary JSON from raw
    JSON benchmark logs, fails closed on missing inputs or duplicate arms,
    regenerates ONLY telemetry for Part C (never attaching hardcoded manual
    grades by arm name; pass --adjudication-json bound by SHA-256 to attach
    manual bug-catch grades), and writes repro/audit_summary.rebuilt.json by
    default unless --update-checked-in or --out is explicitly passed.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = HERE / "audit_summary.json"
DEFAULT_REBUILT = HERE / "audit_summary.rebuilt.json"

# Fixed benchmark design denominators (distinct from dynamically counted source rows)
FIXED_DESIGN_TRACK1B_N_TASKS = 24
FIXED_DESIGN_REVIEW_N_PROMPTS = 28
FIXED_DESIGN_REVIEW_NONTRIVIAL_N_PROMPTS = 20
FIXED_DESIGN_GHOST_N_PROMPTS = 20
FIXED_DESIGN_PART_C_SEEDED_BUGS = 6

EXPECTED_UNCAPPED_QWEN4_ARMS = (
    "fast_rust_metal_stock",
    "fast_rust_metal_lora",
    "fast_hull_hard_stock",
    "fast_hull_hard_lora",
)

EXPECTED_MONOREPO_SUITEA_ARMS = (
    "suiteA_uncapped_fast_off",
    "suiteA_uncapped_fast_low",
    "suiteA_uncapped_deep_off",
    "suiteA_uncapped_deep_low",
    "suiteA_uncapped_deep_existing_review",
)

EXPECTED_REVIEW_ALL28_ARMS = (
    "review_off",
    "review_low",
    "deep_low",
)

EXPECTED_RLVR_ARMS = (
    "stock",
    "rft",
    "dpo_rev",
    "isdpo",
    "isdpo_kl",
    "grpo_nokl",
    "grpo_cliphigher",
    "dr_grpo_cliphigher",
)

EXPECTED_RLVR_FIELDS = (
    "trunc",
    "ppl",
    "all_pass1_pct",
    "all_pass4_pct",
    "rust_pass1_pct",
    "rust_pass4_pct",
    "hh_pass4_pct",
    "v_c",
    "d_c_struct",
    "ead_c",
)

EXPECTED_PART_C_ARMS = (
    "arm1_review_std",
    "arm2_deep_std",
    "arm3_review_probe",
    "arm4_deep_probe",
)

EXPECTED_PART_C_V2_ARMS = (
    "v2_review_std_default",
    "v2_review_std_low",
)

EAD_DEFINITION = (
    "Expectation-Adjusted Distinct N-grams (EAD, averaged over n=1..4; "
    "length-adjusted distinct n-gram diversity adapted from arXiv:2604.16027)."
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _is_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_adjudication_obj(
    arm_key: str,
    adj: object,
    *,
    is_bound: bool,
    arm_run_sha256: str | None = None,
    arm_fixture_id: str | None = None,
    arm_response_sha256: str | None = None,
) -> None:
    """Fail-closed schema, range, consistency, and SHA-256 validator for manual adjudication objects."""
    _require(isinstance(adj, dict) and bool(adj), f"{arm_key}: adjudication must be a non-empty dict")
    if is_bound:
        sha = adj.get("run_sha256")
        _require(
            isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) is not None,
            f"{arm_key}: bound manual adjudication requires 64-hex run_sha256, got {sha!r}",
        )
        _require(
            arm_run_sha256 is not None and sha == arm_run_sha256,
            f"{arm_key}: adjudication run_sha256 {sha!r} != arm run_sha256 {arm_run_sha256!r}",
        )
        fix_id = adj.get("fixture_id")
        _require(
            isinstance(fix_id, str) and bool(fix_id.strip()),
            f"{arm_key}: bound manual adjudication requires non-empty fixture_id",
        )
        _require(
            arm_fixture_id is not None and fix_id == arm_fixture_id,
            f"{arm_key}: adjudication fixture_id {fix_id!r} != raw arm fixture_id {arm_fixture_id!r}",
        )
        resp_sha = adj.get("response_sha256")
        _require(
            isinstance(resp_sha, str) and re.fullmatch(r"[0-9a-f]{64}", resp_sha) is not None,
            f"{arm_key}: bound manual adjudication requires 64-hex response_sha256, got {resp_sha!r}",
        )
        _require(
            arm_response_sha256 is not None and resp_sha == arm_response_sha256,
            f"{arm_key}: adjudication response_sha256 {resp_sha!r} != raw arm response_sha256 {arm_response_sha256!r}",
        )
        _require(
            "seeded_total" in adj and _is_int(adj["seeded_total"]) and adj["seeded_total"] == FIXED_DESIGN_PART_C_SEEDED_BUGS,
            f"{arm_key}: bound manual adjudication requires seeded_total == {FIXED_DESIGN_PART_C_SEEDED_BUGS}",
        )
        _require(
            "false_positives" in adj and _is_int(adj["false_positives"]) and adj["false_positives"] >= 0,
            f"{arm_key}: bound manual adjudication requires non-negative integer false_positives",
        )
    else:
        _require(
            adj.get("evidence_status") == "historical_manual_adjudication",
            f"{arm_key}: historical adjudication invalid evidence_status={adj.get('evidence_status')!r}",
        )
        _require(isinstance(adj.get("note"), str) and bool(adj["note"].strip()), f"{arm_key}: missing adjudication note")
        if "run_sha256" in adj:
            _require(
                arm_run_sha256 is not None and adj["run_sha256"] == arm_run_sha256,
                f"{arm_key}: historical adjudication run_sha256 mismatch",
            )

    seeded_total = adj.get("seeded_total", FIXED_DESIGN_PART_C_SEEDED_BUGS)
    _require(
        _is_int(seeded_total) and seeded_total == FIXED_DESIGN_PART_C_SEEDED_BUGS,
        f"{arm_key}: invalid seeded_total={seeded_total!r} (expected {FIXED_DESIGN_PART_C_SEEDED_BUGS})",
    )
    seeded_caught = adj.get("seeded_caught")
    _require(
        _is_number(seeded_caught) and 0.0 <= float(seeded_caught) <= float(seeded_total),
        f"{arm_key}: seeded_caught={seeded_caught!r} out of [0, {seeded_total}]",
    )
    partial_caught = adj.get("partial_caught", 0.0)
    _require(
        _is_number(partial_caught) and 0.0 <= float(partial_caught) <= float(seeded_total),
        f"{arm_key}: partial_caught={partial_caught!r} out of [0, {seeded_total}]",
    )
    _require(
        float(seeded_caught) + float(partial_caught) <= float(seeded_total) + 1e-9,
        f"{arm_key}: seeded_caught ({seeded_caught}) + partial_caught ({partial_caught}) exceeds seeded_total ({seeded_total})",
    )
    if "probe_confirmed" in adj:
        pc = adj["probe_confirmed"]
        _require(_is_int(pc) and 0 <= pc <= float(seeded_caught), f"{arm_key}: invalid probe_confirmed={pc!r}")
    if "static_caught" in adj:
        sc = adj["static_caught"]
        _require(_is_int(sc) and 0 <= sc <= float(seeded_caught), f"{arm_key}: invalid static_caught={sc!r}")
    if "probe_confirmed" in adj and "static_caught" in adj:
        _require(
            adj["probe_confirmed"] + adj["static_caught"] <= seeded_total
            and adj["probe_confirmed"] + adj["static_caught"] <= float(seeded_caught) + 1e-9,
            f"{arm_key}: probe_confirmed + static_caught exceeds seeded_caught/seeded_total",
        )
    if "false_positives" in adj:
        fp = adj["false_positives"]
        _require(_is_int(fp) and fp >= 0, f"{arm_key}: invalid false_positives={fp!r}")


def _load_required(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required raw benchmark log is missing: {path}")
    data = json.loads(path.read_text())
    _require(isinstance(data, dict), f"Expected JSON object in {path}")
    return data


def _arm_payload_sha256(arm_val: dict) -> str:
    canonical = json.dumps(arm_val, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def merge_rlvr_arms(main_arms: dict, dapo_arms: dict) -> dict:
    """Merge RLVR arm dicts from main + DAPO runs, rejecting duplicates and missing/empty arms."""
    _require(isinstance(main_arms, dict) and bool(main_arms), "rlvr_main['arms'] must be a non-empty dict")
    _require(isinstance(dapo_arms, dict) and bool(dapo_arms), "rlvr_dapo['arms'] must be a non-empty dict")
    rlvr_arms: dict = {}
    for src_label, src in (("rlvr_main", main_arms), ("rlvr_dapo", dapo_arms)):
        for name, v in src.items():
            if name in rlvr_arms:
                raise ValueError(f"Duplicate RLVR arm name during merge ({src_label}): {name!r}")
            _require(isinstance(v, dict) and bool(v), f"Empty or invalid RLVR arm object: {name!r}")
            rlvr_arms[name] = {
                "trunc": v["trunc"],
                "ppl": v["general_ppl"]["ppl"],
                "all_pass1_pct": v["domains"]["all"]["pass1_pct"],
                "all_pass4_pct": v["domains"]["all"]["pass4_pct"],
                "rust_pass1_pct": v["domains"]["rust"]["pass1_pct"],
                "rust_pass4_pct": v["domains"]["rust"]["pass4_pct"],
                "hh_pass4_pct": v["domains"]["hull_hard"]["pass4_pct"],
                "v_c": v["domains"]["all"]["v_c"],
                "d_c_struct": v["domains"]["all"]["d_c_struct"],
                "ead_c": v["domains"]["all"]["ead_c"],
            }
    missing = [a for a in EXPECTED_RLVR_ARMS if a not in rlvr_arms]
    extra = [a for a in rlvr_arms if a not in EXPECTED_RLVR_ARMS]
    _require(not missing and not extra, f"RLVR arm set mismatch: missing={missing}, extra={extra}")
    return rlvr_arms


def _verify_part_c_telemetry(arm_key: str, arm: object, *, require_model: bool) -> None:
    _require(isinstance(arm, dict) and bool(arm), f"Part C arm {arm_key!r} must be a non-empty dict")
    if require_model:
        _require(isinstance(arm.get("model"), str) and bool(arm["model"].strip()), f"{arm_key}: missing model")
        _require(_is_int(arm.get("output_chars")) and arm["output_chars"] > 0, f"{arm_key}: invalid output_chars")
        _require(_is_int(arm.get("bash_calls")) and arm["bash_calls"] >= 0, f"{arm_key}: invalid bash_calls")
    _require(_is_number(arm.get("wall_s")) and arm["wall_s"] > 0, f"{arm_key}: invalid wall_s")
    _require(_is_int(arm.get("turns")) and arm["turns"] > 0, f"{arm_key}: invalid turns")
    _require(_is_int(arm.get("read_calls")) and arm["read_calls"] >= 0, f"{arm_key}: invalid read_calls")
    _require(
        _is_int(arm.get("custom_probe_calls")) and arm["custom_probe_calls"] >= 0,
        f"{arm_key}: invalid custom_probe_calls",
    )
    usage = arm.get("usage")
    _require(isinstance(usage, dict) and bool(usage), f"{arm_key}: usage must be a non-empty dict")
    for ukey in ("input", "output", "cacheRead"):
        _require(_is_int(usage.get(ukey)) and usage[ukey] >= 0, f"{arm_key}: invalid usage.{ukey}")
    arm_sha = arm.get("run_sha256")
    if arm_sha is not None:
        _require(
            isinstance(arm_sha, str) and re.fullmatch(r"[0-9a-f]{64}", arm_sha) is not None,
            f"{arm_key}: invalid run_sha256={arm_sha!r}",
        )
    if "manual_adjudication" in arm:
        _validate_adjudication_obj(
            arm_key,
            arm["manual_adjudication"],
            is_bound=True,
            arm_run_sha256=arm_sha,
            arm_fixture_id=arm.get("fixture_id"),
            arm_response_sha256=arm.get("response_sha256"),
        )
    if "historical_manual_adjudication" in arm:
        _validate_adjudication_obj(
            arm_key, arm["historical_manual_adjudication"], is_bound=False, arm_run_sha256=arm_sha
        )


def verify_assertions(summary: dict) -> None:
    _require(isinstance(summary, dict) and bool(summary), "summary must be a non-empty dict")

    # 1. Track 1B exact pass@4 math (16/24 - 11/24 = 5/24 = 20.833... pp -> +20.8 pp)
    t1b = summary.get("b4g_track1b_glimmer30b")
    _require(isinstance(t1b, dict), "Missing b4g_track1b_glimmer30b")
    hh = t1b.get("hull_hard")
    rm = t1b.get("rust_metal")
    _require(isinstance(hh, dict) and isinstance(rm, dict), "Missing hull_hard or rust_metal in b4g_track1b_glimmer30b")
    _require(
        hh.get("n_tasks") == FIXED_DESIGN_TRACK1B_N_TASKS and rm.get("n_tasks") == FIXED_DESIGN_TRACK1B_N_TASKS,
        f"Track 1B n_tasks must equal {FIXED_DESIGN_TRACK1B_N_TASKS} for both domains",
    )
    _require(
        _is_number(hh["b4g_isdpo"].get("eval_ppl")) and hh["b4g_isdpo"]["eval_ppl"] > 0,
        "Missing or invalid hull_hard.b4g_isdpo.eval_ppl (required by figures/render.py collapse())",
    )
    _require(
        isinstance(rm.get("rust_metal_pass4_variant"), str) and bool(rm["rust_metal_pass4_variant"].strip()),
        "Missing rust_metal.rust_metal_pass4_variant (required by figures/render.py collapse())",
    )
    hh_gain_pp = (hh["b4g_isdpo"]["pass4"] - hh["stock"]["pass4"]) * 100.0
    _require(abs(hh_gain_pp - (200.0 / 24.0)) < 1e-6, f"Unexpected hull_hard pass@4 gain: {hh_gain_pp}")
    rm_gain_pp = (rm["b4g_isdpo"]["pass4"] - rm["stock"]["pass4"]) * 100.0
    _require(abs(rm_gain_pp - (500.0 / 24.0)) < 1e-6, f"Unexpected rust_metal pass@4 gain: {rm_gain_pp}")
    _require(round(rm_gain_pp, 1) == 20.8, f"Expected rust_metal pass@4 gain 20.8 pp, got {round(rm_gain_pp, 1)}")

    # 2. Confounded v1 -> v2 monorepo PPL drop + explicit confound ledger
    ablation = summary.get("b4g_layer_ablation_monorepo")
    _require(isinstance(ablation, dict), "Missing b4g_layer_ablation_monorepo")
    _require(ablation["v1_doc_seeded_L3_51"]["eval_ppl"] > 17.0, "Expected v1 eval_ppl > 17.0")
    _require(ablation["v2_zero_init_L15_51"]["eval_ppl"] < 5.84, "Expected v2 eval_ppl < 5.84")
    _require(len(ablation["v1_to_v2_confounds"]) == 5, "Expected exactly 5 v1->v2 confounds")
    ks = ablation["kernel_speedup"]
    _require(ks["v1_us"] > 0 and ks["v2_us"] > 0, "Invalid kernel speedup microsecond operands")
    _require(round(ks["v1_us"] / ks["v2_us"], 2) == ks["speedup_x"], "Kernel speedup_x mismatch")

    # 3. 496-request diversity audit aggregates + complete Part C arms
    div = summary.get("diversity_audit_496")
    _require(isinstance(div, dict), "Missing diversity_audit_496")
    cfg = div["config"]
    expected_total_req = 3 * cfg["review_n_prompts"] * cfg["k"] + 2 * cfg["ghost_n_prompts"] * cfg["k"]
    _require(cfg["review_n_prompts"] == 28 and cfg["ghost_n_prompts"] == 20 and cfg["k"] == 4, "Invalid diversity config")
    _require(cfg["total_requests"] == expected_total_req == 496, f"Expected 496 requests, got {cfg['total_requests']}")

    trap = div["review_low_think_trap"]
    _require(
        trap["empty_content_samples"] == 59 and trap["total_samples"] == 112,
        "Unexpected review_low_think_trap totals",
    )
    _require(
        trap["diff_empty_samples"] == 40 and trap["diff_total_samples"] == 40,
        "Unexpected review_low_think_trap diff totals",
    )
    track_empty_sum = sum(v["empty"] for v in trap["empty_by_track"].values())
    track_total_sum = sum(v["total"] for v in trap["empty_by_track"].values())
    _require(track_empty_sum == 59 and track_total_sum == 112, "empty_by_track counts do not sum to 59/112")

    nt20 = div["review_nontrivial_20"]
    for arm_name in ("review_off", "review_low", "deep_low"):
        _require(isinstance(nt20.get(arm_name), dict) and bool(nt20[arm_name]), f"Missing review_nontrivial_20.{arm_name}")
    dc_drop_pct = (
        (nt20["review_off"]["D_c_tfidf_cond"] - nt20["deep_low"]["D_c_tfidf_cond"])
        / nt20["deep_low"]["D_c_tfidf_cond"]
        * 100.0
    )
    _require(round(dc_drop_pct, 1) == -25.6, f"Unexpected review D_c drop: {dc_drop_pct}")

    ghost = div["ghost_20"]
    for arm_name in ("ghost_lora", "fast_stock"):
        _require(isinstance(ghost.get(arm_name), dict) and bool(ghost[arm_name]), f"Missing ghost_20.{arm_name}")
    ghost_gain_uncond_pct = (
        (ghost["ghost_lora"]["D_c_tfidf_uncond"] - ghost["fast_stock"]["D_c_tfidf_uncond"])
        / ghost["fast_stock"]["D_c_tfidf_uncond"]
        * 100.0
    )
    ghost_gain_cond_pct = (
        (ghost["ghost_lora"]["D_c_tfidf_cond"] - ghost["fast_stock"]["D_c_tfidf_cond"])
        / ghost["fast_stock"]["D_c_tfidf_cond"]
        * 100.0
    )
    _require(round(ghost_gain_uncond_pct, 1) == 32.9, f"Unexpected ghost uncond D_c gain: {ghost_gain_uncond_pct}")
    _require(round(ghost_gain_cond_pct, 1) == 19.6, f"Unexpected ghost cond D_c gain: {ghost_gain_cond_pct}")

    part_c = div.get("part_c_6bug_ab")
    _require(isinstance(part_c, dict), "Missing diversity_audit_496.part_c_6bug_ab")
    _require(
        set(part_c.keys()) == set(EXPECTED_PART_C_ARMS),
        f"part_c_6bug_ab must contain exact arms {EXPECTED_PART_C_ARMS}, got {sorted(part_c.keys())}",
    )
    for arm_key in EXPECTED_PART_C_ARMS:
        _verify_part_c_telemetry(arm_key, part_c[arm_key], require_model=True)
    _require(part_c["arm1_review_std"]["custom_probe_calls"] == 0, "Expected arm1_review_std custom_probe_calls == 0")
    _require(part_c["arm2_deep_std"]["custom_probe_calls"] == 4, "Expected arm2_deep_std custom_probe_calls == 4")
    _require(part_c["arm3_review_probe"]["custom_probe_calls"] == 10, "Expected arm3_review_probe custom_probe_calls == 10")
    _require(part_c["arm4_deep_probe"]["custom_probe_calls"] == 7, "Expected arm4_deep_probe custom_probe_calls == 7")

    # Structured diversity_summary block (verify EVERY field read by figures/render.py::collapse())
    dsum = div.get("diversity_summary")
    _require(isinstance(dsum, dict) and bool(dsum), "Missing diversity_audit_496.diversity_summary")
    _require(
        dsum.get("review_n_prompts") == FIXED_DESIGN_REVIEW_NONTRIVIAL_N_PROMPTS,
        f"diversity_summary.review_n_prompts must equal {FIXED_DESIGN_REVIEW_NONTRIVIAL_N_PROMPTS}",
    )
    _require(
        dsum.get("ghost_n_prompts") == FIXED_DESIGN_GHOST_N_PROMPTS,
        f"diversity_summary.ghost_n_prompts must equal {FIXED_DESIGN_GHOST_N_PROMPTS}",
    )
    _require(
        dsum.get("track1b_n_tasks") == rm["n_tasks"] == FIXED_DESIGN_TRACK1B_N_TASKS,
        f"diversity_summary.track1b_n_tasks must equal {FIXED_DESIGN_TRACK1B_N_TASKS} (required by figures/render.py collapse())",
    )
    _require(dsum.get("review_v1_valid_delta_pct") == round(dc_drop_pct, 1) == -25.6, "diversity_summary review_v1_valid_delta_pct mismatch")
    _require(dsum.get("ghost_all_delta_pct") == round(ghost_gain_uncond_pct, 1) == 32.9, "diversity_summary ghost_all_delta_pct mismatch")
    _require(dsum.get("ghost_valid_delta_pct") == round(ghost_gain_cond_pct, 1) == 19.6, "diversity_summary ghost_valid_delta_pct mismatch")
    _require(dsum.get("part_c_baseline_probe_calls") == part_c["arm1_review_std"]["custom_probe_calls"] == 0, "diversity_summary part_c_baseline_probe_calls mismatch")
    _require(isinstance(dsum.get("ead_definition"), str) and bool(dsum["ead_definition"].strip()), "diversity_summary missing ead_definition")
    _require(
        dsum.get("rust_metal_pass4_variant") == rm["rust_metal_pass4_variant"],
        "diversity_summary.rust_metal_pass4_variant mismatch with rust_metal block",
    )

    # 3b. review_all_28 MUST be non-empty with all 3 published arms and valid counts
    r_all28 = div.get("review_all_28")
    _require(isinstance(r_all28, dict) and bool(r_all28), "Missing or empty diversity_audit_496.review_all_28")
    _require(
        set(r_all28.keys()) == set(EXPECTED_REVIEW_ALL28_ARMS),
        f"review_all_28 arms mismatch: expected {EXPECTED_REVIEW_ALL28_ARMS}, got {sorted(r_all28.keys())}",
    )
    for arm_name in EXPECTED_REVIEW_ALL28_ARMS:
        entry = r_all28[arm_name]
        _require(isinstance(entry, dict) and bool(entry), f"Empty review_all_28.{arm_name}")
        _require(entry.get("n_prompts") == FIXED_DESIGN_REVIEW_N_PROMPTS, f"review_all_28.{arm_name}: n_prompts != 28")
        _require(entry.get("n_verdict_prompts") == 22, f"review_all_28.{arm_name}: n_verdict_prompts != 22")
        for fkey in ("acc_at_1", "pass_at_4", "D_c_tfidf_uncond", "D_c_tfidf_cond", "V_c_tfidf_uncond", "V_c_tfidf_cond"):
            _require(_is_number(entry.get(fkey)), f"review_all_28.{arm_name}: missing/invalid {fkey}")

    # 3c. uncapped_qwen4_verify MUST be non-empty with all 4 published arms and trunc=0
    uq4 = summary.get("uncapped_qwen4_verify")
    _require(isinstance(uq4, dict) and bool(uq4), "Missing or empty uncapped_qwen4_verify")
    _require(
        set(uq4.keys()) == set(EXPECTED_UNCAPPED_QWEN4_ARMS),
        f"uncapped_qwen4_verify arms mismatch: expected {EXPECTED_UNCAPPED_QWEN4_ARMS}, got {sorted(uq4.keys())}",
    )
    for arm_name in EXPECTED_UNCAPPED_QWEN4_ARMS:
        entry = uq4[arm_name]
        _require(isinstance(entry, dict) and bool(entry), f"Empty uncapped_qwen4_verify.{arm_name}")
        _require(entry.get("n_tasks") == FIXED_DESIGN_TRACK1B_N_TASKS and entry.get("k") == 4, f"uncapped_qwen4_verify.{arm_name}: invalid n_tasks/k")
        _require(entry.get("truncated_rollouts") == 0 and entry.get("unclosed_fences") == 0, f"uncapped_qwen4_verify.{arm_name}: non-zero trunc/unclosed_fences")
        for pkey in ("pass1", "passk"):
            _require(_is_number(entry.get(pkey)) and 0.0 <= entry[pkey] <= 1.0, f"uncapped_qwen4_verify.{arm_name}: invalid {pkey}")

    # 3d. monorepo_clean_uncapped_suiteA MUST be non-empty with all 5 published arms
    msA = summary.get("monorepo_clean_uncapped_suiteA")
    _require(isinstance(msA, dict) and bool(msA), "Missing or empty monorepo_clean_uncapped_suiteA")
    _require(
        set(msA.keys()) == set(EXPECTED_MONOREPO_SUITEA_ARMS),
        f"monorepo_clean_uncapped_suiteA arms mismatch: expected {EXPECTED_MONOREPO_SUITEA_ARMS}, got {sorted(msA.keys())}",
    )
    for arm_name in EXPECTED_MONOREPO_SUITEA_ARMS:
        entry = msA[arm_name]
        _require(isinstance(entry, dict) and bool(entry), f"Empty monorepo_clean_uncapped_suiteA.{arm_name}")
        _require(_is_number(entry.get("pass1")) and 0.0 <= entry["pass1"] <= 1.0, f"monorepo_clean_uncapped_suiteA.{arm_name}: invalid pass1")
        _require(_is_number(entry.get("grounded_f1")) and 0.0 <= entry["grounded_f1"] <= 1.0, f"monorepo_clean_uncapped_suiteA.{arm_name}: invalid grounded_f1")
        _require(_is_int(entry.get("false_positives")) and entry["false_positives"] >= 0, f"monorepo_clean_uncapped_suiteA.{arm_name}: invalid false_positives")
        _require(entry.get("truncated_rollouts") == 0, f"monorepo_clean_uncapped_suiteA.{arm_name}: non-zero truncated_rollouts")
        _require(_is_number(entry.get("mean_gen_tokens")) and entry["mean_gen_tokens"] > 0, f"monorepo_clean_uncapped_suiteA.{arm_name}: invalid mean_gen_tokens")

    # 4. 4B RLVR capability floor + complete 8-arm set
    rlvr = summary.get("rlvr_8arm_rtx4070_qwen3_4b")
    _require(isinstance(rlvr, dict), "Missing rlvr_8arm_rtx4070_qwen3_4b")
    ds = rlvr.get("dataset")
    _require(isinstance(ds, dict), "Missing rlvr_8arm_rtx4070_qwen3_4b.dataset")
    _require(ds.get("hull_hard_rows") == 0, "Expected hull_hard_rows == 0")
    _require(ds.get("hull_hard_tasks_total") == 24, "Expected hull_hard_tasks_total == 24")
    _require(ds.get("rft_isdpo_rows") == 14 and ds.get("dpo_pairs") == 14, "Expected 14 RFT/iSDPO rows and 14 DPO pairs")
    _require(ds.get("grpo_groups") == 7 and ds.get("grpo_rollouts") == 42, "Expected 7 GRPO groups and 42 rollouts")

    arms = rlvr.get("arms")
    _require(isinstance(arms, dict), "Missing rlvr_8arm_rtx4070_qwen3_4b.arms")
    _require(
        set(arms.keys()) == set(EXPECTED_RLVR_ARMS),
        f"RLVR arms must equal {EXPECTED_RLVR_ARMS}, got {sorted(arms.keys())}",
    )
    for arm_name in EXPECTED_RLVR_ARMS:
        arm = arms[arm_name]
        _require(isinstance(arm, dict) and bool(arm), f"RLVR arm {arm_name!r} must be a non-empty dict")
        for field in EXPECTED_RLVR_FIELDS:
            val = arm.get(field)
            if field == "trunc":
                _require(_is_int(val) and val >= 0, f"RLVR arm {arm_name!r}: invalid trunc={val!r}")
            else:
                _require(_is_number(val), f"RLVR arm {arm_name!r}: invalid {field}={val!r}")
        _require(arm["ppl"] > 0, f"RLVR arm {arm_name!r}: ppl must be positive")
        for pct_field in ("all_pass1_pct", "all_pass4_pct", "rust_pass1_pct", "rust_pass4_pct", "hh_pass4_pct"):
            _require(0.0 <= arm[pct_field] <= 100.0, f"RLVR arm {arm_name!r}: {pct_field} out of range")
    _require(arms["stock"]["rust_pass1_pct"] == 16.7 and arms["dr_grpo_cliphigher"]["rust_pass1_pct"] == 25.0, "Unexpected RLVR rust pass@1 shift")
    _require(arms["rft"]["trunc"] == 0 and arms["dr_grpo_cliphigher"]["trunc"] == 0, "Expected trunc=0 for rft and dr_grpo_cliphigher")

    # 5. review-v2 recovery + open regressions (effort=low AND effort=off) + complete 28-case outcomes + part_c_v2
    rv = summary.get("review_v2_recovery")
    _require(isinstance(rv, dict), "Missing review_v2_recovery")
    dstats = rv.get("dataset_stats")
    _require(isinstance(dstats, dict), "Missing review_v2_recovery.dataset_stats")
    _require(
        dstats["comp_a_cot_low"] + dstats["comp_b_replay_off"] + dstats["comp_c_probe_multiturn"]
        == dstats["total_rows"]
        == 142,
        "review_v2 dataset_stats component sum must equal 142",
    )
    tsum = rv.get("train_summary")
    _require(isinstance(tsum, dict) and tsum.get("steps") == 36 and tsum.get("total_tokens") == 111934, "Invalid review_v2 train_summary")

    _require(rv["review_v1"]["diversity_k2_low_ead"] == 0.7229, "Unexpected review_v1 diversity_k2_low_ead")
    _require(rv["review_v2"]["diversity_k2_low_ead"] == 0.7422, "Unexpected review_v2 diversity_k2_low_ead")
    _require(dsum.get("review_v2_k2_ead_before") == 0.7229, "diversity_summary review_v2_k2_ead_before mismatch")
    _require(dsum.get("review_v2_k2_ead_after") == 0.7422, "diversity_summary review_v2_k2_ead_after mismatch")

    v1_off = rv["review_v1"]["effort_off"]
    v1_low = rv["review_v1"]["effort_low"]
    v2_off = rv["review_v2"]["effort_off"]
    v2_low = rv["review_v2"]["effort_low"]

    _require(v1_low["rescued_count"] == 17 and v1_low["native_cot_closure_pct"] == 39.29, "Unexpected v1_low rescue counts")
    _require(v2_low["rescued_count"] == 0 and v2_low["native_cot_closure_pct"] == 100.0, "Unexpected v2_low rescue counts")
    _require(v2_low["nonempty_unrescued_count"] == 26, "Expected v2_low nonempty_unrescued_count == 26")
    _require(
        round(100.0 * v2_low["nonempty_unrescued_count"] / 28, 2) == v2_low["nonempty_unrescued_pct"],
        "v2_low nonempty_unrescued_pct mismatch",
    )
    _require(v2_low["trunc_count"] == 4, "Expected v2_low trunc_count == 4")
    _require(
        v1_low["acc_with_rescue_pct"] == 85.71 and v2_low["acc_with_rescue_pct"] == 82.14,
        "Expected v1_low -> v2_low rescued accuracy drop 85.71% (24/28) -> 82.14% (23/28)",
    )
    # Published effort=low AND effort=off metrics (strict semantic + clean restraint + trunc)
    _require(v1_low.get("gh_strict_semantic_pct") == 0.0 and v2_low.get("gh_strict_semantic_pct") == 50.0, "Expected effort=low gh_strict_semantic 0.0% -> 50.0%")
    _require(v1_low.get("clean_restraint_pct") == 50.0 and v2_low.get("clean_restraint_pct") == 100.0, "Expected effort=low clean_restraint 50.0% -> 100.0%")
    _require(v1_off.get("clean_restraint_pct") == 100.0 and v2_off.get("clean_restraint_pct") == 100.0, "Expected effort=off clean_restraint == 100.0%")
    _require(v1_off.get("trunc_count") == 0 and v2_off.get("trunc_count") == 1, "Expected effort=off trunc regression 0 -> 1")
    _require(
        v1_off.get("gh_strict_semantic_pct") == 33.33 and v2_off.get("gh_strict_semantic_pct") == 16.67,
        "Expected effort=off gh_strict_semantic regression 33.33% -> 16.67%",
    )

    part_c_v2 = rv.get("part_c_v2")
    _require(isinstance(part_c_v2, dict), "Missing review_v2_recovery.part_c_v2")
    _require(
        set(part_c_v2.keys()) == set(EXPECTED_PART_C_V2_ARMS),
        f"part_c_v2 must contain exact arms {EXPECTED_PART_C_V2_ARMS}, got {sorted(part_c_v2.keys())}",
    )
    for arm_key in EXPECTED_PART_C_V2_ARMS:
        _verify_part_c_telemetry(arm_key, part_c_v2[arm_key], require_model=False)
        _require(part_c_v2[arm_key]["custom_probe_calls"] == 3, f"{arm_key}: expected custom_probe_calls == 3")
    _require(
        dsum.get("part_c_v2_probe_calls") == part_c_v2["v2_review_std_default"]["custom_probe_calls"] == 3,
        "diversity_summary part_c_v2_probe_calls mismatch",
    )

    reference_case_pairs: set[tuple[str, str]] | None = None
    for arm_name in ("review_v1", "review_v2"):
        for eff_name in ("effort_off", "effort_low"):
            block = rv[arm_name][eff_name]
            for req_metric in (
                "acc_unrescued_pct",
                "acc_with_rescue_pct",
                "clean_restraint_pct",
                "gh_strict_semantic_pct",
                "rescued_count",
                "native_cot_closure_pct",
                "trunc_count",
                "nonempty_unrescued_count",
                "nonempty_unrescued_pct",
                "wall_s",
            ):
                _require(_is_number(block.get(req_metric)), f"{arm_name}.{eff_name}: missing/invalid {req_metric}")
            cases = block.get("case_outcomes")
            _require(isinstance(cases, list) and len(cases) == FIXED_DESIGN_REVIEW_N_PROMPTS, f"Expected 28 cases for {arm_name}.{eff_name}")
            ids = [c.get("id") for c in cases]
            tracks = [c.get("track") for c in cases]
            _require(all(isinstance(cid, str) and bool(cid) for cid in ids), f"Invalid case id in {arm_name}.{eff_name}")
            _require(all(isinstance(tr, str) and bool(tr) for tr in tracks), f"Invalid case track in {arm_name}.{eff_name}")
            _require(len(set(ids)) == FIXED_DESIGN_REVIEW_N_PROMPTS, f"Duplicate case IDs in {arm_name}.{eff_name}")
            case_pairs = set(zip(ids, tracks))
            if reference_case_pairs is None:
                reference_case_pairs = case_pairs
            else:
                _require(
                    case_pairs == reference_case_pairs,
                    f"Paired 28-case ID/track mismatch in {arm_name}.{eff_name}: "
                    f"extra={sorted(case_pairs - reference_case_pairs)}, missing={sorted(reference_case_pairs - case_pairs)}",
                )
            n_cases = len(cases)
            for c in cases:
                _require(c.get("finish") in ("stop", "length"), f"Invalid finish in {arm_name}.{eff_name}: {c.get('id')}")
                for bfield in ("rescued", "has_reasoning", "nonempty_unrescued", "ok_unrescued", "ok_with_rescue"):
                    _require(isinstance(c.get(bfield), bool), f"Non-bool {bfield} in {arm_name}.{eff_name}: {c.get('id')}")
            _require(sum(1 for c in cases if c["finish"] == "length") == block["trunc_count"], f"trunc_count mismatch in {arm_name}.{eff_name}")
            _require(sum(1 for c in cases if c["rescued"]) == block["rescued_count"], f"rescued_count mismatch in {arm_name}.{eff_name}")
            _require(
                round(100.0 * (n_cases - block["rescued_count"]) / n_cases, 2) == block["native_cot_closure_pct"],
                f"native_cot_closure_pct mismatch in {arm_name}.{eff_name}",
            )
            _require(
                sum(1 for c in cases if c["nonempty_unrescued"]) == block["nonempty_unrescued_count"],
                f"nonempty_unrescued_count mismatch in {arm_name}.{eff_name}",
            )
            _require(
                round(100.0 * block["nonempty_unrescued_count"] / n_cases, 2) == block["nonempty_unrescued_pct"],
                f"nonempty_unrescued_pct mismatch in {arm_name}.{eff_name}",
            )
            _require(
                round(100.0 * sum(1 for c in cases if c["ok_unrescued"]) / n_cases, 2) == block["acc_unrescued_pct"],
                f"acc_unrescued_pct mismatch in {arm_name}.{eff_name}",
            )
            _require(
                round(100.0 * sum(1 for c in cases if c["ok_with_rescue"]) / n_cases, 2) == block["acc_with_rescue_pct"],
                f"acc_with_rescue_pct mismatch in {arm_name}.{eff_name}",
            )


def _scrub_review_arm(arm_dict: dict) -> dict:
    out = {"diversity_k2_low_ead": arm_dict["diversity_k2_low_ead"]}
    for eff in ("effort_off", "effort_low"):
        src = arm_dict[eff]
        details = src.get("details")
        if not isinstance(details, list) or len(details) != 28:
            raise ValueError(f"Expected 28 per-case details in {eff}")
        cases = []
        for row in details:
            if "content" not in row or row["content"] is None:
                raise ValueError(
                    f"Missing content field (None) in {eff} case {row.get('id')!r}; "
                    "refusing to coerce missing content to empty string"
                )
            if not isinstance(row["content"], str):
                raise ValueError(f"Non-string content in {eff} case {row.get('id')!r}")
            rescued = bool(row["rescued"])
            content_is_empty = row["content"].strip() == ""
            nonempty_raw = (not content_is_empty) and (not rescued)
            cases.append(
                {
                    "id": row["id"],
                    "track": row["track"],
                    "finish": row["finish"],
                    "rescued": rescued,
                    "has_reasoning": bool(row["has_reasoning"]),
                    "nonempty_unrescued": nonempty_raw,
                    "ok_unrescued": bool(row["ok_unrescued"]),
                    "ok_with_rescue": bool(row["ok_with_rescue"]),
                }
            )
        block = {k: v for k, v in src.items() if k != "details"}
        nonempty_count = sum(1 for c in cases if c["nonempty_unrescued"])
        block["nonempty_unrescued_count"] = nonempty_count
        block["nonempty_unrescued_pct"] = round(100.0 * nonempty_count / len(cases), 2)
        block["case_outcomes"] = cases
        out[eff] = block
    return out


def _extract_arm_fixture_and_response_identity(arm_key: str, arm_raw: dict) -> tuple[str, str]:
    """Require explicit fixture_id and response_sha256 (or raw response text) on raw arm before attaching grades."""
    fix_id = arm_raw.get("fixture_id")
    _require(
        isinstance(fix_id, str) and bool(fix_id.strip()),
        f"{arm_key}: raw arm missing non-empty fixture_id required for bound adjudication",
    )
    resp_sha = arm_raw.get("response_sha256")
    if isinstance(resp_sha, str) and re.fullmatch(r"[0-9a-f]{64}", resp_sha):
        return fix_id, resp_sha
    for text_key in ("response", "content", "final_review"):
        text_val = arm_raw.get(text_key)
        if isinstance(text_val, str) and bool(text_val.strip()):
            return fix_id, hashlib.sha256(text_val.encode("utf-8")).hexdigest()
    raise ValueError(
        f"{arm_key}: raw arm missing response_sha256 or non-empty response text required for bound adjudication"
    )


def _attach_bound_adjudication(
    arm_key: str,
    arm_raw: dict,
    adjudication_section: dict | None,
) -> dict | None:
    """Bind external manual adjudication strictly by SHA-256 + fixture_id + response_sha256 + schema/bounds."""
    if adjudication_section is None:
        return None
    if arm_key not in adjudication_section:
        raise ValueError(f"Adjudication JSON missing arm {arm_key!r}")
    entry = adjudication_section[arm_key]
    arm_fixture_id, arm_response_sha256 = _extract_arm_fixture_and_response_identity(arm_key, arm_raw)
    expected_sha = _arm_payload_sha256(arm_raw)
    _validate_adjudication_obj(
        arm_key,
        entry,
        is_bound=True,
        arm_run_sha256=expected_sha,
        arm_fixture_id=arm_fixture_id,
        arm_response_sha256=arm_response_sha256,
    )
    bound = dict(entry)
    bound["evidence_status"] = "bound_manual_adjudication"
    return bound


def run_negative_controls(summary: dict) -> None:
    """In-memory negative controls proving fail-closed gates reject missing groups, ID breaks, and bad grades."""
    cases = []

    # 1. Emptying uncapped_qwen4_verify
    m1 = copy.deepcopy(summary)
    m1["uncapped_qwen4_verify"] = {}
    cases.append(("empty uncapped_qwen4_verify", m1))

    # 2. Emptying review_all_28
    m2 = copy.deepcopy(summary)
    m2["diversity_audit_496"]["review_all_28"] = {}
    cases.append(("empty review_all_28", m2))

    # 3. Replacing one low-effort v2 case ID with an unrelated unique ID
    m3 = copy.deepcopy(summary)
    m3["review_v2_recovery"]["review_v2"]["effort_low"]["case_outcomes"][0]["id"] = "unrelated-case-id"
    cases.append(("unpaired v2 case_outcomes ID", m3))

    # 4. Deleting gh_strict_semantic_pct from review_v2 effort_low
    m4 = copy.deepcopy(summary)
    del m4["review_v2_recovery"]["review_v2"]["effort_low"]["gh_strict_semantic_pct"]
    cases.append(("deleted v2 effort_low gh_strict_semantic_pct", m4))

    # 5. Deleting diversity_summary.track1b_n_tasks (read by figures/render.py collapse())
    m5 = copy.deepcopy(summary)
    del m5["diversity_audit_496"]["diversity_summary"]["track1b_n_tasks"]
    cases.append(("deleted diversity_summary.track1b_n_tasks", m5))

    # 6. Contradictory manual adjudication (99/6 catches + mismatched run_sha256) on archive read
    m6 = copy.deepcopy(summary)
    m6["diversity_audit_496"]["part_c_6bug_ab"]["arm1_review_std"]["run_sha256"] = "a" * 64
    m6["diversity_audit_496"]["part_c_6bug_ab"]["arm1_review_std"]["manual_adjudication"] = {
        "run_sha256": "b" * 64,
        "fixture_id": "6bug-fixture",
        "seeded_caught": 99,
        "seeded_total": 6,
        "false_positives": 0,
    }
    cases.append(("contradictory 99/6 manual adjudication + digest mismatch", m6))

    for label, mutated in cases:
        try:
            verify_assertions(mutated)
        except ValueError:
            pass
        else:
            raise RuntimeError(f"NEGATIVE CONTROL FAILED: {label} did not raise ValueError!")

    # 7. Contradictory grade on attachment even with a matching SHA-256 MUST raise ValueError
    resp_text = "seeded review findings"
    resp_sha = hashlib.sha256(resp_text.encode("utf-8")).hexdigest()
    raw_arm = {"fixture_id": "6bug-fixture", "response": resp_text, "wall_s": 100.0, "telemetry": {"turns": 2}}
    good_sha = _arm_payload_sha256(raw_arm)
    try:
        _attach_bound_adjudication(
            "arm1_review_std",
            raw_arm,
            {
                "arm1_review_std": {
                    "run_sha256": good_sha,
                    "fixture_id": "6bug-fixture",
                    "response_sha256": resp_sha,
                    "seeded_caught": 99,
                    "seeded_total": 6,
                    "false_positives": 0,
                }
            },
        )
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: _attach_bound_adjudication accepted 99/6 catches!")

    # 8. Telemetry-only raw arm (missing fixture_id / response_sha256) MUST be rejected even with matching run_sha256
    minimal_arm = {"wall_s": 100.0, "telemetry": {"turns": 2}}
    minimal_sha = _arm_payload_sha256(minimal_arm)
    try:
        _attach_bound_adjudication(
            "arm1_review_std",
            minimal_arm,
            {
                "arm1_review_std": {
                    "run_sha256": minimal_sha,
                    "fixture_id": "unrelated-fixture",
                    "response_sha256": resp_sha,
                    "seeded_caught": 2,
                    "seeded_total": 6,
                    "false_positives": 0,
                }
            },
        )
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: _attach_bound_adjudication accepted telemetry-only arm without fixture/response identity!")


def rebuild_from_runs(args: argparse.Namespace) -> dict:
    runs = Path(args.runs_dir)
    track1b = _load_required(runs / args.track1b_file)
    gated_b4g = _load_required(runs / args.gated_b4g_file)
    mono_capped = _load_required(runs / args.monorepo_capped_file)
    mono_uncapped = _load_required(runs / args.monorepo_uncapped_file)
    uncapped_qwen4 = _load_required(runs / args.uncapped_qwen4_file)
    rlvr_main = _load_required(runs / args.rlvr_main_file)
    rlvr_dapo = _load_required(runs / args.rlvr_dapo_file)

    div_dir = runs / args.diversity_audit_dir
    part_b_sum = _load_required(div_dir / "part_b_summary.json")
    part_b_diag = _load_required(div_dir / "part_b_deep_diag.json")
    part_c_raw = _load_required(div_dir / "part_c_raw.json")

    rv2_dir = runs / args.review_v2_dir
    rv2_stats = _load_required(rv2_dir / "dataset_stats.json")
    rv2_train = _load_required(rv2_dir / "train_metrics.json")
    rv2_ab = _load_required(rv2_dir / "eval_v2_ab.json")
    rv2_partc = _load_required(rv2_dir / "part_c_v2_results.json")

    adjudication_data = None
    if args.adjudication_json:
        adjudication_data = _load_required(Path(args.adjudication_json))

    t1b_hh = track1b["track1b_partial_hull_hard"]
    t1b_hh_muon = track1b["track1b_hull_hard_armB_fixed_muon"]
    t1b_rm = track1b["track1b_rust_metal"]
    t1b_armd = track1b["track1b_armD_and_ttt"]
    kernel_section = track1b.get("b4g_v2_and_gating") or track1b[args.kernel_section_key]

    v1_b4g = mono_capped["v1_unbalanced_archive"]["suiteA_deep_b4g"]
    v2_b4g = mono_capped["suiteA_deep_b4g"]

    rlvr_arms = merge_rlvr_arms(rlvr_main["arms"], rlvr_dapo["arms"])

    trap_src = part_b_diag["review_low_think_trap"]
    diff_empty = (
        trap_src["empty_by_track"]["turning_point_diff"]["empty"]
        + trap_src["empty_by_track"]["gh_heldout_buggy"]["empty"]
    )
    diff_total = (
        trap_src["empty_by_track"]["turning_point_diff"]["total"]
        + trap_src["empty_by_track"]["gh_heldout_buggy"]["total"]
    )

    def scrub_review_all28(arm: dict) -> dict:
        d = arm["diversity"]
        return {
            "n_prompts": arm["n_prompts"],
            "n_verdict_prompts": arm["n_verdict_prompts"],
            "acc_at_1": arm["acc_at_1"],
            "pass_at_4": arm["pass_at_4"],
            "verdict_acc_at_1": arm["verdict_acc_at_1"],
            "verdict_mv_at_4": arm["verdict_mv_at_4"],
            "exact_dup_pair_rate": d["exact_dup_pair_rate"],
            "ead_mean_1_4": d["ead_mean_1_4"],
            "D_a_tfidf": d["D_a_tfidf"],
            "D_c_tfidf_uncond": d["D_c_tfidf_uncond"],
            "D_c_tfidf_cond": d["D_c_tfidf_cond"],
            "V_a_tfidf": d["V_a_tfidf"],
            "V_c_tfidf_uncond": d["V_c_tfidf_uncond"],
            "V_c_tfidf_cond": d["V_c_tfidf_cond"],
            "prompts_with_ge2_correct": d["prompts_with_ge2_correct"],
            "mean_words": arm["mean_words"],
            "mean_wall_s_per_sample": arm["mean_wall_s_per_sample"],
        }

    def scrub_ghost_arm(arm: dict) -> dict:
        d = arm["diversity"]
        return {
            "n_prompts": arm["n_prompts"],
            "adherence_rate": arm["adherence_rate"],
            "lowercase_start_rate": arm["lowercase_start_rate"],
            "zero_em_dash_rate": arm["zero_em_dash_rate"],
            "zero_slop_rate": arm["zero_slop_rate"],
            "concise_rate": arm["concise_rate"],
            "mean_words": arm["mean_words"],
            "gold_mean_words": arm["gold_mean_words"],
            "mean_len_ratio": arm["mean_len_ratio"],
            "neg_contraction_no_apos_rate": arm["neg_contraction_no_apos_rate"],
            "neg_contraction_counts": arm["neg_contraction_counts"],
            "mean_wall_s_per_sample": arm["mean_wall_s_per_sample"],
            "exact_dup_pair_rate": d["exact_dup_pair_rate"],
            "ead_mean_1_4": d["ead_mean_1_4"],
            "D_a_tfidf": d["D_a_tfidf"],
            "D_c_tfidf_uncond": d["D_c_tfidf_uncond"],
            "D_c_tfidf_cond": d["D_c_tfidf_cond"],
            "V_a_tfidf": d["V_a_tfidf"],
            "V_c_tfidf_uncond": d["V_c_tfidf_uncond"],
            "V_c_tfidf_cond": d["V_c_tfidf_cond"],
            "V_a_shingle": d["V_a_shingle"],
            "V_c_shingle_uncond": d["V_c_shingle_uncond"],
            "V_c_shingle_cond": d["V_c_shingle_cond"],
            "prompts_with_ge2_correct": d["prompts_with_ge2_correct"],
        }

    # Regenerate ONLY telemetry for Part C (never attach hardcoded grades by arm name).
    part_c_arms_raw = part_c_raw.get("arms")
    _require(isinstance(part_c_arms_raw, dict), "part_c_raw.json missing 'arms'")
    _require(
        set(part_c_arms_raw.keys()) == set(EXPECTED_PART_C_ARMS),
        f"part_c_raw arms must equal {EXPECTED_PART_C_ARMS}, got {sorted(part_c_arms_raw.keys())}",
    )
    part_c_adj = adjudication_data.get("part_c_6bug_ab") if adjudication_data is not None else None
    part_c_scrubbed = {}
    for arm_key in EXPECTED_PART_C_ARMS:
        arm_val = part_c_arms_raw[arm_key]
        tel = arm_val["telemetry"]
        rec = {
            "model": arm_val["model"],
            "wall_s": arm_val["wall_s"],
            "output_chars": arm_val["output_chars"],
            "turns": tel["turns"],
            "read_calls": tel["read_calls"],
            "bash_calls": tel["bash_calls"],
            "custom_probe_calls": tel["custom_probe_calls"],
            "usage": tel["usage"],
            "run_sha256": _arm_payload_sha256(arm_val),
        }
        bound_adj = _attach_bound_adjudication(arm_key, arm_val, part_c_adj)
        if bound_adj is not None:
            rec["fixture_id"] = bound_adj["fixture_id"]
            rec["response_sha256"] = bound_adj["response_sha256"]
            rec["manual_adjudication"] = bound_adj
        else:
            rec["adjudication_evidence_status"] = "telemetry_only_no_manual_adjudication"
        part_c_scrubbed[arm_key] = rec

    part_c_v2_adj = adjudication_data.get("part_c_v2") if adjudication_data is not None else None
    _require(
        set(rv2_partc.keys()) == set(EXPECTED_PART_C_V2_ARMS),
        f"part_c_v2_results.json arms must equal {EXPECTED_PART_C_V2_ARMS}, got {sorted(rv2_partc.keys())}",
    )
    part_c_v2_scrubbed = {}
    for arm_key in EXPECTED_PART_C_V2_ARMS:
        v = rv2_partc[arm_key]
        rec = {
            "wall_s": v["wall_s"],
            "turns": v["telemetry"]["turns"],
            "read_calls": v["telemetry"]["read_calls"],
            "custom_probe_calls": v["telemetry"]["custom_probe_calls"],
            "usage": v["telemetry"]["usage"],
            "run_sha256": _arm_payload_sha256(v),
        }
        bound_adj = _attach_bound_adjudication(arm_key, v, part_c_v2_adj)
        if bound_adj is not None:
            rec["fixture_id"] = bound_adj["fixture_id"]
            rec["response_sha256"] = bound_adj["response_sha256"]
            rec["manual_adjudication"] = bound_adj
        else:
            rec["adjudication_evidence_status"] = "telemetry_only_no_manual_adjudication"
        part_c_v2_scrubbed[arm_key] = rec

    nt20 = part_b_diag["nontrivial_20_prompts"]
    ghost_arms = {k: scrub_ghost_arm(part_b_sum["ghost"]["arms"][k]) for k in ("ghost_lora", "fast_stock")}
    rv1_scrubbed = _scrub_review_arm(rv2_ab["review_v1"])
    rv2_scrubbed = _scrub_review_arm(rv2_ab["review_v2"])

    review_v1_valid_delta_pct = round(
        (nt20["review_off"]["D_c_tfidf_cond"] - nt20["deep_low"]["D_c_tfidf_cond"])
        / nt20["deep_low"]["D_c_tfidf_cond"]
        * 100.0,
        1,
    )
    ghost_all_delta_pct = round(
        (ghost_arms["ghost_lora"]["D_c_tfidf_uncond"] - ghost_arms["fast_stock"]["D_c_tfidf_uncond"])
        / ghost_arms["fast_stock"]["D_c_tfidf_uncond"]
        * 100.0,
        1,
    )
    ghost_valid_delta_pct = round(
        (ghost_arms["ghost_lora"]["D_c_tfidf_cond"] - ghost_arms["fast_stock"]["D_c_tfidf_cond"])
        / ghost_arms["fast_stock"]["D_c_tfidf_cond"]
        * 100.0,
        1,
    )

    rlvr_dataset = dict(rlvr_main["dataset"])
    if "hull_hard_tasks_total" not in rlvr_dataset:
        # Fixed benchmark design count (24 hull_hard tasks), labeled as historical external mining metadata
        rlvr_dataset["hull_hard_tasks_total"] = FIXED_DESIGN_TRACK1B_N_TASKS
        rlvr_dataset["hull_hard_mining_evidence_status"] = "historical_external_log"

    return {
        "b4g_track1b_glimmer30b": {
            "hull_hard": {
                # Fixed benchmark design count (not dynamically counted from per-task rows in this aggregate)
                "n_tasks": FIXED_DESIGN_TRACK1B_N_TASKS,
                "stock": {"pass1": t1b_hh["armA_stock"]["pass1"], "pass4": t1b_hh["armA_stock"]["passk"]},
                "lora_muon_fixed": {
                    "pass1": t1b_hh_muon["eval"]["pass1"],
                    "pass4": t1b_hh_muon["eval"]["passk"],
                    "eval_ppl": t1b_hh_muon["train"]["eval_ppl"],
                },
                "b4g_isdpo": {
                    "pass1": t1b_hh["armC_cart_eval"]["pass1"],
                    "pass4": t1b_hh["armC_cart_eval"]["passk"],
                    "eval_ppl": t1b_hh["armC_cart_train"]["eval_ppl"],
                    "global_layers": t1b_hh["armC_cart_train"]["global_layers"],
                    "prefix_len": t1b_hh["armC_cart_train"]["prefix_len"],
                },
                "stacked_unweighted_armD": {
                    "pass1": t1b_armd["armD_hull_hard"]["pass1"],
                    "pass4": t1b_armd["armD_hull_hard"]["passk"],
                },
            },
            "rust_metal": {
                # Fixed benchmark design count (24 unseen rust_metal tasks)
                "n_tasks": FIXED_DESIGN_TRACK1B_N_TASKS,
                "rust_metal_pass4_variant": "L15..51 zero-init .b4g",
                "stock": {"pass1": t1b_rm["armA_stock"]["pass1"], "pass4": t1b_rm["armA_stock"]["passk"]},
                "lora_muon": {
                    "pass1": t1b_rm["armB_lora_eval"]["pass1"],
                    "pass4": t1b_rm["armB_lora_eval"]["passk"],
                    "eval_ppl": t1b_rm["armB_lora_train"]["eval_ppl"],
                },
                "b4g_isdpo": {
                    "pass1": t1b_rm["armC_cart_eval"]["pass1"],
                    "pass4": t1b_rm["armC_cart_eval"]["passk"],
                    "eval_ppl": t1b_rm["armC_cart_train"]["eval_ppl"],
                },
                "stacked_unweighted_armD": {
                    "pass1": t1b_armd["armD_rust_metal"]["pass1"],
                    "pass4": t1b_armd["armD_rust_metal"]["passk"],
                },
            },
        },
        "b4g_layer_ablation_monorepo": {
            "v1_doc_seeded_L3_51": {
                "global_layers": v1_b4g["train"]["global_layers"],
                "prefix_len": v1_b4g["train"]["prefix_len"],
                "eval_ppl": v1_b4g["train"]["eval_ppl"],
                "pass1": v1_b4g["eval"]["pass1"],
                "pass3": v1_b4g["eval"]["passk"],
            },
            "v2_zero_init_L15_51": {
                "global_layers": v2_b4g["train"]["global_layers"],
                "prefix_len": v2_b4g["train"]["prefix_len"],
                "eval_ppl": v2_b4g["train"]["eval_ppl"],
                "pass1": v2_b4g["eval"]["pass1"],
                "pass3": v2_b4g["eval"]["passk"],
            },
            "v1_to_v2_confounds": [
                "layer_placement_L3_51_vs_L15_51",
                "initialization_doc_seeded_vs_zero_init",
                "prefix_slot_count_216_vs_128",
                "unshuffled_RC_first_CE_cursor_in_v1",
                "eval_max_tokens_320_cap",
            ],
            "gated_stack_v2_8task": gated_b4g,
            "kernel_speedup": kernel_section["kernel_microbench_p257_s1025"],
        },
        "diversity_audit_496": {
            "config": {
                "k": part_b_sum["config"]["k"],
                "seeds": part_b_sum["config"]["seeds"],
                "temperature": part_b_sum["config"]["temperature"],
                "top_p": part_b_sum["config"]["top_p"],
                "review_n_prompts": part_b_sum["config"]["review_n_prompts"],
                "ghost_n_prompts": part_b_sum["config"]["ghost_n_prompts"],
                "total_requests": (
                    3 * part_b_sum["config"]["review_n_prompts"] * part_b_sum["config"]["k"]
                    + 2 * part_b_sum["config"]["ghost_n_prompts"] * part_b_sum["config"]["k"]
                ),
                "evidence_status": "archived_verified_aggregates_scrubbed_of_host_and_raw_outputs",
            },
            "diversity_summary": {
                "review_n_prompts": 20,
                "ghost_n_prompts": 20,
                "review_v1_valid_delta_pct": review_v1_valid_delta_pct,
                "ghost_all_delta_pct": ghost_all_delta_pct,
                "ghost_valid_delta_pct": ghost_valid_delta_pct,
                "review_v2_k2_ead_before": rv1_scrubbed["diversity_k2_low_ead"],
                "review_v2_k2_ead_after": rv2_scrubbed["diversity_k2_low_ead"],
                "ead_definition": EAD_DEFINITION,
                "part_c_baseline_probe_calls": part_c_scrubbed["arm1_review_std"]["custom_probe_calls"],
                "part_c_v2_probe_calls": part_c_v2_scrubbed["v2_review_std_default"]["custom_probe_calls"],
                "rust_metal_pass4_variant": "L15..51 zero-init .b4g",
                # Fixed benchmark design count matching b4g_track1b_glimmer30b.rust_metal.n_tasks
                "track1b_n_tasks": FIXED_DESIGN_TRACK1B_N_TASKS,
            },
            "review_all_28": {
                k: scrub_review_all28(part_b_sum["review"]["arms"][k])
                for k in ("review_off", "review_low", "deep_low")
            },
            "review_low_think_trap": {
                "total_samples": trap_src["total_samples"],
                "empty_content_samples": trap_src["empty_content_samples"],
                "empty_content_rate": trap_src["empty_content_rate"],
                "nonempty_with_think_samples": trap_src["nonempty_with_think_samples"],
                "normal_acc_at_1": trap_src["normal_acc_at_1"],
                "rescued_acc_at_1": trap_src["rescued_acc_at_1"],
                "diff_empty_samples": diff_empty,
                "diff_total_samples": diff_total,
                "empty_by_track": trap_src["empty_by_track"],
            },
            "review_nontrivial_20": nt20,
            "ghost_20": ghost_arms,
            "part_c_6bug_ab": part_c_scrubbed,
        },
        "uncapped_qwen4_verify": uncapped_qwen4,
        "monorepo_clean_uncapped_suiteA": {
            k: {
                "pass1": mono_uncapped[k]["pass1"],
                "grounded_f1": mono_uncapped[k]["grounded_f1"],
                "false_positives": mono_uncapped[k]["false_positives"],
                "truncated_rollouts": mono_uncapped[k]["truncated_rollouts"],
                "mean_gen_tokens": mono_uncapped[k]["mean_gen_tokens"],
            }
            for k in (
                "suiteA_uncapped_fast_off",
                "suiteA_uncapped_fast_low",
                "suiteA_uncapped_deep_off",
                "suiteA_uncapped_deep_low",
                "suiteA_uncapped_deep_existing_review",
            )
        },
        "rlvr_8arm_rtx4070_qwen3_4b": {
            "model": rlvr_main["model"],
            "dataset": rlvr_dataset,
            "arms": rlvr_arms,
        },
        "review_v2_recovery": {
            "closure_metric_definition": (
                "Three distinct events: (1) zero server EOS rescue (native_cot_closure_pct = "
                "100 * (28 - rescued_count) / 28 = 100.0% on review_v2 effort=low, 0/28 rescued); "
                "(2) non-empty final answer without rescue (nonempty_unrescued_pct = 26/28 = 92.86%, "
                "with 2/28 hitting finish=length inside <think> and emitting empty content); and "
                "(3) literal </think> token observation, which is NOT recorded as a separate boolean "
                "field in the saved case_outcomes schema."
            ),
            "dataset_stats": rv2_stats,
            "train_summary": {
                k: rv2_train[k]
                for k in (
                    "steps",
                    "total_tokens",
                    "start_layer",
                    "rank",
                    "alpha",
                    "peak_metal_vram_gb",
                    "mean_tok_per_sec",
                    "eval_ppl",
                    "verify_hotswap_ms",
                    "verify_logit_max_abs_diff",
                )
            },
            "review_v1": rv1_scrubbed,
            "review_v2": rv2_scrubbed,
            "part_c_v2": part_c_v2_scrubbed,
        },
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Verify or regenerate post-training-collapse-and-nope-cartridges audit_summary.json (fail-closed).")
    ap.add_argument("--runs-dir", default=os.environ.get("B4_RUNS_DIR"), help="Raw benchmark runs directory (env: B4_RUNS_DIR)")
    ap.add_argument("--out", default=None, help="Override summary JSON path (default: audit_summary.json in verify mode, audit_summary.rebuilt.json in rebuild mode)")
    ap.add_argument(
        "--update-checked-in",
        action="store_true",
        help="When rebuilding with --runs-dir, write directly to repro/audit_summary.json instead of repro/audit_summary.rebuilt.json",
    )
    ap.add_argument(
        "--adjudication-json",
        default=None,
        help="Optional manual adjudication JSON bound by per-arm run_sha256 digest (fails closed on mismatch)",
    )
    ap.add_argument("--track1b-file", default="track1b_cartridge_vs_lora.json")
    ap.add_argument("--gated-b4g-file", default="b4g_v2_gated_ab/ab_results.json")
    ap.add_argument("--monorepo-capped-file", default="monorepo_eval/results.json")
    ap.add_argument("--monorepo-uncapped-file", default="monorepo_eval_clean/results.json")
    ap.add_argument("--uncapped-qwen4-file", default="uncapped_qwen4_verify/results.json")
    ap.add_argument("--rlvr-main-file", default="rlvr_8arm_ablation/results.json")
    ap.add_argument("--rlvr-dapo-file", default="rlvr_8arm_ablation/arms_7_8_dapo.json")
    ap.add_argument("--diversity-audit-dir", default="review_diversity_audit")
    ap.add_argument("--review-v2-dir", default="review_v2_lora")
    ap.add_argument("--kernel-section-key", default="b4g_v2_and_gating")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs_dir:
        out_path = Path(args.out) if args.out else (DEFAULT_ARCHIVE if args.update_checked_in else DEFAULT_REBUILT)
        summary = rebuild_from_runs(args)
        verify_assertions(summary)
        run_negative_controls(summary)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote {out_path} (all checks + 8/8 negative controls passed)")
    else:
        in_path = Path(args.out) if args.out else DEFAULT_ARCHIVE
        summary = _load_required(in_path)
        verify_assertions(summary)
        run_negative_controls(summary)
        print(f"Verified {in_path} (all checks + 8/8 negative controls passed)")


if __name__ == "__main__":
    main()
