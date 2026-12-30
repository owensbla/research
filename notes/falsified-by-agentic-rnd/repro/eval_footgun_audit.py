#!/usr/bin/env python3
"""Deterministic fail-closed CPU audit script for falsified-by-agentic-rnd:
FALSIFIED_BY Agentic R&D and Evaluation Failure Modes.

Uses explicit ValueError checks everywhere (never Python `assert`, so `python3 -BO`
enforces every gate).

Usage:
  - Without --runs-dir / B4_RUNS_DIR: verifies all invariants against the
    checked-in repro/footgun_audit_summary.json and runs in-memory negative controls.
  - With --runs-dir <path> --b4-repo <path>: rebuilds summary from raw run logs
    and eval.jsonl (fail-closed if any required input or coding arm is missing)
    into repro/footgun_audit_summary.rebuilt.json by default. Pass
    --update-checked-in to intentionally overwrite repro/footgun_audit_summary.json.
"""

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

REPRO_DIR = Path(__file__).resolve().parent
CHECKED_IN_SUMMARY = REPRO_DIR / "footgun_audit_summary.json"
DEFAULT_REBUILD_OUT = REPRO_DIR / "footgun_audit_summary.rebuilt.json"

EXPECTED_EMPTY_MCA_IDS = {
    "gh-heldout-01",
    "gh-heldout-02",
    "gh-heldout-03",
    "gh-heldout-04",
    "gh-heldout-05",
    "gh-heldout-06",
}

EXPECTED_UNCAPPED_CODING_ARMS = {
    "fast_rust_metal_stock",
    "fast_rust_metal_lora",
    "fast_hull_hard_stock",
    "fast_hull_hard_lora",
}


def _require(condition: bool, msg: str) -> None:
    if not condition:
        raise ValueError(msg)


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def strip_phase_prefix(entry: str) -> str:
    """Normalize legacy internal prototype prefixes (p1_, p2_, p3_) into clean descriptive keys."""
    for old, new in (
        ("p1_kepler_", "kepler_"),
        ("p2_swe_", "swe_"),
        ("p3_recency", "kv8x_recency"),
        ("p3_sink4_recency12", "kv8x_sink4_recency12"),
        ("p3_deltas_", "kv8x_deltas_"),
        ("p3_deltakv_", "kv8x_deltakv_"),
    ):
        if entry.startswith(old):
            return new + entry[len(old):]
    return entry


def check_uncapped_coding_arms(uncapped_verify: dict) -> bool:
    """Fail-closed check that all 4 named uncapped coding arms are present and have zero truncations/unclosed fences."""
    _require(isinstance(uncapped_verify, dict) and len(uncapped_verify) > 0, "uncapped_verify must be a non-empty dict")
    actual_arms = set(uncapped_verify.keys())
    _require(
        actual_arms == EXPECTED_UNCAPPED_CODING_ARMS,
        f"Expected exact 4 named coding arms {sorted(EXPECTED_UNCAPPED_CODING_ARMS)}, got {sorted(actual_arms)}",
    )
    for arm_name in sorted(EXPECTED_UNCAPPED_CODING_ARMS):
        arm = uncapped_verify[arm_name]
        _require(isinstance(arm, dict), f"Coding arm {arm_name} must be a dict")
        _require(
            "truncated_rollouts" in arm and "unclosed_fences" in arm,
            f"Coding arm {arm_name} missing truncated_rollouts or unclosed_fences",
        )
        _require(
            isinstance(arm["truncated_rollouts"], int) and arm["truncated_rollouts"] == 0,
            f"Coding arm {arm_name} has non-zero truncated_rollouts: {arm['truncated_rollouts']!r}",
        )
        _require(
            isinstance(arm["unclosed_fences"], int) and arm["unclosed_fences"] == 0,
            f"Coding arm {arm_name} has non-zero unclosed_fences: {arm['unclosed_fences']!r}",
        )
    return True


def _is_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def verify_assertions(summary: dict) -> None:
    """Validate all falsified-by-agentic-rnd summary invariants using explicit ValueError (never assert)."""
    _require(isinstance(summary, dict), "Summary root must be a dict")

    cap = summary.get("max_tokens_320_cap_flip")
    _require(isinstance(cap, dict), "Missing max_tokens_320_cap_flip")

    # Require ALL published cap-table fields (pass1, grounded_f1, false_positives, tokens, trunc)
    expected_cap_arms = {
        "fast_stock_capped_320": {
            "pass1": 0.375,
            "grounded_f1": 0.4,
            "false_positives": 8,
            "mean_gen_tokens": 278.5,
        },
        "fast_stock_uncapped_off": {
            "pass1": 0.75,
            "grounded_f1": 0.7273,
            "false_positives": 2,
            "mean_gen_tokens": 602.1,
            "max_gen_tokens": 1125,
            "truncated_rollouts": 0,
        },
        "deep_stock_capped_320": {
            "pass1": 0.75,
            "grounded_f1": 0.7857,
            "false_positives": 5,
        },
        "deep_stock_uncapped_low": {
            "pass1": 0.9167,
            "grounded_f1": 0.9091,
            "false_positives": 0,
            "mean_gen_tokens": 586.9,
            "truncated_rollouts": 0,
        },
    }
    for arm_name, expected_fields in expected_cap_arms.items():
        arm = cap.get(arm_name)
        _require(isinstance(arm, dict) and bool(arm), f"Missing or empty cap arm: {arm_name}")
        for field, expected_val in expected_fields.items():
            _require(field in arm and arm[field] is not None, f"{arm_name} missing required field {field!r}")
            actual_val = arm[field]
            if isinstance(expected_val, int):
                _require(_is_int(actual_val) and actual_val == expected_val, f"{arm_name}.{field}={actual_val!r} != {expected_val!r}")
            else:
                _require(_is_number(actual_val) and actual_val == expected_val, f"{arm_name}.{field}={actual_val!r} != {expected_val!r}")
        # Arithmetic consistency bounds on 24-diff suite (12 buggy + 12 clean)
        _require(0 <= arm["false_positives"] <= 12, f"{arm_name}: false_positives out of [0, 12]")
        _require(0.0 <= arm["grounded_f1"] <= 1.0, f"{arm_name}: grounded_f1 out of [0, 1]")
        _require(0.0 <= arm["pass1"] <= 1.0, f"{arm_name}: pass1 out of [0, 1]")
        if "mean_gen_tokens" in arm:
            _require(arm["mean_gen_tokens"] > 0, f"{arm_name}: mean_gen_tokens must be > 0")
        if "max_gen_tokens" in arm:
            _require(arm["max_gen_tokens"] >= arm["mean_gen_tokens"], f"{arm_name}: max_gen_tokens < mean_gen_tokens")

    _require(cap.get("uncapped_coding_all_arms_trunc_zero") is True, "Expected uncapped_coding_all_arms_trunc_zero is True")

    blindspot = summary.get("empty_assertion_blindspot")
    _require(isinstance(blindspot, dict), "Missing empty_assertion_blindspot")
    empty_ids = blindspot.get("empty_must_contain_any_ids")
    _require(isinstance(empty_ids, list), "empty_must_contain_any_ids must be a list")
    _require(len(empty_ids) == 6, f"Expected 6 empty must_contain_any IDs, got {len(empty_ids)}")
    _require(len(set(empty_ids)) == 6, f"Duplicate IDs in empty_must_contain_any_ids: {empty_ids}")
    _require(
        set(empty_ids) == EXPECTED_EMPTY_MCA_IDS,
        f"empty_must_contain_any_ids mismatch: expected {sorted(EXPECTED_EMPTY_MCA_IDS)}, got {sorted(set(empty_ids))}",
    )
    _require(blindspot.get("review_v1_off_headline_acc_pct") == 100.0, "Expected review_v1_off_headline_acc_pct == 100.0")
    _require(blindspot.get("review_v1_off_gh_strict_semantic_pct") == 33.33, "Expected review_v1_off_gh_strict_semantic_pct == 33.33")
    _require(blindspot.get("review_v2_low_gh_strict_semantic_pct") == 50.0, "Expected review_v2_low_gh_strict_semantic_pct == 50.0")

    loop = summary.get("uncapped_turn_loop_pathology")
    _require(isinstance(loop, dict), "Missing uncapped_turn_loop_pathology")
    _require(loop.get("deep_blind_max_turns") == 105, "Expected deep_blind_max_turns == 105")
    _require(loop.get("deep_blind_total_tokens") == 5601021, "Expected deep_blind_total_tokens == 5601021")
    _require(loop.get("deep_b4i_max_turns") == 446, "Expected deep_b4i_max_turns == 446")
    _require(loop.get("deep_b4i_total_tokens") == 7236913, "Expected deep_b4i_total_tokens == 7236913")

    ledger = summary.get("oracle_falsified_ledger")
    _require(isinstance(ledger, dict), "Missing oracle_falsified_ledger")
    falsified = ledger.get("falsified")
    wins = ledger.get("verified_wins")
    _require(isinstance(falsified, list) and len(falsified) == 7 and len(set(falsified)) == 7, "Expected 7 unique falsified entries")
    _require(isinstance(wins, list) and len(wins) == 4 and len(set(wins)) == 4, "Expected 4 unique verified_wins entries")
    _require(ledger.get("n_falsified") == 7, "Expected n_falsified == 7")
    _require(ledger.get("n_verified_wins") == 4, "Expected n_verified_wins == 4")


def run_negative_controls(summary: dict) -> None:
    """In-memory negative controls proving fail-closed gates reject duplicates, missing F1/FP, and empty coding dicts."""
    # 1. Repeating one ID 6 times MUST raise ValueError
    dup_ids_summary = copy.deepcopy(summary)
    dup_ids_summary["empty_assertion_blindspot"]["empty_must_contain_any_ids"] = ["gh-heldout-01"] * 6
    try:
        verify_assertions(dup_ids_summary)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: repeated empty_must_contain_any ID x6 was not rejected!")

    # 2. Empty uncapped coding arms dict MUST raise ValueError (never vacuous all() == True!)
    try:
        check_uncapped_coding_arms({})
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: empty uncapped coding arms dict was not rejected!")

    # 3. Missing one of the 4 named coding arms MUST raise ValueError
    partial_arms = {
        k: {"truncated_rollouts": 0, "unclosed_fences": 0}
        for k in sorted(EXPECTED_UNCAPPED_CODING_ARMS)[:3]
    }
    try:
        check_uncapped_coding_arms(partial_arms)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: partial 3/4 coding arms dict was not rejected!")

    # 4. Removing cap-table grounded_f1 / false_positives fields MUST raise ValueError
    no_f1_fp = copy.deepcopy(summary)
    for arm_name in ("fast_stock_capped_320", "fast_stock_uncapped_off", "deep_stock_capped_320", "deep_stock_uncapped_low"):
        no_f1_fp["max_tokens_320_cap_flip"][arm_name].pop("grounded_f1", None)
        no_f1_fp["max_tokens_320_cap_flip"][arm_name].pop("false_positives", None)
    try:
        verify_assertions(no_f1_fp)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: deleting cap-table F1/FP fields did not raise ValueError!")


def rebuild_from_runs(args: argparse.Namespace) -> dict:
    runs = Path(args.runs_dir)
    if not args.b4_repo:
        print(
            "Error: --b4-repo (or B4_REPO) is required with --runs-dir so data/adapters/review/eval.jsonl "
            "can be audited without erasing empty_must_contain_any_ids (fail-closed).",
            file=sys.stderr,
        )
        sys.exit(2)

    required = {
        "monorepo_capped": runs / args.monorepo_capped_file,
        "monorepo_uncapped": runs / args.monorepo_uncapped_file,
        "uncapped_verify": runs / args.uncapped_verify_file,
        "review_ab": runs / args.review_ab_file,
        "oracle_ledger": runs / args.oracle_ledger_file,
        "review_eval_jsonl": Path(args.b4_repo) / "data/adapters/review/eval.jsonl",
    }
    missing = [f"{k}={v}" for k, v in required.items() if not v.exists()]
    if missing:
        print(f"Error: missing required input files (fail-closed): {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)

    mono_capped = json.loads(required["monorepo_capped"].read_text(encoding="utf-8"))
    mono_uncapped = json.loads(required["monorepo_uncapped"].read_text(encoding="utf-8"))
    uncapped_verify = json.loads(required["uncapped_verify"].read_text(encoding="utf-8"))
    review_ab = json.loads(required["review_ab"].read_text(encoding="utf-8"))
    oracle_ledger = json.loads(required["oracle_ledger"].read_text(encoding="utf-8"))

    all_arms_trunc_zero = check_uncapped_coding_arms(uncapped_verify)

    empty_mca_ids = []
    for line in required["review_eval_jsonl"].read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("track") == "gh_heldout_buggy" and not row.get("must_contain_any"):
            empty_mca_ids.append(row["id"])

    falsified = [strip_phase_prefix(x) for x in oracle_ledger["falsified"]]
    verified_wins = [strip_phase_prefix(x) for x in oracle_ledger["verified_wins"]]

    return {
        "max_tokens_320_cap_flip": {
            "fast_stock_capped_320": {
                "pass1": mono_capped["suiteA_stock_fast"]["pass1"],
                "grounded_f1": mono_capped["suiteA_stock_fast"]["grounded_f1"],
                "false_positives": mono_capped["suiteA_stock_fast"]["false_positives"],
                "mean_gen_tokens": mono_capped["suiteA_stock_fast"]["mean_gen_tokens"],
            },
            "fast_stock_uncapped_off": {
                "pass1": mono_uncapped["suiteA_uncapped_fast_off"]["pass1"],
                "grounded_f1": mono_uncapped["suiteA_uncapped_fast_off"]["grounded_f1"],
                "false_positives": mono_uncapped["suiteA_uncapped_fast_off"]["false_positives"],
                "mean_gen_tokens": mono_uncapped["suiteA_uncapped_fast_off"]["mean_gen_tokens"],
                "max_gen_tokens": mono_uncapped["suiteA_uncapped_fast_off"]["max_gen_tokens"],
                "truncated_rollouts": mono_uncapped["suiteA_uncapped_fast_off"]["truncated_rollouts"],
            },
            "deep_stock_capped_320": {
                "pass1": mono_capped["suiteA_stock_deep"]["pass1"],
                "grounded_f1": mono_capped["suiteA_stock_deep"]["grounded_f1"],
                "false_positives": mono_capped["suiteA_stock_deep"]["false_positives"],
            },
            "deep_stock_uncapped_low": {
                "pass1": mono_uncapped["suiteA_uncapped_deep_low"]["pass1"],
                "grounded_f1": mono_uncapped["suiteA_uncapped_deep_low"]["grounded_f1"],
                "false_positives": mono_uncapped["suiteA_uncapped_deep_low"]["false_positives"],
                "mean_gen_tokens": mono_uncapped["suiteA_uncapped_deep_low"]["mean_gen_tokens"],
                "truncated_rollouts": mono_uncapped["suiteA_uncapped_deep_low"]["truncated_rollouts"],
            },
            "uncapped_coding_all_arms_trunc_zero": all_arms_trunc_zero,
        },
        "empty_assertion_blindspot": {
            "empty_must_contain_any_ids": empty_mca_ids,
            "review_v1_off_headline_acc_pct": review_ab["review_v1"]["effort_off"]["acc_unrescued_pct"],
            "review_v1_off_gh_strict_semantic_pct": review_ab["review_v1"]["effort_off"]["gh_strict_semantic_pct"],
            "review_v2_low_gh_strict_semantic_pct": review_ab["review_v2"]["effort_low"]["gh_strict_semantic_pct"],
        },
        "uncapped_turn_loop_pathology": {
            "deep_blind_max_turns": mono_uncapped["suiteB_uncapped_deep"]["blind"]["max_turns_seen"],
            "deep_blind_total_tokens": mono_uncapped["suiteB_uncapped_deep"]["blind"]["total_tokens_all"],
            "deep_b4i_max_turns": mono_uncapped["suiteB_uncapped_deep"]["plus_b4i"]["max_turns_seen"],
            "deep_b4i_total_tokens": mono_uncapped["suiteB_uncapped_deep"]["plus_b4i"]["total_tokens_all"],
        },
        "oracle_falsified_ledger": {
            "n_falsified": len(falsified),
            "n_verified_wins": len(verified_wins),
            "falsified": falsified,
            "verified_wins": verified_wins,
        },
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fail-closed verifier and rebuilder for falsified-by-agentic-rnd footgun_audit_summary.json.")
    ap.add_argument("--runs-dir", default=os.environ.get("B4_RUNS_DIR"), help="Raw benchmark runs directory (env: B4_RUNS_DIR)")
    ap.add_argument("--b4-repo", default=os.environ.get("B4_REPO"), help="owensbla/b4 repo path for eval.jsonl inspection (required with --runs-dir)")
    ap.add_argument(
        "--out",
        default=None,
        help="Summary JSON path (default: checked-in footgun_audit_summary.json for verify; footgun_audit_summary.rebuilt.json for rebuild)",
    )
    ap.add_argument(
        "--update-checked-in",
        action="store_true",
        help="With --runs-dir, intentionally overwrite checked-in repro/footgun_audit_summary.json",
    )
    ap.add_argument("--monorepo-capped-file", default="monorepo_eval/results.json")
    ap.add_argument("--monorepo-uncapped-file", default="monorepo_eval_clean/results.json")
    ap.add_argument("--uncapped-verify-file", default="uncapped_qwen4_verify/results.json")
    ap.add_argument("--review-ab-file", default="review_v2_lora/eval_v2_ab.json")
    ap.add_argument("--oracle-ledger-file", default="compaction_oracle_results.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs_dir:
        if args.out:
            out_path = Path(args.out)
        elif args.update_checked_in:
            out_path = CHECKED_IN_SUMMARY
        else:
            out_path = DEFAULT_REBUILD_OUT
        summary = rebuild_from_runs(args)
        verify_assertions(summary)
        run_negative_controls(summary)
        _write_json_atomic(out_path, summary)
        print(f"Wrote {out_path} (all assertions + 4/4 negative controls passed)")
    else:
        in_path = Path(args.out) if args.out else CHECKED_IN_SUMMARY
        summary = json.loads(in_path.read_text(encoding="utf-8"))
        verify_assertions(summary)
        run_negative_controls(summary)
        print(f"Verified {in_path} (all assertions + 4/4 negative controls passed)")


if __name__ == "__main__":
    main()
