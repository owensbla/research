#!/usr/bin/env python3
"""Interleaved multi-arm evaluation harness over `b4d serve` (0 ms hot-swap PEFT LoRA + DFlash-2).

Runs all 12 deterministic prompts across specified adapters (plus Stock) in interleaved order
so Apple Silicon thermal state is balanced across arms. Records exact ground-truth pass/fail,
think_tokens, answer_tokens, gen_tokens, finish_reason, trunc count, decode_tok_s, wall_s,
and DFlash-2 acceptance statistics.
"""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_suite import PROMPTS, SYSTEM_PROMPT

B4D_BIN = os.environ.get("B4D_BIN", "b4d")
MODEL_DIR = os.environ.get("GLIMMER_MODEL_DIR", "./models/muse-glimmer-1.5-30b-int4")


def http_json(url: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_ready(port: int, proc: subprocess.Popen, timeout_s: float = 120.0) -> dict:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"b4d serve exited early (rc={proc.returncode}):\n{err}\n{out}")
        try:
            h = http_json(url, timeout=2.0)
            return h
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"b4d serve did not become healthy on port {port} within {timeout_s}s")


DEFAULT_OUT = Path(__file__).resolve().parent / "eval" / "wsp_eval_live.json"
PROTECTED_ARCHIVES = {
    "wsp_7arm_eval.json",
    "wsp_8arm_eval.json",
    "wsp_4site_control_eval.json",
}


def _require_field(obj: dict, key: str, ctx: str):
    if key not in obj or obj[key] is None:
        raise ValueError(f"Missing required field {key!r} in {ctx}")
    return obj[key]


def merge_eval_sessions(primary: dict, followup: dict) -> dict:
    """Checked merge of primary multi-arm eval JSON with a same-session follow-up control eval JSON.

    Verifies matching config, exact token/pass/content parity on overlapping control arms
    (e.g. stock, helium_b5b6_4), disjoint new arms, and emits `same_session_4site_wall_s`.
    """
    p_cfg = primary.get("config") or {}
    f_cfg = followup.get("config") or {}
    for k in ("model", "dflash", "max_tokens", "efforts"):
        if p_cfg.get(k) != f_cfg.get(k):
            raise ValueError(f"Cannot merge eval sessions: config.{k} mismatch ({p_cfg.get(k)!r} vs {f_cfg.get(k)!r})")

    p_records = primary.get("records")
    f_records = followup.get("records")
    if not isinstance(p_records, list) or not isinstance(f_records, list) or not p_records or not f_records:
        raise ValueError("Cannot merge eval sessions: missing or empty records")

    p_by_key: dict[tuple[str, str, str], dict] = {}
    for r in p_records:
        key = (r["effort"], r["arm"], r["id"])
        if key in p_by_key:
            raise ValueError(f"Duplicate primary record key: {key}")
        p_by_key[key] = r

    f_by_key: dict[tuple[str, str, str], dict] = {}
    for r in f_records:
        key = (r["effort"], r["arm"], r["id"])
        if key in f_by_key:
            raise ValueError(f"Duplicate follow-up record key: {key}")
        f_by_key[key] = r

    efforts = list(p_cfg["efforts"])
    if not efforts:
        raise ValueError("Cannot merge eval sessions: empty config.efforts")

    p_arms = {r["arm"] for r in p_records}
    f_arms = {r["arm"] for r in f_records}
    p_ids = {r["id"] for r in p_records}
    f_ids = {r["id"] for r in f_records}
    if not p_ids or p_ids != f_ids:
        raise ValueError(
            f"Cannot merge eval sessions: prompt ID set mismatch "
            f"(primary_only={sorted(p_ids - f_ids)}, followup_only={sorted(f_ids - p_ids)})"
        )

    # Require complete effort x arm x prompt_id grids in BOTH primary and follow-up sessions
    for eff in efforts:
        for arm_name in sorted(p_arms):
            missing_p = [pid for pid in sorted(p_ids) if (eff, arm_name, pid) not in p_by_key]
            if missing_p:
                raise ValueError(f"Incomplete primary session grid for ({eff}, {arm_name}): missing {missing_p}")
        for arm_name in sorted(f_arms):
            missing_f = [pid for pid in sorted(p_ids) if (eff, arm_name, pid) not in f_by_key]
            if missing_f:
                raise ValueError(f"Incomplete follow-up session grid for ({eff}, {arm_name}): missing {missing_f}")

    overlap_arms = p_arms & f_arms
    new_arms = f_arms - p_arms
    if not new_arms:
        raise ValueError("Cannot merge eval sessions: follow-up contains zero disjoint new arms")
    if not overlap_arms:
        raise ValueError("Cannot merge eval sessions: follow-up shares zero calibration arms with primary session")

    # Verify exact greedy parity on every overlapping (effort, arm, id) record
    overlap_checked = 0
    for eff in efforts:
        for arm_name in sorted(overlap_arms):
            for pid in sorted(p_ids):
                key = (eff, arm_name, pid)
                pr = p_by_key[key]
                fr = f_by_key[key]
                for field in ("gen_tokens", "passed", "trunc", "finish_reason", "rescued_from_reasoning", "content"):
                    if pr.get(field) != fr.get(field):
                        raise ValueError(
                            f"Cross-session parity mismatch on {key} field {field!r}: "
                            f"primary={pr.get(field)!r} vs followup={fr.get(field)!r}"
                        )
                overlap_checked += 1

    expected_overlap = len(efforts) * len(overlap_arms) * len(p_ids)
    if overlap_checked != expected_overlap:
        raise ValueError(f"Overlap count mismatch: checked {overlap_checked} != expected {expected_overlap}")

    new_records = [r for r in f_records if r["arm"] in new_arms]
    merged_records = list(p_records) + new_records

    # Reconcile summary n, passed, total_gen_tokens, and total_wall_s against actual records for every arm
    def _verify_summary_block(eff: str, arm_name: str, stats: dict, arm_recs: list[dict], ctx: str) -> None:
        if not isinstance(stats, dict):
            raise ValueError(f"{ctx} summary for ({eff}, {arm_name}) is not a dict")
        n_expected = len(arm_recs)
        if stats.get("n") != n_expected:
            raise ValueError(f"{ctx} summary ({eff}, {arm_name}) n={stats.get('n')!r} != record count {n_expected}")
        n_passed = sum(1 for r in arm_recs if r.get("passed"))
        if stats.get("passed") != n_passed:
            raise ValueError(f"{ctx} summary ({eff}, {arm_name}) passed={stats.get('passed')!r} != {n_passed}")
        tot_tok = sum(int(r["gen_tokens"]) for r in arm_recs)
        if stats.get("total_gen_tokens") != tot_tok:
            raise ValueError(
                f"{ctx} summary ({eff}, {arm_name}) total_gen_tokens={stats.get('total_gen_tokens')!r} != {tot_tok}"
            )
        tot_think = sum(int(r["think_tokens"]) for r in arm_recs)
        if "total_think_tokens" in stats and stats.get("total_think_tokens") != tot_think:
            raise ValueError(
                f"{ctx} summary ({eff}, {arm_name}) total_think_tokens={stats.get('total_think_tokens')!r} != {tot_think}"
            )
        if "total_think_tokens" not in stats:
            raise ValueError(f"{ctx} summary ({eff}, {arm_name}) missing total_think_tokens")
        wall_vals = []
        for r in arm_recs:
            w = r.get("wall_s")
            if not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(float(w)) or float(w) <= 0:
                raise ValueError(f"{ctx} record ({eff}, {arm_name}, {r.get('id')}) invalid wall_s={w!r}")
            wall_vals.append(float(w))
        expected_wall = round(sum(wall_vals), 2)
        claimed_wall = stats.get("total_wall_s")
        if (
            not isinstance(claimed_wall, (int, float))
            or isinstance(claimed_wall, bool)
            or not math.isfinite(float(claimed_wall))
        ):
            raise ValueError(f"{ctx} summary ({eff}, {arm_name}) missing finite numeric total_wall_s: {claimed_wall!r}")
        if round(float(claimed_wall), 2) != expected_wall or abs(float(claimed_wall) - expected_wall) > 1e-6:
            raise ValueError(
                f"{ctx} summary ({eff}, {arm_name}) total_wall_s={claimed_wall!r} != rounded record sum {expected_wall:.2f}"
            )

    merged_summary: dict[str, dict] = {}
    for eff in efforts:
        if eff not in (primary.get("summary") or {}) or eff not in (followup.get("summary") or {}):
            raise ValueError(f"Missing summary section for effort {eff!r}")
        p_sum_arms = set(primary["summary"][eff].keys())
        f_sum_arms = set(followup["summary"][eff].keys())
        if p_sum_arms != p_arms:
            raise ValueError(
                f"Primary summary arm set mismatch for effort {eff!r}: "
                f"summary={sorted(p_sum_arms)} != records={sorted(p_arms)}"
            )
        if f_sum_arms != f_arms:
            raise ValueError(
                f"Follow-up summary arm set mismatch for effort {eff!r}: "
                f"summary={sorted(f_sum_arms)} != records={sorted(f_arms)}"
            )
        merged_summary[eff] = dict(primary["summary"][eff])
        for arm_name in sorted(p_arms):
            arm_recs = [p_by_key[(eff, arm_name, pid)] for pid in sorted(p_ids)]
            _verify_summary_block(eff, arm_name, merged_summary[eff][arm_name], arm_recs, "primary")
        for arm_name in sorted(f_arms):
            arm_recs = [f_by_key[(eff, arm_name, pid)] for pid in sorted(p_ids)]
            _verify_summary_block(eff, arm_name, followup["summary"][eff][arm_name], arm_recs, "followup")
        for arm_name in sorted(new_arms):
            merged_summary[eff][arm_name] = followup["summary"][eff][arm_name]

    same_session_wall: dict[str, dict[str, float]] = {}
    for eff in p_cfg["efforts"]:
        same_session_wall[eff] = {
            arm_name: float(stats["total_wall_s"])
            for arm_name, stats in followup["summary"][eff].items()
        }

    merged_adapters = dict(p_cfg.get("adapters") or {})
    merged_adapters.update(f_cfg.get("adapters") or {})
    merged_cfg = {
        "model": p_cfg["model"],
        "dflash": p_cfg["dflash"],
        "max_tokens": p_cfg["max_tokens"],
        "efforts": p_cfg["efforts"],
        "adapters": merged_adapters,
        "note": (
            f"Checked merge of primary session ({len(p_records)} records) with follow-up new arms "
            f"{sorted(new_arms)} ({len(new_records)} records; {overlap_checked}/{overlap_checked} overlapping "
            "calibration records matched exactly). Compare follow-up arm wall times strictly against "
            "same_session_4site_wall_s."
        ),
    }
    return {
        "config": merged_cfg,
        "same_session_4site_wall_s": same_session_wall,
        "summary": merged_summary,
        "records": merged_records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b4d-bin", default=B4D_BIN, help="Path to b4d executable (default: $B4D_BIN or 'b4d')")
    ap.add_argument("--model-dir", default=MODEL_DIR, help="Path to model directory (default: $GLIMMER_MODEL_DIR)")
    ap.add_argument("--port", type=int, default=18899)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--efforts", nargs="+", default=["high", "low"])
    ap.add_argument(
        "--adapter",
        action="append",
        default=[],
        help="Repeatable name=dir PEFT LoRA adapter",
    )
    ap.add_argument("--skip-stock", action="store_true", help="Skip the unadapted stock arm")
    ap.add_argument("--no-dflash", action="store_true")
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output JSON path (default: {DEFAULT_OUT}; never clobbers checked-in archives unless --overwrite-archive)",
    )
    ap.add_argument(
        "--overwrite-archive",
        action="store_true",
        help="Explicitly allow overwriting a checked-in archive JSON",
    )
    ap.add_argument(
        "--allow-failures",
        action="store_true",
        help="Allow non-stop finish_reason, truncation, or reasoning rescue without failing closed",
    )
    ap.add_argument(
        "--merge-with",
        type=Path,
        default=None,
        help="Optional primary session JSON to merge this follow-up run with (validates parity and emits same_session_4site_wall_s)",
    )
    ap.add_argument(
        "--merge-only",
        type=Path,
        default=None,
        help="Offline merge mode: merge --merge-with <primary_json> with --merge-only <followup_json> into --out without launching b4d",
    )
    args = ap.parse_args()

    out_path = Path(args.out)
    if out_path.name in PROTECTED_ARCHIVES and not args.overwrite_archive:
        raise ValueError(
            f"Refusing to clobber checked-in archive {out_path.name}. "
            f"Write to a live path (default: {DEFAULT_OUT.name}) or pass --overwrite-archive."
        )

    if args.merge_only is not None:
        if args.merge_with is None:
            raise ValueError("--merge-only requires --merge-with <primary_json>")
        primary_data = json.loads(Path(args.merge_with).read_text(encoding="utf-8"))
        followup_data = json.loads(Path(args.merge_only).read_text(encoding="utf-8"))
        merged = merge_eval_sessions(primary_data, followup_data)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        print(f"Saved checked merged evaluation -> {out_path}")
        return

    adapter_specs: list[tuple[str, str]] = []
    for spec in args.adapter:
        if "=" not in spec:
            raise ValueError(f"Expected --adapter name=dir, got {spec}")
        name, d = spec.split("=", 1)
        abs_d = os.path.abspath(os.path.expanduser(d.strip()))
        if not Path(abs_d).is_dir():
            raise FileNotFoundError(f"Adapter directory missing for {name}: {abs_d}")
        adapter_specs.append((name.strip(), abs_d))

    cmd = [
        args.b4d_bin,
        "serve",
        "--model",
        args.model_dir,
        "--max-seq",
        "8192",
        "--no-adapters",
        "--no-store",
        "--no-trace",
        "--no-telemetry",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    if not args.no_dflash:
        cmd.extend(["--dflash", "auto"])
    for name, d in adapter_specs:
        cmd.extend(["--adapter", f"{name}={d}"])

    print(f"Launching b4d serve on port {args.port} with {len(adapter_specs)} adapters...")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        health = wait_ready(args.port, proc)
        models_resp = http_json(f"http://127.0.0.1:{args.port}/v1/models")
        print("Server ready. Models:", [m["id"] for m in models_resp.get("data", [])])

        arms = ([] if args.skip_stock else [("stock", "muse-glimmer-1.5-30b-int4")]) + [
            (name, name) for name, _ in adapter_specs
        ]

        records = []
        url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

        for effort in args.efforts:
            print(f"\n=== Effort: {effort} (interleaved across {len(arms)} arms x {len(PROMPTS)} prompts) ===")
            for p_idx, p in enumerate(PROMPTS):
                # Rotate starting arm per prompt for balanced thermal interleaving
                rot = p_idx % len(arms)
                ordered_arms = arms[rot:] + arms[:rot]
                for arm_name, model_id in ordered_arms:
                    payload = {
                        "model": model_id,
                        "reasoning_effort": effort,
                        "temperature": 0.0,
                        "seed": 42,
                        "max_tokens": args.max_tokens,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": p.prompt},
                        ],
                    }
                    t0 = time.monotonic()
                    resp = http_json(url, payload, timeout=300.0)
                    wall_s = time.monotonic() - t0

                    choices = _require_field(resp, "choices", f"{arm_name}/{p.id}")
                    if not isinstance(choices, list) or len(choices) == 0:
                        raise ValueError(f"Empty choices list for {arm_name}/{p.id}")
                    choice = choices[0]
                    msg = _require_field(choice, "message", f"{arm_name}/{p.id} choice")
                    content = msg.get("content")
                    if content is None:
                        raise ValueError(f"Missing message.content for {arm_name}/{p.id}")
                    reasoning = msg.get("reasoning_content") or ""
                    finish_reason = _require_field(choice, "finish_reason", f"{arm_name}/{p.id} choice")
                    if not isinstance(finish_reason, str) or not finish_reason:
                        raise ValueError(f"Invalid finish_reason={finish_reason!r} for {arm_name}/{p.id}")
                    trunc = finish_reason == "length"
                    telemetry = _require_field(resp, "telemetry", f"{arm_name}/{p.id}")
                    dp = _require_field(telemetry, "decode_profile", f"{arm_name}/{p.id} telemetry")
                    gen_tokens = int(_require_field(dp, "gen_tokens", f"{arm_name}/{p.id} decode_profile"))
                    think_tokens = int(_require_field(dp, "think_tokens", f"{arm_name}/{p.id} decode_profile"))
                    prompt_tokens = int(_require_field(dp, "prompt_tokens", f"{arm_name}/{p.id} decode_profile"))
                    cached_prefix = int(_require_field(dp, "cached_prefix", f"{arm_name}/{p.id} decode_profile"))
                    decode_tok_s = float(_require_field(dp, "decode_tok_s", f"{arm_name}/{p.id} decode_profile"))
                    rescued_raw = _require_field(dp, "rescued_from_reasoning", f"{arm_name}/{p.id} decode_profile")
                    if not isinstance(rescued_raw, bool):
                        raise ValueError(f"Non-boolean rescued_from_reasoning={rescued_raw!r} for {arm_name}/{p.id}")
                    rescued = rescued_raw
                    answer_tokens = max(0, gen_tokens - think_tokens)
                    if not args.no_dflash:
                        df_rounds = int(_require_field(dp, "dflash_rounds", f"{arm_name}/{p.id} decode_profile"))
                        df_drafted = int(_require_field(dp, "dflash_drafted", f"{arm_name}/{p.id} decode_profile"))
                        df_accepted = int(_require_field(dp, "dflash_accepted", f"{arm_name}/{p.id} decode_profile"))
                        if df_rounds <= 0 or df_drafted <= 0:
                            raise ValueError(
                                f"Invalid DFlash telemetry (rounds={df_rounds}, drafted={df_drafted}) for {arm_name}/{p.id}"
                            )
                        df_acc_rate = df_accepted / df_drafted
                        avg_emit = gen_tokens / df_rounds
                    else:
                        df_rounds = int(dp.get("dflash_rounds", 0))
                        df_drafted = int(dp.get("dflash_drafted", 0))
                        df_accepted = int(dp.get("dflash_accepted", 0))
                        df_acc_rate = (df_accepted / df_drafted) if df_drafted > 0 else 0.0
                        avg_emit = (gen_tokens / df_rounds) if df_rounds > 0 else 1.0
                    passed = p.check(content)

                    rec = {
                        "arm": arm_name,
                        "model_reported": _require_field(resp, "model", f"{arm_name}/{p.id}"),
                        "effort": effort,
                        "id": p.id,
                        "category": p.category,
                        "passed": passed,
                        "trunc": trunc,
                        "finish_reason": finish_reason,
                        "rescued_from_reasoning": rescued,
                        "prompt_tokens": prompt_tokens,
                        "cached_prefix": cached_prefix,
                        "gen_tokens": gen_tokens,
                        "think_tokens": think_tokens,
                        "answer_tokens": answer_tokens,
                        "decode_tok_s": decode_tok_s,
                        "wall_s": round(wall_s, 3),
                        "dflash_rounds": df_rounds,
                        "dflash_drafted": df_drafted,
                        "dflash_accepted": df_accepted,
                        "dflash_acc_rate": round(df_acc_rate, 4),
                        "dflash_avg_emit": round(avg_emit, 3),
                        "expected": p.expected_desc,
                        "content": content,
                        "reasoning_preview": reasoning[:400],
                    }
                    records.append(rec)
                    print(
                        f"  [{effort:4s}] {p.id:24s} | {arm_name:22s} | "
                        f"pass={str(passed):5s} trunc={str(trunc):5s} "
                        f"think={think_tokens:4d} ans={answer_tokens:3d} tot={gen_tokens:4d} "
                        f"tok/s={decode_tok_s:5.1f} df_emit={avg_emit:.2f} wall={wall_s:5.2f}s"
                    )

        # Aggregate summary per (effort, arm)
        summary = {}
        for effort in args.efforts:
            summary[effort] = {}
            for arm_name, _ in arms:
                sub = [r for r in records if r["effort"] == effort and r["arm"] == arm_name]
                n = len(sub)
                n_pass = sum(1 for r in sub if r["passed"])
                n_trunc = sum(1 for r in sub if r["trunc"])
                n_rescued = sum(1 for r in sub if r["rescued_from_reasoning"])
                tot_think = sum(r["think_tokens"] for r in sub)
                tot_ans = sum(r["answer_tokens"] for r in sub)
                tot_gen = sum(r["gen_tokens"] for r in sub)
                tot_wall = sum(r["wall_s"] for r in sub)
                tot_df_acc = sum(r["dflash_accepted"] for r in sub)
                tot_df_dr = sum(r["dflash_drafted"] for r in sub)
                tot_df_rd = sum(r["dflash_rounds"] for r in sub)
                mean_tok_s = sum(r["decode_tok_s"] for r in sub) / max(n, 1)
                summary[effort][arm_name] = {
                    "n": n,
                    "passed": n_pass,
                    "accuracy": round(n_pass / max(n, 1), 4),
                    "trunc_count": n_trunc,
                    "rescued_count": n_rescued,
                    "mean_think_tokens": round(tot_think / max(n, 1), 1),
                    "mean_answer_tokens": round(tot_ans / max(n, 1), 1),
                    "mean_total_tokens": round(tot_gen / max(n, 1), 1),
                    "total_think_tokens": tot_think,
                    "total_gen_tokens": tot_gen,
                    "total_wall_s": round(tot_wall, 2),
                    "mean_decode_tok_s": round(mean_tok_s, 1),
                    "dflash_acc_rate": round(tot_df_acc / max(tot_df_dr, 1), 4),
                    "dflash_avg_emit": round(tot_gen / max(tot_df_rd, 1), 3),
                }

        gate_failures = [
            f"{r['effort']}/{r['arm']}/{r['id']} (finish={r['finish_reason']}, trunc={r['trunc']}, rescued={r['rescued_from_reasoning']})"
            for r in records
            if r["finish_reason"] != "stop" or r["trunc"] or r["rescued_from_reasoning"]
        ]
        if gate_failures and not args.allow_failures:
            raise RuntimeError(
                f"Fail-closed gate triggered BEFORE writing {out_path} ({len(gate_failures)} non-stop/truncated/rescued runs; "
                f"pass --allow-failures to override): " + "; ".join(gate_failures[:5])
            )

        payload_out = {
            "config": {
                "model": Path(args.model_dir).name,
                "dflash": not args.no_dflash,
                "max_tokens": args.max_tokens,
                "efforts": args.efforts,
                "adapters": {n: f"repro/adapters/{Path(d).name}" for n, d in adapter_specs},
            },
            "summary": summary,
            "records": records,
        }
        if args.merge_with is not None:
            primary_data = json.loads(Path(args.merge_with).read_text(encoding="utf-8"))
            payload_out = merge_eval_sessions(primary_data, payload_out)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(payload_out, f, indent=2)
        print(f"\nSaved evaluation results -> {out_path}")
        print(json.dumps(payload_out["summary"], indent=2))
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    main()
