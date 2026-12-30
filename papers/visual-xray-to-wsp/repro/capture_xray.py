#!/usr/bin/env python3
"""Capture 52-layer per-token X-Ray traces on Muse-Glimmer-1.5-30B-INT4 via `b4d run --xray`."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_suite import PROMPTS, SYSTEM_PROMPT


B4D_BIN = os.environ.get("B4D_BIN", "b4d")
MODEL_DIR = os.environ.get("GLIMMER_MODEL_DIR", "./models/muse-glimmer-1.5-30b-int4")


def split_think_answer(stdout: str) -> tuple[str, str]:
    if "<think>" in stdout and "</think>" in stdout:
        pre, rest = stdout.split("<think>", 1)
        think, ans = rest.split("</think>", 1)
        return think.strip(), ans.strip()
    return "", stdout.strip()


def run_one(
    p,
    out_dir: Path,
    effort: str,
    max_tokens: int,
    adapter: str | None,
    b4d_bin: str = B4D_BIN,
    model_dir: str = MODEL_DIR,
) -> dict:
    xray_path = out_dir / f"{p.id}_xray.json"
    rel_xray_display = f"./repro/xray/{out_dir.name}/{xray_path.name}"
    cmd = [
        b4d_bin,
        "run",
        "--model",
        model_dir,
        "--no-store",
        "--no-trace",
        "--no-telemetry",
        "--temp",
        "0.0",
        "--seed",
        "42",
        "--effort",
        effort,
        "--max-tokens",
        str(max_tokens),
        "--system",
        SYSTEM_PROMPT,
        "--xray",
        str(xray_path),
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    cmd.append(p.prompt)

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_s = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"b4d failed (rc={proc.returncode}) on {p.id}:\nSTDERR:\n{proc.stderr}"
        )

    clean_stderr = proc.stderr.strip().replace(str(xray_path), rel_xray_display)

    think_text, answer_text = split_think_answer(proc.stdout)
    passed = p.check(answer_text)

    # Parse X-Ray JSON summary (fail closed on missing/empty frames or prompt_tokens)
    if not xray_path.is_file():
        raise FileNotFoundError(f"Expected X-Ray output missing: {xray_path}")
    with open(xray_path, "r") as f:
        xr = json.load(f)
    frames = xr.get("frames")
    if not isinstance(frames, list) or len(frames) == 0:
        raise ValueError(f"X-Ray output has missing or empty 'frames' list: {xray_path}")
    if "prompt_tokens" not in xr or xr["prompt_tokens"] is None:
        raise ValueError(f"X-Ray output missing 'prompt_tokens': {xray_path}")
    n_frames = len(frames)

    # Find transition from to=self (thinking) to to=user (answer) via token_id / token_text
    # In Muse Glimmer, <|eom|> is token_id 200007, <|start|> is 200022, <|message|> is 200023
    eom_steps = [fr["step"] for fr in frames if fr["token_id"] == 200007]
    msg_steps = [fr["step"] for fr in frames if fr["token_id"] == 200023]
    # Transition boundary: first <|message|> after an <|eom|> (or first <|eom|>)
    boundary_step = None
    if eom_steps:
        first_eom = eom_steps[0]
        after_msgs = [s for s in msg_steps if s > first_eom]
        boundary_step = after_msgs[0] if after_msgs else first_eom

    trunc = n_frames >= max_tokens - 1

    rec = {
        "id": p.id,
        "category": p.category,
        "effort": effort,
        "adapter": (adapter.split("=", 1)[0] if adapter and "=" in adapter else adapter) or "stock",
        "max_tokens": max_tokens,
        "wall_s": round(wall_s, 3),
        "n_frames": n_frames,
        "prompt_tokens": xr.get("prompt_tokens", 0),
        "eom_steps": eom_steps,
        "msg_steps": msg_steps,
        "boundary_step": boundary_step,
        "trunc": trunc,
        "passed": passed,
        "expected": p.expected_desc,
        "think_chars": len(think_text),
        "answer_text": answer_text,
        "think_preview": think_text[:300],
        "stderr": clean_stderr,
        "xray_path": xray_path.name,
    }
    print(
        f"[{rec['adapter']}:{effort}] {p.id}: frames={n_frames} boundary={boundary_step} "
        f"trunc={trunc} pass={passed} wall={wall_s:.2f}s"
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b4d-bin", default=B4D_BIN, help="Path to b4d executable (default: $B4D_BIN or 'b4d')")
    ap.add_argument("--model-dir", default=MODEL_DIR, help="Path to model directory (default: $GLIMMER_MODEL_DIR)")
    ap.add_argument("--arm", required=True, help="Output subdirectory name under repro/xray/")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--adapter", default=None, help="Optional name=dir PEFT LoRA adapter")
    ap.add_argument("--ids", nargs="*", default=None, help="Optional subset of prompt IDs")
    args = ap.parse_args()

    valid_ids = {p.id for p in PROMPTS}
    if args.ids is not None:
        if len(args.ids) == 0:
            raise ValueError("--ids was passed with zero prompt IDs")
        unknown = [pid for pid in args.ids if pid not in valid_ids]
        if unknown:
            raise ValueError(f"Unknown prompt IDs: {unknown}. Valid IDs: {sorted(valid_ids)}")
        id_set = set(args.ids)
        selected = [p for p in PROMPTS if p.id in id_set]
    else:
        selected = [p for p in PROMPTS if p.xray_diag]

    if not selected:
        raise ValueError("No prompts selected for X-Ray capture")

    out_dir = Path(__file__).resolve().parent / "xray" / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for p in selected:
        results.append(
            run_one(p, out_dir, args.effort, args.max_tokens, args.adapter, args.b4d_bin, args.model_dir)
        )

    if not results:
        raise ValueError("Capture produced zero results; refusing to write empty summary")
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
