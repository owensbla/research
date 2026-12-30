#!/usr/bin/env python3
"""
Portable 20-prompt multi-domain DFlash-2 & decode benchmark and fail-closed
archive verifier for b4d (validated on Apple M1 Max 64 GB).

Modes:
  1. Live benchmark (default): runs sequentially against a live b4d server
     (--server-url / B4_BASE_URL, default http://127.0.0.1:8080) and writes
     repro/m1max_20prompt_bench.live.json by default (never overwrites the
     checked-in archive unless --out explicitly targets it).
  2. --enrich-only: enriches an existing JSON capture with Tier-0 .b4t binary
     telemetry from --store-dir or --ssh-host. Fails closed (non-zero exit,
     never overwrites --out) on SSH/parse errors, empty/incomplete telemetry
     coverage, or ambiguous/duplicate join keys.
  3. --verify-archive: offline CPU-only fail-closed verification (using
     explicit ValueError/RuntimeError, never Python assert) of:
       - repro/m1max_20prompt_bench.json
       - repro/archived_m4max_runs.json
       - repro/historical_kernel_numbers.json
     plus in-memory negative controls (1 matched row for 20 prompts, SSH error,
     duplicate trace_id, ambiguous telemetry join).
"""

import argparse
import copy
import json
import math
import os
import shlex
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
SESSION_ID = "bench-m1max-paper02"
REPRO_DIR = Path(__file__).resolve().parent
ARCHIVED_BENCH_PATH = REPRO_DIR / "m1max_20prompt_bench.json"
ARCHIVED_M4_PATH = REPRO_DIR / "archived_m4max_runs.json"
HISTORICAL_KERNELS_PATH = REPRO_DIR / "historical_kernel_numbers.json"
DEFAULT_OUT_PATH = REPRO_DIR / "m1max_20prompt_bench.live.json"

PROMPTS = [
    # 5 Rust / systems code
    {
        "id": "rust_01",
        "domain": "rust_systems",
        "pro_arm": True,
        "stochastic_arm": True,
        "prompt": "Write a lock-free bounded SPSC ring buffer in Rust using core::sync::atomic::AtomicUsize with Acquire/Release ordering, power-of-two capacity, and safe push/pop methods. Keep the code self-contained and concise.",
    },
    {
        "id": "rust_02",
        "domain": "rust_systems",
        "pro_arm": True,
        "stochastic_arm": True,
        "prompt": "Write a Metal Shading Language (MSL) compute kernel for fused RMSNorm over a row of BF16 elements using simd_sum and threadgroup memory reduction, outputting BF16. Include the kernel signature and buffer layout.",
    },
    {
        "id": "rust_03",
        "domain": "rust_systems",
        "pro_arm": True,
        "stochastic_arm": False,
        "prompt": "Write a Rust function using std::arch::aarch64 NEON intrinsics to compute the maximum absolute value of a 32-element &[u16] BF16 slice without NaN/Inf corruption, and explain why masking 0x7fff preserves BF16 magnitude ordering.",
    },
    {
        "id": "rust_04",
        "domain": "rust_systems",
        "pro_arm": False,
        "stochastic_arm": False,
        "prompt": "Write a Rust bounded HTTP/1.1 Transfer-Encoding: chunked decoder implementing std::io::Read that rejects malformed chunk sizes, bare LF terminators, and premature EOF cleanly.",
    },
    {
        "id": "rust_05",
        "domain": "rust_systems",
        "pro_arm": False,
        "stochastic_arm": False,
        "prompt": "Write a Rust zero-dependency safetensors header parser that checks integer overflow on header_len + data_offsets against file length before slicing an mmap buffer.",
    },
    # 5 TypeScript / debug
    {
        "id": "ts_01",
        "domain": "typescript_debug",
        "pro_arm": True,
        "stochastic_arm": True,
        "prompt": "Given a TypeScript async request queue that leaks AbortController listeners and resolves out-of-order responses when rapid input cancels prior fetches, write a clean discriminated-union state machine and fixed implementation without `any`.",
    },
    {
        "id": "ts_02",
        "domain": "typescript_debug",
        "pro_arm": True,
        "stochastic_arm": False,
        "prompt": "Debug this TypeScript bug and provide the fixed code: `const cache = new Map<string, Promise<Data>>(); async function get(k: string) { if (!cache.has(k)) cache.set(k, fetchData(k)); return cache.get(k)!; }` — explain how rejected promises poison the cache permanently and fix it with TTL + in-flight deduplication.",
    },
    {
        "id": "ts_03",
        "domain": "typescript_debug",
        "pro_arm": True,
        "stochastic_arm": False,
        "prompt": "Write a strict TypeScript SSE (Server-Sent Events) line parser over a ReadableStream<Uint8Array> that handles UTF-8 multi-byte characters split across chunks and CRLF/LF framing without dropping final events.",
    },
    {
        "id": "ts_04",
        "domain": "typescript_debug",
        "pro_arm": False,
        "stochastic_arm": False,
        "prompt": "Write a TypeScript type-safe binary reader class over DataView with bounds checking and a discriminated Result<T, DecodeError> return type, zero non-null assertions, and zero `as` casts.",
    },
    {
        "id": "ts_05",
        "domain": "typescript_debug",
        "pro_arm": False,
        "stochastic_arm": False,
        "prompt": "Explain why `Array.prototype.sort()` mutates in place and compares numbers lexicographically by default in JS/TS, then write a generic immutable binary-search insertion helper with a typed comparator.",
    },
    # 5 Math / reasoning
    {
        "id": "math_01",
        "domain": "math_reasoning",
        "pro_arm": True,
        "stochastic_arm": True,
        "prompt": "Derive the exact arithmetic intensity (FLOPs per byte) of a quantized 4-bit GEMM `C = A * W^T` with matrix dimensions M x K and N x K, group size G=32 with BF16 scale and bias per group, and compute the ridge-point batch size M* for an Apple M4 Max (14.6 TFLOPS AMX, 546 GB/s) vs Apple M1 Max (400 GB/s).",
    },
    {
        "id": "math_02",
        "domain": "math_reasoning",
        "pro_arm": True,
        "stochastic_arm": False,
        "prompt": "Prove that standard speculative decoding rejection sampling with target distribution p(x) and draft distribution q(x) — accepting with probability min(1, p(x)/q(x)) and resampling from norm(max(0, p - q)) on rejection — yields exact samples from p(x).",
    },
    {
        "id": "math_03",
        "domain": "math_reasoning",
        "pro_arm": False,
        "stochastic_arm": False,
        "prompt": "Show why the FP16 bit trick `as_type<half>(0x6400 | n) - 1024.0h` is bit-exact for every 4-bit unsigned integer n in 0..15 by inspecting the IEEE 754 binary16 sign, exponent, and mantissa fields.",
    },
    {
        "id": "math_04",
        "domain": "math_reasoning",
        "pro_arm": False,
        "stochastic_arm": False,
        "prompt": "A speculative verifier has relative step cost c(S) compared to autoregressive S=1 (c(1)=1.0), plus draft overhead d=0.25. For M4 Max c(4)=1.50, c(8)=2.23 and for M1 Max c(4)=2.41, c(8)=2.66. Solve for the exact break-even expected accepted tokens per round for S=4 and S=8 on both chips.",
    },
    {
        "id": "math_05",
        "domain": "math_reasoning",
        "pro_arm": False,
        "stochastic_arm": False,
        "prompt": "Compute the exact memory footprint in megabytes for a hybrid Transformer KV cache with 13 full-attention layers (2 KV heads, head_dim=128) and 39 sliding-window layers (SWA-2048, 2 KV heads, head_dim=128) at sequence length L=8192 in BF16 vs Q8_32 (1 byte/elem + 2-byte BF16 scale per 32 elements).",
    },
    # 5 Concise prose
    {
        "id": "prose_01",
        "domain": "concise_prose",
        "pro_arm": True,
        "stochastic_arm": True,
        "prompt": "In plain technical English (under 180 words), explain why a fixed GPU register file causes a sudden latency cliff when a Metal kernel spills registers to thread-local memory, and how Apple9 Dynamic Caching mitigates it.",
    },
    {
        "id": "prose_02",
        "domain": "concise_prose",
        "pro_arm": True,
        "stochastic_arm": False,
        "prompt": "In plain technical English (under 180 words), explain the difference between a dense Transformer and a sparse Mixture-of-Experts model during speculative verification of 8 candidate tokens.",
    },
    {
        "id": "prose_03",
        "domain": "concise_prose",
        "pro_arm": False,
        "stochastic_arm": False,
        "prompt": "Write a concise postmortem summary (under 180 words) explaining why calling macOS madvise(MADV_WILLNEED) on a random-access 12.8 GB mmap file stalls the calling thread instead of prefetching asynchronously, and how a fixed thread pool solves it.",
    },
    {
        "id": "prose_04",
        "domain": "concise_prose",
        "pro_arm": False,
        "stochastic_arm": False,
        "prompt": "In plain technical English (under 180 words), explain why interleaved A/B benchmarking with an untouched control kernel is necessary when measuring GPU latency on Apple Silicon laptops.",
    },
    {
        "id": "prose_05",
        "domain": "concise_prose",
        "pro_arm": False,
        "stochastic_arm": False,
        "prompt": "Write a crisp technical architecture note (under 180 words) describing how zero-dependency Rust + raw Objective-C Metal FFI eliminates Python/CUDA runtime overhead for on-device 30B LoRA training.",
    },
]


def _require(condition: bool, msg: str, exc_type: type[Exception] = ValueError) -> None:
    if not condition:
        raise exc_type(msg)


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


def http_get_json(base_url: str, path: str):
    req = urllib.request.Request(f"{base_url.rstrip('/')}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(base_url: str, path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _entry_request_ids(entry: dict) -> set[str]:
    ids = set()
    for k in ("trace_id", "request_id", "response_id", "id", "run_id"):
        val = entry.get(k)
        if isinstance(val, str) and val.strip():
            ids.add(val.strip())
    return ids


def _match_entries_fail_closed(queries: list[dict], entries: list[dict]) -> dict[str, dict]:
    """Match queries one-to-one against run-log entries; fail closed on conflicts, reuse, or ambiguity."""
    seen_trace_ids: set[str] = set()
    for q in queries:
        tid = q.get("trace_id")
        _require(isinstance(tid, str) and bool(tid.strip()), "Missing or empty trace_id in query")
        _require(tid not in seen_trace_ids, f"Duplicate trace_id in query set: {tid}")
        seen_trace_ids.add(tid)

    # Check if fallback join keys would collide across queries when stable IDs are absent
    fallback_keys: dict[tuple, str] = {}
    for q in queries:
        fkey = (
            q["prompt"],
            round(float(q["temperature"]), 3),
            int(q["gen_tokens"]),
            q["content_prefix"],
        )
        if not q.get("run_id") and fkey in fallback_keys:
            raise ValueError(
                f"Ambiguous duplicate fallback join key across trace_ids "
                f"{fallback_keys[fkey]} and {q['trace_id']}"
            )
        fallback_keys[fkey] = q["trace_id"]

    used_entry_indices: set[int] = set()
    used_run_ids: set[str] = set()
    used_telemetry_files: set[str] = set()
    matched: dict[str, dict] = {}
    for q in queries:
        tid = q["trace_id"].strip()
        q_run_id = q.get("run_id").strip() if isinstance(q.get("run_id"), str) and q["run_id"].strip() else None
        expected_ids = {tid}
        if q_run_id:
            expected_ids.add(q_run_id)

        # 1. Prefer exact match on stable request/run ID
        id_candidates = [
            idx
            for idx, e in enumerate(entries)
            if idx not in used_entry_indices and bool(expected_ids & _entry_request_ids(e))
        ]
        if len(id_candidates) > 1:
            raise RuntimeError(
                f"Ambiguous .b4t join: {len(id_candidates)} run-log entries share stable ID for trace_id={tid}"
            )
        if len(id_candidates) == 1:
            chosen = id_candidates[0]
            chosen_entry = entries[chosen]
            # Verify no conflicting explicit ID on the matched entry
            e_run_id = chosen_entry.get("run_id")
            if q_run_id and isinstance(e_run_id, str) and e_run_id.strip() and e_run_id.strip() != q_run_id:
                raise ValueError(
                    f"Conflicting explicit run_id for trace_id={tid}: query={q_run_id!r}, entry={e_run_id!r}"
                )
            e_tid = chosen_entry.get("trace_id")
            if isinstance(e_tid, str) and e_tid.strip() and e_tid.strip() != tid:
                raise ValueError(
                    f"Conflicting explicit trace_id for trace_id={tid}: entry={e_tid!r}"
                )
        else:
            # 2. Fallback match on (prompt, temperature, gen_tokens, content_prefix)
            #    MUST reject entries with conflicting explicit trace_id/run_id BEFORE matching!
            fb_candidates = []
            for idx, e in enumerate(entries):
                if idx in used_entry_indices:
                    continue
                msgs = e.get("messages") or []
                up = msgs[-1].get("content") if msgs else ""
                if (
                    up == q["prompt"]
                    and abs(float(e.get("temperature", -1)) - float(q["temperature"])) < 1e-3
                    and int(e.get("gen_tokens", -1)) == int(q["gen_tokens"])
                    and (e.get("content") or "")[:120] == q["content_prefix"]
                ):
                    e_ids = _entry_request_ids(e)
                    if e_ids and e_ids.isdisjoint(expected_ids):
                        raise ValueError(
                            f"Conflicting explicit IDs on fallback candidate for trace_id={tid} "
                            f"(query_ids={sorted(expected_ids)}, entry_ids={sorted(e_ids)}); "
                            "refusing to join stale telemetry by prompt/prefix fallback."
                        )
                    fb_candidates.append(idx)
            if len(fb_candidates) > 1:
                raise RuntimeError(
                    f"Ambiguous .b4t fallback join: {len(fb_candidates)} run-log entries matched trace_id={tid}; "
                    "require stable request_id/run_id in run log."
                )
            if len(fb_candidates) != 1:
                continue
            chosen = fb_candidates[0]
            chosen_entry = entries[chosen]

        # Enforce unique underlying telemetry record (run_id & telemetry_file) across requests
        tfile = chosen_entry.get("telemetry_file")
        rid = chosen_entry.get("run_id")
        if isinstance(tfile, str) and tfile.strip():
            _require(
                tfile.strip() not in used_telemetry_files,
                f"Reused telemetry record across multiple requests: telemetry_file={tfile!r}",
            )
            used_telemetry_files.add(tfile.strip())
        if isinstance(rid, str) and rid.strip():
            _require(
                rid.strip() not in used_run_ids,
                f"Reused telemetry record across multiple requests: run_id={rid!r}",
            )
            used_run_ids.add(rid.strip())

        used_entry_indices.add(chosen)
        matched[tid] = chosen_entry

    return matched


def _decode_b4t_frame(b: bytes, entry: dict) -> dict:
    if len(b) < 16 or b[:4] != b"B4T1":
        raise RuntimeError(f"Invalid B4T1 header in {entry.get('telemetry_file')}")
    ver, n_layers, n_tok, flags = struct.unpack_from("<HHII", b, 4)
    off = 16
    acc_bits = []
    ent_sum = 0.0
    p1_sum = 0.0
    for _ in range(n_tok):
        tok_id, top1_p, ent_h, s33, s36, df_acc, n_moe = struct.unpack_from("<IffffBB", b, off)
        off += 22
        acc_bits.append(1 if df_acc != 0 else 0)
        ent_sum += ent_h
        p1_sum += top1_p
        for _m in range(n_moe):
            k = b[off]
            off += 1 + k * 4
    if len(acc_bits) <= 1:
        dec_tokens = 0
        dec_acc = 0
        dec_rounds = 0
    else:
        tail = acc_bits[1:]
        dec_tokens = len(tail)
        dec_acc = sum(tail)
        zeros = sum(1 for x in tail if x == 0)
        dec_rounds = zeros + (1 if tail[-1] == 1 else 0)
    return {
        "run_id": entry.get("run_id"),
        "telemetry_file": entry.get("telemetry_file"),
        "b4t_tokens": n_tok,
        "b4t_flags": flags,
        "decode_tokens_in_b4t": dec_tokens,
        "dflash_accepted_tokens": dec_acc,
        "dflash_rounds": dec_rounds,
        "avg_tokens_per_step": round(dec_tokens / dec_rounds, 3) if dec_rounds > 0 else 0.0,
        "accepted_fraction": round(dec_acc / dec_tokens, 4) if dec_tokens > 0 else 0.0,
        "mean_entropy_h": round(ent_sum / n_tok, 4) if n_tok > 0 else 0.0,
        "mean_top1_prob": round(p1_sum / n_tok, 4) if n_tok > 0 else 0.0,
    }


def parse_b4t_stats_local(queries: list[dict], store_dir: Path) -> dict:
    """Match runs in <store_dir>/runs/*.jsonl and parse Tier-0 .b4t binary telemetry frames."""
    runs_dir = store_dir / "runs"
    if not runs_dir.exists():
        raise RuntimeError(f"Telemetry runs directory does not exist: {runs_dir}")
    run_files = sorted(runs_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:2]
    if not run_files:
        raise RuntimeError(f"No run .jsonl files found in {runs_dir}")

    entries = []
    for rf in run_files:
        for line in rf.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("endpoint") == "chat_completions" and obj.get("telemetry_file"):
                entries.append(obj)

    matched_entries = _match_entries_fail_closed(queries, entries)
    out = {}
    for tid, e in matched_entries.items():
        p = store_dir / e["telemetry_file"]
        if not p.exists():
            raise RuntimeError(f"Missing referenced .b4t telemetry file for trace_id={tid}: {p}")
        out[tid] = _decode_b4t_frame(p.read_bytes(), e)
    return out


def fetch_b4t_stats(records: list[dict], *, store_dir: Path | None, ssh_host: str | None) -> dict:
    """Read Tier-0 .b4t frames locally (from --store-dir) or over read-only SSH (--ssh-host)."""
    _require(bool(records), "fetch_b4t_stats requires non-empty records list")
    queries = []
    for r in records:
        tid = r.get("trace_id")
        _require(isinstance(tid, str) and bool(tid.strip()), "Record missing non-empty trace_id")
        existing_b4t = r.get("b4t_dflash") if isinstance(r.get("b4t_dflash"), dict) else {}
        queries.append(
            {
                "trace_id": tid,
                "run_id": existing_b4t.get("run_id"),
                "prompt": r["prompt"],
                "temperature": r["temperature"],
                "gen_tokens": r["decode_profile"].get("gen_tokens", 0),
                "content_prefix": (r.get("content") or "")[:120],
            }
        )
    if ssh_host:
        store_expr = f"Path({str(store_dir)!r})" if store_dir else 'Path.home() / ".b4" / "store"'
        remote_script = f"""
import json, struct, sys
from pathlib import Path

queries = json.loads(sys.stdin.read())
store = {store_expr}
runs_dir = store / "runs"
if not runs_dir.exists():
    print(json.dumps({{"_ssh_error": f"Missing runs_dir: {{runs_dir}}"}}))
    sys.exit(0)
run_files = sorted(runs_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:2]

entries = []
for rf in run_files:
    for line in rf.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if obj.get("endpoint") == "chat_completions" and obj.get("telemetry_file"):
            entries.append(obj)

def entry_ids(e):
    ids = set()
    for k in ("trace_id", "request_id", "response_id", "id", "run_id"):
        v = e.get(k)
        if isinstance(v, str) and v.strip():
            ids.add(v.strip())
    return ids

used = set()
used_tfiles = set()
used_rids = set()
out = {{}}
for q in queries:
    tid = q["trace_id"].strip()
    q_rid = q.get("run_id").strip() if isinstance(q.get("run_id"), str) and q["run_id"].strip() else None
    expected = {{tid}}
    if q_rid:
        expected.add(q_rid)
    id_cands = [i for i, e in enumerate(entries) if i not in used and bool(expected & entry_ids(e))]
    if len(id_cands) > 1:
        print(json.dumps({{"_ambiguous_error": f"Multiple stable ID matches for {{tid}}"}}))
        sys.exit(0)
    if len(id_cands) == 1:
        chosen = id_cands[0]
    else:
        fb_cands = []
        for idx, e in enumerate(entries):
            if idx in used:
                continue
            msgs = e.get("messages") or []
            up = msgs[-1].get("content") if msgs else ""
            if (
                up == q["prompt"]
                and abs(float(e.get("temperature", -1)) - float(q["temperature"])) < 1e-3
                and int(e.get("gen_tokens", -1)) == int(q["gen_tokens"])
                and (e.get("content") or "")[:120] == q["content_prefix"]
            ):
                e_ids = entry_ids(e)
                if e_ids and e_ids.isdisjoint(expected):
                    print(json.dumps({{"_ambiguous_error": f"Conflicting explicit IDs on fallback for {{tid}}"}}))
                    sys.exit(0)
                fb_cands.append(idx)
        if len(fb_cands) > 1:
            print(json.dumps({{"_ambiguous_error": f"Multiple fallback matches for {{tid}}"}}))
            sys.exit(0)
        if len(fb_cands) != 1:
            continue
        chosen = fb_cands[0]
    e = entries[chosen]
    tf = e.get("telemetry_file")
    ri = e.get("run_id")
    if (isinstance(tf, str) and tf.strip() in used_tfiles) or (isinstance(ri, str) and ri.strip() in used_rids):
        print(json.dumps({{"_ambiguous_error": f"Reused telemetry record across multiple requests for {{tid}}"}}))
        sys.exit(0)
    if isinstance(tf, str) and tf.strip():
        used_tfiles.add(tf.strip())
    if isinstance(ri, str) and ri.strip():
        used_rids.add(ri.strip())
    used.add(chosen)
    p = store / e["telemetry_file"]
    if not p.exists():
        print(json.dumps({{"_parse_error": f"Missing telemetry file: {{p}}"}}))
        sys.exit(0)
    b = p.read_bytes()
    if len(b) < 16 or b[:4] != b"B4T1":
        print(json.dumps({{"_parse_error": f"Invalid B4T1 header: {{p}}"}}))
        sys.exit(0)
    ver, n_layers, n_tok, flags = struct.unpack_from("<HHII", b, 4)
    off = 16
    acc_bits = []
    ent_sum = 0.0
    p1_sum = 0.0
    for _ in range(n_tok):
        tok_id, top1_p, ent_h, s33, s36, df_acc, n_moe = struct.unpack_from("<IffffBB", b, off)
        off += 22
        acc_bits.append(1 if df_acc != 0 else 0)
        ent_sum += ent_h
        p1_sum += top1_p
        for _m in range(n_moe):
            k = b[off]
            off += 1 + k * 4
    if len(acc_bits) <= 1:
        dec_tokens = 0
        dec_acc = 0
        dec_rounds = 0
    else:
        tail = acc_bits[1:]
        dec_tokens = len(tail)
        dec_acc = sum(tail)
        zeros = sum(1 for x in tail if x == 0)
        dec_rounds = zeros + (1 if tail[-1] == 1 else 0)
    out[tid] = {{
        "run_id": e.get("run_id"),
        "telemetry_file": e.get("telemetry_file"),
        "b4t_tokens": n_tok,
        "b4t_flags": flags,
        "decode_tokens_in_b4t": dec_tokens,
        "dflash_accepted_tokens": dec_acc,
        "dflash_rounds": dec_rounds,
        "avg_tokens_per_step": round(dec_tokens / dec_rounds, 3) if dec_rounds > 0 else 0.0,
        "accepted_fraction": round(dec_acc / dec_tokens, 4) if dec_tokens > 0 else 0.0,
        "mean_entropy_h": round(ent_sum / n_tok, 4) if n_tok > 0 else 0.0,
        "mean_top1_prob": round(p1_sum / n_tok, 4) if n_tok > 0 else 0.0,
    }}
print(json.dumps(out))
"""
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", ssh_host, f"python3 -B -c {shlex.quote(remote_script)}"],
            input=json.dumps(queries),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if res.returncode != 0:
            raise RuntimeError(f"SSH .b4t telemetry fetch failed: {res.stderr.strip()}")
        try:
            parsed = json.loads(res.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Failed to parse SSH .b4t JSON output: {res.stdout[:400]}") from exc
        _validate_b4t_map_errors(parsed)
        return parsed

    resolved_store = store_dir if store_dir is not None else (Path.home() / ".b4" / "store")
    return parse_b4t_stats_local(queries, resolved_store)


def _validate_b4t_map_errors(b4t_map: dict) -> None:
    if not isinstance(b4t_map, dict):
        raise RuntimeError(f"Expected b4t_map dict, got {type(b4t_map).__name__}")
    for err_key in ("_ssh_error", "_parse_error", "_ambiguous_error"):
        if err_key in b4t_map:
            raise RuntimeError(f"Telemetry error ({err_key}): {b4t_map[err_key]}")


def run_chat_stream(
    base_url: str,
    model: str,
    prompt_text: str,
    *,
    temperature: float,
    reasoning_effort: str,
    max_tokens: int,
    session_id: str,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-Session-Id": session_id,
        },
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t = None
    trace_id = None
    resolved_model = None
    finish_reason = None
    usage = None
    content_parts = []
    reasoning_parts = []
    chunks = 0

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if trace_id is None and obj.get("id"):
                trace_id = obj["id"]
            if resolved_model is None and obj.get("model"):
                resolved_model = obj["model"]
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                c_txt = delta.get("content") or ""
                r_txt = delta.get("reasoning_content") or ""
                if c_txt or r_txt:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    if c_txt:
                        content_parts.append(c_txt)
                    if r_txt:
                        reasoning_parts.append(r_txt)

    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_ms = (first_tok_t - t0) * 1000.0 if first_tok_t is not None else wall_s * 1000.0

    # Immediately grab server-side decode_profile telemetry (sequential single-client bench).
    telem = http_get_json(base_url, "/v1/telemetry/last")
    dp = telem.get("decode_profile") or {}

    return {
        "trace_id": trace_id,
        "requested_model": model,
        "resolved_model": resolved_model,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "wall_s": round(wall_s, 4),
        "ttft_ms": round(ttft_ms, 2),
        "sse_chunks": chunks,
        "finish_reason": finish_reason,
        "usage": usage,
        "decode_profile": dp,
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
    }


def summarize_arm(records: list[dict], b4t_map: dict, is_glimmer: bool) -> dict:
    """Summarize one benchmark arm; fail closed on missing, duplicate, or incomplete telemetry."""
    _require(isinstance(records, list) and len(records) > 0, "summarize_arm requires non-empty records")

    dec_rates = [r["decode_profile"]["decode_tok_s"] for r in records if r["decode_profile"].get("decode_tok_s")]
    pf_rates = [r["decode_profile"]["prefill_tok_s"] for r in records if r["decode_profile"].get("prefill_tok_s")]
    ttfts = [r["ttft_ms"] for r in records]
    gen_toks: list[int] = []
    for idx, r in enumerate(records):
        dp = r.get("decode_profile")
        _require(isinstance(dp, dict), f"Record[{idx}] ({r.get('prompt_id')}) missing decode_profile")
        gt = dp.get("gen_tokens")
        _require(
            isinstance(gt, int) and not isinstance(gt, bool) and gt > 0,
            f"Record[{idx}] ({r.get('prompt_id')}) missing or non-positive decode_profile.gen_tokens: {gt!r}",
        )
        usage = r.get("usage")
        if isinstance(usage, dict) and "completion_tokens" in usage:
            ct = usage["completion_tokens"]
            _require(
                isinstance(ct, int) and not isinstance(ct, bool) and ct == gt,
                f"Record[{idx}] ({r.get('prompt_id')}) decode_profile.gen_tokens ({gt}) != usage.completion_tokens ({ct!r})",
            )
        gen_toks.append(gt)

    _require(len(dec_rates) == len(records), f"Missing decode_tok_s on {len(records) - len(dec_rates)} records")
    _require(len(pf_rates) == len(records), f"Missing prefill_tok_s on {len(records) - len(pf_rates)} records")

    by_domain: dict[str, list[dict]] = {}
    for r in records:
        dom = r["domain"]
        by_domain.setdefault(dom, []).append(r)

    summary = {
        "n_prompts": len(records),
        "total_gen_tokens": sum(gen_toks),
        "decode_tok_s_mean": round(statistics.mean(dec_rates), 2),
        "decode_tok_s_median": round(statistics.median(dec_rates), 2),
        "decode_tok_s_min": round(min(dec_rates), 2),
        "decode_tok_s_max": round(max(dec_rates), 2),
        "prefill_tok_s_mean": round(statistics.mean(pf_rates), 2),
        "ttft_ms_median": round(statistics.median(ttfts), 2),
        "ttft_ms_mean": round(statistics.mean(ttfts), 2),
    }

    if is_glimmer:
        tot_acc = 0
        tot_dr = 0
        tot_rd = 0
        for idx, r in enumerate(records):
            dp = r.get("decode_profile")
            _require(isinstance(dp, dict), f"Glimmer record[{idx}] missing decode_profile")
            acc = dp.get("dflash_accepted")
            dr = dp.get("dflash_drafted")
            rd = dp.get("dflash_rounds")
            _require(
                isinstance(dr, int) and not isinstance(dr, bool) and dr > 0,
                f"Glimmer record[{idx}] ({r.get('prompt_id')}) missing or non-positive dflash_drafted: {dr!r}",
            )
            _require(
                isinstance(rd, int) and not isinstance(rd, bool) and rd > 0,
                f"Glimmer record[{idx}] ({r.get('prompt_id')}) missing or non-positive dflash_rounds: {rd!r}",
            )
            _require(
                isinstance(acc, int) and not isinstance(acc, bool) and 0 <= acc <= dr,
                f"Glimmer record[{idx}] ({r.get('prompt_id')}) invalid dflash_accepted={acc!r} for drafted={dr!r}",
            )
            tot_acc += acc
            tot_dr += dr
            tot_rd += rd
        tot_gen = sum(gen_toks)
        summary["dflash_accepted_total"] = tot_acc
        summary["dflash_drafted_total"] = tot_dr
        summary["dflash_rounds_total"] = tot_rd
        summary["dflash_accept_rate_pct"] = round(100.0 * tot_acc / tot_dr, 2)
        summary["dflash_accepted_metric_note"] = "accepted_tokens / total_drafted_tokens"
        summary["dflash_avg_tok_per_round"] = round((tot_acc + tot_rd) / tot_rd, 3)
        summary["dflash_eff_gen_per_round"] = round(tot_gen / tot_rd, 3)
    else:
        _validate_b4t_map_errors(b4t_map)
        seen_tids: set[str] = set()
        for r in records:
            tid = r.get("trace_id")
            _require(isinstance(tid, str) and bool(tid.strip()), "Record missing trace_id")
            _require(tid not in seen_tids, f"Duplicate trace_id in arm records: {tid}")
            seen_tids.add(tid)

        missing_tids = [r["trace_id"] for r in records if r["trace_id"] not in b4t_map]
        if missing_tids:
            matched_n = len(records) - len(missing_tids)
            raise RuntimeError(
                f"Fail-closed: incomplete .b4t telemetry coverage ({matched_n}/{len(records)} matched). "
                f"Refusing to report acceptance across {len(records)} prompts from partial telemetry; "
                f"missing trace_ids={missing_tids[:5]}"
            )

        b4t_rows = []
        seen_obj_ids: set[int] = set()
        seen_run_ids: set[str] = set()
        seen_tfiles: set[str] = set()
        for r in records:
            tid = r["trace_id"]
            x = b4t_map[tid]
            _require(isinstance(x, dict), f"Malformed .b4t telemetry row for trace_id={tid}: {x!r}")

            # Reject reused underlying telemetry record across multiple requests (even under distinct trace_id keys)
            obj_id = id(x)
            _require(
                obj_id not in seen_obj_ids,
                f"Reused telemetry record across multiple requests (identical object mapped to trace_id={tid})",
            )
            seen_obj_ids.add(obj_id)

            rid = x.get("run_id")
            tfile = x.get("telemetry_file")
            _require(
                isinstance(rid, str) and bool(rid.strip()),
                f"Missing or empty run_id in .b4t telemetry row for trace_id={tid}",
            )
            _require(
                isinstance(tfile, str) and bool(tfile.strip()),
                f"Missing or empty telemetry_file in .b4t telemetry row for trace_id={tid}",
            )
            _require(
                rid.strip() not in seen_run_ids,
                f"Reused telemetry record across multiple requests: duplicate run_id={rid!r}",
            )
            _require(
                tfile.strip() not in seen_tfiles,
                f"Reused telemetry record across multiple requests: duplicate telemetry_file={tfile!r}",
            )
            seen_run_ids.add(rid.strip())
            seen_tfiles.add(tfile.strip())

            # Validate counts and token-count parity against request record
            gen_tok = r["decode_profile"].get("gen_tokens")
            b4t_tok = x.get("b4t_tokens")
            dec_tok = x.get("decode_tokens_in_b4t")
            df_rd = x.get("dflash_rounds")
            df_acc = x.get("dflash_accepted_tokens")
            _require(
                isinstance(gen_tok, int) and not isinstance(gen_tok, bool) and gen_tok > 1,
                f"Invalid gen_tokens={gen_tok!r} for trace_id={tid}",
            )
            _require(
                isinstance(b4t_tok, int) and not isinstance(b4t_tok, bool) and b4t_tok == gen_tok,
                f"Token-count parity mismatch for trace_id={tid}: request gen_tokens={gen_tok} != b4t_tokens={b4t_tok}",
            )
            _require(
                isinstance(dec_tok, int) and not isinstance(dec_tok, bool) and dec_tok == gen_tok - 1,
                f"Decode token parity mismatch for trace_id={tid}: decode_tokens_in_b4t={dec_tok} != gen_tokens-1 ({gen_tok - 1})",
            )
            _require(
                isinstance(df_rd, int) and not isinstance(df_rd, bool) and df_rd > 0,
                f"Invalid dflash_rounds={df_rd!r} for trace_id={tid}",
            )
            _require(
                isinstance(df_acc, int) and not isinstance(df_acc, bool) and 0 <= df_acc <= dec_tok,
                f"Invalid dflash_accepted_tokens={df_acc!r} for decode_tokens_in_b4t={dec_tok}",
            )
            b4t_rows.append(x)

        tot_acc = sum(x["dflash_accepted_tokens"] for x in b4t_rows)
        tot_dec = sum(x["decode_tokens_in_b4t"] for x in b4t_rows)
        tot_rd = sum(x["dflash_rounds"] for x in b4t_rows)
        summary["b4t_matched_prompts"] = len(b4t_rows)
        summary["dflash_accepted_tokens_total"] = tot_acc
        summary["dflash_decode_tokens_total"] = tot_dec
        summary["dflash_rounds_total"] = tot_rd
        summary["dflash_accepted_fraction_pct"] = round(100.0 * tot_acc / tot_dec, 2)
        summary["dflash_accepted_metric_note"] = "accepted_tokens / total_emitted_decode_tokens (not accepted/drafted)"
        summary["dflash_avg_tok_per_step"] = round(tot_dec / tot_rd, 3)
        summary["dflash_avg_tok_per_step_pooled"] = round(tot_dec / tot_rd, 3)
        per_prompt_tps = [x["avg_tokens_per_step"] for x in b4t_rows if x.get("avg_tokens_per_step") is not None]
        _require(len(per_prompt_tps) == len(records), "Missing avg_tokens_per_step on one or more .b4t rows")
        summary["dflash_avg_tok_per_step_unweighted"] = round(statistics.mean(per_prompt_tps), 3)

    dom_summary = {}
    for dom, items in by_domain.items():
        d_rates = [x["decode_profile"]["decode_tok_s"] for x in items if x["decode_profile"].get("decode_tok_s")]
        d_ttft = [x["ttft_ms"] for x in items]
        entry = {
            "n": len(items),
            "decode_tok_s_mean": round(statistics.mean(d_rates), 2),
            "decode_tok_s_median": round(statistics.median(d_rates), 2),
            "ttft_ms_median": round(statistics.median(d_ttft), 2),
        }
        if is_glimmer:
            acc = sum(x["decode_profile"]["dflash_accepted"] for x in items)
            dr = sum(x["decode_profile"]["dflash_drafted"] for x in items)
            rd = sum(x["decode_profile"]["dflash_rounds"] for x in items)
            entry["dflash_accept_rate_pct"] = round(100.0 * acc / dr, 2)
            entry["dflash_avg_tok_per_round"] = round((acc + rd) / rd, 3)
        else:
            rows = [b4t_map[x["trace_id"]] for x in items if x["trace_id"] in b4t_map]
            _require(len(rows) == len(items), f"Incomplete .b4t coverage in domain {dom}", RuntimeError)
            acc = sum(x["dflash_accepted_tokens"] for x in rows)
            dec = sum(x["decode_tokens_in_b4t"] for x in rows)
            rd = sum(x["dflash_rounds"] for x in rows)
            entry["dflash_accepted_fraction_pct"] = round(100.0 * acc / dec, 2)
            entry["dflash_avg_tok_per_step"] = round(dec / rd, 3)
        dom_summary[dom] = entry

    summary["by_domain"] = dom_summary
    return summary


def run_benchmark(args: argparse.Namespace) -> None:
    base_url = args.server_url
    out_path = Path(args.out)
    store_dir = Path(args.store_dir) if args.store_dir else None

    t_start = time.perf_counter()
    health_before = http_get_json(base_url, "/health")
    print(
        f"[bench] server health before: status={health_before.get('status')} "
        f"fast={health_before.get('fast_model')} deep={health_before.get('deep_model')} "
        f"deep_loaded={health_before.get('deep_loaded')}",
        flush=True,
    )

    # 1. Qwen4-35B-A3B (b4-fast) greedy 20 prompts
    fast_greedy = []
    print("\n=== ARM 1: Qwen4-35B-A3B (b4-fast, MoE DFlash-2 conf_floor=0.55) greedy T=0.0, effort=off, 20 prompts ===", flush=True)
    for i, p in enumerate(PROMPTS, 1):
        res = run_chat_stream(
            base_url,
            "b4-fast",
            p["prompt"],
            temperature=0.0,
            reasoning_effort="off",
            max_tokens=256,
            session_id=SESSION_ID,
        )
        res["prompt_id"] = p["id"]
        res["domain"] = p["domain"]
        res["prompt"] = p["prompt"]
        fast_greedy.append(res)
        dp = res["decode_profile"]
        print(
            f"  [{i:02d}/20] {p['id']:8s} ({p['domain']:16s}) gen={dp.get('gen_tokens',0):3d} "
            f"pf={dp.get('prefill_tok_s',0):6.1f} dec={dp.get('decode_tok_s',0):5.1f} tok/s "
            f"ttft={res['ttft_ms']:6.1f}ms finish={res['finish_reason']} id={res['trace_id']}",
            flush=True,
        )

    # 2. Qwen4-35B-A3B (b4-fast) stochastic 5 prompts (T=0.6)
    fast_stochastic = []
    stoch_prompts = [p for p in PROMPTS if p["stochastic_arm"]]
    print(f"\n=== ARM 2: Qwen4-35B-A3B (b4-fast) stochastic T=0.6, effort=off, {len(stoch_prompts)} prompts ===", flush=True)
    for i, p in enumerate(stoch_prompts, 1):
        res = run_chat_stream(
            base_url,
            "b4-fast",
            p["prompt"],
            temperature=0.6,
            reasoning_effort="off",
            max_tokens=256,
            session_id=SESSION_ID,
        )
        res["prompt_id"] = p["id"]
        res["domain"] = p["domain"]
        res["prompt"] = p["prompt"]
        fast_stochastic.append(res)
        dp = res["decode_profile"]
        print(
            f"  [{i:02d}/{len(stoch_prompts):02d}] {p['id']:8s} ({p['domain']:16s}) gen={dp.get('gen_tokens',0):3d} "
            f"pf={dp.get('prefill_tok_s',0):6.1f} dec={dp.get('decode_tok_s',0):5.1f} tok/s "
            f"ttft={res['ttft_ms']:6.1f}ms finish={res['finish_reason']} id={res['trace_id']}",
            flush=True,
        )

    # 3. Muse-Glimmer-1.5-30B-INT4 (b4-pro) warmup + 10 prompts greedy T=0.0, effort=low
    print("\n=== ARM 3 WARMUP: Muse-Glimmer-1.5-30B-INT4 (b4-pro, QAT INT4 DFlash-2 conf_floor=0.04) lazy-load warmup ===", flush=True)
    pro_warmup = run_chat_stream(
        base_url,
        "b4-pro",
        "Reply with the single word READY.",
        temperature=0.0,
        reasoning_effort="off",
        max_tokens=16,
        session_id=SESSION_ID,
    )
    print(
        f"  [warmup] wall={pro_warmup['wall_s']:.2f}s ttft={pro_warmup['ttft_ms']:.1f}ms "
        f"dec={pro_warmup['decode_profile'].get('decode_tok_s')} tok/s",
        flush=True,
    )

    pro_greedy = []
    pro_prompts = [p for p in PROMPTS if p["pro_arm"]]
    print(f"\n=== ARM 3: Muse-Glimmer-1.5-30B-INT4 (b4-pro) greedy T=0.0, effort=low, {len(pro_prompts)} prompts ===", flush=True)
    for i, p in enumerate(pro_prompts, 1):
        res = run_chat_stream(
            base_url,
            "b4-pro",
            p["prompt"],
            temperature=0.0,
            reasoning_effort="low",
            max_tokens=256,
            session_id=SESSION_ID,
        )
        res["prompt_id"] = p["id"]
        res["domain"] = p["domain"]
        res["prompt"] = p["prompt"]
        pro_greedy.append(res)
        dp = res["decode_profile"]
        acc = dp.get("dflash_accepted", 0)
        dr = dp.get("dflash_drafted", 0)
        rd = dp.get("dflash_rounds", 0)
        print(
            f"  [{i:02d}/{len(pro_prompts):02d}] {p['id']:8s} ({p['domain']:16s}) gen={dp.get('gen_tokens',0):3d} "
            f"(think={dp.get('think_tokens',0):3d}) pf={dp.get('prefill_tok_s',0):5.1f} "
            f"dec={dp.get('decode_tok_s',0):5.1f} tok/s dflash={acc}/{dr} ({rd}r) "
            f"ttft={res['ttft_ms']:6.1f}ms finish={res['finish_reason']}",
            flush=True,
        )

    # Fetch exact Tier-0 .b4t DFlash acceptance records for all Qwen4-35B-A3B runs (fail closed!)
    fast_all = fast_greedy + fast_stochastic
    print(f"\n[bench] Reading Tier-0 .b4t DFlash acceptance telemetry for {len(fast_all)} Qwen4-35B-A3B traces...", flush=True)
    b4t_map = fetch_b4t_stats(fast_all, store_dir=store_dir, ssh_host=args.ssh_host)
    _validate_b4t_map_errors(b4t_map)
    for r in fast_all:
        tid = r.get("trace_id")
        if tid not in b4t_map:
            raise RuntimeError(f"Fail-closed: missing .b4t telemetry for trace_id={tid}")
        r["b4t_dflash"] = b4t_map[tid]

    # Clean up benchmark session
    drop_resp = None
    try:
        drop_resp = http_post_json(base_url, "/v1/sessions/drop", {"session_id": SESSION_ID})
    except Exception as e:
        drop_resp = {"error": str(e)}

    health_after = http_get_json(base_url, "/health")

    out = {
        "benchmark": "m1max_20prompt_dflash_decode",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": base_url,
        "hardware": args.hardware_label,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "health_before": health_before,
        "health_after": health_after,
        "session_drop_resp": drop_resp,
        "summaries": {
            "b4_fast_greedy_20": summarize_arm(fast_greedy, b4t_map, is_glimmer=False),
            "b4_fast_stochastic_5": summarize_arm(fast_stochastic, b4t_map, is_glimmer=False),
            "b4_pro_greedy_10": summarize_arm(pro_greedy, b4t_map, is_glimmer=True),
        },
        "b4_pro_warmup": pro_warmup,
        "arms": {
            "b4_fast_greedy_20": fast_greedy,
            "b4_fast_stochastic_5": fast_stochastic,
            "b4_pro_greedy_10": pro_greedy,
        },
    }

    _write_json_atomic(out_path, out)
    print(f"\n[bench] Wrote {out_path} in {out['total_wall_s']}s", flush=True)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(out["summaries"], indent=2), flush=True)


def enrich_existing(args: argparse.Namespace) -> None:
    in_path = Path(args.input) if args.input else Path(args.out)
    out_path = Path(args.out)
    store_dir = Path(args.store_dir) if args.store_dir else None

    if not in_path.exists():
        raise FileNotFoundError(f"Input benchmark JSON does not exist: {in_path}")

    out = json.loads(in_path.read_text(encoding="utf-8"))
    fast_greedy = out["arms"]["b4_fast_greedy_20"]
    fast_stochastic = out["arms"]["b4_fast_stochastic_5"]
    pro_greedy = out["arms"]["b4_pro_greedy_10"]
    fast_all = fast_greedy + fast_stochastic

    # Fail closed before modifying any arm or touching out_path
    b4t_map = fetch_b4t_stats(fast_all, store_dir=store_dir, ssh_host=args.ssh_host)
    _validate_b4t_map_errors(b4t_map)

    summary_fast_greedy = summarize_arm(fast_greedy, b4t_map, is_glimmer=False)
    summary_fast_stoch = summarize_arm(fast_stochastic, b4t_map, is_glimmer=False)
    summary_pro_greedy = summarize_arm(pro_greedy, b4t_map, is_glimmer=True)

    for r in fast_all:
        r["b4t_dflash"] = b4t_map[r["trace_id"]]

    out["summaries"]["b4_fast_greedy_20"] = summary_fast_greedy
    out["summaries"]["b4_fast_stochastic_5"] = summary_fast_stoch
    out["summaries"]["b4_pro_greedy_10"] = summary_pro_greedy

    _write_json_atomic(out_path, out)
    print(json.dumps(out["summaries"], indent=2))


def verify_archive(
    m1_path: Path = ARCHIVED_BENCH_PATH,
    m4_path: Path = ARCHIVED_M4_PATH,
    hist_path: Path = HISTORICAL_KERNELS_PATH,
) -> None:
    """Fail-closed CPU-only verifier for all dual-silicon-metal-llm archived JSONs + negative controls."""
    # 1. Verify M1 Max 20-prompt live bench JSON
    _require(m1_path.exists(), f"Missing M1 archive: {m1_path}")
    m1 = json.loads(m1_path.read_text(encoding="utf-8"))
    arms = m1.get("arms")
    summaries = m1.get("summaries")
    _require(isinstance(arms, dict) and isinstance(summaries, dict), "Missing arms/summaries in M1 archive")

    fast_greedy = arms.get("b4_fast_greedy_20")
    fast_stoch = arms.get("b4_fast_stochastic_5")
    pro_greedy = arms.get("b4_pro_greedy_10")
    _require(isinstance(fast_greedy, list) and len(fast_greedy) == 20, "b4_fast_greedy_20 must have 20 records")
    _require(isinstance(fast_stoch, list) and len(fast_stoch) == 5, "b4_fast_stochastic_5 must have 5 records")
    _require(isinstance(pro_greedy, list) and len(pro_greedy) == 10, "b4_pro_greedy_10 must have 10 records")

    b4t_map: dict[str, dict] = {}
    seen_archive_rids: set[str] = set()
    seen_archive_tfiles: set[str] = set()
    for rec in fast_greedy + fast_stoch:
        tid = rec.get("trace_id")
        _require(isinstance(tid, str) and bool(tid), "Missing trace_id in M1 archive")
        _require(tid not in b4t_map, f"Duplicate trace_id across fast arms: {tid}")
        b4t = rec.get("b4t_dflash")
        _require(isinstance(b4t, dict), f"Missing embedded b4t_dflash for trace_id={tid}")
        rid = b4t.get("run_id")
        tfile = b4t.get("telemetry_file")
        _require(isinstance(rid, str) and bool(rid.strip()), f"Missing run_id for trace_id={tid}")
        _require(isinstance(tfile, str) and bool(tfile.strip()), f"Missing telemetry_file for trace_id={tid}")
        _require(rid not in seen_archive_rids, f"Reused telemetry record across fast arms: run_id={rid}")
        _require(tfile not in seen_archive_tfiles, f"Reused telemetry record across fast arms: telemetry_file={tfile}")
        seen_archive_rids.add(rid)
        seen_archive_tfiles.add(tfile)
        b4t_map[tid] = b4t

    recomputed = {
        "b4_fast_greedy_20": summarize_arm(fast_greedy, b4t_map, is_glimmer=False),
        "b4_fast_stochastic_5": summarize_arm(fast_stoch, b4t_map, is_glimmer=False),
        "b4_pro_greedy_10": summarize_arm(pro_greedy, b4t_map, is_glimmer=True),
    }
    for arm_name, expected_sum in recomputed.items():
        stored = summaries.get(arm_name)
        _require(stored == expected_sum, f"Summary mismatch for {arm_name}: stored != recomputed")

    _require(
        recomputed["b4_fast_greedy_20"]["dflash_avg_tok_per_step_pooled"] == 2.776,
        "Expected fast greedy pooled tok/step 2.776",
    )
    _require(
        recomputed["b4_fast_greedy_20"]["dflash_avg_tok_per_step_unweighted"] == 2.937,
        "Expected fast greedy unweighted tok/step 2.937",
    )
    _require(
        recomputed["b4_fast_greedy_20"]["decode_tok_s_mean"] == 69.31,
        "Expected fast greedy decode_tok_s_mean 69.31",
    )
    _require(
        recomputed["b4_fast_stochastic_5"]["dflash_avg_tok_per_step_unweighted"] == 2.904,
        "Expected fast stochastic unweighted tok/step 2.904",
    )
    _require(
        recomputed["b4_pro_greedy_10"]["dflash_accept_rate_pct"] == 39.45,
        "Expected pro greedy accept rate 39.45%",
    )

    # 2. Verify archived M4 Max runs JSON
    _require(m4_path.exists(), f"Missing M4 archive: {m4_path}")
    m4 = json.loads(m4_path.read_text(encoding="utf-8"))

    # 2a. Qwen4 confidence-floor ablation
    cf = m4["qwen4_confidence_floor_ablation"]
    cf_arms = cf["arms"]
    _require(len(cf_arms) == 3, "Expected 3 arms in qwen4_confidence_floor_ablation")
    sha_by_prompt: dict[str, set[str]] = {}
    for arm in cf_arms:
        prompts = arm["prompts"]
        _require(len(prompts) == 3, f"Expected 3 prompts in {arm['arm']}")
        tot_tok = sum(p["tok"] for p in prompts)
        tot_sec = round(sum(p["sec"] for p in prompts), 2)
        agg = round(tot_tok / tot_sec, 2)
        arith = round(statistics.mean(p["tok_s"] for p in prompts), 2)
        _require(tot_tok == arm["total_tokens"] == 480, f"Token total mismatch in {arm['arm']}")
        _require(tot_sec == arm["total_sec"], f"Total sec mismatch in {arm['arm']}")
        _require(agg == arm["aggregate_tok_s"], f"Aggregate tok/s mismatch in {arm['arm']}: {agg} != {arm['aggregate_tok_s']}")
        _require(arith == arm["arithmetic_mean_tok_s"], f"Arith mean mismatch in {arm['arm']}: {arith} != {arm['arithmetic_mean_tok_s']}")
        for p in prompts:
            sha_by_prompt.setdefault(p["prompt"], set()).add(p["sha256_prefix"])
    for pname, shas in sha_by_prompt.items():
        _require(len(shas) == 3, f"Expected all 3 Qwen4 arms to record distinct sha256_prefix on {pname}")

    ar, c04, c55 = cf_arms[0], cf_arms[1], cf_arms[2]
    deltas = cf["derived_deltas"]
    _require(round(100.0 * (c55["aggregate_tok_s"] / ar["aggregate_tok_s"] - 1.0), 2) == deltas["conf0.55_vs_ar_aggregate_pct"], "Delta mismatch vs AR agg")
    _require(round(100.0 * (c55["arithmetic_mean_tok_s"] / ar["arithmetic_mean_tok_s"] - 1.0), 2) == deltas["conf0.55_vs_ar_arithmetic_mean_pct"], "Delta mismatch vs AR mean")
    _require(round(100.0 * (c55["aggregate_tok_s"] / c04["aggregate_tok_s"] - 1.0), 2) == deltas["conf0.55_vs_conf0.04_aggregate_pct"], "Delta mismatch vs 0.04 agg")
    _require(round(100.0 * (c55["arithmetic_mean_tok_s"] / c04["arithmetic_mean_tok_s"] - 1.0), 2) == deltas["conf0.55_vs_conf0.04_arithmetic_mean_pct"], "Delta mismatch vs 0.04 mean")

    # 2b. Glimmer tile tuning A/B
    gl = m4["glimmer_m5_8_tile_tuning_ab"]
    _require(gl["exact_sha_parity_all_prompts"] is True, "Expected Glimmer exact_sha_parity_all_prompts == true")
    leg_runs = [r for r in gl["runs"] if r["arm"] == "legacy"]
    tun_runs = [r for r in gl["runs"] if r["arm"] == "tuned_m8_k128_bf16"]
    _require(len(leg_runs) == 3 and len(tun_runs) == 3, "Expected 3 legacy and 3 tuned Glimmer runs")
    for lr, tr in zip(leg_runs, tun_runs):
        _require(lr["prompt"] == tr["prompt"] and lr["sha256_prefix"] == tr["sha256_prefix"], f"Glimmer SHA parity failed on {lr['prompt']}")
    _require(round(statistics.mean(r["decode_tok_s"] for r in leg_runs), 2) == gl["summary"]["legacy_arithmetic_mean_tok_s"], "Glimmer legacy mean mismatch")
    _require(round(statistics.mean(r["decode_tok_s"] for r in tun_runs), 2) == gl["summary"]["tuned_arithmetic_mean_tok_s"], "Glimmer tuned mean mismatch")

    # 2c. Sparse-MoE BF16-AMX prefill MLX ratios
    pref = m4["bf16_amx_prefill_suite"]["interleaved_kernel_ab_ms"]
    _require(round(pref["moe_gate_up_S256_E256"]["mlx_2x_gather_min_ms"] / pref["moe_gate_up_S256_E256"]["new_ms"], 2) == 2.23, "MoE Gate/Up MLX ratio mismatch")
    _require(round(pref["moe_down_S256_E256"]["mlx_gather_min_ms"] / pref["moe_down_S256_E256"]["new_ms"], 2) == 2.23, "MoE Down MLX ratio mismatch")
    _require(round(pref["linear_q4_256x10240x2048"]["mlx_min_ms"] / pref["linear_q4_256x10240x2048"]["new_ms"], 2) == 0.84, "Dense linear_q4 MLX ratio mismatch")

    # 3. Verify historical_kernel_numbers.json
    _require(hist_path.exists(), f"Missing historical kernel JSON: {hist_path}")
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    _require(hist.get("evidence_tier") == "historical_manuscript_record", "Invalid historical evidence_tier")
    required_hist_nums = {
        "m1max_streaming_ms": 973.05,
        "m1max_original_ms": 155.29,
        "m1max_ratio": 6.266,
        "m4max_streaming_ms": 57.21,
        "m4max_original_ms": 72.33,
        "m1max_verify_m4_vs_m1_speedup": 2.41,
        "m4max_verify_m4_vs_m1_speedup": 1.50,
        "m4max_pre_tuning_baseline_tps": 100.5,
    }
    for k, expected_v in required_hist_nums.items():
        val = hist.get(k)
        _require(isinstance(val, (int, float)) and math.isfinite(val) and val == expected_v, f"Historical kernel key {k}={val!r} != {expected_v!r}")
    _require(round(hist["m1max_streaming_ms"] / hist["m1max_original_ms"], 3) == hist["m1max_ratio"], "m1max_ratio arithmetic mismatch")

    # 4. In-memory negative controls (prove fail-closed gates actually raise!)
    # 4a. 1 matched row for 20 prompts MUST raise RuntimeError
    first_tid = fast_greedy[0]["trace_id"]
    one_row_map = {first_tid: b4t_map[first_tid]}
    try:
        summarize_arm(fast_greedy, one_row_map, is_glimmer=False)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: 1 matched .b4t row for 20 prompts was not rejected!")

    # 4b. _ssh_error in b4t_map MUST raise RuntimeError
    try:
        summarize_arm(fast_greedy, {"_ssh_error": "connection refused"}, is_glimmer=False)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: _ssh_error was not rejected!")

    # 4c. Duplicate trace_id MUST raise ValueError
    dup_records = [copy.deepcopy(fast_greedy[0]), copy.deepcopy(fast_greedy[0])]
    try:
        summarize_arm(dup_records, b4t_map, is_glimmer=False)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: duplicate trace_id was not rejected!")

    # 4d. Ambiguous fallback join (2 entries match 1 query without stable ID) MUST raise RuntimeError
    q_sample = [{
        "trace_id": "t1",
        "run_id": None,
        "prompt": "hello",
        "temperature": 0.0,
        "gen_tokens": 10,
        "content_prefix": "world",
    }]
    dup_entries = [
        {"messages": [{"content": "hello"}], "temperature": 0.0, "gen_tokens": 10, "content": "world", "telemetry_file": "a.b4t"},
        {"messages": [{"content": "hello"}], "temperature": 0.0, "gen_tokens": 10, "content": "world", "telemetry_file": "b.b4t"},
    ]
    try:
        _match_entries_fail_closed(q_sample, dup_entries)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: ambiguous fallback join was not rejected!")

    # 4e. 20 distinct trace_id keys pointing to the SAME single telemetry record MUST raise ValueError
    reused_map = {r["trace_id"]: b4t_map[first_tid] for r in fast_greedy}
    try:
        summarize_arm(fast_greedy, reused_map, is_glimmer=False)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: 20 distinct trace_ids mapped to 1 reused telemetry record was not rejected!")

    # 4f. Conflicting explicit trace_id/run_id with identical prompt/prefix MUST raise ValueError
    q_conflict = [{
        "trace_id": "new-trace-id",
        "run_id": "new-run-id",
        "prompt": "hello",
        "temperature": 0.0,
        "gen_tokens": 10,
        "content_prefix": "world",
    }]
    stale_entry = [{
        "trace_id": "old-trace-id",
        "run_id": "old-run-id",
        "messages": [{"content": "hello"}],
        "temperature": 0.0,
        "gen_tokens": 10,
        "content": "world",
        "telemetry_file": "stale.b4t",
    }]
    try:
        _match_entries_fail_closed(q_conflict, stale_entry)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: conflicting explicit trace_id/run_id joined via fallback!")

    # 4g. Removing dflash_accepted/dflash_drafted/dflash_rounds from 1 of 10 deep requests MUST raise ValueError
    bad_pro = copy.deepcopy(pro_greedy)
    for k in ("dflash_accepted", "dflash_drafted", "dflash_rounds"):
        bad_pro[0]["decode_profile"].pop(k, None)
    try:
        summarize_arm(bad_pro, b4t_map, is_glimmer=True)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: missing DFlash telemetry on 1 of 10 deep requests was not rejected!")

    # 4h. Deleting gen_tokens on 1 of 10 deep requests MUST raise ValueError (no silent 0 default)
    bad_pro_gt = copy.deepcopy(pro_greedy)
    bad_pro_gt[0]["decode_profile"].pop("gen_tokens", None)
    try:
        summarize_arm(bad_pro_gt, b4t_map, is_glimmer=True)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: missing decode_profile.gen_tokens on deep request was not rejected!")

    # 4i. Mismatch between decode_profile.gen_tokens and usage.completion_tokens MUST raise ValueError
    bad_pro_usage = copy.deepcopy(pro_greedy)
    bad_pro_usage[0]["decode_profile"]["gen_tokens"] = 123
    try:
        summarize_arm(bad_pro_usage, b4t_map, is_glimmer=True)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: gen_tokens vs usage.completion_tokens mismatch was not rejected!")

    print(
        "VERIFIED dual-silicon-metal-llm archives (m1max_20prompt_bench.json, archived_m4max_runs.json, "
        "historical_kernel_numbers.json) + 9/9 fail-closed negative controls PASSED."
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sequential 20-prompt DFlash-2 & decode benchmark and archive verifier for b4d.")
    ap.add_argument(
        "--server-url",
        "--base-url",
        dest="server_url",
        default=os.environ.get("B4_BASE_URL", DEFAULT_BASE_URL),
        help="Live b4d server URL (env: B4_BASE_URL, default: http://127.0.0.1:8080)",
    )
    ap.add_argument(
        "--store-dir",
        default=os.environ.get("B4_STORE_DIR"),
        help="Path to b4d telemetry store directory containing runs/ and telemetry/ (env: B4_STORE_DIR)",
    )
    ap.add_argument(
        "--ssh-host",
        default=os.environ.get("B4_SSH_HOST"),
        help="Optional SSH host for remote read-only .b4t telemetry enrichment (env: B4_SSH_HOST)",
    )
    ap.add_argument(
        "--hardware-label",
        default="Apple M1 Max (32-core GPU, Apple7 fixed register file, 64 GB unified RAM, 400 GB/s)",
        help="Hardware description recorded in output JSON metadata",
    )
    ap.add_argument(
        "--input",
        default=None,
        help="Input JSON path for --enrich-only (defaults to --out)",
    )
    ap.add_argument(
        "--out",
        default=str(DEFAULT_OUT_PATH),
        help="Output JSON path (default: repro/m1max_20prompt_bench.live.json; never overwrites checked-in archive by default)",
    )
    ap.add_argument(
        "--enrich-only",
        action="store_true",
        help="Re-enrich an existing output JSON with Tier-0 .b4t stats without running live inference (fail-closed)",
    )
    ap.add_argument(
        "--verify-archive",
        action="store_true",
        help="Verify checked-in dual-silicon-metal-llm JSON archives and fail-closed negative controls offline (CPU only)",
    )
    return ap.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.verify_archive:
        verify_archive()
    elif cli_args.enrich_only:
        enrich_existing(cli_args)
    else:
        run_benchmark(cli_args)
