#!/usr/bin/env bash
set -euo pipefail

# Portable CPU-only verification for symbolic-vs-continuous-agent-memory:
# Symbolic (.b4i) vs Continuous KV/NVMe Memory.
# Runs zero GPU kernels — strictly CPU unit proofs and `b4 review-pack` .b4i indexing.
#
# Modes (strictly separated):
#   1. Timing-only mode (default, when --runs-dir is omitted):
#      Writes `$OUT_DIR/b4_review_pack_cpu_bench.timing.json` with
#      `"schema_version": "2-timing-only"` plus `$OUT_DIR/b4d_core_cargo_test_release.txt`.
#      Refuses `--update-checked-in` so timing-only runs can NEVER clobber the full archive.
#   2. Full archive refresh mode (`--runs-dir <dir> --b4c-footprint-json <file>`):
#      Requires all archived JSON inputs, `.b4i` artifacts, AND the `.b4c` footprint JSON.
#      Writes to `.tmp` siblings, validates every schema-v2, domain-feasibility, &
#      `figures/render.py` (`memory()`) field via `python3 -BO repro/verify_p4_archive.py`,
#      and performs a rollback-safe joint replacement of both files ONLY after validation
#      passes (preserving existing destination files untouched on any failure).
#
# Configuration via flags or environment variables:
#   --b4-repo            / B4_REPO                Path to owensbla/b4 checkout (required)
#   --b4-bin             / B4_BIN                 Path to compiled `b4` CLI binary
#   --hull-repo          / HULL_REPO              Optional path to hull checkout for second review-pack benchmark
#   --runs-dir           / B4_RUNS_DIR            Path to archived benchmark JSON runs (for full refresh)
#   --b4c-footprint-json / B4_B4C_FOOTPRINT_JSON  JSON containing archived_b4c_hybrid_qsa_footprint_delta_pct & archived_b4i_zero_invented_symbols
#   --out-dir                                     Directory for fresh outputs (default: ./repro/latest_run)
#   --update-checked-in                           Atomically replace checked-in repro/ files (requires --runs-dir and --b4c-footprint-json)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
B4_REPO="${B4_REPO:-}"
B4_BIN="${B4_BIN:-}"
HULL_REPO="${HULL_REPO:-}"
B4_RUNS_DIR="${B4_RUNS_DIR:-}"
B4C_FOOTPRINT_JSON="${B4_B4C_FOOTPRINT_JSON:-}"
OUT_DIR="$SCRIPT_DIR/latest_run"
UPDATE_CHECKED_IN=0

require_arg() {
  if [[ "$2" -lt 2 || -z "${3:-}" ]]; then
    echo "Error: $1 requires a non-empty value." >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --b4-repo) require_arg "$1" $# "${2:-}"; B4_REPO="$2"; shift 2 ;;
    --b4-bin) require_arg "$1" $# "${2:-}"; B4_BIN="$2"; shift 2 ;;
    --hull-repo) require_arg "$1" $# "${2:-}"; HULL_REPO="$2"; shift 2 ;;
    --runs-dir) require_arg "$1" $# "${2:-}"; B4_RUNS_DIR="$2"; shift 2 ;;
    --b4c-footprint-json) require_arg "$1" $# "${2:-}"; B4C_FOOTPRINT_JSON="$2"; shift 2 ;;
    --out-dir) require_arg "$1" $# "${2:-}"; OUT_DIR="$2"; shift 2 ;;
    --update-checked-in) UPDATE_CHECKED_IN=1; shift ;;
    -h|--help)
      echo "Usage: $0 --b4-repo <path> [--b4-bin <bin>] [--hull-repo <path>] [--runs-dir <dir> --b4c-footprint-json <file>] [--out-dir <dir>] [--update-checked-in]"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$B4_REPO" ]]; then
  echo "Error: set --b4-repo or B4_REPO to the local owensbla/b4 checkout path." >&2
  exit 2
fi

if [[ ! -d "$B4_REPO/engine" ]]; then
  echo "Error: expected engine directory at $B4_REPO/engine." >&2
  exit 2
fi

FULL_REFRESH=0
if [[ -n "$B4_RUNS_DIR" || -n "$B4C_FOOTPRINT_JSON" || "$UPDATE_CHECKED_IN" -eq 1 ]]; then
  if [[ -z "$B4_RUNS_DIR" || -z "$B4C_FOOTPRINT_JSON" ]]; then
    echo "Error: full refresh / --update-checked-in requires BOTH --runs-dir <dir> and --b4c-footprint-json <file> (fail-closed)." >&2
    exit 2
  fi
  if [[ ! -d "$B4_RUNS_DIR" ]]; then
    echo "Error: --runs-dir does not exist: $B4_RUNS_DIR" >&2
    exit 2
  fi
  if [[ ! -f "$B4C_FOOTPRINT_JSON" ]]; then
    echo "Error: --b4c-footprint-json does not exist: $B4C_FOOTPRINT_JSON" >&2
    exit 2
  fi
  FULL_REFRESH=1
fi

SCRIPT_DIR_CANON="$(python3 -BO -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$SCRIPT_DIR")"
OUT_DIR_CANON="$(python3 -BO -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$OUT_DIR")"

if [[ "$UPDATE_CHECKED_IN" -eq 1 ]]; then
  OUT_DIR="$SCRIPT_DIR_CANON"
else
  if [[ "$OUT_DIR_CANON" == "$SCRIPT_DIR_CANON" ]]; then
    echo "Error: --out-dir resolves to checked-in archive directory ($SCRIPT_DIR_CANON). Pass --update-checked-in (with --runs-dir and --b4c-footprint-json) to update checked-in evidence, or choose a separate output directory." >&2
    exit 2
  fi
  mkdir -p "$OUT_DIR"
fi

B4_ENGINE="$B4_REPO/engine"
if [[ -z "$B4_BIN" ]]; then
  if [[ -x "$B4_ENGINE/target/release/b4" ]]; then
    B4_BIN="$B4_ENGINE/target/release/b4"
  else
    B4_BIN="b4"
  fi
fi

TEST_LOG="$OUT_DIR/b4d_core_cargo_test_release.txt"
if [[ "$FULL_REFRESH" -eq 1 ]]; then
  BENCH_JSON="$OUT_DIR/b4_review_pack_cpu_bench.json"
else
  BENCH_JSON="$OUT_DIR/b4_review_pack_cpu_bench.timing.json"
fi

TEST_LOG_TMP="$OUT_DIR/.b4d_core_cargo_test_release.txt.tmp.$$"
BENCH_JSON_TMP="$OUT_DIR/.$(basename "$BENCH_JSON").tmp.$$"
TEST_LOG_BAK="$OUT_DIR/.b4d_core_cargo_test_release.txt.bak.$$"
BENCH_JSON_BAK="$OUT_DIR/.$(basename "$BENCH_JSON").bak.$$"

COMMIT_IN_PROGRESS=0
COMMIT_HAD_LOG=0
COMMIT_HAD_JSON=0

rollback_pair() {
  local rc=0
  if [[ "$COMMIT_HAD_LOG" -eq 1 ]]; then
    if [[ -f "$TEST_LOG_BAK" ]]; then
      if ! mv -f "$TEST_LOG_BAK" "$TEST_LOG"; then
        echo "Error: failed to restore $TEST_LOG; preserving backup $TEST_LOG_BAK" >&2
        rc=1
      fi
    else
      echo "Error: missing backup $TEST_LOG_BAK during rollback" >&2
      rc=1
    fi
  else
    rm -f "$TEST_LOG" || rc=1
  fi

  if [[ "$COMMIT_HAD_JSON" -eq 1 ]]; then
    if [[ -f "$BENCH_JSON_BAK" ]]; then
      if ! mv -f "$BENCH_JSON_BAK" "$BENCH_JSON"; then
        echo "Error: failed to restore $BENCH_JSON; preserving backup $BENCH_JSON_BAK" >&2
        rc=1
      fi
    else
      echo "Error: missing backup $BENCH_JSON_BAK during rollback" >&2
      rc=1
    fi
  else
    rm -f "$BENCH_JSON" || rc=1
  fi

  if [[ "$rc" -eq 0 ]]; then
    COMMIT_IN_PROGRESS=0
  fi
  return "$rc"
}

cleanup_tmp() {
  if [[ "$COMMIT_IN_PROGRESS" -eq 1 ]]; then
    rollback_pair || true
  fi
  rm -f "$TEST_LOG_TMP" "$BENCH_JSON_TMP"
}

handle_signal() {
  local sig="$1"
  if [[ "$COMMIT_IN_PROGRESS" -eq 1 ]]; then
    rollback_pair || true
  fi
  rm -f "$TEST_LOG_TMP" "$BENCH_JSON_TMP"
  trap - "$sig" EXIT
  case "$sig" in
    HUP)  exit 129 ;;
    INT)  exit 130 ;;
    TERM) exit 143 ;;
    *)    exit 1 ;;
  esac
}

trap cleanup_tmp EXIT
trap 'handle_signal HUP' HUP
trap 'handle_signal INT' INT
trap 'handle_signal TERM' TERM

# Pre-validate required archive inputs BEFORE running cargo or touching outputs
if [[ "$FULL_REFRESH" -eq 1 ]]; then
  echo "[0/4] Pre-validating full-refresh archive inputs (fail-closed)..."
  B4_RUNS_DIR="$B4_RUNS_DIR" B4C_FOOTPRINT_JSON="$B4C_FOOTPRINT_JSON" python3 -BO - <<'PY'
import json
import math
import os
from pathlib import Path

runs_dir = Path(os.environ["B4_RUNS_DIR"])
b4i_subdir = os.environ.get("B4_REPO_INDEX_SUBDIR", "repo_index")
b4i_dir = runs_dir / b4i_subdir
required = [
    b4i_dir / "b4.b4i",
    b4i_dir / "hull.b4i",
    runs_dir / os.environ.get("B4_COMPACTION_JSON", "compaction_oracle_results.json"),
    runs_dir / os.environ.get("B4_TRACK1A_JSON", "track1a_cartridge_recall.json"),
    runs_dir / os.environ.get("B4_MULTITURN_JSON", "multiturn_bench/results.json"),
    runs_dir / os.environ.get("B4_MONOREPO_CAPPED_JSON", "monorepo_eval/results.json"),
    runs_dir / os.environ.get("B4_MONOREPO_UNCAPPED_JSON", "monorepo_eval_clean/results.json"),
]
missing = [str(p) for p in required if not p.exists()]
if missing:
    raise SystemExit(f"Error: missing required archived inputs (fail-closed): {', '.join(missing)}")

fp_path = Path(os.environ["B4C_FOOTPRINT_JSON"])
fp_data = json.loads(fp_path.read_text(encoding="utf-8"))
delta = fp_data.get("archived_b4c_hybrid_qsa_footprint_delta_pct")
zero_sym = fp_data.get("archived_b4i_zero_invented_symbols")
if not (isinstance(delta, (int, float)) and not isinstance(delta, bool) and math.isfinite(delta) and -100.0 < delta < 0.0):
    raise SystemExit(
        f"Error: --b4c-footprint-json must provide finite archived_b4c_hybrid_qsa_footprint_delta_pct in (-100, 0), got {delta!r}"
    )
if zero_sym is not True:
    raise SystemExit(
        f"Error: --b4c-footprint-json must provide archived_b4i_zero_invented_symbols=true, got {zero_sym!r}"
    )
PY
fi

echo "[1/4] Running release-mode b4d-core CPU tests (.b4i, DeltaS+AM, DC-Box NVMe, .b4c)..."
(cd "$B4_ENGINE" && cargo test --release -p b4d-core -- --nocapture) \
  > "$TEST_LOG_TMP" 2>&1

echo "[2/4] Running live CPU b4 review-pack (.b4i) benchmark..."
B4_REPO="$B4_REPO" B4_BIN="$B4_BIN" HULL_REPO="$HULL_REPO" \
  B4_RUNS_DIR="$B4_RUNS_DIR" B4C_FOOTPRINT_JSON="$B4C_FOOTPRINT_JSON" \
  FULL_REFRESH="$FULL_REFRESH" BENCH_JSON_TMP="$BENCH_JSON_TMP" \
  python3 -BO - <<'PY'
import json
import math
import os
import subprocess
import time
from pathlib import Path

EXTS = {".rs", ".metal", ".zig", ".wgsl", ".hull", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".py"}
SKIP = {".git", "target", "node_modules", "zig-out", ".zig-cache", "dist", "build", "__pycache__", ".venv", "venv", ".next", "runs", "data", "models"}


def repo_stats(root: str) -> tuple[int, int]:
    n_files, n_bytes = 0, 0
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in SKIP]
        for fn in fns:
            if os.path.splitext(fn)[1] in EXTS:
                full = os.path.join(dp, fn)
                st = os.stat(full)
                n_bytes += st.st_size
                n_files += 1
    if n_files <= 0 or n_bytes <= 0:
        raise ValueError(f"Repository source walk produced empty stats for {root}: files={n_files}, bytes={n_bytes}")
    return n_files, n_bytes


def git_rev(root: str, rev: str) -> str:
    p = subprocess.run(["git", "-C", root, "rev-parse", rev], capture_output=True, text=True, check=True)
    sha = p.stdout.strip()
    if not sha:
        raise ValueError(f"Empty git rev-parse output for {root} {rev}")
    return sha


b4_repo = os.environ["B4_REPO"]
b4_bin = os.environ["B4_BIN"]
hull_repo = os.environ.get("HULL_REPO", "")
runs_dir_env = os.environ.get("B4_RUNS_DIR", "")
b4c_fp_env = os.environ.get("B4C_FOOTPRINT_JSON", "")
full_refresh = os.environ.get("FULL_REFRESH") == "1"
out_tmp_path = Path(os.environ["BENCH_JSON_TMP"])

targets = [("b4", b4_repo, "HEAD~5...HEAD")]
if hull_repo:
    targets.append(("hull", hull_repo, "HEAD~5...HEAD"))

if full_refresh:
    out = {
        "schema_version": 2,
        "live_review_pack_cpu": {},
        "archived_b4i_artifacts": {},
        "raw_json_checks": {},
    }
else:
    out = {
        "schema_version": "2-timing-only",
        "live_review_pack_cpu": {},
        "note": "Timing-only live CPU review-pack run (no archived runs_dir or b4c footprint inputs supplied; checked-in schema_version 2 archive untouched).",
    }

for name, root, rng in targets:
    times = []
    last_stdout = ""
    for _ in range(3):
        t0 = time.perf_counter()
        p = subprocess.run(
            [b4_bin, "review-pack", rng, "--dir", root],
            capture_output=True, text=True, check=True,
        )
        times.append((time.perf_counter() - t0) * 1000.0)
        if not p.stdout.strip():
            raise ValueError(f"b4 review-pack returned empty stdout for {name} ({rng})")
        last_stdout = p.stdout
    sym_lines = [line for line in last_stdout.splitlines() if line.startswith("- `")]
    nf, nb = repo_stats(root)
    out["live_review_pack_cpu"][name] = {
        "range": rng,
        "base_commit": git_rev(root, "HEAD~5"),
        "head_commit": git_rev(root, "HEAD"),
        "runs_ms": [round(x, 2) for x in times],
        "median_ms": round(sorted(times)[1], 2),
        "packet_chars": len(last_stdout),
        "changed_symbol_lines": len(sym_lines),
        "repo_source_files": nf,
        "repo_raw_source_bytes": nb,
    }

if full_refresh:
    runs_dir = Path(runs_dir_env)
    b4i_subdir = os.environ.get("B4_REPO_INDEX_SUBDIR", "repo_index")
    b4i_dir = runs_dir / b4i_subdir
    for name, fname, raw_key in [("b4_lab_engine", "b4.b4i", None), ("hull", "hull.b4i", "hull")]:
        fp = b4i_dir / fname
        if not fp.exists():
            raise ValueError(f"Missing required archived index artifact: {fp}")
        sz = fp.stat().st_size
        if sz <= 0:
            raise ValueError(f"Archived index artifact is empty: {fp}")
        entry = {
            "path": f"<runs>/{b4i_subdir}/{fname}",
            "bytes": sz,
            "kib": round(sz / 1024.0, 2),
            "mib": round(sz / (1024.0 * 1024.0), 3),
        }
        if raw_key and raw_key in out["live_review_pack_cpu"]:
            raw_b = out["live_review_pack_cpu"][raw_key]["repo_raw_source_bytes"]
            entry["raw_source_bytes"] = raw_b
            entry["compression_ratio_vs_raw_source"] = round(raw_b / sz, 2)
        out["archived_b4i_artifacts"][name] = entry

    required_files = {
        "compaction": runs_dir / os.environ.get("B4_COMPACTION_JSON", "compaction_oracle_results.json"),
        "track1a": runs_dir / os.environ.get("B4_TRACK1A_JSON", "track1a_cartridge_recall.json"),
        "multiturn": runs_dir / os.environ.get("B4_MULTITURN_JSON", "multiturn_bench/results.json"),
        "mono_capped": runs_dir / os.environ.get("B4_MONOREPO_CAPPED_JSON", "monorepo_eval/results.json"),
        "mono_uncapped": runs_dir / os.environ.get("B4_MONOREPO_UNCAPPED_JSON", "monorepo_eval_clean/results.json"),
    }
    comp = json.loads(required_files["compaction"].read_text(encoding="utf-8"))
    p3 = comp["prototypes"]["p3_deltas_deltakv_8x"]
    t1a = json.loads(required_files["track1a"].read_text(encoding="utf-8"))
    mt20 = json.loads(required_files["multiturn"].read_text(encoding="utf-8"))
    mc = json.loads(required_files["mono_capped"].read_text(encoding="utf-8"))
    mu = json.loads(required_files["mono_uncapped"].read_text(encoding="utf-8"))
    fp_data = json.loads(Path(b4c_fp_env).read_text(encoding="utf-8"))

    b4c_delta = fp_data["archived_b4c_hybrid_qsa_footprint_delta_pct"]
    zero_sym = fp_data["archived_b4i_zero_invented_symbols"]
    if not (isinstance(b4c_delta, (int, float)) and not isinstance(b4c_delta, bool) and math.isfinite(b4c_delta)):
        raise ValueError(f"Invalid archived_b4c_hybrid_qsa_footprint_delta_pct: {b4c_delta!r}")
    if zero_sym is not True:
        raise ValueError(f"Invalid archived_b4i_zero_invented_symbols: {zero_sym!r}")

    blind_exp20 = mt20["arm1_stock_blind"]["summary"]["mean_explore_calls"]
    b4i_exp20 = mt20["arm2_stock_plus_b4i_card"]["summary"]["mean_explore_calls"]
    blind_exp16 = mc["suiteB_multiturn"]["fast_blind"]["mean_explore_calls"]
    b4i_exp16 = mc["suiteB_multiturn"]["fast_plus_b4i"]["mean_explore_calls"]

    out["raw_json_checks"] = {
        "archived_compaction_8x_deltas_unweighted_vs_am_ratio": round(
            p3["deltas_gdn_unweighted_l2_err"] / p3["deltas_am_mass_reweighted_l2_err"], 1
        ),
        "archived_compaction_8x_recency_vs_am_ratio": round(
            p3["recency_l2_err"] / p3["deltas_am_mass_reweighted_l2_err"], 1
        ),
        "archived_track1a_b4g_exact_recall": (
            f"{t1a['track1a_repo_cartridge']['arm2_gradient_refined']['exact_file']}/"
            f"{t1a['track1a_repo_cartridge']['arm2_gradient_refined']['total']}"
        ),
        "archived_b4i_exact_recall": t1a["phase12_repo_index_b4i"]["track1a_30_query_recall"],
        "archived_b4i_zero_invented_symbols": zero_sym,
        "archived_multiturn_20": {
            "blind_solve_rate": mt20["arm1_stock_blind"]["summary"]["solve_rate"],
            "b4i_solve_rate": mt20["arm2_stock_plus_b4i_card"]["summary"]["solve_rate"],
            "b4i_turn1_solved": mt20["arm2_stock_plus_b4i_card"]["summary"]["turn1_solved"],
            "explore_calls_delta_pct": round(100.0 * (b4i_exp20 - blind_exp20) / blind_exp20, 1),
        },
        "archived_multiturn_16_capped": {
            "fast_blind": mc["suiteB_multiturn"]["fast_blind"]["solve_rate"],
            "fast_b4i": mc["suiteB_multiturn"]["fast_plus_b4i"]["solve_rate"],
            "deep_blind": mc["suiteB_multiturn"]["deep_blind"]["solve_rate"],
            "deep_b4i": mc["suiteB_multiturn"]["deep_plus_b4i"]["solve_rate"],
            "fast_explore_calls_delta_pct": round(100.0 * (b4i_exp16 - blind_exp16) / blind_exp16, 1),
        },
        "archived_multiturn_16_uncapped": {
            "fast_blind_solve_rate": mu["suiteB_uncapped_fast"]["blind"]["solve_rate"],
            "fast_b4i_solve_rate": mu["suiteB_uncapped_fast"]["plus_b4i"]["solve_rate"],
            "fast_blind_wall_s": mu["suiteB_uncapped_fast"]["blind"]["total_wall_sec"],
            "fast_b4i_wall_s": mu["suiteB_uncapped_fast"]["plus_b4i"]["total_wall_sec"],
            "fast_blind_tokens": mu["suiteB_uncapped_fast"]["blind"]["total_tokens_all"],
            "fast_b4i_tokens": mu["suiteB_uncapped_fast"]["plus_b4i"]["total_tokens_all"],
            "deep_blind_solve_rate": mu["suiteB_uncapped_deep"]["blind"]["solve_rate"],
            "deep_b4i_solve_rate": mu["suiteB_uncapped_deep"]["plus_b4i"]["solve_rate"],
            "deep_blind_tokens": mu["suiteB_uncapped_deep"]["blind"]["total_tokens_all"],
            "deep_b4i_tokens": mu["suiteB_uncapped_deep"]["plus_b4i"]["total_tokens_all"],
        },
        "archived_b4c_hybrid_qsa_footprint_delta_pct": float(b4c_delta),
    }

out_tmp_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PY

echo "[3/4] Validating staged outputs before rollback-safe joint commit..."
if [[ "$FULL_REFRESH" -eq 1 ]]; then
  python3 -BO "$SCRIPT_DIR/verify_p4_archive.py" \
    --bench-json "$BENCH_JSON_TMP" \
    --cargo-log "$TEST_LOG_TMP" \
    --contract-only \
    --check-figure \
    --skip-negative-controls
else
  SCRIPT_DIR="$SCRIPT_DIR" TEST_LOG_TMP="$TEST_LOG_TMP" BENCH_JSON_TMP="$BENCH_JSON_TMP" python3 -BO - <<'PY'
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["SCRIPT_DIR"])
import verify_p4_archive

log_text = Path(os.environ["TEST_LOG_TMP"]).read_text(encoding="utf-8")
verify_p4_archive.validate_cargo_log(log_text, require_exact_archive_values=False)

data = json.loads(Path(os.environ["BENCH_JSON_TMP"]).read_text(encoding="utf-8"))
if data.get("schema_version") != "2-timing-only":
    raise ValueError(f"Expected schema_version='2-timing-only', got {data.get('schema_version')!r}")
if "b4" not in data.get("live_review_pack_cpu", {}):
    raise ValueError("Timing-only output missing live_review_pack_cpu.b4")
PY
fi

commit_pair_rollback_safe() {
  COMMIT_HAD_LOG=0
  COMMIT_HAD_JSON=0
  COMMIT_IN_PROGRESS=0
  rm -f "$TEST_LOG_BAK" "$BENCH_JSON_BAK"
  if [[ -f "$TEST_LOG" ]]; then
    cp -p "$TEST_LOG" "$TEST_LOG_BAK"
    COMMIT_HAD_LOG=1
  fi
  if [[ -f "$BENCH_JSON" ]]; then
    cp -p "$BENCH_JSON" "$BENCH_JSON_BAK"
    COMMIT_HAD_JSON=1
  fi

  COMMIT_IN_PROGRESS=1
  if ! mv "$TEST_LOG_TMP" "$TEST_LOG"; then
    rollback_pair || true
    echo "Error: failed to move cargo test log into $TEST_LOG; rolled back both outputs." >&2
    return 1
  fi
  if ! mv "$BENCH_JSON_TMP" "$BENCH_JSON"; then
    rollback_pair || true
    echo "Error: failed to move benchmark JSON into $BENCH_JSON; rolled back both outputs." >&2
    return 1
  fi

  if [[ "$FULL_REFRESH" -eq 1 ]]; then
    if ! python3 -BO "$SCRIPT_DIR/verify_p4_archive.py" \
      --bench-json "$BENCH_JSON" \
      --cargo-log "$TEST_LOG" \
      --contract-only \
      --check-figure \
      --skip-negative-controls >/dev/null; then
      rollback_pair || true
      echo "Error: post-commit validation failed; rolled back both outputs." >&2
      return 1
    fi
  else
    if [[ ! -s "$TEST_LOG" || ! -s "$BENCH_JSON" ]]; then
      rollback_pair || true
      echo "Error: post-commit timing output missing or empty; rolled back both outputs." >&2
      return 1
    fi
  fi

  COMMIT_IN_PROGRESS=0
  rm -f "$TEST_LOG_BAK" "$BENCH_JSON_BAK"
  return 0
}

commit_pair_rollback_safe
echo "[4/4] Done. Committed validated output pair to $OUT_DIR"
