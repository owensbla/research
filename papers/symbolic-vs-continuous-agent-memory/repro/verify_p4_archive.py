#!/usr/bin/env python3
"""Fail-closed CPU-only verifier for symbolic-vs-continuous-agent-memory archives.

Requires zero external checkouts and zero GPU execution. Uses explicit ValueError
checks everywhere (never Python `assert`, so `python3 -BO` executes every gate).

Usage:
  # Verify checked-in repro/b4_review_pack_cpu_bench.json + cargo release log + negative controls
  # (default: exact reference verification against every published operand):
  python3 -BO repro/verify_p4_archive.py

  # Validate fresh candidate files during a full refresh (candidate schema, domain feasibility,
  # and figures/render.py::memory() contract without pinning historical timings/operands):
  python3 -BO repro/verify_p4_archive.py \
      --bench-json /path/to/candidate.json \
      --cargo-log /path/to/candidate.txt \
      --contract-only --check-figure
"""

import argparse
import copy
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPRO_DIR = Path(__file__).resolve().parent
PAPER_DIR = REPRO_DIR.parent
DEFAULT_BENCH_JSON = REPRO_DIR / "b4_review_pack_cpu_bench.json"
DEFAULT_CARGO_LOG = REPRO_DIR / "b4d_core_cargo_test_release.txt"
DEFAULT_PAPER_MD = PAPER_DIR / "paper.md"
DEFAULT_RENDER_PY = PAPER_DIR.parent.parent / "figures" / "render.py"


def _require(condition: bool, msg: str) -> None:
    if not condition:
        raise ValueError(msg)


def _require_finite_number(val, name: str) -> float:
    _require(
        isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val),
        f"Expected finite number for {name}, got {val!r}",
    )
    return float(val)


def _require_positive_number(val, name: str) -> float:
    num = _require_finite_number(val, name)
    _require(num > 0.0, f"Expected strictly positive number for {name}, got {val!r}")
    return num


def _require_int(val, name: str) -> int:
    _require(isinstance(val, int) and not isinstance(val, bool), f"Expected integer for {name}, got {val!r}")
    return int(val)


def _require_positive_int(val, name: str) -> int:
    num = _require_int(val, name)
    _require(num > 0, f"Expected strictly positive integer for {name}, got {val!r}")
    return num


def _require_nonneg_int(val, name: str) -> int:
    num = _require_int(val, name)
    _require(num >= 0, f"Expected non-negative integer for {name}, got {val!r}")
    return num


def _require_rate_on_grid(val, n_tasks: int, name: str) -> float:
    num = _require_finite_number(val, name)
    _require(0.0 <= num <= 1.0, f"Solve rate {name} out of [0.0, 1.0]: {val!r}")
    k = round(num * n_tasks)
    _require(
        0 <= k <= n_tasks and abs(num - (k / n_tasks)) <= 1e-6,
        f"Solve rate {name}={val!r} does not lie on exact k/{n_tasks} task grid",
    )
    return num


def validate_cargo_log(log_text: str, *, require_exact_archive_values: bool = True) -> dict:
    """Validate release-mode b4d-core cargo test output and extract key metrics."""
    _require(isinstance(log_text, str) and bool(log_text.strip()), "Cargo test log is empty")

    m_run = re.search(r"^running (\d+) tests$", log_text, re.MULTILINE)
    _require(m_run is not None, "Missing 'running N tests' line in cargo test log")
    n_running = int(m_run.group(1))
    _require(n_running > 0, f"Expected positive running test count, got {n_running}")

    test_ok_names = re.findall(r"^test (\S+) \.\.\. ok$", log_text, re.MULTILINE)
    _require(len(test_ok_names) == n_running, f"Passing test count {len(test_ok_names)} != running {n_running}")
    _require(len(set(test_ok_names)) == len(test_ok_names), "Duplicate passing test names in cargo test log")

    m_res = re.search(
        r"^test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out;",
        log_text,
        re.MULTILINE,
    )
    _require(m_res is not None, "Missing primary 'test result: ok.' line in cargo test log")
    n_passed, n_failed, n_ignored = int(m_res.group(1)), int(m_res.group(2)), int(m_res.group(3))
    _require(n_failed == 0 and n_ignored == 0, f"Expected 0 failed and 0 ignored tests, got failed={n_failed}, ignored={n_ignored}")
    _require(n_passed == n_running, f"Summary passed ({n_passed}) != running ({n_running})")

    if require_exact_archive_values:
        _require(n_passed == 40, f"Expected 40 passing tests in checked-in log, got {n_passed}")

    repo_lines = [line for line in log_text.splitlines() if "[repo_index]" in line]
    _require(len(repo_lines) == 1, f"Expected exactly 1 [repo_index] line, found {len(repo_lines)}")
    m_repo = re.search(
        r"files=(\d+)\s+syms=(\d+)\s+calls=(\d+)\s+build=([\d.]+)ms\s+load=([\d.]+)ms\s+query=([\d.]+)ms\s+update_1file=([\d.]+)ms",
        repo_lines[0],
    )
    _require(m_repo is not None, f"Malformed [repo_index] line: {repo_lines[0]}")
    for idx, label in ((1, "files"), (2, "syms"), (3, "calls")):
        _require(int(m_repo.group(idx)) > 0, f"[repo_index] {label} must be > 0")
    for idx, label in ((4, "build"), (5, "load"), (6, "query"), (7, "update_1file")):
        _require_positive_number(float(m_repo.group(idx)), f"[repo_index].{label}_ms")

    nvme_lines = [line for line in log_text.splitlines() if "[NVMe L4 64K]" in line]
    _require(len(nvme_lines) == 1, f"Expected exactly 1 [NVMe L4 64K] line, found {len(nvme_lines)}")
    m_nvme = re.search(
        r"write=([\d.]+)ms\s*\|\s*cold_open=([\d.]+)ms\s*\|\s*DC-Box\+top8_pread=([\d.]+)ms\s*\|\s*UB_violations=(\d+)\s*\|\s*needle_rank=(\d+)",
        nvme_lines[0],
    )
    _require(m_nvme is not None, f"Malformed [NVMe L4 64K] line: {nvme_lines[0]}")

    nvme_metrics = {
        "write_ms": _require_positive_number(float(m_nvme.group(1)), "nvme_l4.write_ms"),
        "cold_open_ms": _require_positive_number(float(m_nvme.group(2)), "nvme_l4.cold_open_ms"),
        "dcbox_top8_pread_ms": _require_positive_number(float(m_nvme.group(3)), "nvme_l4.dcbox_top8_pread_ms"),
        "ub_violations": int(m_nvme.group(4)),
        "needle_rank": int(m_nvme.group(5)),
    }
    _require(nvme_metrics["ub_violations"] == 0, f"Expected UB_violations=0, got {nvme_metrics['ub_violations']}")
    _require(nvme_metrics["needle_rank"] == 1, f"Expected needle_rank=1, got {nvme_metrics['needle_rank']}")

    if require_exact_archive_values:
        _require(int(m_repo.group(1)) == 11 and int(m_repo.group(2)) == 463 and int(m_repo.group(3)) == 1366, "Unexpected [repo_index] counts")
        _require(float(m_repo.group(4)) == 5.18 and float(m_repo.group(5)) == 1.45, "Unexpected [repo_index] build/load ms")
        _require(float(m_repo.group(6)) == 0.038 and float(m_repo.group(7)) == 1.443, "Unexpected [repo_index] query/update ms")
        _require(nvme_metrics["write_ms"] == 110.8, f"Expected write=110.8ms, got {nvme_metrics['write_ms']}")
        _require(nvme_metrics["cold_open_ms"] == 0.98, f"Expected cold_open=0.98ms, got {nvme_metrics['cold_open_ms']}")
        _require(nvme_metrics["dcbox_top8_pread_ms"] == 1.24, f"Expected DC-Box+top8_pread=1.24ms, got {nvme_metrics['dcbox_top8_pread_ms']}")

    return {"tests_passed": n_passed, "nvme_l4": nvme_metrics}


def validate_bench_payload(bench: dict, log_text: str, *, require_exact_archive_values: bool = True) -> None:
    """Validate schema v2 bench JSON and cargo log against all symbolic-vs-continuous-agent-memory & figures/render.py invariants."""
    _require(isinstance(bench, dict), "Benchmark JSON root must be a dict")
    _require(bench.get("schema_version") == 2, f"Expected schema_version == 2, got {bench.get('schema_version')!r}")

    live = bench.get("live_review_pack_cpu")
    _require(isinstance(live, dict) and "b4" in live, "live_review_pack_cpu must contain 'b4'")
    for repo_name, entry in live.items():
        _require(isinstance(entry, dict), f"live_review_pack_cpu[{repo_name}] must be a dict")
        runs_ms = entry.get("runs_ms")
        _require(isinstance(runs_ms, list) and len(runs_ms) == 3, f"{repo_name} runs_ms must have 3 timings")
        parsed_runs = [_require_positive_number(x, f"{repo_name}.runs_ms[{i}]") for i, x in enumerate(runs_ms)]
        med = _require_positive_number(entry.get("median_ms"), f"{repo_name}.median_ms")
        _require(med == round(sorted(parsed_runs)[1], 2), f"{repo_name} median_ms mismatch")
        _require_positive_int(entry.get("packet_chars"), f"{repo_name}.packet_chars")
        _require_positive_int(entry.get("repo_source_files"), f"{repo_name}.repo_source_files")
        _require_positive_int(entry.get("repo_raw_source_bytes"), f"{repo_name}.repo_raw_source_bytes")
        if "changed_symbol_lines" in entry:
            _require_nonneg_int(entry.get("changed_symbol_lines"), f"{repo_name}.changed_symbol_lines")

    artifacts = bench.get("archived_b4i_artifacts")
    _require(isinstance(artifacts, dict) and len(artifacts) > 0, "archived_b4i_artifacts must be a non-empty dict")
    for art_name, art in artifacts.items():
        _require(isinstance(art, dict), f"archived_b4i_artifacts[{art_name}] must be a dict")
        _require_positive_int(art.get("bytes"), f"archived_b4i_artifacts[{art_name}].bytes")
        _require_positive_number(art.get("kib"), f"archived_b4i_artifacts[{art_name}].kib")
        _require_positive_number(art.get("mib"), f"archived_b4i_artifacts[{art_name}].mib")
        if "raw_source_bytes" in art:
            _require_positive_int(art.get("raw_source_bytes"), f"archived_b4i_artifacts[{art_name}].raw_source_bytes")
        if "compression_ratio_vs_raw_source" in art:
            _require_positive_number(
                art.get("compression_ratio_vs_raw_source"),
                f"archived_b4i_artifacts[{art_name}].compression_ratio_vs_raw_source",
            )

    checks = bench.get("raw_json_checks")
    _require(isinstance(checks, dict) and len(checks) > 0, "raw_json_checks must be a non-empty dict")

    # Mandatory keys required by figures/render.py memory() and paper.md tables
    required_check_keys = {
        "archived_compaction_8x_deltas_unweighted_vs_am_ratio",
        "archived_compaction_8x_recency_vs_am_ratio",
        "archived_track1a_b4g_exact_recall",
        "archived_b4i_exact_recall",
        "archived_b4i_zero_invented_symbols",
        "archived_multiturn_20",
        "archived_multiturn_16_capped",
        "archived_multiturn_16_uncapped",
        "archived_b4c_hybrid_qsa_footprint_delta_pct",
    }
    missing = sorted(required_check_keys - set(checks.keys()))
    _require(not missing, f"Missing required raw_json_checks keys: {missing}")

    ratio_deltas = _require_positive_number(
        checks["archived_compaction_8x_deltas_unweighted_vs_am_ratio"],
        "archived_compaction_8x_deltas_unweighted_vs_am_ratio",
    )
    ratio_rec = _require_positive_number(
        checks["archived_compaction_8x_recency_vs_am_ratio"],
        "archived_compaction_8x_recency_vs_am_ratio",
    )

    b4c_delta = _require_finite_number(
        checks["archived_b4c_hybrid_qsa_footprint_delta_pct"],
        "archived_b4c_hybrid_qsa_footprint_delta_pct",
    )
    _require(-100.0 < b4c_delta <= 0.0, f"archived_b4c_hybrid_qsa_footprint_delta_pct out of (-100, 0]: {b4c_delta}")
    zero_sym = checks["archived_b4i_zero_invented_symbols"]
    _require(
        isinstance(zero_sym, bool) and zero_sym is True,
        f"archived_b4i_zero_invented_symbols must be boolean True, got {zero_sym!r}",
    )

    t1a_str = checks["archived_track1a_b4g_exact_recall"]
    _require(isinstance(t1a_str, str) and re.fullmatch(r"\d+/\d+", t1a_str) is not None, f"Invalid track1a recall: {t1a_str!r}")
    hits, total = map(int, t1a_str.split("/"))

    b4i = checks["archived_b4i_exact_recall"]
    _require(isinstance(b4i, dict), "archived_b4i_exact_recall must be a dict")
    for k in ("top1", "top5", "top12", "total", "mean_query_ms"):
        _require(k in b4i, f"archived_b4i_exact_recall missing key {k}")
    b4i_top1 = _require_nonneg_int(b4i["top1"], "archived_b4i_exact_recall.top1")
    b4i_top5 = _require_nonneg_int(b4i["top5"], "archived_b4i_exact_recall.top5")
    b4i_top12 = _require_nonneg_int(b4i["top12"], "archived_b4i_exact_recall.top12")
    b4i_total = _require_positive_int(b4i["total"], "archived_b4i_exact_recall.total")
    _require(total == b4i_total == 30, f"Expected 30-query denominator in both .b4g and .b4i recall, got {total} / {b4i_total}")
    _require(0 <= hits <= 30, f"b4g recall hits out of [0, 30]: {hits}")
    _require(0 <= b4i_top1 <= b4i_top5 <= b4i_top12 <= 30, f"Invalid recall ordering: {b4i_top1}, {b4i_top5}, {b4i_top12}")
    b4i_query_ms = _require_positive_number(b4i["mean_query_ms"], "archived_b4i_exact_recall.mean_query_ms")

    mt20 = checks["archived_multiturn_20"]
    _require(isinstance(mt20, dict), "archived_multiturn_20 must be a dict")
    mt20_blind = _require_rate_on_grid(mt20.get("blind_solve_rate"), 20, "archived_multiturn_20.blind_solve_rate")
    mt20_b4i = _require_rate_on_grid(mt20.get("b4i_solve_rate"), 20, "archived_multiturn_20.b4i_solve_rate")
    mt20_t1 = _require_nonneg_int(mt20.get("b4i_turn1_solved"), "archived_multiturn_20.b4i_turn1_solved")
    _require(
        mt20_t1 <= round(mt20_b4i * 20),
        f"archived_multiturn_20.b4i_turn1_solved ({mt20_t1}) exceeds total solved ({round(mt20_b4i * 20)})",
    )
    mt20_exp = _require_finite_number(mt20.get("explore_calls_delta_pct"), "archived_multiturn_20.explore_calls_delta_pct")
    _require(mt20_exp > -100.0, f"archived_multiturn_20.explore_calls_delta_pct must be > -100.0, got {mt20_exp}")

    mt16c = checks["archived_multiturn_16_capped"]
    _require(isinstance(mt16c, dict), "archived_multiturn_16_capped must be a dict")
    for k in ("fast_blind", "fast_b4i", "deep_blind", "deep_b4i"):
        _require_rate_on_grid(mt16c.get(k), 16, f"archived_multiturn_16_capped.{k}")
    mt16c_exp = _require_finite_number(
        mt16c.get("fast_explore_calls_delta_pct"), "archived_multiturn_16_capped.fast_explore_calls_delta_pct"
    )
    _require(mt16c_exp > -100.0, f"archived_multiturn_16_capped.fast_explore_calls_delta_pct must be > -100.0, got {mt16c_exp}")

    mt16u = checks["archived_multiturn_16_uncapped"]
    _require(isinstance(mt16u, dict), "archived_multiturn_16_uncapped must be a dict")
    for k in ("fast_blind_solve_rate", "fast_b4i_solve_rate", "deep_blind_solve_rate", "deep_b4i_solve_rate"):
        _require_rate_on_grid(mt16u.get(k), 16, f"archived_multiturn_16_uncapped.{k}")
    for k in ("fast_blind_wall_s", "fast_b4i_wall_s"):
        _require_positive_number(mt16u.get(k), f"archived_multiturn_16_uncapped.{k}")
    for k in ("fast_blind_tokens", "fast_b4i_tokens", "deep_blind_tokens", "deep_b4i_tokens"):
        _require_positive_int(mt16u.get(k), f"archived_multiturn_16_uncapped.{k}")

    if require_exact_archive_values:
        _require(live["b4"]["median_ms"] == 494.37, f"Expected b4 median 494.37, got {live['b4']['median_ms']}")
        _require("hull" in live and live["hull"]["median_ms"] == 256.46, "Expected hull median 256.46")
        hull_art = artifacts.get("hull", {})
        _require(
            round(live["hull"]["repo_raw_source_bytes"] / hull_art.get("bytes", 0), 2) == 9.72,
            "Expected hull compression ratio 9.72",
        )
        _require(ratio_deltas == 66456.5, f"Expected 66456.5 ratio, got {ratio_deltas}")
        _require(ratio_rec == 1777711.6, f"Expected 1777711.6 recency ratio, got {ratio_rec}")
        _require(b4c_delta == -58.5, f"Expected -58.5 QSA delta, got {b4c_delta}")
        _require(hits == 1 and b4i_top1 == 22 and b4i_top5 == 29 and b4i_top12 == 30, "Unexpected recall numbers")
        _require(b4i_query_ms == 0.872, f"Expected 0.872 ms query, got {b4i_query_ms}")
        _require(
            mt20_blind == 0.6 and mt20_b4i == 0.95 and mt20_t1 == 10 and mt20_exp == -73.2,
            "Unexpected multiturn_20 operands",
        )
        _require(
            mt16c["fast_blind"] == 0.5625
            and mt16c["fast_b4i"] == 0.9375
            and mt16c["deep_blind"] == 0.625
            and mt16c["deep_b4i"] == 0.8125
            and mt16c_exp == -63.6,
            "Unexpected multiturn_16_capped operands",
        )
        _require(
            mt16u["fast_blind_solve_rate"] == 1.0
            and mt16u["fast_b4i_solve_rate"] == 1.0
            and mt16u["fast_blind_wall_s"] == 226.9
            and mt16u["fast_b4i_wall_s"] == 93.2
            and mt16u["fast_blind_tokens"] == 311404
            and mt16u["fast_b4i_tokens"] == 127302
            and mt16u["deep_blind_solve_rate"] == 0.6875
            and mt16u["deep_b4i_solve_rate"] == 0.875
            and mt16u["deep_blind_tokens"] == 5601021
            and mt16u["deep_b4i_tokens"] == 7236913,
            "Unexpected multiturn_16_uncapped operands",
        )

    validate_cargo_log(log_text, require_exact_archive_values=require_exact_archive_values)


def check_figure_constructor(bench: dict, log_text: str, paper_md_path: Path, render_py_path: Path) -> None:
    """Exercise figures/render.py memory() directly in memory against candidate files (fail-closed)."""
    if not render_py_path.is_file():
        raise FileNotFoundError(f"Requested figure renderer not found: {render_py_path}")
    if not paper_md_path.is_file():
        raise FileNotFoundError(f"Requested paper.md not found: {paper_md_path}")
    spec = importlib.util.spec_from_file_location("_owensbla_render_check", render_py_path)
    _require(spec is not None and spec.loader is not None, f"Failed to load spec from {render_py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    paper_text = paper_md_path.read_text(encoding="utf-8")
    with TemporaryDirectory() as tmp:
        tmp_repro = Path(tmp)
        (tmp_repro / "b4_review_pack_cpu_bench.json").write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
        (tmp_repro / "b4d_core_cargo_test_release.txt").write_text(log_text, encoding="utf-8")
        labels, values = mod.memory(tmp_repro, paper_text)
        _require(labels is not None and isinstance(values, list) and len(values) >= 6, "memory() returned invalid figure data")


def run_negative_controls(bench: dict, log_text: str, paper_md_path: Path = DEFAULT_PAPER_MD) -> None:
    """Verify in-memory negative controls raise ValueError/FileNotFoundError (fail-closed proof)."""
    # 1. Missing archived_b4c_hybrid_qsa_footprint_delta_pct MUST raise ValueError
    bad_no_footprint = copy.deepcopy(bench)
    del bad_no_footprint["raw_json_checks"]["archived_b4c_hybrid_qsa_footprint_delta_pct"]
    try:
        validate_bench_payload(bad_no_footprint, log_text, require_exact_archive_values=False)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: missing archived_b4c_hybrid_qsa_footprint_delta_pct did not raise ValueError!")

    # 2. Missing archived_b4i_zero_invented_symbols MUST raise ValueError
    bad_no_zero_sym = copy.deepcopy(bench)
    del bad_no_zero_sym["raw_json_checks"]["archived_b4i_zero_invented_symbols"]
    try:
        validate_bench_payload(bad_no_zero_sym, log_text, require_exact_archive_values=False)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: missing archived_b4i_zero_invented_symbols did not raise ValueError!")

    # 3. Empty raw_json_checks MUST raise ValueError
    bad_empty_checks = copy.deepcopy(bench)
    bad_empty_checks["raw_json_checks"] = {}
    try:
        validate_bench_payload(bad_empty_checks, log_text, require_exact_archive_values=False)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: empty raw_json_checks did not raise ValueError!")

    # 4. Failing test in cargo log MUST raise ValueError
    bad_log = log_text.replace("40 passed; 0 failed;", "39 passed; 1 failed;")
    try:
        validate_bench_payload(bench, bad_log, require_exact_archive_values=False)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: cargo log with 1 failed test did not raise ValueError!")

    # 5. Out-of-bounds solve rate (1.5 = 150%) in contract mode MUST raise ValueError
    bad_rate_150 = copy.deepcopy(bench)
    bad_rate_150["raw_json_checks"]["archived_multiturn_16_capped"]["fast_b4i"] = 1.5
    try:
        validate_bench_payload(bad_rate_150, log_text, require_exact_archive_values=False)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: 1.5 (150%) solve rate in contract mode did not raise ValueError!")

    # 6. Negative uncapped fast indexed tokens (-1) in exact & contract modes MUST raise ValueError
    bad_neg_tokens = copy.deepcopy(bench)
    bad_neg_tokens["raw_json_checks"]["archived_multiturn_16_uncapped"]["fast_b4i_tokens"] = -1
    for exact_mode in (True, False):
        try:
            validate_bench_payload(bad_neg_tokens, log_text, require_exact_archive_values=exact_mode)
        except ValueError:
            pass
        else:
            raise RuntimeError(f"NEGATIVE CONTROL FAILED: -1 fast_b4i_tokens (exact={exact_mode}) did not raise ValueError!")

    # 7. Mutated top1 (22 -> 0) in exact reference mode MUST raise ValueError
    bad_top1 = copy.deepcopy(bench)
    bad_top1["raw_json_checks"]["archived_b4i_exact_recall"]["top1"] = 0
    try:
        validate_bench_payload(bad_top1, log_text, require_exact_archive_values=True)
    except ValueError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: top1=0 in exact archive mode did not raise ValueError!")

    # 8. Missing --render-py with --check-figure MUST raise FileNotFoundError
    try:
        check_figure_constructor(bench, log_text, paper_md_path, PAPER_DIR / "nonexistent_render.py")
    except FileNotFoundError:
        pass
    else:
        raise RuntimeError("NEGATIVE CONTROL FAILED: missing render.py did not raise FileNotFoundError!")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fail-closed CPU-only verifier for symbolic-vs-continuous-agent-memory archives.")
    ap.add_argument("--bench-json", default=str(DEFAULT_BENCH_JSON), help="Path to b4_review_pack_cpu_bench.json")
    ap.add_argument("--cargo-log", default=str(DEFAULT_CARGO_LOG), help="Path to b4d_core_cargo_test_release.txt")
    ap.add_argument("--paper-md", default=str(DEFAULT_PAPER_MD), help="Path to paper.md for figure check")
    ap.add_argument("--render-py", default=str(DEFAULT_RENDER_PY), help="Path to figures/render.py for figure check")
    ap.add_argument(
        "--contract-only",
        action="store_true",
        help=(
            "Candidate validation mode: validate schema v2, domain/grid feasibility bounds, and figure contract "
            "without pinning checked-in published historical timings/operands (does NOT certify exact agreement "
            "with published paper numbers)"
        ),
    )
    ap.add_argument(
        "--check-figure",
        action="store_true",
        help="Require figures/render.py memory() constructor check (fails closed if --render-py or --paper-md is missing)",
    )
    ap.add_argument(
        "--skip-negative-controls",
        action="store_true",
        help="Skip built-in in-memory negative control checks",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    bench_path = Path(args.bench_json)
    log_path = Path(args.cargo_log)
    _require(bench_path.exists(), f"Missing benchmark JSON: {bench_path}")
    _require(log_path.exists(), f"Missing cargo test log: {log_path}")

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    log_text = log_path.read_text(encoding="utf-8")

    validate_bench_payload(bench, log_text, require_exact_archive_values=not args.contract_only)

    if args.check_figure:
        render_path = Path(args.render_py)
        paper_path = Path(args.paper_md)
        check_figure_constructor(bench, log_text, paper_path, render_path)

    if not args.skip_negative_controls:
        run_negative_controls(bench, log_text, Path(args.paper_md))

    mode = "candidate contract" if args.contract_only else "exact published reference"
    extra = " + figure memory() check" if args.check_figure else ""
    nc = "" if args.skip_negative_controls else " + 8/8 negative controls"
    print(f"VERIFIED symbolic-vs-continuous-agent-memory ({mode}{extra}{nc}) PASSED.")


if __name__ == "__main__":
    main()
