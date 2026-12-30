#!/usr/bin/env python3
"""Analyze multi-arm causal WSP evaluation results: category breakdown, paired sign tests,
matched 4-site orthogonal comparison, Holm-Bonferroni multiplicity check, and low-effort audit.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def exact_sign_test_two_sided(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def holm_adjust(p_map: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for a family of tests."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = round(running_max, 4)
    return adj


def analyze(eval_path: Path, out_path: Path) -> None:
    if not eval_path.is_file():
        raise FileNotFoundError(f"Required evaluation JSON missing: {eval_path}")
    with open(eval_path) as f:
        d = json.load(f)

    canonical_order = [
        "stock",
        "orth_ctrl_11",
        "orth_b5b6_4",
        "thinkingless_11",
        "helium_no_early_8",
        "helium_safe_7",
        "helium_b5b6_4",
        "danger_only_4",
    ]
    present = set(d["summary"]["high"].keys())
    arms = [a for a in canonical_order if a in present]
    cats = ["reasoning_logic", "code_bug_diagnosis", "math_algorithmic", "concise_canary"]

    print(f"=== Analyzing {eval_path.name} ({len(arms)} arms) ===")
    print("\n=== LOW-EFFORT FAILURE AUDIT (code_02_python_closure) ===")
    low_audit = {}
    for r in d["records"]:
        if r["effort"] == "low" and r["id"] == "code_02_python_closure":
            arm = r["arm"]
            tail = r["content"][-120:]
            low_audit[arm] = {
                "passed": r["passed"],
                "gen_tokens": r["gen_tokens"],
                "think_tokens": r["think_tokens"],
                "content_tail": tail,
            }
            print(f"  {arm:20s} pass={str(r['passed']):5s} gen={r['gen_tokens']:3d} tail={tail!r}")

    print("\n=== CATEGORY BREAKDOWN AT effort=high (mean total tokens) ===")
    by_ca = defaultdict(list)
    for r in d["records"]:
        if r["effort"] == "high":
            by_ca[(r["category"], r["arm"])].append(r["gen_tokens"])

    cat_summary = {}
    print("category".ljust(20) + "".join(a[:11].rjust(13) for a in arms))
    for c in cats:
        row = c.ljust(20)
        st = sum(by_ca[(c, "stock")]) / len(by_ca[(c, "stock")])
        cat_summary[c] = {}
        for a in arms:
            v = sum(by_ca[(c, a)]) / len(by_ca[(c, a)])
            pct = (v - st) / st * 100.0
            cat_summary[c][a] = {"mean_tokens": round(v, 2), "delta_pct": round(pct, 2)}
            cell = f"{v:.0f}" if a == "stock" else f"{v:.0f}({pct:+.0f}%)"
            row += cell.rjust(13)
        print(row)

    print("\n=== PAIRED STATS AT effort=high (n=12) ===")
    by_pa = {(r["id"], r["arm"]): r["gen_tokens"] for r in d["records"] if r["effort"] == "high"}
    pids = list(dict.fromkeys(r["id"] for r in d["records"] if r["effort"] == "high"))
    nc_pids = [p for p in pids if not p.startswith("canary_")]
    diag_pids = {"logic_01_knights", "code_01_rust_underflow", "math_01_modexp", "canary_01_bitwise"}
    untouched_pids = [p for p in pids if p not in diag_pids]

    def median_diff(diffs: list[int]) -> float:
        s = sorted(diffs)
        n = len(s)
        return float(s[n // 2]) if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    paired = {}
    raw_p_vs_stock = {}
    has_orth4 = "orth_b5b6_4" in present
    for a in arms[1:]:
        w_st = sum(1 for p in pids if by_pa[(p, a)] < by_pa[(p, "stock")])
        l_st = sum(1 for p in pids if by_pa[(p, a)] > by_pa[(p, "stock")])
        w_oc = sum(1 for p in pids if by_pa[(p, a)] < by_pa[(p, "orth_ctrl_11")])
        l_oc = sum(1 for p in pids if by_pa[(p, a)] > by_pa[(p, "orth_ctrl_11")])
        med_st = median_diff([by_pa[(p, a)] - by_pa[(p, "stock")] for p in pids])
        med_oc = median_diff([by_pa[(p, a)] - by_pa[(p, "orth_ctrl_11")] for p in pids])
        p_st = exact_sign_test_two_sided(w_st, l_st)
        p_oc = exact_sign_test_two_sided(w_oc, l_oc)
        raw_p_vs_stock[a] = p_st

        nc_stock = sum(by_pa[(p, "stock")] for p in nc_pids)
        nc_arm = sum(by_pa[(p, a)] for p in nc_pids)
        nc_pct = (nc_arm - nc_stock) / nc_stock * 100.0
        nc_w_st = sum(1 for p in nc_pids if by_pa[(p, a)] < by_pa[(p, "stock")])
        nc_l_st = sum(1 for p in nc_pids if by_pa[(p, a)] > by_pa[(p, "stock")])
        nc_p_st = exact_sign_test_two_sided(nc_w_st, nc_l_st)

        ut_w_st = sum(1 for p in untouched_pids if by_pa[(p, a)] < by_pa[(p, "stock")])
        ut_l_st = sum(1 for p in untouched_pids if by_pa[(p, a)] > by_pa[(p, "stock")])
        ut_p_st = exact_sign_test_two_sided(ut_w_st, ut_l_st)

        entry = {
            "shorter_vs_stock": w_st,
            "longer_vs_stock": l_st,
            "sign_p_vs_stock": round(p_st, 4),
            "median_delta_vs_stock": round(med_st, 1),
            "shorter_vs_orth": w_oc,
            "longer_vs_orth": l_oc,
            "sign_p_vs_orth": round(p_oc, 4),
            "median_delta_vs_orth": round(med_oc, 1),
            "non_canary_9_mean_tokens": round(nc_arm / len(nc_pids), 2),
            "non_canary_9_delta_pct": round(nc_pct, 2),
            "non_canary_9_wins_vs_stock": nc_w_st,
            "non_canary_9_losses_vs_stock": nc_l_st,
            "non_canary_9_sign_p_vs_stock": round(nc_p_st, 4),
            "untouched_8_wins_vs_stock": ut_w_st,
            "untouched_8_losses_vs_stock": ut_l_st,
            "untouched_8_sign_p_vs_stock": round(ut_p_st, 4),
        }

        if has_orth4:
            w_o4 = sum(1 for p in pids if by_pa[(p, a)] < by_pa[(p, "orth_b5b6_4")])
            l_o4 = sum(1 for p in pids if by_pa[(p, a)] > by_pa[(p, "orth_b5b6_4")])
            p_o4 = exact_sign_test_two_sided(w_o4, l_o4)
            med_o4 = median_diff([by_pa[(p, a)] - by_pa[(p, "orth_b5b6_4")] for p in pids])
            nc_w_o4 = sum(1 for p in nc_pids if by_pa[(p, a)] < by_pa[(p, "orth_b5b6_4")])
            nc_l_o4 = sum(1 for p in nc_pids if by_pa[(p, a)] > by_pa[(p, "orth_b5b6_4")])
            nc_p_o4 = exact_sign_test_two_sided(nc_w_o4, nc_l_o4)
            ut_w_o4 = sum(1 for p in untouched_pids if by_pa[(p, a)] < by_pa[(p, "orth_b5b6_4")])
            ut_l_o4 = sum(1 for p in untouched_pids if by_pa[(p, a)] > by_pa[(p, "orth_b5b6_4")])
            ut_p_o4 = exact_sign_test_two_sided(ut_w_o4, ut_l_o4)
            entry.update({
                "shorter_vs_orth4": w_o4,
                "longer_vs_orth4": l_o4,
                "sign_p_vs_orth4": round(p_o4, 4),
                "median_delta_vs_orth4": round(med_o4, 1),
                "non_canary_9_wins_vs_orth4": nc_w_o4,
                "non_canary_9_losses_vs_orth4": nc_l_o4,
                "non_canary_9_sign_p_vs_orth4": round(nc_p_o4, 4),
                "untouched_8_wins_vs_orth4": ut_w_o4,
                "untouched_8_losses_vs_orth4": ut_l_o4,
                "untouched_8_sign_p_vs_orth4": round(ut_p_o4, 4),
            })

        paired[a] = entry
        o4_str = (
            f" | vs_orth4 {entry['shorter_vs_orth4']:2d}W/{entry['longer_vs_orth4']:2d}L (p={entry['sign_p_vs_orth4']:.4f})"
            if has_orth4
            else ""
        )
        print(
            f"  {a:20s}: vs_stock {w_st:2d}W/{l_st:2d}L (p={p_st:.4f}, med={med_st:+.1f}t) | "
            f"vs_orth11 {w_oc:2d}W/{l_oc:2d}L (p={p_oc:.4f}, med={med_oc:+.1f}t){o4_str} | "
            f"non_canary_9={nc_pct:+.1f}%"
        )

    holm_vs_stock = holm_adjust(raw_p_vs_stock)
    for a, hp in holm_vs_stock.items():
        paired[a]["holm_p_vs_stock"] = hp

    # Exact compression retention of helium_b5b6_4 vs thinkingless_11
    st_tot = d["summary"]["high"]["stock"]["total_gen_tokens"]
    tl_tot = d["summary"]["high"]["thinkingless_11"]["total_gen_tokens"]
    h4_tot = d["summary"]["high"]["helium_b5b6_4"]["total_gen_tokens"]
    retention_all = round((st_tot - h4_tot) / (st_tot - tl_tot) * 100.0, 2)
    nc_st_tot = sum(by_pa[(p, "stock")] for p in nc_pids)
    nc_tl_tot = sum(by_pa[(p, "thinkingless_11")] for p in nc_pids)
    nc_h4_tot = sum(by_pa[(p, "helium_b5b6_4")] for p in nc_pids)
    retention_nc = round((nc_st_tot - nc_h4_tot) / (nc_st_tot - nc_tl_tot) * 100.0, 2)

    out_obj = {
        "eval_source": eval_path.name,
        "arms": arms,
        "compression_retention_helium_b5b6_4_vs_thinkingless_11": {
            "all_12_prompts_pct": retention_all,
            "non_canary_9_prompts_pct": retention_nc,
        },
        "low_effort_code_02_audit": low_audit,
        "category_breakdown_high": cat_summary,
        "paired_stats_high": paired,
    }
    with open(out_path, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nWrote {out_path}")


def main() -> None:
    repro_eval = Path(__file__).resolve().parent / "eval"
    default_eval = repro_eval / "wsp_8arm_eval.json"
    default_out = repro_eval / "wsp_8arm_analysis.json"
    if not default_eval.is_file():
        default_eval = repro_eval / "wsp_7arm_eval.json"
        default_out = repro_eval / "wsp_7arm_analysis.json"

    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", type=Path, default=default_eval)
    ap.add_argument("--out-json", type=Path, default=default_out)
    args = ap.parse_args()
    analyze(args.eval_json, args.out_json)


if __name__ == "__main__":
    main()
