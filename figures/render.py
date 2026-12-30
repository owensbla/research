"""Run with python3 figures/render.py. Requires Hull, Node, Pillow and ffmpeg."""
import json
import os
import shutil
import subprocess
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
HULL = os.environ.get("HULL_BIN") or shutil.which("hull") or "hull"
SIZE = (1200, 720)
INK, GREY, TEAL, RED, BLUE = "#152d41", "#485e69", "#006f64", "#b63b21", "#385b9c"
LOW, HIGH = "← lower is better", "higher is better →"


@lru_cache(None)
def font(size, bold):
    try:
        face = ImageFont.truetype("SFNS.ttf", size)
        face.set_variation_by_name("Bold" if bold else "Medium")
        return face
    except (OSError, ValueError):
        try:
            return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default(size=size)


class Labels:
    def __init__(self, kind, title, topic):
        self.image = Image.new("RGBA", SIZE)
        self.draw = ImageDraw.Draw(self.image)
        self.boxes = []
        self(40, 25, f"{kind}   +   {topic}", 18, TEAL, True)
        self(40, 63, title, 37, INK, True, width=1120)

    def __call__(self, x, y, s, size=21, color=INK, bold=False, align="l", width=1120):
        s = str(s)
        while self.draw.textlength(s, font=font(size, bold)) > width:
            size -= 1
            if size < 16:
                raise ValueError(s)
        kw = dict(font=font(size, bold), anchor=align + "m")
        a, b, c, d = self.draw.textbbox((x, y), s, **kw)
        if a < 0 or b < 0 or c > SIZE[0] or d > SIZE[1]:
            raise ValueError(f"Off canvas: {s}")
        for left, top, right, bottom, label in self.boxes:
            if a < right and c > left and b < bottom and d > top:
                raise ValueError(f"Overlap: {label} / {s}")
        self.boxes.append((a, b, c, d, s))
        self.draw.text((x, y), s, fill=color, **kw)

    def axis(self, x, y, step, labels):
        for i, label in enumerate(labels):
            self(x + i * step, y, label, 18, GREY, align="m")


def read(path):
    return json.loads(path.read_text())


def wsp(repro, paper_text=None):
    evaluation = read(repro / "eval/wsp_8arm_eval.json")
    arms = evaluation["summary"]["high"]
    paired = read(repro / "eval/wsp_8arm_analysis.json")["paired_stats_high"]
    core, matched, control = "helium_b5b6_4", "orth_b5b6_4", "orth_ctrl_11"
    names = {
        core: "Helium B5+B6 (4)",
        "thinkingless_11": "Thinkingless (11)",
        "helium_safe_7": "Helium Safe Core (7)",
        "helium_no_early_8": "Helium No-Early (8)",
        "danger_only_4": "Danger Complement (4)",
        "stock": "Stock INT4",
        control: "Orthogonal ctrl (11)",
        matched: "Orthogonal ctrl (4)",
    }
    session = evaluation["same_session_4site_wall_s"]["high"]
    first = [arm for arm in arms if arm != matched]
    if list(names)[:-1] != sorted(first, key=lambda k: arms[k]["total_wall_s"]):
        raise ValueError("Unexpected session 1 arm order")
    if session[matched] != arms[matched]["total_wall_s"]:
        raise ValueError("Follow-up control timing mismatch")
    values = [arms[k]["total_wall_s"] for k in names]
    values.extend([session["stock"], session[core]])
    layers = read(repro / "adapters/ablation_manifest.json")[core]["layers"]
    label = Labels("PAPER", "Helium cuts tokens at four sites. Gate changes peak at L47.", "WEIGHT-SPACE PROGRAMMING")
    label(40, 128, "Session 1   /   sites", 21, bold=True)
    label(292, 117, "High-effort wall time (s)", 20, bold=True)
    label(712, 117, LOW, 18, GREY, align="r")
    label.axis(292, 142, 105, range(0, 401, 100))
    label(824, 128, "Seconds", 19, bold=True, align="r")
    label(1160, 116, "Token change vs stock", 19, bold=True, align="r")
    label(971, 141, f"All {arms[core]['n']}", 18, GREY, align="r")
    label(1160, 141, "9 multi-step", 18, GREY, align="r")
    colors = {core: TEAL, matched: "#975009", control: RED, "stock": GREY}
    # Round only once for display. The analysis already rounds deltas to two decimals.
    non_canary = {arm: 0 for arm in arms}
    for row in evaluation["records"]:
        if row["effort"] == "high" and not row["id"].startswith("canary"):
            non_canary[row["arm"]] += row["gen_tokens"]
    for i, arm in enumerate(names):
        y = 380 if arm == matched else 166 + 25 * i
        color = colors.get(arm, INK)
        label(40, y, names[arm], 20, color, arm in colors, width=239)
        label(824, y, f"{values[i]:.2f}", 20, color, True, "r")
        delta = 100 * (arms[arm]["total_gen_tokens"] / arms["stock"]["total_gen_tokens"] - 1)
        label(971, y, f"{delta:+.1f}%" if arm != "stock" else "baseline", 20, INK, True, "r")
        subset = 100 * (non_canary[arm] / non_canary["stock"] - 1)
        if arm != "stock":
            if round(subset, 2) != paired[arm]["non_canary_9_delta_pct"]:
                raise ValueError(f"Multi-step token delta mismatch for {arm}")
        change = f"{subset:+.1f}%" if arm != "stock" else "baseline"
        label(1160, y, change, 20, INK, True, "r")
    label(40, 350, "Follow-up run (same-session controls)", 19, bold=True)
    label(500, 350, f"Helium {session[core]:.2f} s", 19, TEAL, True)
    label(737, 350, f"Stock {session['stock']:.2f} s", 19, INK, True)
    wins = paired[core]["non_canary_9_wins_vs_orth4"]
    losses = paired[core]["non_canary_9_losses_vs_orth4"]
    label(40, 412, f"Helium time   {session[core]/session[matched]-1:+.1%} vs Orth 4   ·   "
          f"{session[core]/session['stock']-1:+.1%} vs Stock", 19, TEAL, True, width=510)
    label(1160, 412, f"Helium used fewer tokens than Orth 4 on {wins}/{wins+losses} multi-step tasks.",
          19, TEAL, True, "r", 590)

    xray = repro / "xray"
    prefixes = read(xray / "matched_prefix_causal.json")

    label(40, 458, "Matched prefixes   /   mean absolute gate change per head", 22, bold=True)
    label(1160, 458, "Cascade = L40–51 mean / L27–39 mean", 19, GREY, align="r")
    for x, arm in zip((64, 448, 833), (core, matched, control)):
        # Take absolute differences BEFORE averaging over heads.
        stats = prefixes[arm]["per_head_mean_abs_dgate"]
        sums = [0.0] * 52
        count = 0
        for prompt, info in prefixes[arm]["per_prompt"].items():
            stock, edited = [read(xray / f"{k}_high/{prompt}_xray.json")["frames"] for k in ("stock", arm)]
            n = info["identical_input_steps"]
            divergence = next((j for j, (a, b) in enumerate(zip(stock, edited))
                               if a["token_id"] != b["token_id"]), None)
            if divergence != n - 1:
                raise ValueError(f"Prefix length mismatch for {arm} on {prompt}")
            for a, b in zip(stock[:n], edited[:n]):
                for j, (u, v) in enumerate(zip(a["head_gates"], b["head_gates"], strict=True)):
                    sums[j // 32] += abs(u - v)
            count += n
        if not count or count != prefixes[arm]["pooled_identical_tokens"]:
            raise ValueError(f"Invalid pooled token count for {arm}")
        curve = [s / (32 * count) for s in sums]
        for start, end in [(0, 26), (27, 39), (40, 51)]:
            if round(mean(curve[start:end+1]), 6) != stats[f"L{start:02}_L{end:02}"]:
                raise ValueError(f"Gate change mismatch for {arm} at layers {start}–{end}")
        values.extend(curve)
        ratio = mean(curve[40:]) / mean(curve[27:40])
        if round(ratio, 4) != stats["late_over_core_ratio"]:
            raise ValueError(f"Cascade ratio mismatch for {arm}")
        label(x, 491, f"{names[arm]} · {count} tokens · {ratio:.2f}×", 19, colors[arm], True, width=327)
        if arm == core:
            peak = curve.index(max(curve))
            if not (peak == 47 and peak not in layers and max(curve[:27]) == 0):
                raise ValueError("Unexpected Helium gate profile")
            label(146, 548, f"Helium   /   L00–26 unchanged   ·   Peak at L{peak}", 20, TEAL, True)
            label(175, 588, "Four-site edits    " + " · ".join(f"L{k}" for k in layers), 20, GREY)
    for k in range(4):
        label(106, 664 - 50*k, f"{k * .001:.3f}", 18, GREY, align="r")
    label(638, 704, "Layer index", 17, GREY, align="m")
    for k in (0, 8, 16, 24, *layers, 43, 47, 51):
        label(129 + k*20, 681, f"L{k:02}", 18, TEAL if k in layers else GREY, k in layers, "m")
    return label, values


def silicon(repro, paper_text=None):
    m4 = read(repro / "archived_m4max_runs.json")["qwen4_confidence_floor_ablation"]
    summaries = read(repro / "m1max_20prompt_bench.json")["summaries"]
    suite, deep = summaries["b4_fast_greedy_20"], summaries["b4_pro_greedy_10"]
    archive = read(repro / "historical_kernel_numbers.json")
    if archive["provenance"]["hardware_spill_counters_archived"] is not False:
        raise ValueError("Review kernel evidence label")
    values = [archive[f"{chip}_{kernel}_ms"] for chip in ("m1max", "m4max")
              for kernel in ("original", "streaming")]
    cliff = archive["m1max_ratio"]
    if round(values[1] / values[0], 2) != round(cliff, 2):
        raise ValueError("M1 Max latency ratio mismatch")
    start, end = [Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) for v in values[:2]]
    label = Labels("NOTE", f"M1 Max streaming latency rose {cliff:.2f}×   /   {start} → {end} ms", "APPLE SILICON   /   METAL")
    label(40, 121, "Historical kernel archive (no spill counters)", 22, bold=True)
    label(40, 152, "Glimmer 30B   /   M=4 Fractional-Q4 matmul (ms)", 19, GREY)
    label(740, 152, LOW, 18, GREY, align="r")
    label(66, 183, "Original", 18, BLUE, True)
    label(66, 209, "Streaming", 18, "#704697", True)
    label.axis(229, 183, 125, range(0, 1001, 250))
    label(1000, 121, "Full-layer verify   /   M=4 ÷ M=1", 20, bold=True, align="m")
    label(914, 153, "Latency ratio", 19, bold=True, align="m")
    label(1082, 153, "Throughput ratio", 19, bold=True, align="m")
    label(914, 179, "lower is better", 18, GREY, align="m")
    label(1082, 179, "higher is better", 18, GREY, align="m")
    label(1000, 205, "Position rate ratio = 4 ÷ latency ratio", 17, GREY, align="m")
    for i, (chip, family, key) in enumerate([("M1 Max", "Apple7", "m1max"), ("M4 Max", "Apple9", "m4max")]):
        y = 235 + i * 68
        label(40, y+5, chip, 23, bold=True)
        label(40, y+30, family, 18, GREY)
        ratio = archive[f"{key}_verify_m4_vs_m1_speedup"]
        label(914, y+12, f"{ratio:.2f}×", 27, INK, True, "m")
        label(1082, y+12, f"≈{4/ratio:.2f}×", 25, TEAL, True, "m")
        for j in range(2):
            label(822, y+j*27, f"{values[i*2+j]:.2f}", 20, [BLUE, "#704697"][j], True, "r")
    label(40, 393, f"M4 Max   /   {len(m4['arms'][0]['prompts'])}-prompt aggregate", 24, bold=True, width=530)
    label(636, 393, f"M1 Max   /   {suite['n_prompts']}-prompt mean by domain", 24, bold=True, width=520)
    for x in (208, 782):
        label(x, 429, f"Qwen4 MoE tok/s    {HIGH}", 19, GREY)
        label.axis(x, 461, 72, range(0, 161, 40))
    speeds = [("Pre-tuning¹", archive["m4max_pre_tuning_baseline_tps"])]
    for arm in m4["arms"]:
        name = "No drafter" if arm["arm"] == "ar_s1" else f"Floor {arm['conf_floor']:.2f}"
        speeds.append((name, arm["aggregate_tok_s"]))
    if not (len(speeds) == 4 and speeds[-1][1] == max(speed for _, speed in speeds)):
        raise ValueError("Unexpected M4 throughput ranking")
    for i, (name, speed) in enumerate(speeds):
        label(40, 500+i*40, name, 20, width=158)
        label(578, 500+i*40, f"{speed:.2f}", 21, TEAL if i == 3 else BLUE, True, "r")
        values.append(speed)
    for i, (key, name) in enumerate([("math_reasoning", "Math"), ("typescript_debug", "TypeScript"), ("rust_systems", "Rust"), ("concise_prose", "Prose")]):
        speed = suite["by_domain"][key]["decode_tok_s_mean"]
        label(636, 500+i*40, name)
        label(1160, 500+i*40, f"{speed:.2f}", 22, BLUE, True, "r")
        values.append(speed)
    label(40, 661, "Floor = minimum draft confidence. Outputs differed.", 19, GREY, width=535)
    label(40, 688, "Total tokens / total decode time.   ¹ Historical baseline.", 19, GREY)
    label(636, 661, f"Fast   {suite['decode_tok_s_mean']:.2f} tok/s   ·   {suite['dflash_accepted_fraction_pct']:.2f}% accepted/emitted", 19, GREY)
    label(636, 688, f"Glimmer ({deep['n_prompts']} prompts)  {deep['decode_tok_s_mean']:.2f} tok/s   ·   {deep['dflash_accept_rate_pct']:.2f}% accepted/drafted", 19, GREY, width=524)
    return label, values


def collapse(repro, paper_text=None):
    audit = read(repro / "audit_summary.json")
    recovery = audit["review_v2_recovery"]
    ablation = audit["b4g_layer_ablation_monorepo"]
    coding = audit["b4g_track1b_glimmer30b"]
    label = Labels("NOTE", "Fewer rescues after retraining. Perplexity fell in a separate test.", "POST-TRAINING   /   GLOBAL-NoPE")
    label(40, 132, f"Review LoRA   /   {recovery['dataset_stats']['total_rows']}-row retraining run", 24, bold=True, width=505)
    label(632, 132, ".b4g   /   Global-NoPE cartridges", 24, bold=True)
    label(40, 187, "No server rescue", 23, bold=True)
    label(565, 187, HIGH, 19, GREY, align="r")
    percentages = [f"{x}%" for x in range(0, 101, 25)]
    label.axis(195, 223, 70, percentages)
    values = []
    for i, key in enumerate(["review_v1", "review_v2"]):
        pct = recovery[key]["effort_low"]["native_cot_closure_pct"]
        label(40, 268 + 48*i, key)
        label(573, 268 + 48*i, f"{pct:.1f}%", 22, TEAL if i else RED, True, "r")
        values.append(pct)
    low = recovery["review_v2"]["effort_low"]
    label(40, 361, f"Low effort   ·   v2 returned {low['nonempty_unrescued_count']}/{len(low['case_outcomes'])} nonempty answers.", 19, GREY)
    diversity = audit["diversity_audit_496"]
    summary = diversity["diversity_summary"]
    label(40, 402, f"TF-IDF diversity vs stock (K={diversity['config']['k']})", 22, bold=True)
    label(573, 402, HIGH, 18, GREY, align="r")
    label.axis(231, 438, 61, ["−40%", "−20%", "0%", "+20%", "+40%"])
    for i, (name, scope, key) in enumerate([
        ("review_v1", f"Valid only · {summary['review_n_prompts']} prompts", "review_v1_valid_delta_pct"),
        ("Voice LoRA", f"All outputs · {summary['ghost_n_prompts']} prompts", "ghost_all_delta_pct"),
    ]):
        change = summary[key]
        y = 478 + 54*i
        label(40, y-11, name, 20, bold=True)
        label(40, y+11, scope, 17, GREY, width=184)
        label(573, y, f"{change:+.1f}%", 21, BLUE if i else RED, True, "r")
        values.append(change)
    label(40, 565, "Voice LoRA is a separate personal-voice adapter.", 18, BLUE)
    label(40, 587, "EAD = Expectation-Adjusted Distinct N-grams (K=2)", 18, GREY, width=535)
    label(40, 609, f"Separate K=2 EAD test   /   review_v1 {summary['review_v2_k2_ead_before']:.4f} → "
          f"review_v2 {summary['review_v2_k2_ead_after']:.4f}", 19, GREY)
    before, after = summary["part_c_baseline_probe_calls"], summary["part_c_v2_probe_calls"]
    label(40, 655, "Bash probes resumed   /   v1 → v2", 21, bold=True)
    label(565, 655, f"{before} → {after}", 33, TEAL, True, "r")
    label(632, 187, "General perplexity", 23, bold=True)
    label(1160, 187, LOW, 19, GREY, align="r")
    label.axis(806, 223, 66, range(0, 21, 5))
    ppl = [ablation["v1_doc_seeded_L3_51"]["eval_ppl"], ablation["v2_zero_init_L15_51"]["eval_ppl"], coding["hull_hard"]["b4g_isdpo"]["eval_ppl"]]
    for i, name in enumerate(["L3–51 doc", "L15–51 zero", "L15–51 Hull Hard"]):
        label(632, 268+50*i, name, 20, width=165)
        label(1160, 268+50*i, f"{ppl[i]:.3f}" if i else f"{ppl[i]:.2f}", 22, TEAL if i else RED, True, "r")
    values.extend(ppl)
    if len(ablation["v1_to_v2_confounds"]) != 5:
        raise ValueError("Review confound list changed")
    label(632, 411, "Doc seed vs zero initialization changed five variables", 18, GREY, width=530)
    label(632, 435, "including layer range, slots, data order and token cap.", 18, GREY, width=530)
    label(632, 475, "Rust Metal   /   pass@4", 23, bold=True)
    label(1160, 475, HIGH, 19, GREY, align="r")
    rust = coding["rust_metal"]
    n = summary["track1b_n_tasks"]
    variant = rust["rust_metal_pass4_variant"]
    if n != rust["n_tasks"] or variant != summary["rust_metal_pass4_variant"]:
        raise ValueError("Rust Metal task count or variant mismatch")
    label.axis(806, 515, 66, percentages)
    for i, key in enumerate(["stock", "b4g_isdpo"]):
        rate = rust[key]["pass4"] * 100
        if i:
            layers, init, cartridge = variant.split()
            label(632, 596, layers.replace("..", "–"), 20)
            label(632, 619, f"{init} {cartridge}", 19, width=160)
        else:
            label(632, 559, "Stock")
        label(1160, 559+48*i, f"{rate:.1f}%", 22, TEAL if i else BLUE, True, "r")
        values.append(rate)
    label(632, 661, f"{round(n*values[-2]/100)}/{n} → {round(n*values[-1]/100)}/{n} tasks   ·   +{values[-1]-values[-2]:.1f} percentage points", 21, TEAL, True)
    return label, values


def memory(repro, paper_text=None):
    bench = read(repro / "b4_review_pack_cpu_bench.json")
    if bench["schema_version"] != 2:
        raise ValueError("Expected benchmark schema v2")
    checks = bench["raw_json_checks"]
    log = (repro / "b4d_core_cargo_test_release.txt").read_text()
    index = checks["archived_b4i_exact_recall"]
    hits, total = map(int, checks["archived_track1a_b4g_exact_recall"].split("/"))
    top1, top12 = index["top1"], index["top12"]
    if not (total == index["total"] == 30 and 0 <= hits <= total and 0 <= top1 <= top12 <= total):
        raise ValueError("Invalid recall counts")
    if checks.get("archived_b4i_zero_invented_symbols") is not True:
        raise ValueError("Missing evidence for zero invented symbols")
    label = Labels("PAPER", f"The symbol index ranked the correct file first on {top1}/{total} queries.", "AGENT MEMORY   /   SYMBOLS AND CONTEXT")
    label(40, 127, "Function → file recall", 22, bold=True)
    label(1160, 127, HIGH, 19, GREY, align="r")
    label.axis(256, 168, 100, range(0, total+1, 5))
    values = [top1, top12, hits]
    label(40, 210, "Symbol index (.b4i)", 21, TEAL, True, width=207)
    label(905, 197, f"Exact rank #1   {top1}/{total} ({top1/total:.1%})", 19, TEAL, True, width=255)
    label(905, 223, f"Ranks #2–12   +{top12-top1} → {top12}/{total}", 19, INK, True, width=255)
    label(40, 267, "Continuous KV (.b4g)", 21, RED, True, width=207)
    label(905, 254, f"Generated (.b4g)   {hits}/{total} ({hits/total:.1%})", 19, RED, True, width=255)
    label(905, 280, f"Miss (.b4g)   {total-hits}/{total}", 19, GREY, True)
    label(40, 305, f"Symbol index   /   {index['mean_query_ms']:.3f} ms per query   ·   0 invented symbols across {total} queries", 19, GREY)
    label(40, 365, "Navigation   /   six-turn limit", 26, bold=True)
    label(68, 410, "Blind", 21, BLUE, True)
    label(208, 410, "With .b4i", 21, TEAL, True)
    label(616, 410, HIGH, 19, GREY, align="r")
    label.axis(180, 448, 64, ["0%", "25%", "50%", "75%", "100%"])
    a, b = checks["archived_multiturn_20"], checks["archived_multiturn_16_capped"]
    values.extend([a["blind_solve_rate"], a["b4i_solve_rate"], b["fast_blind"], b["fast_b4i"]])
    for i, name in enumerate(["20  ·  Deep", "16  ·  Fast"]):
        y = 508 + i*84
        label(40, y, name)
        start, end = values[3+2*i:5+2*i]
        label(618, y-13, f"{start:.2%} → {end:.2%}", 19, INK, True, "r", 173)
        label(618, y+13, f"{100*(end-start):+.1f} pp", 19, TEAL, True, "r")
    label(40, 448, "Tasks", 19, GREY)
    label(618, 448, "Solve rate", 19, GREY, align="r")
    label(40, 660, f"Explore calls   ·   Deep {a['explore_calls_delta_pct']:.1f}%   /   Fast {b['fast_explore_calls_delta_pct']:.1f}%", 21, GREY)
    label(680, 365, "Continuous memory", 26, bold=True)
    size = checks["archived_b4c_hybrid_qsa_footprint_delta_pct"]
    label(680, 413, ".b4c   /   Keep symbols exact", 22, bold=True)
    label(680, 457, f"Compress bodies 4×   ·   {size:.1f}% attention cache", 21, TEAL, True, width=480)
    ratio = checks["archived_compaction_8x_deltas_unweighted_vs_am_ratio"]
    label(680, 522, "Attention matching   /   8× compression", 22, bold=True, width=480)
    label(680, 552, f"{ratio:,.1f}× lower L2 error vs unweighted selection", 20, TEAL, True, width=480)
    # The v2 archive retains only the ratio. These rounded reference values
    # are historical annotations supplied with the figure specification.
    reference = read(ROOT / "figures/compaction_reference.json")
    unweighted, matched = reference["unweighted_l2"], reference["matched_l2"]
    if round(unweighted / ratio, 8) != matched:
        raise ValueError("Historical L2 annotations disagree with the archived ratio")
    label(680, 579, f"Historical L2 error (rounded)   {unweighted} → {matched:.2e}".replace("e-0", "e-"), 18, GREY)
    line, = [line for line in log.splitlines() if line.startswith("[NVMe L4 64K] ")]
    fields = dict(item.split("=") for item in line.removeprefix("[NVMe L4 64K] ").split(" | "))
    cold, pread = [fields[key] for key in ("cold_open", "DC-Box+top8_pread")]
    if not (cold.endswith("ms") and pread.endswith("ms") and fields["UB_violations"] == "0"
            and fields["needle_rank"] == "1"):
        raise ValueError("Invalid NVMe release test")
    label(680, 632, f"64K NVMe paging   /   Cold open {float(cold[:-2]):.2f} ms", 22, bold=True, width=480)
    label(680, 672, f"Bounds scan + top-8 direct read   {float(pread[:-2]):.2f} ms", 20, TEAL, True, width=480)
    return label, values


def render(source, labels, values):
    with TemporaryDirectory() as tmp:
        build = Path(tmp)
        subprocess.run([HULL, "check", source], check=True)
        subprocess.run([HULL, "build", source, "--target=wasm", f"--out={build}"], check=True)
        (build / "program.js").rename(build / "program.mjs")
        node = ["node", ROOT / "figures/render.mjs", build, json.dumps(values, allow_nan=False)]
        png, gif = build / "print.png", build / "loop.gif"
        ffmpeg = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                  "-s", "1200x720", "-framerate", "20", "-i", "pipe:0",
                  "-filter_complex", "[0:v]split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none",
                  "-loop", "0", gif]
        with subprocess.Popen(node, stdout=subprocess.PIPE) as frames:
            def frame():
                pixels = frames.stdout.read(4 * SIZE[0] * SIZE[1])
                image = Image.frombytes("RGBA", SIZE, pixels)
                # Text sits on the cream page. Check the entire label rectangle
                # before compositing so an animated cursor cannot hide behind it.
                for a, b, c, d, text in labels.boxes:
                    background = image.crop((a, b, c, d)).getcolors(1)
                    if background is None or background[0][1] != (250, 249, 244, 255):
                        raise ValueError(f"Graphic crosses label: {text}")
                image.alpha_composite(labels.image)
                return image

            frame().save(png)
            with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as encoder:
                for _ in range(100):
                    encoder.stdin.write(frame().tobytes())
            if encoder.returncode:
                raise RuntimeError("GIF encoding failed")
        if frames.returncode:
            raise RuntimeError("Hull frame generation failed")
        with Image.open(png) as image:
            image.load()
            if not (image.size == SIZE and image.getextrema()[3] == (255, 255)):
                raise ValueError("Invalid PNG size or opacity")
        with Image.open(gif) as loop:
            if not (loop.n_frames == 100 and loop.info["loop"] == 0):
                raise ValueError("Invalid animation length or loop")
            for i in range(100):
                loop.seek(i)
                loop.load()
                if loop.info["duration"] != 50:
                    raise ValueError("Invalid GIF frame duration")
        print(source.stem, gif.stat().st_size, "bytes", flush=True)
        if gif.stat().st_size >= 220000:
            raise ValueError("GIF exceeds size budget")
        for output in (png, gif):
            shutil.copyfile(output, source.with_suffix(output.suffix))


if __name__ == "__main__":
    for rel_dir, name, chart in [
        ("papers/visual-xray-to-wsp", "wsp_causal_cascade", wsp),
        ("notes/dual-silicon-metal-llm", "dual_silicon_roofline", silicon),
        ("notes/post-training-collapse-and-nope-cartridges", "collapse_and_nope_cliff", collapse),
        ("papers/symbolic-vs-continuous-agent-memory", "memory_boundary", memory),
    ]:
        folder = ROOT / rel_dir
        render(folder / "visuals" / f"{name}.hull",
               *chart(folder / "repro"))
