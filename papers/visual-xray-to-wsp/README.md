# Visual X-Ray to Weight-Space Programming (WSP)

We tested eight versions of a 30-billion-parameter reasoning model (`Muse-Glimmer-1.5-30B-INT4`, a 4-bit quantized model) on 12 deterministic problems. A blind vision audit of internal layer heatmaps ranked `L47` `#1`, `L27/31/35` `#2`, and `L38/39` `#3` (favoring `gate_proj`, the attention output gate projection). Intersecting those blind candidate layers with the available `Thinkingless` adapter projections isolated four `o_proj` (attention output projection) layers (`L27, L31, L35, L39`; `85 KB`). Editing only those four layers cut total tokens by **15.7%** (`20.2%` on 9 multi-step problems) with **12/12** high-effort accuracy and zero truncations. Elapsed wall time fell **23.15%** vs Stock in Session 1 (`224.62` vs `292.28 s`), **6.93%** vs Stock in Session 2 (`280.48` vs `301.38 s`, reflecting a `+24.9%` cross-session throughput shift on `helium_b5b6_4`), and **19.91%** vs the matched 4-layer control in Session 2 (`280.48` vs `350.21 s`).

A matched write-orthogonal, read-aligned control at the **exact same four layers** (`orth_b5b6_4`, matching per-layer Frobenius norm, perpendicular write vector `B`, read alignment `cos(A) = 0.72–0.91`) produced **no compression (`+1.3%` overall, `−0.6%` on 9 multi-step problems)**. The four-layer edit still lengthened two short factual questions (`+12.7%` on 3 short canaries), and the suite is small (`n = 12`, including 4 diagnostic prompts; on the 8 untouched prompts alone, `helium_b5b6_4` vs `orth_b5b6_4` is `7W/1L`, `p = 0.0703`, greedy decoding).

![Eight WSP arms with token deltas on all 12 prompts and 9 multi-step non-canaries, plus matched-prefix per-head gate cascade peaking at unedited L47.](visuals/wsp_causal_cascade.gif)

[Static PNG](visuals/wsp_causal_cascade.png) · [Hull source](visuals/wsp_causal_cascade.hull) *(Note: top animation summarizes all 8 arms with both all-12 and 9-non-canary token deltas; `orth_b5b6_4` ran in the Session 2 follow-up where same-session `stock = 301.38 s` and `helium_b5b6_4 = 280.48 s`.)*

---

## 1. What We Did

Reasoning models often solve a problem partway through their scratchpad, then burn hundreds of extra tokens double-checking format and edge cases. Summary accuracy tables hide where inside the model that happens.

We ran a four-step loop on a local Apple M4 Max (128 GB):

1. **Record a 52-layer activation X-Ray.** We used `b4d`, a pure-Rust and Apple Metal inference engine. It records per-token layer statistics (`--xray`) and swaps low-rank adapter patches (`LoRA`) in zero milliseconds alongside `DFlash-2` (a block-diffusion speculative decoder).
2. **Run a blind vision audit.** We plotted four stock traces (`2,922` tokens) as neutral heatmaps with no token text, no end-of-thinking markers, and no adapter data. An isolated `Gemini Helium (High)` vision model inspected only those two PNGs.
3. **Test the vision model's layer split with matched controls.** We pruned the published 11-layer zero-training adapter (`Thinkingless`, `234 KB`) into subsets and built a matched 4-layer orthogonal control (`orth_b5b6_4`) at the exact same four layers with matching Frobenius norm (total matrix magnitude).
4. **Verify internal changes on identical inputs.** We compared per-layer attention gates strictly on bit-identical input token prefixes so trace-length differences could not bias the averages.

---

## 2. What the Blind Vision Model Found

![52-Layer Stock X-Ray Strips](visuals/xray_stock_strips.png)

![52-Layer Architectural & Head-Gate Profiles](visuals/xray_stock_layer_profiles.png)

Inspecting only the two images above (no generated text, no JSON logs, no adapter weights), `Gemini Helium` made three verifiable calls:

1. **A three-phase reasoning pattern.** Across all four traces, the auditor flagged a mid-trace shift (**Boundary A**) where token entropy jumped **3.18×** (`0.163` to `0.518` nats), followed by a late collapse (**Boundary B**, `0.128` nats). Unblinding showed Boundary A sits near solution arrival (`28.4%` to `75.8%` of thinking tokens follow the visual midpoint; on the short bitwise prompt, the final hex answer finishes 8 tokens after the midpoint).
2. **Exact structural outliers (verbatim ledger).** Scored strictly against its original written report without post-hoc edits, the auditor hit **6/9** extrema to the exact single layer (`L03` lowest gate / `13.61×` attention-to-gate gain, `L07` deepest cosine dip `0.6345`, `L08` highest attention update, `L07`/`L51` highest feed-forward MLP spikes, `L27` highest gate `0.3492`, and `L47` isolated late open gate `0.2644`), **2/9** at the band level (`L24..35` dense SwiGLU feed-forward band containing `L33`; `L47..51` sparse band containing `L47`), and **1/9** to the exact layer ±1 head column (`L38, H22` vs true #1 switching head `L38, H23`).
3. **Safe targets vs. hazardous layers.** Helium ranked **`L47`** `#1`, **`L27, L31, L35`** `#2` (Band B5), and **`L38/L39`** `#3` (Band B6)—favoring `gate_proj` over `o_proj`—and warned against touching **`L03, L07, L11`** and **`L51`**. Intersecting those blind candidate layers with the projections available in `Thinkingless` gave the tested 4-site `o_proj` treatment (`L27, L31, L35, L39`).

---

## 3. Eight-Arm Causal Results (With Matched 4-Layer Control)

Unblinding `Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless` showed its 11 edited layers mixed Helium's safe core with all four hazardous layers. We tested 8 arms across 12 verified prompts (logic, Rust/Zig/Python bugs, math, and short canaries) at both `high` and `low` reasoning effort (`192` runs, greedy `T = 0`, `max_tokens = 2048`, **zero truncations**).

![8-Arm Causal WSP Ablation Results](visuals/wsp_7arm_results.png)

### High-Effort Summary (`n = 12` prompts, `12/12` accuracy and `0` truncations on every arm)

| Arm | Edited Layers | Size | Total Norm | Mean Tokens | Δ vs Stock | 9 Non-Canaries | Paired vs `orth_b5b6_4` |
|---|---:|---:|---:|---:|---:|---:|---|
| **Stock INT4** | 0 | 0 KB | 0.00 | 609.5 | — | 702.3 | — |
| **Orthogonal Ctrl (11 sites)** | 11 | 234 KB | 8.14 | 663.9 | +8.9% | +5.8% | 5W/6L/1T (`p=1.00`) |
| **Orthogonal Ctrl (4 sites, `orth_b5b6_4`)** | 4 (`L27,31,35,39`) | 85 KB | 2.74 | 617.3 | +1.3% | −0.6% | baseline control |
| **Danger Complement (`danger_only_4`)** | 4 (`L3,7,11,51`) | 85 KB | 2.98 | 585.8 | −3.9% | −6.3% | 7W/5L (`p=0.77`) |
| **Helium No-Early (8 sites)** | 8 (`L15..39,51`) | 170 KB | 5.50 | 524.8 | −13.9% | −18.4% | 9W/3L (`p=0.15`) |
| **Helium Safe Core (7 sites)** | 7 (`L15..39`) | 149 KB | 5.14 | 524.3 | −14.0% | −18.4% | 9W/3L (`p=0.15`) |
| **Helium B5+B6 Core (`helium_b5b6_4`)** | **4 (`L27,31,35,39`)** | **85 KB** | **2.74** | **513.7** | **−15.7%** | **−20.2%** | **10W/2L (`p=0.039`)** |
| **Thinkingless Full (11 sites)** | 11 (`L3..39,51`) | 234 KB | 8.12 | 492.2 | −19.3% | −22.3% | 11W/1L (`p=0.006`) |

### Key Takeaways
- **Direction matters at the exact same four layers (with prompt-reuse caveat).** `orth_b5b6_4` edits the exact same four `o_proj` layers (`L27, L31, L35, L39`) at matched individual site Frobenius norms (`0.466–0.947` per site; **sum of Frobenius norms across the 4 sites** `2.74` vs `2.74`, write-vector cosine `<= 2.6e-5`, read-vector alignment `cos(A) = 0.723–0.909`), yet gives `+1.3%` tokens overall (`−0.6%` on 9 multi-step prompts). `helium_b5b6_4` beats `orth_b5b6_4` on **10/12 prompts (`p = 0.0386`)**, sweeps **9/9 multi-step prompts (`p = 0.0039`)**, scores **7/8 on the untouched prompts (`p = 0.0703`, excluding the 4 stock X-Ray diagnostic prompts)**, and runs **19.91% faster** in same-session wall time (`280.48 s` vs `350.21 s`).
- **Four layers keep 81.7% of full compression (`90.6%` on multi-step tasks).** Same-session wall time vs Stock was **−23.15%** in Session 1 (`224.62 s` vs `292.28 s`, `30.6` vs `27.9 tok/s`) and **−6.93%** in Session 2 (`280.48 s` vs `301.38 s`, `23.9` vs `26.5 tok/s`); because `helium_b5b6_4` shifted `+24.9%` in wall time across sessions (`stock` `+3.1%`), we compare wall times strictly within each session rather than across sessions.
- **Hazardous layers alone did not compress.** `danger_only_4` (`L3, L7, L11, L51`) has a larger weight norm (`2.98`) yet failed to beat Stock (`−3.9%`, `p = 0.774`).
- **Zero low-effort regression.** At `low` effort, all 8 arms stayed within `±1.3%` of Stock (`196.2–201.2` tokens). `helium_b5b6_4` scored `12/12` vs `11/12` for Stock and `orth_b5b6_4` (a single-item difference; we claim only zero regression).

### What Failed or Surprised Us
- **Short factual canaries got longer.** On two of three short canary prompts, `helium_b5b6_4` added tokens (`+12.7%` category mean). Compression happens on multi-step reasoning, not short Q&A.
- **Middle layers `L15, L19, L23` interfered negatively.** Adding them back (`helium_safe_7`) weakened compression from `−15.7%` to `−14.0%` (`+128` tokens).
- **The blind auditor caught a confound in our first diff plot.** Averaging full traces of unequal length leaked non-zero deltas into unedited `L00..L26`. Restricting diffs to identical input prefixes fixed it.
- **Single-prompt greedy runs diverged between autoregressive (`AR`) and DFlash-2 decode.** On `math_01_modexp`, `orth_ctrl_11` shifted by `+216` tokens between single-token autoregressive (`AR`, `658`) and batched DFlash-2 (`874`), proving multi-prompt evaluation is mandatory.

---

## 4. Matched-Prefix Activation Cascade into Unedited `L47`

![Before-vs-After Causal X-Ray Diff](visuals/xray_causal_diff.png)

Measured strictly on identical input tokens across `logic_01_knights` and `math_01_modexp` (zero length confound; ratios computed from unrounded float64 means in `repro/xray/matched_prefix_causal.json`):
- Both 4-layer edits (`helium_b5b6_4` and `orth_b5b6_4`) leave `L00..L26` identically `0.000000` in recorded FP32 telemetry.
- **Matched common prefix (`N = 164`: `114` `logic_01` + `50` `math_01`, exact same positions across all arms):** using per-head `mean(|Δgate_h|)` (avoiding head sign cancellation), `helium_b5b6_4` amplifies **`1.76×`** into unedited `L40..L51` vs **`1.18×`** for `orth_b5b6_4`. At unedited **`L47`**, `helium_b5b6_4` drives a **`23.09×` larger** signed `Δgate` (`+0.000913` vs `+0.000040`). At unedited **`L51`**, `helium_b5b6_4` drives an **`11.38×` larger** `L51` attention-delta (`Δ(||attn||/||h_in||)`) suppression (`−0.000976` vs `−0.000086`, retaining `94.4%` of 11-site `thinkingless_11`'s `−0.001034`).
- **Full per-arm identical prefixes (`191` vs `232` tokens):** per-head late/core amplification is **`1.75×`** (`helium_b5b6_4`) vs **`1.16×`** (`orth_b5b6_4`), `L47` signed `Δgate` ratio is **`20.94×`** (`+0.000816` vs `+0.000039`), and `L51` attention-delta (`Δ(||attn||/||h_in||)`) ratio is **`22.94×`** (`−0.000887` vs `−0.000039`, retaining `96.27%` of `thinkingless_11`'s `−0.000921` on their shared `191` positions). Meanwhile, 11-site `orth_ctrl_11` damps per-head (`0.94×`) and stays flat on head-averaged gates (`1.02×`).

---

## 5. Files & Quick Verification

- **[`paper.md`](paper.md)** — Full technical paper, exact statistics (including Holm-Bonferroni adjustment), limitations, and prior-art citations.
- **[`repro/adapters/PROVENANCE.md`](repro/adapters/PROVENANCE.md)** — Upstream Apache 2.0 attribution and SHA-256 checksums for all adapters.
- **[`repro/`](repro/)** — Runnable scripts, raw X-Ray traces, 85–234 KB adapters, evaluation logs (`wsp_7arm_eval.json`, `wsp_4site_control_eval.json`, `wsp_8arm_eval.json`), and verbatim blind audits.

### Verify All Numbers and Figures (CPU Only, Seconds)

```bash
python3 repro/eval_suite.py
python3 repro/build_ablated_adapters.py
python3 repro/analyze_boundary_signatures.py
python3 repro/analyze_eval.py
python3 repro/matched_prefix_causal_check.py
python3 repro/render_xray_strips.py \
  --xray-dir repro/xray/stock_high \
  --out-strips visuals/xray_stock_strips.png \
  --out-profiles visuals/xray_stock_layer_profiles.png
python3 repro/render_eval_charts.py \
  --eval-json repro/eval/wsp_8arm_eval.json \
  --out-png visuals/wsp_7arm_results.png
python3 repro/render_causal_diff.py \
  --stock-dir repro/xray/stock_high \
  --arm thinkingless_11=repro/xray/thinkingless_11_high \
  --arm helium_b5b6_4=repro/xray/helium_b5b6_4_high \
  --arm orth_b5b6_4=repro/xray/orth_b5b6_4_high \
  --arm orth_ctrl_11=repro/xray/orth_ctrl_11_high \
  --prompts logic_01_knights math_01_modexp \
  --out-png visuals/xray_causal_diff.png \
  --out-json repro/xray/causal_diff_stats.json
```

### Re-Run Live Inference on Apple Silicon (`b4d`)

```bash
python3 repro/capture_xray.py \
  --b4d-bin /path/to/b4d \
  --model-dir /path/to/muse-glimmer-1.5-30b-int4 \
  --arm orth_b5b6_4_high_live --effort high --max-tokens 1536 \
  --adapter orth_b5b6_4=repro/adapters/orth_b5b6_4 \
  --ids logic_01_knights math_01_modexp

python3 repro/eval_harness.py \
  --b4d-bin /path/to/b4d \
  --model-dir /path/to/muse-glimmer-1.5-30b-int4 \
  --max-tokens 2048 --efforts high low \
  --adapter helium_b5b6_4=repro/adapters/helium_b5b6_4 \
  --adapter orth_b5b6_4=repro/adapters/orth_b5b6_4 \
  --out repro/eval/wsp_eval_live.json
```
