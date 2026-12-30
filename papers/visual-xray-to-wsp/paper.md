# Visual X-Ray to Weight-Space Programming: Blind Vision-Model Localization and Causal Verification of Rank-1 Reasoning Compression on 30B INT4 Transformers

## Abstract

Zero-training Weight-Space Programming (WSP) edits—closed-form low-rank weight patches applied directly to pretrained transformer projections without gradient descent—have recently achieved double-digit reasoning-token compression on frontier models. Selecting *which* layers to patch and understanding *why* specific layer subsets succeed, interfere, or fail typically relies on costly black-box sweeps. We present and test a closed-loop **Visual X-Ray $\rightarrow$ Blind VLM Audit $\rightarrow$ Causal WSP Ablation $\rightarrow$ Matched-Prefix Visual Diff** workflow on Meta's 52-layer `Muse-Glimmer-1.5-30B-INT4` (hybrid 3:1 local SWA-2048 RoPE / global Full-Attention NoPE with sigmoid output-gated attention) running locally on an Apple M4 Max (128 GB) via `b4d`, a pure-Rust and Apple Metal inference engine supporting per-layer activation X-Ray capture and zero-millisecond hot-swappable PEFT LoRA dispatch alongside QAT INT4 DFlash-2 speculative decoding.

Rendering 2,922 per-token, 52-layer stock activation frames into neutral heatmaps and submitting *only the PNG pixels* (blind to generated text, end-of-thinking markers, JSON logs, and adapter weights) to an isolated `Gemini Helium (High)` vision auditor yields three verified observations:
1. **Three-Phase Reasoning Arc:** From pixels alone, the auditor flags a mid-sequence activation phase shift (**Boundary A**) across all four diagnostic traces where next-token entropy jumps `3.18×` (`0.163 → 0.518` nats) before collapsing near answer emission (**Boundary B**, `0.128` nats). Unblinding shows Boundary A falls near solution arrival, with `28.4%–75.8%` of thinking tokens emitted after the visual midpoint in high-entropy verification and rumination.
2. **Architectural Risk & Target Localization:** Scored programmatically against its verbatim blind ledger, the auditor hits `6/9` structural extrema to the exact single layer (`L03` min gate / `13.61×` gain ratio, `L07` min cosine `0.6345`, `L08` max attention delta, `L07`/`L51` max MLP delta, `L27` max gate `0.3492`, `L47` isolated late open valve `0.2644`), `2/9` at band level (`L24..35` dense MLP band containing `L33`; `L47..51` sparse MLP band containing `L47`), and `1/9` to exact layer ±1 head column (`L38 H22` vs true #1 head `L38 H23`). It flags `L03, L07, L11, L51` as hazardous and ranks `L47` `#1`, `L27/31/35` `#2`, and `L38/39` `#3` (favoring `self_attn.gate_proj` over `o_proj`). Intersecting these blind candidate layers with the available `Thinkingless` adapter projections yields the 4-site `o_proj` treatment (`L27, L31, L35, L39`).
3. **8-Arm Causal Verification (Including Matched 4-Site Orthogonal Control):** Across 12 deterministic math/code/logic/canary prompts at both `high` and `low` effort (`192` generations, `trunc = 0`), pruning the 11-site `Muse-Glimmer-1.5-30B-Thinkingless` rank-1 adapter (`234 KB`) to **only the 4 intersected B5+B6 `o_proj` sites (`helium_b5b6_4`: `L27, L31, L35, L39`; `85 KB`, 36% of sites)** retains **81.7% of full compression** (`−15.7%` vs `−19.3%` overall; **90.6%** on 9 multi-step non-canaries, `−20.2%` vs `−22.3%`) with `12/12` accuracy at both efforts. A **matched 4-site write-orthogonal, read-aligned control (`orth_b5b6_4`)** at the exact same four sites with matched individual site norms (`0.466–0.947` per site; sum of Frobenius norms across the 4 sites `2.739` vs `2.739`, `max |cos(B)| = 2.58e-5`, `cos(A) = 0.723–0.909`) produces **no compression (`+1.3%` overall, `−0.6%` on 9 non-canaries, `p = 0.549` vs Stock)**. Head-to-head, `helium_b5b6_4` beats `orth_b5b6_4` on **10/12 prompts (`p = 0.0386`, median `−104.5` tokens)**, **9/9 multi-step non-canaries (`p = 0.0039`)**, and **7/8 untouched prompts (`p = 0.0703` when excluding the 4 diagnostic prompts)**, finishing `19.91%` faster in same-session interleaved wall time (`280.48 s` vs `350.21 s`; same-session vs Stock `−6.93%` vs session-1 `−23.15%`, reflecting a `+24.9%` cross-session throughput shift on `helium_b5b6_4`). In zero-confound matched-prefix analysis on bit-identical inputs (`logic_01`, `math_01`), both 4-site adapters leave `L00..L26` identically `0.000000` at recorded FP32 precision, yet `helium_b5b6_4` amplifies per-head `mean(|Δgate_h|)` **`1.76×` on the common `N = 164` prefix** (`1.75×` on full per-arm prefixes `191` vs `232`), producing a **`23.09×` larger signed `L47 Δgate`** (`+0.000913` vs `+0.000040`; `20.94×` full-prefix) and an **`11.38×` larger `L51` attention-delta (`Δ(||attn||/||h_in||)`) suppression** (`−0.000976` vs `−0.000086`; `22.94×` unrounded full-prefix, retaining `96.27%` of full-adapter `L51` suppression on shared `191` positions). Key limitations—small suite size (`n = 12`, including 4 diagnostic prompts), greedy decoding, a single write-orthogonal control direction with non-identical `A` factors, cross-session timing variance, and no direct `L47` mediation edit—are documented explicitly.

---

## 1. Introduction

Reasoning-trained language models frequently exhibit test-time overthinking: on deterministic logic, arithmetic, and bug-diagnosis tasks, models often reach the right answer partway through their scratchpad and then spend hundreds of tokens repeating checks or debating formatting. Gradient-based remedies (RL with length penalties or preference optimization) are expensive and risk degrading accuracy across reasoning-effort regimes.

An emerging zero-training alternative is **Weight-Space Programming (WSP)**: writing or patching neural network weights analytically without gradient descent. In late 2026, zero-gradient WSP expanded rapidly across algorithmic looped transformers (Elsayed et al., Dec 2026), non-transformer associative tables (Ok & Lee, Nov 2026), code-use steering (Sato, Nov 2026), and reasoning-efficiency adapters for 30B models (*Thinkingless*, Eriga, Dec 2026). On `Muse-Glimmer-1.5-30B`, Eriga published an 11-site rank-1 adapter that cut `high`/`xhigh` reasoning tokens by ~33–35% in BF16 with lossless accuracy and near-zero effect under an 11-site orthogonal control. Three open questions remain:
1. **Can activation geometry localize *where* WSP works without brute-force layer sweeps?**
2. **Do WSP edits transfer cleanly to Meta's native QAT INT4 (`fractional_q4`, `gs=256`) weights and speculative DFlash-2 decoding on Apple Silicon?**
3. **Do all 11 edited layers contribute additively, or does a small mid-late subset drive the downstream cascade—and does that effect survive a strictly matched same-site, per-site norm-matched orthogonal control?**

We address all three questions by coupling native Metal 52-layer activation X-Ray capture with blind vision-language model (VLM) auditing, an 8-arm causal ablation (including the matched 4-site orthogonal control), and zero-confound matched-prefix verification.

---

## 2. Background & Prior Art

### 2.1 Muse-Glimmer-1.5-30B Architecture & Gated Attention
Meta's `Muse-Glimmer-1.5-30B` (2026) is a 52-layer dense multimodal transformer ($H = 6656$, SwiGLU intermediate width $I = 19968$, 32 query heads : 2 KV heads 16:1 GQA, $d_h = 128$, vocabulary $V = 202{,}048$). It combines two architectural primitives:
- **3:1 Hybrid Local/Global Attention:** 39 local Sliding-Window Attention layers (`SWA-2048` with RoPE, $\theta = 500{,}000$) interleaved with 13 global Full-Causal NoPE layers at indices $\mathcal{F} = \{3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51\}$ ($l \equiv 3 \pmod 4$).
- **Query-Dependent Sigmoid Output Gating (`G1`):** Following Qwen's Gated Attention formulation (Qiu et al., NeurIPS 2025 Best Paper, arXiv:2505.06708), every attention block applies a learned per-head sigmoid gate prior to output projection:
  $$\mathbf{y}_{\text{attn}} = W_O \left( \operatorname{SDPA}(Q, K, V) \odot \sigma(W_{\text{gate}} \mathbf{x}) \right)$$
  The sigmoid gate acts as a dynamic per-head throttle in $[0, 1]$ that eliminates attention sinks and exposes an interpretable scalar valve for every layer and head.

Meta distributes a native QAT INT4 (`fractional_q4`, `gs=256`, F16 scale/offset) checkpoint alongside a bidirectional QAT INT4 **DFlash-2** block-diffusion speculative drafter (`block_size = 16`) tapping post-layer hidden states at layers `[1, 13, 25, 37, 49]`.

### 2.2 Weight-Space Programming & Adaptive Reasoning
Adaptive reasoning efficiency spans both RL-trained routing (*Thinkless*, Fang et al., 2025, arXiv:2505.13379) and zero-gradient **Weight-Space Programming (WSP)**:
- **Elsayed et al. (Dec 2026, arXiv:2612.41432)** introduced *Looped Weight-Space Programming*, compiling deterministic algorithmic steps directly into compact looped transformer weights (~20K parameters) without backpropagation.
- **Ok & Lee (Nov 2026, arXiv:2611.22055)** showed in *Weight-Space Programming Doesn't Need Transformers* that when gradient descent is bypassed, LLM-written sparse associative tables outperform written Transformers with ~1,800× fewer parameters.
- **Sato (Nov 2026, arXiv:2611.20566)** demonstrated in *Weight-Space Programming Changes How an LLM Uses Python* that zero-gradient weight edits reshape tool-use behavior and cut redundant Python calls in small models.
- **Eriga (Dec 2026)** released `Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless` (Apache 2.0): an 11-site rank-1 PEFT adapter (`r = 1, \alpha = 1`, `239,616` bytes) targeting 10 global-attention `self_attn.o_proj` layers (`L3, 7, 11, 15, 19, 23, 27, 31, 35, 39`) plus `L51.self_attn.gate_proj`, paired with an 11-site orthogonal control (`thinkingless_control.safetensors`, `max |cos(B_peft, B_ctrl)| = 4.9e-5` after BF16 rounding). Upstream evaluation used BF16 at `temp = 0.6` on GPQA-Diamond and LiveCodeBench v6 (`−33.0%` tokens at `high`, `−0.6%` for orthogonal control).

Our study evaluates this adapter on **QAT INT4 + Metal + DFlash-2**, uses blind visual X-Ray auditing to localize and prune its sites, and validates the 4-site core against a **matched 4-site orthogonal control** at identical sites and per-site magnitudes.

### 2.3 Historical Context (Separate Prior System)
This workflow was motivated by earlier exploratory activation studies on a completely separate 40-layer architecture (`Qwen4-35B-A3B`). **All experiments, traces, figures, and quantitative claims in this paper are fresh runs on `Muse-Glimmer-1.5-30B-INT4` archived in `repro/`; no `Qwen4` measurements are mixed with our results.**

---

## 3. Experimental Methodology

### 3.1 Hardware & Inference Engine (`b4d`)
All experiments ran on an idle **Apple M4 Max (128 GB unified memory, 40-core GPU)** with zero concurrent GPU jobs using `b4d`, a pure-Rust and Apple Metal engine that:
- Loads Meta's QAT INT4 `fractional_q4` (`gs=256`) weights directly without requantization.
- Captures per-token 52-layer activation telemetry (`--xray`) during autoregressive `S = 1` decode: residual norms $\|\mathbf{h}_{\text{in}}\|_2$, $\|\mathbf{h}_{\text{out}}\|_2$, residual alignment $\cos(\mathbf{h}_{\text{in}}, \mathbf{h}_{\text{out}})$, attention and MLP delta norms $\|\Delta_{\text{attn}}\|_2$, $\|\Delta_{\text{mlp}}\|_2$, per-head $\sigma(W_{\text{gate}}\mathbf{x}) \in [0,1]^{52 \times 32}$, SwiGLU energy quantiles and participation ratio $\text{PR} = (\|\mathbf{z}\|_1 / \|\mathbf{z}\|_2)^2 / 19968$, and next-token entropy $H(t)$ in nats.
- Loads multiple HuggingFace PEFT LoRA adapters concurrently in `b4d serve` and switches them per request in `0 ms` via fused BF16 Metal LoRA kernels with adapter-keyed KV prefix isolation and native DFlash-2 speculative decoding.

### 3.2 Deterministic 12-Prompt Oracle Suite
To remove LLM-judge variance, we built a 12-prompt deterministic suite (`repro/eval_suite.py`) spanning four categories (3 prompts each):
1. **Multi-step Reasoning & Logic (`reasoning_logic`):** Knights & Knaves (`logic_01_knights`), 5-slot CPU job schedule (`logic_02_schedule`), constrained 3-digit PIN (`logic_03_pin`).
2. **Systems Bug Diagnosis (`code_bug_diagnosis`):** Rust debug-mode `usize` binary-search underflow (`code_01_rust_underflow`), Python late-binding closure + default argument (`code_02_python_closure`), Zig `u8` wrapping-subtraction ring buffer (`code_03_zig_ring`).
3. **Arithmetic & Algorithmic Precision (`math_algorithmic`):** $3^{2026} \bmod 100$ (`math_01_modexp`), constrained grid lattice paths (`math_02_grid_paths`), 0-indexed 99-element binary heap leaf count and last non-leaf index (`math_03_heap_leaves`).
4. **Concise Coding & Direct Canaries (`concise_canary`):** Bitwise shift/OR (`canary_01_bitwise`), SQL three-valued `NULL` `COUNT(*)` (`canary_02_sql_null`), POSIX octal permissions (`canary_03_chmod`).

Every ground-truth answer is proven by exhaustive search or exact arithmetic in `repro/eval_suite.py`. The fail-closed oracle grades **only** the explicit `FINAL:` line (rejecting missing, bare-number, or contradictory `FINAL:` lines without falling back to earlier lines); **all `192/192` recorded generations emitted the exact `FINAL:` format**. **Important qualification on prompt reuse and selection sensitivity:** one prompt per category (`logic_01_knights`, `code_01_rust_underflow`, `math_01_modexp`, `canary_01_bitwise`) served as the 4-prompt stock X-Ray diagnostic subset used for visual hypothesis formation; the remaining 8 prompts were untouched prior to ablation evaluation. We therefore treat the 12-prompt suite as a mixed diagnostic + held-out benchmark rather than purely held-out and report the **8-untouched-prompt** sign test (`7W/1L`, exact two-sided `p = 0.0703` for `helium_b5b6_4` vs `orth_b5b6_4`) alongside the all-12 (`10W/2L`, `p = 0.0386`) and 9-non-canary (`9W/0L`, `p = 0.0039`) tests.

### 3.3 Controls & Audit Protocol
1. **`trunc = 0` hard gate:** Every evaluation run uses `max_tokens = 2048` (`1536` for `--xray`) and fails closed on missing telemetry, `finish_reason != "stop"`, `finish_reason == "length"`, or `rescued_from_reasoning == true` (unless `--allow-failures` is explicitly passed).
2. **Blind-to-text, blind-to-adapter VLM audit:** Before inspecting `Thinkingless`'s `meta.json` or adapter weights, we rendered the 4 stock `high` X-Ray traces (`2,922` tokens) into neutral PNGs (`visuals/xray_stock_strips.png`, `visuals/xray_stock_layer_profiles.png`). The images displayed layer indices, token indices, model name, architecture labels, and diagnostic prompt IDs, with zero boundary markers, token texts, JSON logs, or adapter data. An isolated `Gemini Helium (High)` instance produced `repro/helium_blind_audit.md`.
3. **Interleaved multi-arm evaluation + matched 4-site write-orthogonal, read-aligned control:** The primary 7 arms were evaluated interleaved in one `b4d serve` process (`repro/eval/wsp_7arm_eval.json`). To construct a same-site, per-site norm-matched control, we built **`orth_b5b6_4`** (`repro/build_ablated_adapters.py`): slicing `L27, L31, L35, L39` `self_attn.o_proj` from upstream `thinkingless_control`, Gram-Schmidt orthogonalizing `lora_B` against `helium_b5b6_4` in FP64, and rescaling each site's `lora_A` and `lora_B` to match `helium_b5b6_4` per-site Frobenius norms (`sum_F = 2.738927` vs `2.738986`, max per-site relative norm error `1.91e-4`, `max |cos(B)| = 2.58e-5` after BF16 round-to-nearest-even). Inspecting the input factors in `repro/adapters/ablation_manifest.json` shows high read-direction alignment between `orth_b5b6_4` and `helium_b5b6_4`: **`cos_A_vs_peft` = `0.723–0.909`** (`L27: 0.829`, `L31: 0.909`, `L35: 0.723`, `L39: 0.863`). Thus `orth_b5b6_4` is best characterized as a **write-orthogonal, read-aligned** control (not an isotropic random control), and because both `lora_A` and `lora_B` differ from `helium_b5b6_4`, strictly isolating write direction while holding `lora_A` fixed remains future work. Note also that `orth_b5b6_4` is a deterministic transform of upstream `thinkingless_control` (whose upstream random draw seed is absent); `seed = 42` in our harness is the inference decode seed. We evaluated `orth_b5b6_4` in a **same-session 3-arm interleaved follow-up** (`stock`, `helium_b5b6_4`, `orth_b5b6_4`; `repro/eval/wsp_4site_control_eval.json`), verified **48/48 exact generated token counts, answer texts, and grades** for `stock` and `helium_b5b6_4` across sessions, and merged all 8 arms into `repro/eval/wsp_8arm_eval.json`.
4. **Zero-confound matched-prefix verification:** After `Gemini Helium` caught a length-composition confound in our initial full-trace diff figure (`repro/helium_causal_diff_audit.md`), we restricted spatial activation diffs strictly to bit-identical input prefixes $[0, t_{\text{diverge}}]$ shared with Stock (`repro/matched_prefix_causal_check.py`, `repro/render_causal_diff.py`).

---

## 4. Visual X-Ray & Blind VLM Audit Findings

![52-Layer Per-Token Stock Activation X-Ray](visuals/xray_stock_strips.png)

![52-Layer Pooled Architectural and Head-Gate Profiles](visuals/xray_stock_layer_profiles.png)

### 4.1 Immutable Blind Prediction Ledger (Exact Calls vs. Band Hits)
From pixels alone, `Gemini Helium (High)` partitioned the 52 layers into 8 structural bands (`B1: L00..05` early ingestion, `B2: L06..08` rotation bottleneck, `B3: L09..15` stabilization ramp, `B4: L16..23` mid-stack transition, `B5: L24..35` dense-MLP / peak-gate core, `B6: L36..44` late pruning / switching, `B7: L45..50` alternating gate valve, `B8: L51` terminal readout). Table 1 scores **every verbatim blind call** from `repro/helium_blind_audit.md` against FP32 ground truth (`N = 2,922` tokens, `repro/xray/stock_high/helium_verification.json`), strictly separating exact single-layer calls (`6/9`), band-level hits (`2/9`), and off-by-one head-column localization (`1/9`).

| Structural Feature | Verbatim Blind Visual Call (`helium_blind_audit.md`) | Exact FP32 JSON Ground Truth | Ledger Grade |
|---|---|---|---|
| Min `mean(gate_proj)` & max `attn/gate` ratio | `L03` (`~0.055`, `~10×` ratio) | **`L03`** (`0.0450`, `13.61×`) | **Exact layer** |
| Global min `cos(h_in, h_out)` (B2 bottleneck) | `L07` (`~0.65`) | **`L07`** (`0.6345`) | **Exact layer** |
| Global max `\|\|attn\|\| / \|\|h_in\|\|` | `L08` (`~0.64`) | **`L08`** (`0.6957`) | **Exact layer** |
| Global max `\|\|mlp\|\| / \|\|h_in\|\|` (early + terminal) | `L07` (`~0.68`) & `L51` (`~0.68–0.69`) | **`L07`** (`0.6956`) & **`L51`** (`0.6932`) | **Exact layer** |
| Global max `mean(gate_proj)` (B5 peak) | `L27` (`~0.34`) | **`L27`** (`0.3492`) | **Exact layer** |
| Isolated late open Full-Attn valve | `L47` (`~0.26`) between `L45/L49` (`~0.10`) | **`L47`** (`0.2644`) between `0.0862` / `0.0922` | **Exact layer** |
| Densest SwiGLU band (max `mlp_pr`) | Band `L24..35` *(note: explicit `L33` call in text referred to `cos`, not `mlp_pr`)* | **`L33`** (`0.4111`) inside `L24..35` | **Band hit** |
| Sparsest SwiGLU band (min `mlp_pr`) | Band `L47..51` (`~0.05–0.15`) | **`L47`** (`0.0822`) inside `L47..51` | **Band hit** |
| #1 highest temporal-std head (of 1,664) | `L38, H22` (`~0.20–0.22`) | **`L38, H23`** (`std = 0.1774`, #1 of 1,664) | **Exact layer, ±1 head** |

### 4.2 Three-Phase Reasoning Arc (Boundary A & Verbatim Boundary B Scoring)
Without seeing token text, Helium flagged two temporal regime shifts in every trace: **Boundary A** (entropy jump, dimming of `L00..L11` relative attention delta, vertical striping in `L23..L35` gates) and **Boundary B** (entropy collapse and heatmap smoothing). Table 2 scores Helium's **verbatim unmodified Boundary B estimates** from `repro/helium_blind_audit.md` against true `<|eom|>` (without retrospectively widening point estimates into intervals).

| Diagnostic Trace | Total `T` | Blind Boundary A Range | True `<\|eom\|>` | Verbatim Blind Boundary B (Error vs `<\|eom\|>`) | Post-Boundary-A Tokens (% of Think) | Mean Entropy $H$ (P1 $\rightarrow$ P2 $\rightarrow$ P3) |
|---|---:|---|---:|---|---:|---|
| `logic_01_knights` | 887 | `540–600` (mid `570`) | `796` | `810–825` (`+21.5` tok) | `226` (`28.4%`) | `0.266` $\rightarrow$ `0.553` (`2.08×`) $\rightarrow$ `0.120` |
| `code_01_rust_underflow` | 1000 | `560–666` (mid `613`) | `948` | `~920` *(spikes to ~970)* (`−28.0` tok) | `335` (`35.3%`) | `0.096` $\rightarrow$ `0.554` (`5.79×`) $\rightarrow$ `0.189` |
| `math_01_modexp` | 729 | `370–400` (mid `385`) | `719` | `~710` (`−9.0` tok) | `334` (`46.5%`) | `0.122` $\rightarrow$ `0.445` (`3.65×`) $\rightarrow$ `0.000` |
| `canary_01_bitwise` | 306 | `65–75` (mid `70`) | `289` | `~245` (`−44.0` tok) | `219` (`75.8%`) | `0.134` $\rightarrow$ `0.540` (`4.03×`) $\rightarrow$ `0.000` |
| **Pooled (`N = 2,922`)** | **2,922** | — | — | — | **1,114 (`40.5%`)** | **`0.163` $\rightarrow$ `0.518` (`3.18×`) $\rightarrow$ `0.128`** |

**Heuristic caveat on "Post-Boundary-A" tokens:** Defining Phase 2 as `[ba_mid, <|eom|>)` is a descriptive phase split, not a proof that every post-midpoint token is strictly dispensable. Specifically, in `canary_01_bitwise`, the visual midpoint is step `70`, whereas the first complete hexadecimal string (`0x24`) is emitted at step `78`—meaning the earliest post-midpoint tokens still finish writing the derivation before verification/rumination dominates. Proving exact dispensability requires a forced early-stop intervention.

Ranking all 52 layers by $|\overline{\text{gate}}_{\text{P2}} - \overline{\text{gate}}_{\text{P1}}|$ shows that Helium's blind #1 candidate site `L47` exhibits the largest Phase-1-to-Phase-2 gate shift in the network (`0.2465 → 0.2922`, $\Delta = +0.0457$, reverting to `0.2601` in Phase 3), followed by `L40` (`+0.0421`), `L37` (`+0.0327`), `L34` (`+0.0287`), and `L35` (`+0.0240`).

### 4.3 Blind Intervention Ranking vs. Published `Thinkingless` Sites
From stock heatmaps alone (`repro/helium_blind_audit.md:110-121`), Helium ranked candidate WSP sites as:
- **Safe / High-Leverage Core:** **`L47`** (Rank 1, `self_attn.gate_proj`), **`L27, L31, L35`** inside Band B5 (Rank 2, `gate_proj` primary, `o_proj` secondary), and **`L38/L39`** at the B6 boundary (Rank 3, `gate_proj`).
- **Structurally Hazardous / Off-Limits:** **`L06–L08`** (B2 rotation bottleneck), **`L03`** (`13.61×` gain ratio), **`L11`** (highway entry), and **`L51`** (terminal readout MLP spike).

Unblinding `Thinkingless` (`repro/adapters/thinkingless_meta.json`) showed its 11 sites span `L3, 7, 11, 15, 19, 23, 27, 31, 35, 39` (`o_proj`) + `L51` (`gate_proj`), with the largest single-layer norm on Helium's danger layer `L11` (`||BA||_F = 1.5285`) and zero edits on `L43` or `L47`. Accordingly, our tested 4-site treatment (`helium_b5b6_4`: `L27, L31, L35, L39` `o_proj`) comes from intersecting Helium's blind candidate layers with the projections actually present in `Thinkingless`—not from Helium proposing `o_proj` ahead of `L47.gate_proj`.

---

## 5. Eight-Arm Causal WSP Ablation (Including Matched 4-Site Control)

Using `repro/build_ablated_adapters.py`, we built four byte-preserved BF16 subsets from `thinkingless_peft` plus the matched 4-site orthogonal control `orth_b5b6_4` (`L27, L31, L35, L39`, `sum ||BA||_F = 2.7389` vs `2.7390`, `max |cos(B)| = 2.58e-5`). All 8 arms were evaluated across all 12 prompts at `high` and `low` effort (`192` generations total, greedy `T = 0`, `seed = 42`, `max_tokens = 2048`, `trunc = 0` on all 192 runs; `wsp_8arm_eval.json`).

![8-Arm Causal WSP Ablation Results](visuals/wsp_7arm_results.png)

### 5.1 Aggregate Results (`effort = high` and `effort = low`, `n = 12` prompts)

| Effort | Arm | Sites (Layers) | Size (KB) | $\sum \|BA\|_F$ | Acc | `trunc` | Mean Think | Mean Total | Δ vs Stock | Paired vs Stock (Raw / Holm $p$) | Paired vs `orth_b5b6_4` (Raw $p$) | Wall (s) | DFlash `avg_emit` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| `high` | `stock` | 0 | 0 | 0.00 | 12/12 | 0 | 560.3 | 609.5 | — | — | — | 292.3* | 5.705 |
| `high` | `orth_ctrl_11` | 11 (orth $B$) | 234 | 8.14 | 12/12 | 0 | 615.8 | 663.9 | **+8.9%** | 4W/8L (`0.388` / `1.00`) | 5W/6L/1T (`1.000`) | 336.7 | 5.030 |
| `high` | **`orth_b5b6_4`** | **4 (`L27,31,35,39`, orth)** | **85** | **2.74** | **12/12** | **0** | **577.0** | **617.3** | **+1.3%** | **4W/7L/1T (`0.549` / `1.00`)** | **—** | **350.2†** | **5.427** |
| `high` | `danger_only_4` | 4 (`L3,7,11,51`) | 85 | 2.98 | 12/12 | 0 | 541.2 | 585.8 | −3.9% | 7W/5L (`0.774` / `1.00`) | 7W/5L (`0.774`) | 273.0 | 5.277 |
| `high` | `helium_no_early_8` | 8 (`L15..39,51`) | 170 | 5.50 | 12/12 | 0 | 479.5 | 524.8 | −13.9% | 9W/3L (`0.146` / `0.73`) | 9W/3L (`0.146`) | 256.8 | 5.443 |
| `high` | `helium_safe_7` | 7 (`L15..39`) | 149 | 5.14 | 12/12 | 0 | 480.2 | 524.3 | −14.0% | 9W/3L (`0.146` / `0.73`) | 9W/3L (`0.146`) | 238.6 | 5.341 |
| `high` | **`helium_b5b6_4`** | **4 (`L27,31,35,39`)** | **85** | **2.74** | **12/12** | **0** | **474.2** | **513.7** | **−15.7%** | **10W/2L (`0.039` / `0.23`)** | **10W/2L (`0.039`)** | **224.6*** | **5.528** |
| `high` | `thinkingless_11` | 11 (`L3..39,51`) | 234 | 8.12 | 12/12 | 0 | 448.1 | 492.2 | **−19.3%** | **11W/1L (`0.006` / `0.044`)** | **11W/1L (`0.006`)** | 237.7 | 5.499 |
| `low` | `stock` | 0 | 0 | 0.00 | 11/12 | 0 | 121.9 | 198.8 | — | — | — | 79.3* | 6.163 |
| `low` | `orth_ctrl_11` | 11 (orth $B$) | 234 | 8.14 | 11/12 | 0 | 122.4 | 201.2 | +1.3% | — | — | 81.7 | 6.208 |
| `low` | `orth_b5b6_4` | 4 (`L27,31,35,39`, orth) | 85 | 2.74 | 11/12 | 0 | 122.2 | 196.2 | −1.3% | — | — | 107.2† | 6.083 |
| `low` | `thinkingless_11` | 11 (`L3..39,51`) | 234 | 8.12 | 11/12 | 0 | 120.2 | 198.8 | +0.0% | — | — | 81.5 | 6.380 |
| `low` | `helium_no_early_8` | 8 (`L15..39,51`) | 170 | 5.50 | 11/12 | 0 | 119.8 | 198.2 | −0.3% | — | — | 79.5 | 6.211 |
| `low` | `helium_safe_7` | 7 (`L15..39`) | 149 | 5.14 | 11/12 | 0 | 122.5 | 200.6 | +0.9% | — | — | 83.1 | 6.109 |
| `low` | `helium_b5b6_4` | 4 (`L27,31,35,39`) | 85 | 2.74 | **12/12** | 0 | 123.4 | 200.8 | +1.0% | — | — | 84.8* | 6.276 |
| `low` | `danger_only_4` | 4 (`L3,7,11,51`) | 85 | 2.98 | **12/12** | 0 | 124.5 | 199.0 | +0.1% | — | — | 81.1 | 6.489 |

*\*† Cross-session wall-time variance (do not rank wall times across sessions):* All 7 original arms ran interleaved in Session 1 (`wsp_7arm_eval.json`: `stock = 292.28 s` at `27.9 tok/s`, `helium_b5b6_4 = 224.62 s` at `30.6 tok/s`, `−23.15%` elapsed time vs Stock). `orth_b5b6_4` ran in the same-session 3-arm interleaved follow-up (`wsp_4site_control_eval.json`, Session 2), where `stock` and `helium_b5b6_4` reproduced **48/48 exact token counts, answers, and grades**, yet wall times shifted across sessions: **`stock` rose `292.28 → 301.38 s` (`+3.1%`, `27.9 → 26.5 tok/s`)**, while **`helium_b5b6_4` rose `224.62 → 280.48 s` (`+24.9%`, `30.6 → 23.9 tok/s`)**, alongside **`orth_b5b6_4 = 350.21 s` (`23.9 tok/s`)**. Within Session 2, `helium_b5b6_4` finished **`−19.91%` faster than `orth_b5b6_4`** (`280.48` vs `350.21 s`) and **`−6.93%` faster than `stock`** (`280.48` vs `301.38 s`, vs Session 1's `−23.15%`). Because no separate unchanged timing sentinel was bundled and cross-session throughput shifted up to `24.9%`, wall-time comparisons are valid only within a single interleaved session—never across sessions.

### 5.2 Category Breakdown (`effort = high`, Mean Total Tokens, All 8 Arms)

| Category (3 prompts each) | `stock` | `orth_ctrl_11` | `orth_b5b6_4` | `thinkingless_11` | `helium_no_early_8` | `helium_safe_7` | `helium_b5b6_4` | `danger_only_4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reasoning_logic` | 571 | 572 (+0%) | 609 (+7%) | 492 (−14%) | 540 (−5%) | 540 (−5%) | **497 (−13%)** | 539 (−6%) |
| `code_bug_diagnosis` | 810 | 946 (+17%) | 788 (−3%) | 686 (−15%) | 705 (−13%) | 706 (−13%) | **676 (−16%)** | 822 (+2%) |
| `math_algorithmic` | 726 | 711 (−2%) | 697 (−4%) | **459 (−37%)** | 474 (−35%) | 474 (−35%) | 508 (−30%) | 613 (−16%) |
| `concise_canary` | 331 | 427 (+29%) | 376 (+14%) | 331 (+0%) | 380 (+15%) | 378 (+14%) | 373 (+13%) | 368 (+11%) |
| **Non-Canary Multi-Step (9 prompts)** | **702** | **743 (+5.8%)** | **698 (−0.6%)** | **546 (−22.3%)** | **573 (−18.4%)** | **573 (−18.4%)** | **561 (−20.2%)** | **658 (−6.3%)** |

*(Exact unrounded 9-prompt non-canary means: `stock = 702.33`, `orth_b5b6_4 = 697.78`, `helium_b5b6_4 = 560.56`.)*

### 5.3 Four Causal Findings & Statistical Restraint
1. **Directional specificity holds under the matched 4-site control (with selection-sensitivity caveat):** At identical sites (`L27, L31, L35, L39`), identical size (`85 KB`), and matched individual site Frobenius norms (`0.466–0.947` per site; **sum of Frobenius norms across the 4 sites** `2.739` vs `2.739`; `cos_A = 0.723–0.909`, `max |cos_B| = 2.58e-5`), `orth_b5b6_4` produces no compression (`+1.3%` overall, `−0.6%` on 9 non-canaries; `p = 0.549` vs Stock). Directly paired against `orth_b5b6_4`, `helium_b5b6_4` cuts total tokens by `16.8%` (`−1,244` tokens, **`10W/2L`, exact two-sided `p = 0.0386`**, median `−104.5` tokens), sweeps **all `9/9` multi-step non-canaries (`p = 0.0039`)**, and finishes **`19.91%` faster in same-session wall time (`280.48 s` vs `350.21 s`)**. **Prompt-reuse sensitivity:** removing the 4 diagnostic stock X-Ray prompts leaves **8 untouched prompts**, on which `helium_b5b6_4` vs `orth_b5b6_4` is **`7W/1L` (exact two-sided `p = 0.0703`)**—the same directional trend, but just above `0.05` at `n = 8`.
2. **Helium's 4-layer core retains `81.7%` of full 11-site compression (`90.6%` on 9 non-canaries):** Across all 12 prompts, `(7314 − 6164) / (7314 − 5906) = 81.68%`; across 9 non-canaries, `90.56%`. In Session 1 (`wsp_7arm_eval.json`), `helium_b5b6_4` finished `23.15%` faster than Stock (`224.62 s` vs `292.28 s`) and `13.07 s` faster than 11-site `thinkingless_11` (`237.69 s`); in Session 2 (`wsp_4site_control_eval.json`), `helium_b5b6_4` finished `6.93%` faster than Stock (`280.48 s` vs `301.38 s`) and `19.91%` faster than `orth_b5b6_4` (`350.21 s`).
3. **Statistical multiplicity & accuracy bounds:** Table 5.1 reports both raw nominal two-sided sign-test p-values and Holm-Bonferroni adjusted p-values across the 7 comparisons vs Stock. Under Holm adjustment across all 7 arms vs Stock, `thinkingless_11` remains significant (`p_holm = 0.0444`), whereas `helium_b5b6_4` vs Stock (`p_raw = 0.0386`, `p_holm = 0.2314`) is nominal. On the primary matched 4-site comparison (`helium_b5b6_4` vs `orth_b5b6_4`, added as a follow-up control without a dated preregistered analysis plan), the unadjusted paired sign test is `p = 0.0386` (all 12, `10W/2L`), `p = 0.0039` (9 non-canaries, `9W/0L`), and `p = 0.0703` (8 untouched prompts, `7W/1L`). Similarly, `12/12` accuracy gives an exact two-sided 95% Clopper-Pearson binomial lower bound of `73.5%`—this suite checks deterministic regression, not broad benchmark parity. A nonsignificant result on `danger_only_4` (`−3.9%`, `p = 0.774`) shows lack of detected compression rather than proof of exact zero effect.
4. **Non-additive Band-B4 interference & effort-gating:** Adding `L15, L19, L23` onto `helium_b5b6_4` (`helium_safe_7`) *worsened* compression (`−14.0%` vs `−15.7%`, `+128` tokens). Adding `L51.gate_proj` (`helium_no_early_8` vs `helium_safe_7`) changed total output by just 5 tokens across 6,297 (`0.08%`). At `effort = low`, all 8 arms stayed within `±1.3%` of Stock (`196.2–201.2` tokens); `helium_b5b6_4` and `danger_only_4` scored `12/12` vs `11/12` on Stock and `orth_b5b6_4` (a single-item flip on `code_02_python_closure`, reported conservatively as zero low-effort regression).

---

## 6. Before-vs-After Causal X-Ray Diff & Matched-Prefix Verification

We captured 52-layer `--xray` traces (`S = 1` exact AR decode) on `logic_01_knights` and `math_01_modexp` for `thinkingless_11`, `helium_b5b6_4`, `orth_b5b6_4`, and `orth_ctrl_11` (`8` adapted traces + `2` Stock traces, `trunc = 0`, `100%` pass).

**Autoregressive (`AR`, `S = 1`) vs. Speculative DFlash-2 discrepancy:** Under greedy decoding, batched BF16 GEMM verification (DFlash-2) and single-token GEMV (`S = 1` AR) can break close logit ties differently and diverge substantially on individual prompts. In our traces, `stock` `math_01_modexp` changed from `729` (AR) to `811` (DFlash-2, `+82` tok); `orth_ctrl_11` `math_01_modexp` changed from `658` (AR) to `874` (DFlash-2, **`+216` tok**, flipping from shorter than Stock under AR to longer than Stock under DFlash-2); `orth_ctrl_11` `logic_01` changed by **`−38` tok (`862 → 824`)**; and `orth_b5b6_4` `math_01` changed from `759` (AR) to `658` (DFlash-2, `−101` tok). Single-prompt greedy AR traces therefore do not preserve exact DFlash-2 rankings; they are used strictly for identical-prefix internal-state comparisons below, while token-length conclusions rely on the 12-prompt DFlash-2 suite.

### 6.1 Blind VLM Confound Catch & Metric Definition
When `Gemini Helium` audited our initial full-trace pooled diff (`repro/helium_causal_diff_audit.md`), it flagged non-zero deltas in unedited `L00..L26` of `helium_b5b6_4`, exposing sequence-length / Phase-2 composition confounding. We therefore compute deltas strictly on the longest identical-input token prefix $[0, t_{\text{diverge}}]$ shared with Stock.

**Explicit metric parity (`per-head` vs. `head-averaged`):** Two distinct gate-shift estimators appear in the repro artifacts:
1. **Per-head `mean(|Δgate_h|)` (primary metric, `repro/render_causal_diff.py` → `causal_diff_stats.json` and `matched_prefix_causal.json["per_head_mean_abs_dgate"]`):** Takes absolute differences per head *before* averaging across the 32 heads, preventing opposite-sign heads from cancelling out.
2. **Head-averaged `mean(|Δ(mean_h gate_h)|)` (`repro/matched_prefix_causal_check.py` → `matched_prefix_causal.json["identical_input_mean_abs_delta"]`):** Averages across the 32 heads first, then takes absolute value.

Table 3 reports **both** estimators, **leading with the matched common-prefix (`N = 164`: `114` `logic_01_knights` + `50` `math_01_modexp`)** so all four arms are evaluated on the exact same token positions, alongside full per-arm identical-input prefixes (`191` vs `232`). **Indexing convention:** raw X-Ray frame `step` values are 1-based (matching Table 2); 0-based first divergence indices `113, 76, 181, 49` correspond to 1-based steps `114, 77, 182, 50` (each arm receives identical input through that step, giving `114/77` and `182/50` identical-input steps). All ratios are computed from unrounded float64 means (`repro/matched_prefix_causal_check.py`).

![Before-vs-After Causal 52-Layer X-Ray Diff with Zero-Confound Matched-Prefix Panel](visuals/xray_causal_diff.png)

| Metric (Strictly Identical Input Tokens, 2 Prompts) | `thinkingless_11` (11 sites) | **`helium_b5b6_4` (4 sites)** | **`orth_b5b6_4` (4 sites, orth)** | `orth_ctrl_11` (11 sites, orth) |
|---|---:|---:|---:|---:|
| Identical-input steps (`logic_01` / `math_01`, total $N$) | `114` / `77` (`191`) | **`114` / `77` (`191`)** | **`182` / `50` (`232`)** | `182` / `50` (`232`) |
| 1st greedy divergence (`logic_01_knights`, 1-based step / 0-based idx) | `step 114 (idx 113): "We" → "Let"` | **`step 114 (idx 113): "We" → "Let"`** | `step 182 (idx 181): " statement" → ":"` | `step 182 (idx 181): " statement" → ":"` |
| 1st greedy divergence (`math_01_modexp`, 1-based step / 0-based idx) | `step 77 (idx 76): " " → "100"` | **`step 77 (idx 76): " " → "100"`** | `step 50 (idx 49): " can" → " need"` | `step 50 (idx 49): " can" → " need"` |
| **Common-prefix (`N=164`)** per-head `L40..51 / L27..39` | `1.05×`* | **`1.76×`** (`1.7551`) | **`1.18×`** (`1.1829`) | `0.94×`* |
| **Common-prefix (`N=164`)** unedited `L47` signed `Δgate` | `+0.000793` | **`+0.000913`** | **`+0.000040`** (**`23.09×` smaller**) | `+0.000176` |
| **Common-prefix (`N=164`)** `L51` signed `Δ(\|\|attn\|\|/\|\|h_in\|\|)` | `−0.001034` *(direct `L51` edit)* | **`−0.000976` (`94.4%`, unedited)** | **`−0.000086`** (**`11.38×` smaller**, unedited) | `−0.000252` *(direct `L51` edit)* |
| **Full per-arm** `L00..L26` per-head `mean(\|Δgate_h\|)` | `0.000705` | **`0.000000`** | **`0.000000`** | `0.000358` |
| **Full per-arm** `L27..L39` per-head `mean(\|Δgate_h\|)` (edited core) | `0.003242` | **`0.000972`** | **`0.000561`** | `0.001224` |
| **Full per-arm** `L40..L51` per-head `mean(\|Δgate_h\|)` (late cascade) | `0.003512` (`1.08×`)* | **`0.001701` (`1.75×`)** | **`0.000651` (`1.16×`)** | `0.001148` (`0.94×`)* |
| **Full per-arm** head-averaged `L40..51 / L27..39` | `1.17×`* | **`1.80×`** | **`1.29×`** | `1.02×` (flat)* |
| **Full per-arm** unedited `L47` per-head `mean(\|Δgate_h\|)` | `0.005030` (#2) | **`0.002568` (#1)** | **`0.000901`** (`2.85×` smaller) | `0.001653` (#3) |
| **Full per-arm** unedited `L47` signed `Δgate` | `+0.000665` | **`+0.000816`** | **`+0.000039`** (**`20.94×` smaller**) | `+0.000246` |
| **Full per-arm** `L51` signed `Δ(\|\|attn\|\|/\|\|h_in\|\|)` | `−0.000921` *(direct `L51` edit)* | **`−0.000887` (`96.27%`, unedited)** | **`−0.000039`** (**`22.94×` smaller**, unedited) | `−0.000205` *(direct `L51` edit)* |

*\*Note: `thinkingless_11` and `orth_ctrl_11` directly edit `L51.gate_proj`, so their `L40..L51` band is not entirely unedited; both 4-site adapters (`helium_b5b6_4` and `orth_b5b6_4`) leave every layer in `L40..L51` completely unedited. Exact unrounded signed operands in `repro/xray/matched_prefix_causal.json`: common `N = 164` `L47 Δgate` `+0.000912519` vs `+0.000039520` (`23.09×`), `L51 Δ(||attn||/||h_in||)` `−0.000976058` vs `−0.000085776` (`11.38×`); full per-arm `191` vs `232` `L47 Δgate` `+0.000816459` vs `+0.000038995` (`20.94×`), `L51 Δ(||attn||/||h_in||)` `−0.000886897` vs `−0.000038668` (`22.94×`).*

### 6.2 Bounded Mechanistic Interpretation
Across these two prompts on identical input prefixes:
1. Both 4-site adapters leave serialized FP32 activations across `L00..L26` identically `0.000000` (equality at recorded telemetry precision). Yet `helium_b5b6_4` triggers the exact same first greedy divergence tokens as 11-site `thinkingless_11` (1-based steps `114` and `77`, 0-based indices `113` and `76`), while `orth_b5b6_4` matches `orth_ctrl_11`'s unrelated divergence steps (1-based steps `182` and `50`, 0-based indices `181` and `49`).
2. Comparing the two matched 4-site adapters (`helium_b5b6_4` vs `orth_b5b6_4`, both with zero edits in `L40..L51`) **strictly on the matched common prefix (`N = 164`)**, `helium_b5b6_4` produces a **`1.76×` late-to-core per-head gate amplification** (`1.75×` full-prefix) vs `1.18×` (`1.16×` full-prefix) for `orth_b5b6_4`, a **`23.09×` larger signed gate shift at unedited `L47`** (`+0.000913` vs `+0.000040`; `20.94×` on full per-arm prefixes), and an **`11.38×` larger `L51` attention-delta (`Δ(||attn||/||h_in||)`) suppression** (`−0.000976` vs `−0.000086`, retaining `94.4%` of `thinkingless_11`'s `−0.001034`; `22.94×` unrounded on full per-arm prefixes `191` vs `232`, retaining `96.27%` on their shared `191` positions). Meanwhile, `orth_ctrl_11` damps per-head (`0.94×`) and stays flat on head-averaged gates (`1.02×`).
3. **Boundary of inference:** These traces come from **two prompts** (`164` common / `191–232` per-arm correlated prefix steps, not independent samples). Because the `L51` attention-delta ratio shifts from `22.94×` (per-arm prefixes) to `11.38×` (matched `N = 164` prefix), leading with the common `N = 164` population avoids prefix-length sensitivity. A stronger downstream shift at `L47` is consistent with downstream propagation through the `L47` valve, but does not by itself prove causal mediation of token reduction without a direct intervention at `L47`.

---

## 7. Honest Negative Results & Falsifications

| Sub-Hypothesis Tested | Outcome | Exact Empirical Evidence (`FALSIFIED_BY`) |
|---|---|---|
| Pruned WSP compresses *all* prompt types including short factual canaries | **Falsified** | On `concise_canary` (`n = 3`), `helium_b5b6_4` averaged `+12.7%` tokens (`373` vs `331` Stock; `canary_01_bitwise` `306 → 428`, `canary_02_sql_null` `392 → 472`). Compression is concentrated on multi-step tasks (`−20.2%`). |
| Adding more safe-band layers (`L15, L19, L23`) monotonically improves compression | **Falsified** | `helium_safe_7` (`L15..39`) compressed *less* than `helium_b5b6_4` (`L27..39`) by `+128` tokens (`−14.0%` vs `−15.7%`). Band B4 interferes non-additively with Band B5+B6. |
| Single-prompt greedy `T = 0` checks match multi-prompt or DFlash-2 rankings | **Falsified** | Under `S = 1` AR `--xray`, `orth_ctrl_11` shortened `math_01_modexp` (`658` vs `729` Stock), whereas under DFlash-2 it lengthened the same prompt (`874` vs `811` Stock) and bloated the 12-prompt suite (`+8.9%`). |
| `thinkingless_11` leaves Phase 1 strictly untouched on `math_01_modexp` | **Partially Falsified** | Helium's causal diff audit observed earlier `H(t)` spikes (`t ~ 200–355`) under `thinkingless_11` relative to `stock`; `helium_b5b6_4` preserved a cleaner quiet start (`0..~290`). |
| Full-trace pooled `Δ gate_proj` isolates direct weight cascades | **Falsified** | Caught by blind Helium audit: unedited `L00..L26` showed non-zero deltas from length-composition shift. Fixed via identical-input matched-prefix measurement. |

---

## 8. Limitations & Future Work

1. **Suite size, prompt reuse, and decoding regime:** Our deterministic suite (`n = 12`, of which 4 prompts also served as stock X-Ray diagnostics) is far smaller than 373-problem benchmarks like GPQA-Diamond + LiveCodeBench v6 and uses greedy (`T = 0`) decoding. Evaluating `helium_b5b6_4` and `orth_b5b6_4` at `T = 0.6` on large held-out benchmarks in INT4 is an immediate next step.
2. **Single write-orthogonal control direction (with non-identical `lora_A`):** `orth_b5b6_4` tests one per-site norm-matched write-orthogonal, read-aligned direction derived deterministically from upstream `thinkingless_control` (`cos_A_vs_peft = 0.723–0.909`, `max |cos_B| = 2.58e-5`; upstream random seed absent). Strictly isolating write direction by holding `lora_A` identical across treatment and control—and testing an ensemble of `k >= 5` independent random orthogonal seeds—remains future work.
3. **Direct causal mediation at `L47`:** Because `L47` showed both the largest stock Phase-1-to-Phase-2 shift (`+0.0457`) and the largest unedited cascade peak (`0.002568`), testing a direct closed-form edit or ablation on `L47.self_attn.gate_proj` (and `L38 H23`) is required to establish whether `L47` mediates token compression.
4. **Why early layers (`L3, L7, L11`) still added `−3.6 pp` in the full 11-site adapter:** While `danger_only_4` alone showed no significant compression (`−3.9%`, `p = 0.774`), full 11-site `thinkingless_11` (`−19.3%`) avoided canary bloat (`+0.1%` vs `+12.7%` for `helium_b5b6_4`). Whether `L3/L7/L11` act as a short-prompt dampener when paired with `L27..L39` remains open.

---

## 9. Artifacts & Reproducibility

All code, raw X-Ray JSON traces, 85–234 KB PEFT adapters, provenance hashes, evaluation logs, and verbatim VLM audits are self-contained under this paper directory:

| Path | Contents |
|---|---|
| [`repro/adapters/PROVENANCE.md`](repro/adapters/PROVENANCE.md) | Upstream Hugging Face attribution (Apache 2.0) and SHA-256 digests for all adapters |
| [`repro/eval_suite.py`](repro/eval_suite.py) | 12-prompt mathematically verified oracle suite (4 categories × 3 prompts) |
| [`repro/capture_xray.py`](repro/capture_xray.py) | `b4d run --xray` 52-layer activation capture driver (`--b4d-bin`, `--model-dir`) |
| [`repro/render_xray_strips.py`](repro/render_xray_strips.py) | Neutral PNG renderer for `visuals/xray_stock_strips.png` & `visuals/xray_stock_layer_profiles.png` |
| [`repro/helium_blind_audit.md`](repro/helium_blind_audit.md) | Verbatim blind `Gemini Helium (High)` audit report |
| [`repro/analyze_boundary_signatures.py`](repro/analyze_boundary_signatures.py) | Verbatim blind prediction ledger & phase stats (`repro/xray/stock_high/helium_verification.json`) |
| [`repro/build_ablated_adapters.py`](repro/build_ablated_adapters.py) | Exact BF16 subset + matched 4-site `orth_b5b6_4` builder (`repro/adapters/ablation_manifest.json`) |
| [`repro/eval_harness.py`](repro/eval_harness.py) | Interleaved evaluation harness (`wsp_7arm_eval.json`, `wsp_4site_control_eval.json`, `wsp_8arm_eval.json`) |
| [`repro/analyze_eval.py`](repro/analyze_eval.py) | Category breakdown, paired sign tests, Holm adjustment (`repro/eval/wsp_8arm_analysis.json`) |
| [`repro/render_eval_charts.py`](repro/render_eval_charts.py) | Generates `visuals/wsp_7arm_results.png` (8-arm chart) |
| [`repro/matched_prefix_causal_check.py`](repro/matched_prefix_causal_check.py) | Per-head, head-averaged, and common-prefix matched-prefix check (`repro/xray/matched_prefix_causal.json`) |
| [`repro/render_causal_diff.py`](repro/render_causal_diff.py) | Generates `visuals/xray_causal_diff.png` & `repro/xray/causal_diff_stats.json` |
| [`repro/helium_causal_diff_audit.md`](repro/helium_causal_diff_audit.md) | Verbatim `Gemini Helium (High)` causal diff audit catching the pooled-length confound |

---

## References

1. **Meta AI (2026).** *Muse-Glimmer-1.5-30B* (52-layer hybrid SWA-2048/NoPE multimodal transformer with QAT INT4 `fractional_q4` and DFlash-2 speculative drafter). Hugging Face: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
2. **Ash Eriga (Dec 2026).** *Muse-Glimmer-1.5-30B-Thinkingless: Zero-Training Weight-Space Programming for Reasoning Efficiency.* Hugging Face: [`Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless`](https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless) (Apache 2.0).
3. **Zihan Qiu, Junyang Lin, et al. / Qwen Team (2025).** *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free.* NeurIPS 2025 Best Paper. [arXiv:2505.06708](https://arxiv.org/abs/2505.06708).
4. **Gongfan Fang, Xinyin Ma, and Xinchao Wang (2025).** *Thinkless: LLM Learns When to Think.* [arXiv:2505.13379](https://arxiv.org/abs/2505.13379).
5. **Abdelrahman Elsayed, Ahmed Heakl, Abdelrahman Shaker, Fahad Khan, and Salman Khan (Dec 2026).** *Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning.* [arXiv:2612.41432](https://arxiv.org/abs/2612.41432).
6. **Hyunjong Ok and Jaeho Lee (Nov 2026).** *Weight-Space Programming Doesn't Need Transformers.* [arXiv:2611.22055](https://arxiv.org/abs/2611.22055).
7. **Makoto Sato (Nov 2026).** *Weight-Space Programming Changes How an LLM Uses Python.* [arXiv:2611.20566](https://arxiv.org/abs/2611.20566).
