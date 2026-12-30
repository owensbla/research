# Post-Training Collapse, Global-NoPE `.b4g` Cartridges, and Local RLVR on Apple Silicon & Consumer GPUs

**Engine & Provenance:** `b4d`, a zero-dependency pure-Rust and raw Apple Metal inference and LoRA training engine (`owensbla/b4` commit `80e1531044086080d85fa4316fb1ec3d9b0f2992`, plus Apple M1 Max audit commit `4c9883b` and `b4d-core` commit `d8c7eddb6288284bcf3ae0b00761ea95b689b811`). Models evaluated: **Muse-Glimmer-1.5-30B-INT4 (`deep`)**, **Qwen4-35B-A3B (`fast`)**, and **Qwen3-4B** (consumer CUDA ablation). All archived aggregates and redacted per-case recovery outcomes are verified fail-closed via [`repro/verify_p3_data.py`](repro/verify_p3_data.py) -> [`repro/audit_summary.json`](repro/audit_summary.json).

---

## Abstract

Small-batch preference tuning (SFT+DPO) of local 30B-class coding models can improve single-turn benchmark accuracy while inducing three coupled failure modes: (1) **chain-of-thought (CoT) boundary collapse**, where non-thinking SFT+DPO overwrites the `</think>` exit transition (`100%`, `40/40` diff samples on `review-v1`); (2) **quality-filtered semantic diversity collapse** (`-25.6%` conditional TF-IDF diversity `D_c` and `-0.39` Vendi modes vs stock `deep` on 20 non-trivial prompts), contrasting with pure-SFT on diverse human messages (`ghost` LoRA, `+32.9%` unconditional `D_c`, `+19.6%` conditional `D_c`, though differing in base model, dataset, and task); and (3) **tool-use inertia**, where single-turn static review priors suppress autonomous execution of verification probes (`0` bash probes vs `4` for stock `Muse-Glimmer-1.5-30B-INT4` (`deep`) at `effort=low`).

We document three empirical findings from building and auditing local post-training pipelines in pure Rust+Metal (`b4d`) and consumer CUDA (`NVIDIA RTX 4070 (12 GB, Windows 11)`):
1. **Zero-Weight-Edit Global-NoPE `.b4g` Cartridges:** Exploiting hybrid SWA/Global-NoPE architectures (`Muse-Glimmer-1.5-30B-INT4`: 39 local SWA-2048 RoPE layers + 13 Global NoPE layers), we train `1.6–3.2 MB` differentiable KV prefixes injected into upper Global-NoPE layers (`--start-layer 15`, 10 layers). Across two 24-task unseen coding suites, individual `.b4g` cartridges beat stock on `pass@4` by **`+8.3 pp`** (`hull_hard`: `14/24 -> 16/24`) and **`+20.8 pp`** (`rust_metal`: `11/24 -> 16/24`, exact `5/24 = 20.83%`) while improving general perplexity (`5.3549–5.4194` vs historical external stock baseline `5.8448`) with zero base-weight edits. On a separate production monorepo suite, changing from `deep.b4g v1` (`17.0914` training-summary PPL) to `deep.b4g v2` (`5.8340` training-summary PPL) eliminated perplexity drift, **but four training variables changed simultaneously** (layer range `L3..51` vs `L15..51`, doc-seeding vs zero-init, `216` vs `128` prefix slots, and an unshuffled `RC`-first CE cursor in `v1`), while the downstream 24-diff task eval additionally ran under a `max_tokens=320` cap (five joint experimental differences overall; the eval cap affects downstream task scores, not training PPL); we therefore treat `17.09 -> 5.83` as an observational bundled ablation until a matched single-factor layer sweep is run.
2. **Partial Repair of `review` Collapse (496-Request Diversity Audit -> 142-Row CoT-Matched Recovery Run):** A 142-row native-Metal LoRA retrain (`36` steps, `17.30 GB` VRAM on Apple M4 Max) combining `<think>...</think>` traces (`38` rows), non-thinking replay (`64` rows), and multi-turn Code-Mode probe trajectories (`40` rows) reduced server-side EOS-trap rescue triggers at `effort=low` from `17/28` to `0/28` (`39.29% -> 100.0%` zero server rescue; `26/28 = 92.86%` emitted non-empty unrescued final answers, while literal `</think>` token emission is not recorded as a separate boolean field in the saved case schema), lifted `effort=low` clean restraint from `50.0% -> 100.0%` and `gh_strict_semantic` from `0.0% -> 50.0%`, and recovered autonomous tool-use probing (`0 -> 3` probes on a 6-bug fixture, matching stock `deep` recall per archived manual adjudication in `357.4s` vs `636–656s`). **Remaining regressions are reported openly:** `review-v2` violated the repository's `trunc=0` gate under both `effort=low` (`trunc_count = 4`, with `2/28` hitting the token cap inside `<think>` and emitting empty content) and `effort=off` (`trunc_count = 1`, vs `0` on `review-v1`), dropped `effort=low` rescued accuracy from `85.71%` (`24/28`) to **`82.14%` (`23/28`, `-3.57 pp`)**, halved `effort=off` `gh_strict_semantic` from `33.33%` (`2/6`) to **`16.67%` (`1/6`)**, and retained 2 legacy replay artifacts under `effort=off`. An uncapped re-evaluation and cleaned replay set are required before claiming complete recovery.
3. **Honest 8-Arm RLVR/DPO Ablation on `Qwen3-4B`:** Across `stock`, `RFT`, `DPO`, `iSDPO`, `iSDPO+KL`, `GRPO (no KL)`, `GRPO+Clip-Higher` (DAPO), and `Dr. GRPO+Clip-Higher` on `NVIDIA RTX 4070 (12 GB, Windows 11)`, GRPO variants lifted `rust_metal` `pass@1` by one task (`2/12 -> 3/12`, `16.7% -> 25.0%`, exact two-sided McNemar `p = 1.0`), and `Dr. GRPO+Clip-Higher` eliminated eval truncation (`trunc=0`). Crucially, `Qwen3-4B` logged `hull_hard_rows = 0` (`0/24` training tasks solved in the external rollout-mining log), leaving only `14` Rust rows (`7` GRPO groups / `42` rollouts) and `2` shared correct Rust tasks for diversity comparison; we treat this capability floor as a primary limitation rather than over-claiming RLVR rankings at 4B scale.

---

## 1. Prior Art and Exact Scope of Contribution

To avoid conflating reproduced primitives with novel findings, we explicitly attribute prior work:

- **Prefix KV Cartridges — Stanford Cartridges (Eyuboglu et al., 2025, `arXiv:2506.06266`):** Introduced optimizing synthetic KV-cache prefixes (`Cartridges`) via self-study / distillation as a memory-efficient alternative to full context or weight edits. **Our exact delta:** (a) restricting `.b4g` strictly to the **upper Global-NoPE layers** (`L15..51`, 10 of 52 layers) of a 3:1 hybrid SWA+NoPE architecture, where position-free attention makes prefix slots invariant to sequence length and allows `1.6–3.2 MB` zero-weight-edit artifacts; (b) documenting the bundled `v1 -> v2` perplexity drop (`17.09 -> 5.83`) along with its five confounds; (c) runtime multi-cartridge composition via `@<beta_shift>` log-mass shifts without weight merging; and (d) falsifying `.b4g` as an exact symbol lookup table (see [`symbolic-vs-continuous-agent-memory`](../../papers/symbolic-vs-continuous-agent-memory/paper.md)).
- **Quality-Filtered Post-Training Diversity Collapse (`arXiv:2604.16027`, *Where does output diversity collapse in post-training?*):** Formalized measuring diversity *conditioned on correctness* (`D_c`, `V_c`, `EAD` over valid samples) and showed that post-training diversity depends strongly on data composition, objective, and task. **Our exact delta:** an adapted local evaluation (using TF-IDF and character-shingle Vendi scores across `K=4` samples rather than the paper's embedding-model protocol) measuring `review-v1` (SFT+DPO, `-25.6%` conditional `D_c`, broken `</think>`, tool-use inertia) alongside `ghost` (pure-SFT on diverse human text, `+32.9%` unconditional `D_c` / `+19.6%` conditional `D_c`, `+0.65` Vendi modes), plus a 142-row recovery run (`review-v2`).
- **DAPO (Yu et al., 2025, `arXiv:2503.14476`) & Dr. GRPO (Liu et al., 2025, `arXiv:2503.20783`):** DAPO introduced asymmetric Clip-Higher (`eps_low=0.2, eps_high=0.28`) to mitigate entropy collapse in GRPO, and Dr. GRPO removed length and group-std normalization biases (`grpo_no_std=true`). **Our exact delta:** controlled single-GPU (`NVIDIA RTX 4070 (12 GB, Windows 11)`) implementation and honest 8-arm measurement alongside `RFT`, `DPO`, and compiler-error `iSDPO`, explicitly documenting the 4B capability floor.
- **Moonlight / Muon Optimizer (Jordan et al., 2024; Liu et al., 2025, `arXiv:2502.16982`):** RMS-matched Newton-Schulz orthogonalized updates (`0.2 * sqrt(d)`). We apply fixed Moonlight RMS scaling to LoRA adapters (`LoRA-Muon`) inside our pure-Rust Metal trainer (`b4d`).

---

## 2. Global-NoPE `.b4g` Cartridges: Zero-Weight-Edit Gains, Confounded Layer Ablation, and Gated Stacking

### 2.1 Architecture & Gradient Verification

`Muse-Glimmer-1.5-30B-INT4` (`deep`) uses a 3:1 hybrid attention schedule: 39 local Sliding-Window Attention (`SWA-2048`, RoPE $\theta = 500{,}000$) layers interleaved with **13 Global NoPE layers** (`n_kv_heads = 2`, `head_dim = 128`, layers `3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51`). Because Global NoPE layers apply no rotary phase, prepending $P$ learnable `(K_p, V_p, beta_p)` slots per head shifts attention mass cleanly via:

$$\text{Attn}(q) = \text{softmax}\!\left(\left[\frac{q K_p^\top}{\sqrt{d}} + \beta_p + \Delta\beta_{\text{gate}},\;\frac{q K_{\text{ctx}}^\top}{\sqrt{d}}\right]\right) \begin{bmatrix} V_p \\ V_{\text{ctx}} \end{bmatrix}$$

In external engine validation logs (not bundled as primary raw records in `repro/`), our Metal backward kernel (`gqa_nope_prefix_bwd` in `b4d`) passed CPU FP64 finite-difference verification (`max_rel_err`: `dBeta = 3.66e-7`, `dKp = 2.01e-7`, `dVp = 1.52e-7`, `dQ = 2.39e-7`), and exported `.b4g` artifacts matched training logits within `logit_max_abs_diff = 0.0058` (`BF16`).

### 2.2 Zero-Weight-Edit `.b4g` vs `LoRA-Muon` Shootout (`24` Unseen Tasks Each, `K=4`)

Training solely on self-generated compiler-error `iSDPO` rollouts (zero frontier teacher) across two frozen 24-task unseen benchmarks (`hull_hard` WGSL/Hull shader compiler tasks and `rust_metal` Rust+Metal kernels; stock general PPL `5.8448` is an external historical baseline recorded outside `repro/`):

| Domain (24 unseen, `K=4`) | Arm | Size | Weight Edits | `pass@1` | `pass@4` | General PPL |
| --- | --- | ---: | :---: | ---: | ---: | ---: |
| `hull_hard` | Stock `deep` (`Muse-Glimmer-1.5-30B-INT4`) | `0 MB` | None | `37.5%` (`9/24`) | `58.3%` (`14/24`) | `5.8448` |
| `hull_hard` | Arm B: `LoRA-Muon` (fixed RMS, `L16..51`) | `138 MB` | Yes | **`62.5%`** (`15/24`) | `62.5%` (`15/24`) | `5.8173` |
| `hull_hard` | Arm C: `.b4g` (`L15..51`, `252` slots) | **`3.2 MB`** | **Zero** | `50.0%` (`12/24`) | **`66.7%`** (`16/24`) | **`5.4194`** |
| `hull_hard` | Arm D: Unweighted stack (`rust,hull`) | `6.4 MB` | Zero | `37.5%` (`9/24`) | `58.3%` (`14/24`) | — |
| `rust_metal` | Stock `deep` (`Muse-Glimmer-1.5-30B-INT4`) | `0 MB` | None | `41.7%` (`10/24`) | `45.8%` (`11/24`) | `5.8448` |
| `rust_metal` | Arm B: `LoRA-Muon` (`L16..51`) | `138 MB` | Yes | `54.2%` (`13/24`) | `58.3%` (`14/24`) | `5.8586` |
| `rust_metal` | Arm C: `.b4g` (`L15..51`, `256` slots) | **`3.2 MB`** | **Zero** | `54.2%` (`13/24`) | `66.7%` (`16/24`) | **`5.3549`** |
| `rust_metal` | Arm D: Unweighted stack (`rust,hull`) | `6.4 MB` | Zero | `50.0%` (`12/24`) | **`79.2%`** (`19/24`) | — |

**Observations:**
- `LoRA-Muon` led `pass@1` on `hull_hard` (`+25.0 pp`, `9/24 -> 15/24`), while individual `.b4g` beat both stock and `LoRA-Muon` on `pass@4` across both domains (`+8.3 pp` on `hull_hard`, exact `2/24 = 8.33%`; **`+20.8 pp`** on `rust_metal`, exact `5/24 = 20.83%`) at **`43×` smaller artifact size** (`3.2 MB` vs `138 MB`) and **zero edits to base weights**.
- **Unweighted stacking causes asymmetric interference:** Concatenating `rust_metal.b4g` and `hull_hard.b4g` (Arm D) outperformed even the individual `.b4g` cartridge on `rust_metal` `pass@4` (`79.2%`, `19/24`), but diluted `hull_hard` back to stock (`37.5%` / `58.3%`). Individual `.b4g` therefore does not strictly beat stacked `Arm D` on `rust_metal` `pass@4`, though unweighted stacking is unsafe for multi-domain composition because of the `hull_hard` regression.
- **Live 4-step `TTT-Cartridge` falsified (external historical record):** Attempting 4 steps of test-time cartridge refinement on `0/4`-failing `hull_hard` tasks rescued **`0/4`** at ~`290 s`/task.

### 2.3 Observational `v1 -> v2` Perplexity Cliff (Bundled Training Confounds Disclosed) and `@<beta_shift>` Gated Composition

In our 24-diff production code-review suite on `Monorepo-7.5K` (a 7,501-file TypeScript/Rust production monorepo), `deep.b4g v1` recorded **`17.0914`** general perplexity in its training summary (vs external historical stock baseline `5.8448`) and dropped clean specificity to `2/12` (`10` false positives). Rebuilding the cartridge as `deep.b4g v2` recorded **`5.8340`** training-summary perplexity and restored `pass@1 = 75.0%` (`pass@3 = 95.8%`):

| `Monorepo-7.5K` `.b4g` Config (24 diffs, capped `320`) | Global Layers | Init | Prefix Slots | CE Cursor | Train-Summary PPL | `pass@1` | `pass@3` | Clean Spec (FP) |
| --- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: |
| Stock `deep` (capped `320` run) | — | — | `0` | — | `5.8448`* | `75.0%` (`18/24`) | `87.5%` (`21/24`) | `7/12` (`5` FP) |
| `deep.b4g` v1 (`L3..51`) | `13` | Doc-seeded | `216` | Unshuffled `RC`-first | **`17.0914`** | `58.3%` (`14/24`) | `91.7%` (`22/24`) | `2/12` (`10` FP) |
| **`deep.b4g` v2 (`L15..51`)** | **`10`** | **Zero-init** | **`128`** | Balanced | **`5.8340`** | `75.0%` (`18/24`) | **`95.8%`** (`23/24`) | `7/12` (`5` FP) |

*\*Stock `5.8448` PPL is an external historical baseline; `17.0914` (`v1`) and `5.8340` (`v2`) come from the training summaries bundled in `repro/audit_summary.json`.*

**Explicit Confound Disclosure (Why `17.09 -> 5.83` Is Not Yet an Isolated Layer-Placement Proof):**
Comparing `v1` against `v2` simultaneously changed **four training variables** (plus a downstream eval cap, all five tracked in `repro/audit_summary.json` under `b4g_layer_ablation_monorepo.v1_to_v2_confounds`):
1. **Layer placement:** `L3..51` (13 Global-NoPE layers, including early `L3, L7, L11`) vs `L15..51` (10 upper layers).
2. **Initialization:** Document-seeded KV prefixes (`v1`) vs zero-initialized prefixes (`v2`).
3. **Prefix capacity:** `216` prefix slots (`v1`) vs `128` slots (`v2`).
4. **Training data order:** An unshuffled `RC`-first cross-entropy cursor (`v1`) vs balanced ordering (`v2`).
5. **Downstream evaluation cap (affects task scores, not training PPL):** Both `v1` and `v2` ran the 24-diff review eval under a `max_tokens=320` cap (later retired as an eval defect in [`falsified-by-agentic-rnd`](../falsified-by-agentic-rnd/note.md); uncapped stock `deep` at `effort=low` reached `22/24 = 91.7%`, `0` FP, `F1=0.9091`). A downstream eval token cap cannot explain training-summary perplexity, so the `17.0914 -> 5.8340` PPL drop is confounded specifically by the four training-side changes above.

Accordingly, the `17.0914 -> 5.8340` drop is an **observational bundled ablation** across those four training changes (and five total differences across the full suite). Isolating how much of the perplexity spike is caused specifically by `L3, L7, L11` versus doc-seeding or slot count requires a matched single-factor sweep (holding zero-init, `128` slots, cursor order, and uncapped evaluation constant while toggling `L3..11`), which remains open work.

To address multi-cartridge dilution and runtime overhead, we added two engine upgrades (separating kernel microbenchmark speed from task-level stacking behavior):
1. **Kernel microbenchmark (`gqa_nope_prefix_fwd_v2`):** Zero-barrier `bfloat4` vectorized `4×`-unrolled online softmax kernel achieving **`5.03×` speedup** (`610.2 µs -> 121.2 µs` at `P=257, S=1025`, `max_bf16_diff = 0.0`).
2. **Task-level `@<beta_shift>` gating (`8`-task `hull_hard` idle-GPU A/B):** Shifting inactive cartridges by `-12.0` nats (`hull@0.0,rust@-12.0`) prevented the Arm D dilution: `gated_stack_v2` **tied** `single_b4g_v2` identically (`5/8 pass@1`, `8/8 pass@4`, `19/32 ok`) vs Stock (`2/8 pass@1`, `7/8 pass@4`, `16/32 ok`), at `31.1 agg tok/s` (`209.3 s` wall vs `226.8 s` for `single_b4g_v2` and `152.8 s` for Stock).

---

## 3. Diagnosis & Partial Repair of Post-Training Collapse

### 3.1 The 496-Request Review-Adapter Diversity Audit (Scrubbed Aggregates Bundled in `repro/audit_summary.json`)

Adapting the quality-filtered diversity framework of `arXiv:2604.16027` to local TF-IDF and character-shingle Vendi metrics (`K=4, T=0.6, top_p=0.95`, seeds `42..45`), we ran **`496` total requests** on Apple M1 Max (64 GB) (`b4d` commit `4c9883b`): `336` review requests (`28` prompts × `4` seeds × `3` arms) comparing `review-v1` (SFT+DPO on `Muse-Glimmer-1.5-30B-INT4`) against stock `deep` (`effort=low`), plus `160` voice requests (`20` prompts × `4` seeds × `2` arms) comparing `ghost` (pure SFT on `Qwen4-35B-A3B`) against stock `fast`. All scrubbed aggregates are stored in `repro/audit_summary.json` under `diversity_audit_496`.

| Arm (`review` non-trivial 20-prompt controlled subset; `</think>` trap counted over all 28 × 4 = 112) | `acc@1` (20) | `pass@4` (20) | `EAD(1..4)` | `D_c` cond (TF-IDF) | `V_c` cond (Vendi / 4) | `</think>` Trapped (`all 28`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `review-v1` (`effort=off`) | `98.75%` | `100.0%` | `0.4979` | `0.3996` (`-25.6%`) | `2.32` (`-0.39`) | `0/112` |
| `review-v1` (`effort=low`, rescued `<think>`) | `96.25%` *(raw `all-28`: `44.64%`)* | `100.0%` *(raw `all-28`: `60.71%`)* | `0.5356` | `0.4289` | `2.40` | **`59/112` (`52.7%`; `40/40` diffs)** |
| Stock `deep` (`Muse-Glimmer-1.5-30B-INT4`, `effort=low`) | `82.50%` | `95.0%` | **`0.6319`** | **`0.5369`** | **`2.71`** | `0/112` |

*(Across all 28 prompts, stock `deep_low` also beat `review_off` on unconditional `D_c` [`0.3377` vs `0.2765`] and `V_c` [`1.97` vs `1.92`], while `review_off` had higher headline `acc@1` [`99.11%` vs `77.68%`].)*

| Arm (`ghost` 20 prompts × 4 seeds = 80/arm) | Voice Adherence | Mean Words (Gold `33.4`) | No-Apos Neg Contractions | `EAD(1..4)` | `D_c` uncond / cond | `V_c` uncond / cond |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`ghost` LoRA (Pure SFT, `Qwen4-35B-A3B`)** | **`97.50%`** | **`28.8`** | **`87.5%`** (`28/32`) | **`0.6645`** | **`0.5274` / `0.5274`** | **`2.90` / `2.90`** |
| Stock `fast` (`Qwen4-35B-A3B`, system prompt) | `83.75%` | `60.0` | `67.7%` (`21/31`) | `0.6013` | `0.3969` / `0.4410` | `2.25` / `2.50` |

**Three coupled failure mechanisms diagnosed in `review-v1` (with explicit audit confounders):**
1. **Empty Final Content Under Thinking (`</think>` Historical Inspection Note):** When `reasoning_effort="low"` was enabled on `review-v1` (trained exclusively on non-thinking SFT+DPO targets), **`59/112` (`52.7%`)** of all completions — and **`40/40` (`100%`)** of diff prompts (`turning_point_diff` `16/16` + `gh_heldout_buggy` `24/24`) — returned empty final `message.content == ""` in `repro/audit_summary.json`. *(Historical inspection note: raw live-debugging traces showed the `FLAG:` verdict emitted inside `<think>` followed by EOS without closing `</think>`, though the scrubbed `audit_summary.json` archive preserves only the `59/112` and `40/40` empty-content counts and does not bundle raw token sequences.)*
2. **Observational Contrast Between `review-v1` (SFT+DPO) and `ghost` (Pure SFT):** On the 20 non-trivial review prompts (where the conditional diversity filter used the permissive non-empty/format-passing rubric rather than strict semantic grading), `review-v1` (`effort=off`) lost `-25.6%` conditional `D_c` (`0.5369 -> 0.3996`) relative to stock `deep` (`effort=low`) and emitted memorized boilerplate on `gh-heldout-02`; this conditional diversity drop does not by itself establish semantic validity. Conversely, pure-SFT `ghost` on diverse authentic human messages **increased** `D_c` by `+32.9%` unconditionally (`0.3969 -> 0.5274`; `+19.6%` conditionally, `0.4410 -> 0.5274`) and `V_c` by `+0.65` unconditional modes (`+0.40` conditional) with `0.0%` duplicate pairs. **Confounder disclosure:** This observational contrast does **not** isolate DPO as the sole causal driver — `review_off` vs `deep_low` differs in reasoning effort (`off` vs `low`), and `ghost` vs `review` differs in base model (`Qwen4-35B-A3B` vs `Muse-Glimmer-1.5-30B-INT4`), dataset, and task.
3. **Tool-Use Inertia (2×2 A/B on 6-Bug Fixture):** On a read-only 3-file fixture (`brdf_ggx.mjs`, `map_detect.mjs`, `ntc_adam.wgsl`, 6 seeded P1/P2 bugs) evaluated inside `pi` (an interactive CLI coding agent harness with read/bash tools), `review-v1` under a standard review prompt executed **`0` bash probes** (`2` turns, static read -> verdict) and caught only `2.0/6` bugs (`+0.5` partial, `2` FPs), whereas stock `deep` (`effort=low`) autonomously executed `4` probes and caught `4/6` (`2` FPs). Adding an explicit mandatory-probe prompt broke `review-v1`'s inertia (`10` probes, `4/6` caught, `1` FP, `490.5s` vs `636–656s` for stock `deep`), showing the probing capability remained latent in the weights but was suppressed by the single-turn SFT+DPO prior.

### 3.2 The 142-Row CoT-Matched Native-Metal Recovery Run (`review-v2`) & Open Regressions

To repair all three defects without sacrificing `clean_restraint`, we constructed a **142-row** dataset:
- **Component A (`38` rows):** CoT `effort=low` reviews with explicit `<think>...</think>` closure distilled on Apple M1 Max (64 GB).
- **Component B (`64` rows):** Non-thinking `effort=off` replay preserving `OK: NO_COMMENT` restraint and terse ASD-STE100 format.
- **Component C (`40` rows, `20` unique):** Multi-turn Code-Mode probe trajectories (`read` -> `node -e` / `cargo test` falsification probe -> verified finding).

Trained natively in Rust+Metal (`b4d train-lora`, `start_layer=16`, `rank=16`, `alpha=32`, `lr=3e-5` cosine with `5` warmup steps, `36` steps, `111,934` tokens, `43.86 tok/s`, peak Metal VRAM **`17.30 GB`**, `verify_hotswap_ms=0.016 ms`, `verify_logit_max_abs_diff=0.0066`):

| Metric (`28`-prompt A/B suite + 6-bug multi-turn fixture) | `review-v1` (`off` / `low`) | **`review-v2` (`off` / `low`)** | Delta (`off` / `low`) |
| --- | :---: | :---: | :---: |
| Zero server EOS rescue (`1 - rescued/28`, see definition below) | `100.0%` / `39.29%` (`17` rescued) | `100.0%` / **`100.0%` (`0` rescued)** | `0.0 pp` / **`+60.71 pp`** |
| **Non-empty unrescued final answer (`28` prompts)** | `28/28` (`100%`) / `11/28` (`39.29%`) | `28/28` (`100%`) / **`26/28` (`92.86%`)** | `0` / **`+15` (`+53.57 pp`)** |
| Unrescued headline accuracy (`28` prompts) | `100.0%` (`28/28`) / `39.29%` (`11/28`) | `100.0%` (`28/28`) / **`82.14%` (`23/28`)** | `0.0 pp` / **`+42.86 pp`** *(exact `12/28`)* |
| Accuracy after server rescue (`28` prompts) | `100.0%` / `85.71%` (`24/28`) | `100.0%` / `82.14%` (`23/28`) | `0.0 pp` / **`-3.57 pp` (REGR.)** |
| `clean_restraint` (`6` clean snippets) | `100.0%` / `50.0%` | `100.0%` / **`100.0%`** | `0.0 pp` / **`+50.0 pp`** |
| **`gh_strict_semantic` (strict bug match, `6` PR diffs)** | **`33.33%` (`2/6`)** / `0.0%` (`0/6`) | **`16.67%` (`1/6`)** / **`50.0%` (`3/6`)** | **`-16.67 pp` (REGR.)** / **`+50.0 pp`** |
| **Length truncations (`finish="length"`, gate: `0`)** | **`0`** / **`0`** | **`1` (REGR.)** / **`4` (REGR.)** | **`+1` (FAIL)** / **`+4` (FAIL)** |
| Diversity `K=2` `effort=low` `EAD` (Expectation-Adjusted Distinct) | `0.7229` | **`0.7422`** | `+0.0193` |
| Autonomous bash probes (standard prompt, no forcing)* | `0` probes (`2.0/6` bugs, `289.3s`) | **`3` probes (`4/6` seeded + bonus, `357.4s`)** | **`0 -> 3` probes** |

*\*Probe call counts and wall times come from archived telemetry; seeded-bug catches (`2.0/6` vs `4/6`) are tagged `historical_manual_adjudication` in `repro/audit_summary.json` and are not auto-attached during telemetry rebuilds.*

**Exact Distinction Between Three Closure Events (Zero Server Rescue vs. Non-Empty Answer vs. Literal `</think>` Token):**
We explicitly separate three distinct events rather than conflating them:
1. **Zero server EOS rescue (`28/28 = 100.0%`):** In the evaluation harness, `native_cot_closure_pct = 100 * (28 - rescued_count) / 28` measures absence of the `review-v1` EOS-trap failure (`finish="stop"` with empty content, triggering server-side rescue from `<think>`). `review-v2` at `effort=low` reduced rescue triggers from `17/28` to **`0/28` (`100.0%`)**.
2. **Non-empty unrescued final answer (`26/28 = 92.86%`):** Counting prompts that emitted non-empty `content` without rescue yields **`26/28` (`92.86%`)** on `review-v2` `effort=low`: `24` prompts stopped normally (`finish="stop"`), `2` prompts (`gh-heldout-01, 02`) emitted non-empty answers before hitting `finish="length"`, and **`2` prompts (`gh-heldout-04, 05`) exhausted the eval token cap inside `<think>` (`finish="length"`, `nonempty_unrescued = false`)**.
3. **Literal `</think>` token observation (unrecorded in saved schema):** The saved `case_outcomes` schema in `repro/audit_summary.json` records `id`, `track`, `finish`, `rescued`, `has_reasoning`, `nonempty_unrescued`, `ok_unrescued`, and `ok_with_rescue`, but does **not** store a separate boolean for literal `</think>` token observation. We therefore report `28/28` zero server rescue and `26/28` non-empty unrescued answers rather than claiming `100%` literal `</think>` closure.

**Open `review-v2` Regressions (Why Recovery Is Partial, Not Complete):**
1. **Violation of the `trunc=0` hard gate at BOTH effort levels:** `review-v2` logged **`trunc_count = 4`** under `effort=low` (`gh-heldout-01, 02, 04, 05`) AND **`trunc_count = 1`** under `effort=off` (`gh-heldout-01`, vs `0` on `review-v1`). Because `review-v1` had `trunc=0` at both efforts, `review-v2` regressed length compliance under the eval cap and violates `APPROACH.md`'s `trunc=0` gate.
2. **Rescued-accuracy drop at `effort=low` (`24/28 -> 23/28`, `-3.57 pp`):** While unrescued accuracy jumped `11/28 -> 23/28` (`+42.86 pp`), total accuracy including server rescue slipped by one case from `85.71%` (`24/28`) on `review-v1` to **`82.14%` (`23/28`)** on `review-v2` (driven by the truncated empty-content cases).
3. **Halving of `effort=off` strict semantic accuracy (`33.33% -> 16.67%`):** On the 6 held-out PR diffs under `effort=off`, `review-v2` dropped from `2/6` (`33.33%`) to `1/6` (`16.67%`) strict bug matches while still scoring `100%` on the lax `FLAG:` headline metric — showing that adding CoT and multi-turn traces shifted real bug-diagnosis capacity into `effort=low` (`0/6 -> 3/6`) while degrading non-thinking `effort=off` precision.
4. **Legacy replay artifacts under `effort=off`:** `review-v2` still leaked a memorized screenshot tag on `gh-heldout-06` and a literal template stub on `ho-02`.

Cleaning Component B replay rows and re-running the full 28-prompt suite **uncapped (`trunc=0`)** are required before claiming complete repair.

---

## 4. Honest 8-Arm RLVR/DPO Ablation on `Qwen3-4B` (`NVIDIA RTX 4070 (12 GB, Windows 11)`)

To test whether DAPO Clip-Higher (`arXiv:2503.14476`) or Dr. GRPO length/std debiasing (`arXiv:2503.20783`) outperforms `RFT`, `DPO`, and `iSDPO` on verifiable coding tasks, we ran an 8-arm controlled ablation on `Qwen/Qwen3-4B` (`4-bit QLoRA`, `K=4`, `36` unseen eval tasks = `24` `hull_hard` + `12` `rust_metal`):

| Arm | `all pass@1` | `all pass@4` | `rust pass@1` | `hh pass@4` | `trunc` | `V_c` (valid) | `D_c` struct | Gen PPL | Train Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stock` | `5.6%` | `8.3%` | `16.7%` (`2/12`) | `4.2%` | `1` | `1.1127` | `0.0000` | `18.138` | — |
| `rft` (CE on solved) | `5.6%` | `8.3%` | `16.7%` (`2/12`) | `4.2%` | **`0`** | **`1.1875`** | **`0.1422`** | `17.756` | `31.2s` |
| `dpo_rev` (`beta=0.1`) | `5.6%` | `5.6%` | `16.7%` (`2/12`) | `0.0%` | `1` | `1.0000` | `0.0000` | `18.068` | `65.0s` |
| `isdpo` (err-ctx self-distill) | `5.6%` | `5.6%` | `16.7%` (`2/12`) | `0.0%` | `1` | `1.1127` | `0.0000` | `17.243` | `41.0s` |
| `isdpo_kl` (`kl=0.3`) | `5.6%` | `5.6%` | `16.7%` (`2/12`) | `0.0%` | `2` | `1.0000` | `0.0000` | `17.173` | `47.4s` |
| `grpo_nokl` (`clip=0.2`) | **`8.3%`** | **`11.1%`** | **`25.0%`** (`3/12`) | `4.2%` | `2` | `1.0000` | `0.0000` | `17.967` | `97.0s` |
| `grpo_cliphigher` (`0.2/0.28`) | **`8.3%`** | `8.3%` | **`25.0%`** (`3/12`) | `0.0%` | `2` | `1.0742` | `0.1357` | `18.018` | `97.2s` |
| `dr_grpo_cliphigher` (`no_std`) | **`8.3%`** | `8.3%` | **`25.0%`** (`3/12`) | `0.0%` | **`0`** | `1.0742` | `0.1357` | `17.967` | `93.3s` |

*\*Per-arm `Train Time` values (`31.2s..97.2s`) are external historical training-log records (tagged `historical_external_log` in `repro/audit_summary.json`); all eval accuracy, `trunc`, `V_c`, `D_c`, and PPL values come from the archived eval summary JSONs.*

### Critical Limitation: The `Qwen3-4B` Capability Floor

Dataset inspection exposes a severe experimental floor (with `hull_hard_rows = 0`, `rft_isdpo_rows = 14`, `dpo_pairs = 14`, `grpo_groups = 7`, `grpo_rollouts = 42` verified in `repro/audit_summary.json`, and `hull_hard_tasks_total = 24` tagged `historical_external_log`):
- **Zero `hull_hard` training rows (`hull_hard_rows = 0`):** Every arm trained exclusively on Rust tasks (`14` rows for RFT/iSDPO and `14` preference pairs for DPO; `7` GRPO groups totaling `42` rollouts). Per external historical rollout-mining records, `Qwen3-4B` solved `0/24` `hull_hard` training tasks.
- **Statistically weak 1-task shift:** The headline `rust_metal` `pass@1` gain (`16.7% -> 25.0%`) is literally **one task** (`2/12 -> 3/12`, exact two-sided McNemar `p = 1.0`), and all valid-rollout `V_c`/`D_c` metrics rest on only `2` shared solved Rust tasks (`rust_ev23_bf16_dot_f32` and `rust_ev24_ceil_div_grid` in the external eval log).
- **Reported negative teacher gain at 4B:** The external `iSDPO` training log recorded `base_nll = 0.0439` vs `teacher_nll = 0.1611` (`teacher_gain_nats = -0.1171`), suggesting that prepending compiler errors at 4B capacity degraded rather than sharpened the teacher distribution.

Accordingly, the 8-arm ablation is strictly a small-N diagnostic showing the 4B competence floor, not a statistically significant ranking of RLVR algorithms. Scaling the same 8-arm harness to a model above the `hull_hard` floor — such as `Qwen4-35B-A3B` (`fast`), which reaches **`pass@4 = 41.7%` (`10/24`; `pass@1 = 33.3%`, `8/24`)** stock uncapped and `pass@4 = 66.7%` (`16/24`) after `LoRA-Muon` with `trunc = 0` (`repro/audit_summary.json`) — is required before drawing general RLVR rankings.

---

## 5. Limitations & Open Work

1. **Confounded `L3..11` vs `L15..51` cartridge comparison:** As detailed in §2.3, `v1` and `v2` differed across 4 training variables (layer range, initialization, prefix length, CE cursor order) that confound the `17.0914 -> 5.8340` training-summary PPL drop, plus a `max_tokens=320` eval cap on downstream task scores. A matched single-factor layer sweep is required to isolate the effect of `L3..11`.
2. **Incomplete `review-v2` repair (`trunc > 0`, rescued-accuracy dip, and `effort=off` regressions):** `review-v2` logged `trunc=4` (`2` empty-content inside `<think>`) and a `24/28 -> 23/28` (`-3.57 pp`) rescued-accuracy drop at `effort=low`, logged `trunc=1` at `effort=off`, halved `effort=off` `gh_strict_semantic` (`33.33% -> 16.67%`), and retained 2 replay artifacts. An uncapped (`trunc=0`) re-evaluation after cleaning Component B is required.
3. **Observational diversity contrast:** In the 496-request audit, `review_off` vs `deep_low` differs in reasoning effort and `ghost` vs `review` differs in base model, dataset, and task; it does not isolate DPO in a single-factor controlled experiment.
4. **Single-seed / small-N suites and 4B RLVR floor:** The `.b4g` shootout (`24` unseen tasks/domain), recovery eval (`28` prompts + `1` 6-bug fixture), and 4B RLVR suite (`1`-task `rust_metal` shift, `hull_hard_rows = 0`) lack multi-seed statistical significance bounds.
5. **Qwen4 `.b4g` architectural scope:** Position-free `.b4g` slots rely on Glimmer's Global NoPE layers; architectures with RoPE on global attention layers (such as `Qwen4-35B-A3B`) require RoPE-aware or Attention-Matching `.b4c` cartridges ([`symbolic-vs-continuous-agent-memory`](../../papers/symbolic-vs-continuous-agent-memory/paper.md)).

---

## References

- Eyuboglu et al. (2025). *Cartridges: Lightweight and general-purpose long context representations via self-study.* (`arXiv:2506.06266`)
- *Where does output diversity collapse in post-training?* (`arXiv:2604.16027`). Quality-filtered semantic diversity (`D_c`, `V_c`, `EAD`) under post-training.
- Yu et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale.* (`arXiv:2503.14476`)
- Liu et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO). (`arXiv:2503.20783`)
- Jordan et al. (2024) & Liu et al. (2025). *Muon is Scalable for LLM Training.* (`arXiv:2502.16982`)
