# Post-Training Collapse and Global-NoPE `.b4g` Cartridges

> **Plain-English Edition (ASD-STE100)** — For full equations, confound tables, prior-art citations, and machine-verified data, see [`note.md`](note.md) and [`repro/`](repro/).

![Retraining eliminates server rescues (39.3% to 100%) and restores 26/28 non-empty answers. Upper-layer Global-NoPE prefixes keep perplexity below 6 and lift Rust Metal pass@4.](visuals/collapse_and_nope_cliff.gif)

[Static PNG](visuals/collapse_and_nope_cliff.png) · [Hull source](visuals/collapse_and_nope_cliff.hull)

## What We Tested and What Happened

Fine-tuning a 30B local coding model with short preference pairs (SFT+DPO) raised its single-turn test score, but broke three other behaviors.

We ran these audits with `b4d` (a pure-Rust and Apple Metal inference and LoRA training engine) on **Muse-Glimmer-1.5-30B-INT4 (`deep`)** and **Qwen4-35B-A3B (`fast`)**:

1. **Empty final output under thinking (`</think>` historical inspection note):** Reasoning models write hidden scratchpad notes inside `<think>...</think>` tags before giving a final answer. When thinking was enabled on our `review-v1` adapter, it returned empty final content on **100% of code-diff samples (`40/40`)** and **52.7% of all samples (`59/112`)** in `repro/audit_summary.json`. *(Historical inspection note: during live debugging, those runs wrote the verdict inside the scratchpad and hit EOS without emitting `</think>`; the saved aggregate JSON records the `59/112` and `40/40` empty-content counts without raw token sequences.)*
2. **Lower answer diversity:** We adapted the quality-filtered diversity audit from `arXiv:2604.16027` across 496 requests (`D_c`: lexical diversity across valid answers; `V_c`: effective distinct answer modes). On 20 non-trivial review prompts (filtered by the permissive non-empty/format-passing rubric rather than strict semantic grading), `review-v1` (`effort=off`) had **`-25.6%` lower conditional `D_c`** (`0.3996` vs `0.5369`) than stock `deep` (`effort=low`). By contrast, a pure-SFT personal writing adapter (`ghost` on `Qwen4-35B-A3B`) had **`+32.9%` higher unconditional `D_c`** (`+19.6%` conditional) than stock `fast`. *(Caveat: these two comparisons differ in reasoning effort, base model, dataset, and task, so they are observational rather than an isolated DPO ablation, and the permissive conditional filter does not by itself establish semantic validity.)*
3. **Suppressed tool use:** Inside `pi` (an interactive CLI coding agent with read and bash tools), `review-v1` ran **`0` bash checks** on a 6-bug test fixture and caught only `2/6` bugs. Stock `deep` (`effort=low`) ran `4` bash checks on its own and caught `4/6`.

## Two Fixes and Their Honest Limits

- **Zero-weight-edit `.b4g` cartridges (Global-NoPE KV prefixes):** `Muse-Glimmer-1.5-30B-INT4` has 13 Global-NoPE layers (global attention layers without rotary position encodings). Instead of changing model weights, we trained `3.2 MB` Key-Value prefixes injected into the upper 10 Global-NoPE layers (`L15..51`) using self-generated compiler-error distillation (`iSDPO`). On 24 unseen tasks per domain, `.b4g` lifted `pass@4` by **`+8.3 pp`** on `hull_hard` (WGSL/Hull shader tasks: `14/24 -> 16/24`) and **`+20.8 pp`** on `rust_metal` (Rust+Metal kernel tasks: `11/24 -> 16/24`, exact `5/24 = 20.83%`). It also lowered general perplexity (a lower-is-better measure of how well the model predicts ordinary text) from `5.845` to `5.355–5.419`. A vectorized Metal kernel ran `5.03×` faster (`610.2 -> 121.2 µs`), and per-cartridge `@beta_shift` gating (lowering attention weight on inactive cartridges) prevented multi-cartridge dilution on an 8-task test (`5/8 pass@1`, `8/8 pass@4`, tying single `.b4g`).
  - **Main limitation (5 confounds):** On a separate 24-diff monorepo review suite, `deep.b4g v1` logged **`17.091`** training-summary perplexity while `deep.b4g v2` stayed at **`5.834`**. However, `v1` and `v2` changed **four training variables at once** — layer range (`L3..51` vs `L15..51`), initialization (document-seeded vs zero-init), slot count (`216` vs `128`), and training cursor order — and both downstream eval runs used a `max_tokens=320` cap (five joint experimental differences overall; the eval cap affects downstream task scores, not training perplexity). Until we run a single-factor layer sweep, treat `17.09 -> 5.83` as a bundled observational result.
- **142-row `review-v2` LoRA recovery run:** We retrained `review` in native Metal (`17.30 GB` VRAM, `36` steps) on 142 examples mixing thinking traces, non-thinking replay, and multi-turn bash probe runs. We track three distinct events: (1) **zero server EOS (end-of-sequence token) rescue**, which improved from `11/28` (`39.3%`, `17` rescued) to **`28/28` (`100.0%`, `0` rescued)** at `effort=low`; (2) **non-empty final answer without rescue**, which rose from `11/28` to **`26/28` (`92.9%`)**; and (3) **literal `</think>` token emission**, which is not recorded as a separate boolean field in the saved case schema. At `effort=low`, clean-code restraint rose from `50.0%` to **`100.0%`**, strict bug matches on 6 held-out PR diffs rose from `0.0%` to **`50.0%`**, and autonomous bash probes on the 6-bug fixture rose from **`0` to `3`** (`4/6` seeded bugs caught per archived manual adjudication in `357.4 s` vs `636–656 s` for stock `deep`).
  - **Main limitations (open regressions):** Recovery is incomplete. Under `effort=low`, `review-v2` hit the token cap on **`4/28` prompts** (`2/28` ran out of tokens inside `<think>` and emitted empty content) and **dropped rescued accuracy** from **`85.7%` (`24/28`) to `82.1%` (`23/28`, `-3.57 pp`)**. Under `effort=off`, it introduced **`1` truncation** (vs `0` on `review-v1`), **halved** strict bug-match accuracy on the 6 PR diffs from **`33.33%` (`2/6`) to `16.67%` (`1/6`)**, and kept 2 memorized replay artifacts. Both effort levels violate our `trunc=0` gate and require an uncapped re-run.
- **8-arm RLVR/DPO test on `Qwen3-4B`:** RLVR (Reinforcement Learning with Verifiable Rewards) on an NVIDIA RTX 4070 (12 GB) lifted `rust_metal` `pass@1` by only **1 task** (`2/12 -> 3/12`, `p = 1.0`). Because `Qwen3-4B` logged `hull_hard_rows = 0` (`0/24` `hull_hard` training tasks solved in the external rollout-mining log), every arm trained on just `14` Rust rows (`7` GRPO groups / `42` rollouts). That 4B floor prevents general RLVR rankings.

## Key Numbers at a Glance

| Metric | Baseline / Before | Treatment / After | Limitation / Caveat |
| --- | ---: | ---: | --- |
| `.b4g` `rust_metal` `pass@4` (24 tasks) | `45.8%` (`11/24`) | **`66.7%`** (`16/24`, `+20.8 pp`) | Unweighted stack reached `79.2%` (`19/24`) but diluted `hull_hard` |
| `.b4g` monorepo training-summary perplexity | `17.091` (`v1`) | **`5.834`** (`v2`) | Bundled 4-variable training change (+ `320`-tok eval cap on downstream tasks) |
| `review` `effort=low` non-empty answer / no rescue | `39.3%` (`11/28`, `17` rescued) | **`92.9%`** (`26/28`, `0` rescued) | `trunc=4` (`2/28` empty); rescued acc dropped `24/28 -> 23/28` (`-3.57 pp`) |
| `review` `effort=off` strict PR bug match (`6` diffs) | `33.3%` (`2/6`, `trunc=0`) | **`16.7%`** (`1/6`, `trunc=1`) | **Regression** in `review-v2`; requires replay cleanup + uncapped re-eval |
| `review` autonomous bash probes (6-bug fixture) | `0` probes (`2/6` bugs) | **`3` probes (`4/6` bugs, `357s`)** | Single 3-file fixture; bug counts from archived manual adjudication |
| 496-request diversity `D_c` vs stock | Stock baseline | **`-25.6%`** (`review`) / **`+32.9%`** (`ghost`) | Observational; effort, model, and task differ across arms |

All archived aggregates — including the scrubbed 496-request diversity summary and all 28 redacted per-case `review-v2` outcomes — live in [`repro/audit_summary.json`](repro/audit_summary.json).

## Verify the Archived Summary (CPU Only)

```bash
python3 repro/verify_p3_data.py
```

Without `--runs-dir`, the script verifies all invariants against [`repro/audit_summary.json`](repro/audit_summary.json) using explicit exceptions (safe under `python3 -O`). Passing `--runs-dir <path>` (or `B4_RUNS_DIR`) rebuilds telemetry into `repro/audit_summary.rebuilt.json` by default (never overwriting the checked-in archive unless `--update-checked-in` is passed, and never attaching hardcoded manual grades unless a SHA-256-bound `--adjudication-json` is provided).
