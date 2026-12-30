# `FALSIFIED_BY` Agentic R&D Discipline and Four Evaluation Failure Modes

**Engine & Provenance:** Experiments conducted on `b4d` (a zero-dependency pure-Rust and raw Apple Metal inference and LoRA training engine) and `hull` (a deterministic shader static prover and visual renderer), evaluating **Qwen4-35B-A3B (`fast`)** and **Muse-Glimmer-1.5-30B-INT4 (`deep`)**. Core summary assertions are checked via [`repro/eval_footgun_audit.py`](repro/eval_footgun_audit.py) against the derived summary [`repro/footgun_audit_summary.json`](repro/footgun_audit_summary.json) (which verifies stored counts and values; reconstructing from raw run files requires `--runs-dir` and `--b4-repo`).

---

## 1. Anatomy of the `FALSIFIED_BY` Closed Loop

Autonomous coding and research loops degrade when models self-grade optimistically, accumulate unverified edits, and repeat dead ends. Our `FALSIFIED_BY` loop enforces four explicit pass/fail controls:

1. **Deterministic External Oracle + Explicit Failure Threshold:** Before modifying any kernel, algorithm, or adapter, pin a non-LLM oracle (`FP64` analytical reference, bit-exact greedy SHA, `hull check --wgsl` static prover, or compiled unit/compiler harness) and a numeric failure threshold.
2. **Fail-Closed Rollback + Typed Counterexample:** Any candidate that fails parsing, parity, timing, or register pressure is reverted atomically to baseline and tagged with a structured counterexample:
   - *WGSL shader pressure gate (`fauna_flora.wgsl`, archived run):* Attempt 3 parsed cleanly and passed a 1-token LLM audit (`Y, p=0.5489`), **but** `hull check --wgsl` measured post-inject register pressure rising from `63 -> 71` (failure threshold `<= 55`). Tagged `FALSIFIED_BY_PRESSURE` and reverted automatically; Attempts 1/2/4 tagged `FALSIFIED_BY_PATCH`.
   - *Analytical physics & KV compaction oracle suite (`repro/footgun_audit_summary.json`):* Logged **7 explicit falsifications** alongside **4 verified wins** (`Euler 4.27e-1`, `Verlet 3.73e-4`, `naive LF 6.21e-2`, `recency 2.758`, `sink4+rec12 2.758`, `unweighted DeltaS 0.1031`, `unweighted DeltaKV 0.1031` -> all failed numeric thresholds and led to Yoshida-4 `9.42e-6`, Audusse HLL `0.0000`, and `DeltaS+AM` `1.55e-6`).
   - *Symbolic conjecture sieve (archived run):* Discovered `5/5` unknown nonlinear modular laws in `1–4` rounds by feeding the first exact counterexample from a `0.24 ms` 10,000-case Wasm sieve back as `FALSIFIED_BY`.
3. **Permanent Dead-End Ledger:** Every reverted kernel (`metal_allk_sram` — an all-K threadgroup SRAM Metal kernel that ran `0.07×`, `260-TG` fused RMSNorm+HC `8.39 -> 8.90 ms`, `o200k` contiguous drafter shortlist `2.96 -> 2.35` accept) and rejected LoRA (`hull-wgsl` R1/R2 — Rounds 1–2 WGSL shader LoRA adapters; `fast_lora` v2 — second-iteration Qwen4 fast LoRA adapter) stays recorded so future sessions do not rediscover the same failure.
4. **Interleaved A/B + Untouched Control:** Sequential GPU benchmarks on Apple Silicon drift with thermal throttling and background apps; timing gates interleave `A, B, A, B...` with an untouched control kernel bounded to `<= 1.5%` drift (with explicit disclosure whenever a benchmark ran sequentially without this control).

---

## 2. Failure Mode #1: Output Truncation Under `max_tokens=320` (`37.5% -> 75.0%`)

In our 24-diff Suite A code-review benchmark on `Monorepo-7.5K` (a 7,501-file TypeScript/Rust production monorepo; `12` `REQUEST CHANGES` + `12` `APPROVE`), the initial harness set `max_tokens=320`.

- Under the 320-token cap, stock `Qwen4-35B-A3B` (`fast`) averaged **`278.5` generated tokens** (against the 320 ceiling) and scored **`9/24` (`37.5%`)**, `8` false positives, `F1 = 0.400`. *(Note: the archived capped-arm summary records mean tokens, accuracy, and false positives rather than a per-case truncation tally.)*
- Removing the arbitrary token cap (`truncated_rollouts = 0`) **doubled `fast`'s accuracy (`37.5% -> 75.0%`)** and sharply narrowed the gap to `deep` — changing our engineering assessment of `fast`, while **`deep` still ranked higher under both comparable conditions** (so this demonstrates a major assessment distortion and narrower gap, **not** a ranking reversal):

| Model / Arm (`Monorepo-7.5K` Suite A, 24 unseen diffs) | `max_tokens` Cap | `pass@1` | Bug Recall | Clean Spec (FP) | Grounded F1 | Mean / Max Gen Tok | `trunc` |
| --- | :---: | ---: | :---: | :---: | ---: | :---: | ---: |
| Stock `fast` (`Qwen4-35B-A3B`, `effort=off`) — **Capped** | `320` | `37.5%` (`9/24`) | `5/12` | `4/12` (`8` FP) | `0.400` | `278.5` / `320` | not recorded in capped summary |
| **Stock `fast` (`effort=off`) — Uncapped** | **None** | **`75.0%` (`18/24`, `+37.5 pp`)** | `8/12` | `10/12` (`2` FP) | **`0.727`** | `602.1` / `1,125` | **`0`** |
| Stock `deep` (`Muse-Glimmer-1.5-30B-INT4`, `effort=off`) — **Capped** | `320` | `75.0%` (`18/24`) | `11/12` | `7/12` (`5` FP) | `0.786` | `141.1`\* / `320` | not recorded in capped summary |
| Stock `deep` (`effort=off`) — Uncapped\* | **None** | `83.3%` (`20/24`) | `8/12` | `12/12` (`0` FP) | `0.800` | `258.8` / `850` | `0` |
| **Stock `deep` (`effort=low`) — Uncapped** | **None** | **`91.7%` (`22/24`)** | `10/12` | **`12/12` (`0` FP)** | **`0.909`** | `586.9` / `1,206` | **`0`** |

\*`deep_stock_uncapped_off` and `deep_stock_capped_320` mean tokens (`141.1`) come from the archived run logs and are not stored in `repro/footgun_audit_summary.json`; all other `pass@1`, `F1`, `FP`, and `trunc=0` values are verified in `repro/footgun_audit_summary.json`.

We subsequently verified all 4 uncapped coding arms (`Qwen4-35B-A3B` stock and LoRA on `rust_metal` and `hull_hard`) strictly with `truncated_rollouts == 0` and `unclosed_fences == 0`.

**Corollary Failure Mode — Uncapped Turns Without Loop Detection:** In our uncapped 16-task monorepo navigation run, removing `max_turns` alongside `max_tokens` exposed a second pathology on `Muse-Glimmer-1.5-30B-INT4` (`deep`): on the few unsolved multi-turn tasks, `deep` repeated tool calls until hitting the `28K` context ceiling (`max_turns_seen = 105` blind / `5,601,021` tokens; `max_turns_seen = 446` on one stuck `+b4i` task / `7,236,913` tokens). **Rule:** never cap `max_tokens` (`trunc == 0` gate), **and** guard multi-turn agents with duplicate-tool / no-progress loop breakers rather than silent truncation.

---

## 3. Failure Mode #2: Empty-Assertion Eval Blindspots (`must_contain_any: []`)

In our initial review adapter eval set (`review/eval.jsonl`), all 6 held-out real GitHub PR diff prompts (`gh-heldout-01` through `gh-heldout-06`, listed in `repro/footgun_audit_summary.json`) shipped with `must_contain_any: []`. Any output beginning with `FLAG:` scored `100%` regardless of whether it identified the real defect.

Strict semantic re-grading in the 142-row CoT-matched recovery evaluation exposed the illusion:
- `review-v1` (`effort=off`) scored **`100.0%`** headline accuracy on the 28-prompt suite, **but only `33.33%` (`2/6`)** on strict semantic grading of `gh-heldout-01..06`. On `gh-heldout-02` (adding a `NOT NULL` column with no default), `review-v1` hallucinated *"add workspace scope to all transcription jobs"* even though the diff literally added `workspaceId: notNull()`.
- `review-v2` (`effort=low`) reached `50.0%` (`3/6`) strict semantic despite `trunc=4` (see [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md) for full caveats, including `review-v2` `effort=off` dropping to `16.67%`).

**Rule:** Every positive evaluation case must assert specific semantic causal tokens or executable test outcomes; zero `must_contain_any: []` format-only passes.

---

## 4. Failure Mode #3: Unverified Single-Shot Static Review vs. Probe-Backed Code Mode

To compare single-shot static review against multi-turn Code-Mode probing without mixing denominators, we separate **seeded-bug recall (out of 6 bugs)**, **false claims among all submitted claims**, and **false claims among probe-confirmed (`CONFIRMED`) claims** on our archived 6-bug 3-file fixture (`brdf_ggx.mjs`, `map_detect.mjs`, `ntc_adam.wgsl`). Because raw per-claim submitted-vs-confirmed denominators and partial-credit ledgers were **not archived in this repository**, the table below is strictly limited to machine-verified probe counts (`0`, `10`, `3` in [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/repro/audit_summary.json)) and historical manual seeded-recall adjudication:

| Review Mode (Archived 6-Bug 3-File Fixture) | Live Probes Executed | Seeded Bugs Caught (Historical Manual) | Missed Seeded Bugs | False / Unconfirmed Claims (All Submitted) | False Claims Among `CONFIRMED` Findings |
| --- | ---: | :---: | :---: | :---: | :---: |
| Single-shot static (`review-v1`, 0 probes) | `0` | `2/6` (`+0.5` partial credit, historical) | `4/6` | `2` wrong/partial claims *(raw per-claim ledger not archived)* | N/A (0 probes) |
| Mandatory-probe Code Mode (`review-v1`) | `10` | `4/6` *(historical manual adjudication, [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md) §3.1)* | `2/6` | `1` static false claim reported; full submitted denominator not archived | `0` on probe-confirmed findings *(does not establish overall precision)* |
| Autonomous-probe Code Mode (`review-v2`) | `3` | `4/6` *(historical manual adjudication, [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md) §3.2)* | `2/6` | Separates `CONFIRMED` (probed) from `PLAUSIBLE` (static); raw per-claim denominator not archived | `0` on probe-confirmed findings *(historical; does not establish overall precision)* |

**Denominator & archive caveat:** Restricting a false-positive count solely to *already probe-confirmed* findings can become tautological if total submitted claims and missed seeded bugs are hidden — zero false claims among probe-confirmed items does **not** establish overall precision. Always report **all five counts** (probes run, seeded bugs caught, missed seeded bugs, false claims across all submitted claims, and false claims among `CONFIRMED` findings) together. *Provenance note:* The `review-v1` and `review-v2` seeded-bug scores (`2/6` with `0.5` historical partial credit on static `review-v1`, `4/6`, `4/6`) come from historical manual adjudication summarized in [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md) (§3.1–§3.2); raw per-claim submitted-vs-confirmed denominators and partial-credit ledgers were not archived in this repository, limiting this comparison to historical seeded recall and the machine-verified telemetry probe counts (`0`, `10`, `3`) in [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/repro/audit_summary.json). In single-shot `review-v1` (0 probes), the model declared a broken GGX denominator clamp (`1e-5`, collapsing the `roughness=0.04` hemisphere integral to `0.002865`) *"checks out against the standard formulas"*; live `node -e` probes immediately computed `0.002865` vs `1.0`, `0.2159` sRGB downsample vs `0.5` linear, and `orm: 'hero_normal_gl.png'`.

---

## 5. Failure Mode #4: Dual-Channel Visual + JSON Auditing (`Gemini Helium` VQA)

Aggregate JSON tables can hide both (a) narrow single-layer phase transitions in neural activations and (b) silent bugs in measurement scripts (axis misalignment, wrong token-span slicing, clamped color scales, or dropped frames). Rendering raw activation tensors and kernel outputs into deterministic `hull` visuals and passing the exported PNG/GIF frames to a **blind vision model (`Gemini Helium`)** that does not see narrative claims creates an independent falsification channel. Crucially, blind VQA findings must themselves be verified against ground-truth code (e.g., an automated visual review can also emit false positives, which are adjudicated against pixel coordinates and source code rather than accepted blindly).

---

## 6. Verification Checklist (Non-Negotiable Gate)

1. `truncated_rollouts == 0` and `unclosed_fences == 0` on every quality evaluation arm.
2. Zero empty-assertion (`must_contain_any: []`) positive eval cases.
3. Report total submitted claims, probe-confirmed claims, false claims, and missed seeded bugs together for code-review benchmarks.
4. Interleaved `A/B` + untouched control (`<= 1.5%` drift) for hardware timings, with explicit disclosure whenever a benchmark ran sequentially.
5. Dead ends and partial misses preserved alongside wins, with fail-closed verification scripts that never silently emit empty evidence when required inputs are absent.
