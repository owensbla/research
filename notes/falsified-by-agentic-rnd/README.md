# `FALSIFIED_BY` Agentic R&D and Four Evaluation Failure Modes

> **Plain-English Edition (ASD-STE100)** — For full audit tables, explicit denominator splits, and verification commands, see [`note.md`](note.md) and [`repro/`](repro/).

## The Short Story

Automated AI benchmarks often produce wrong conclusions because of silent harness bugs rather than model failures. Across our local Apple Silicon work with `b4d` (a zero-dependency pure-Rust and raw Apple Metal inference and LoRA training engine) and `hull` (a deterministic shader static prover and visual renderer), we encountered four concrete evaluation failure modes and turned each into an explicit pass/fail check:

1. **Silent Output Truncation (`max_tokens=320`):** On our 24-diff production code-review suite, an early harness capped output at `320` tokens. Stock **Qwen4-35B-A3B (`fast`)** averaged `278.5` tokens under the cap and scored **`37.5%` (`9/24`, `8` false positives)** versus **Muse-Glimmer-1.5-30B-INT4 (`deep`)** at `75.0%`. Removing the cap (`truncated_rollouts = 0`) **doubled `fast` to `75.0%`** (`18/24`, `2` false positives, `F1 = 0.727`), while `deep` (`effort=low`) rose to **`91.7%` (`22/24`, `0` false positives, `F1 = 0.909`)**. `deep` still scored higher in both conditions, so this narrowed the gap and changed our assessment of `fast` rather than reversing model order. **Failure condition:** reject any quality eval with `truncated_rollouts > 0`.
2. **Empty Keyword Assertions (`must_contain_any: []`):** Inside our 28-case review evaluation suite, all six held-out GitHub PR review cases (`gh-heldout-01..06`) shipped with an empty assertion list (`must_contain_any: []`). Any reply starting with `FLAG:` passed those 6 cases, letting `review-v1` (`effort=off`) score **`100.0%` across the full 28-case suite (`28/28`)** even when it hallucinated the wrong defect on the held-out PRs. Adding strict semantic checks on that **6-case held-out subset** dropped `review-v1` (`effort=off`) to **`33.33%` (`2/6`)**. **Failure condition:** reject any positive eval row with `must_contain_any: []`.
3. **Unverified Static Code Review vs. Live Probes:** On a 6-bug 3-file fixture, single-shot static review (`0` live probes) caught `2/6` bugs (`+0.5` historical partial credit), missed `4/6`, and emitted `2` wrong/partial claims; requiring live `node -e` falsification probes (`10` probes) caught `4/6` bugs and produced exact numerical counterexamples (such as a `0.002865` GGX hemisphere integral instead of `1.0`), with `0` false claims among probe-confirmed findings and `1` static false claim reported separately. *(Note: raw per-claim submitted-vs-confirmed denominators and partial-credit ledgers were not archived in this repo, so this compares historical seeded recall alongside verified probe counts; `0` false claims among confirmed items does not establish overall precision.)* **Failure condition:** always report total claims, confirmed claims, false claims, and missed bugs together.
4. **Dual-Channel Visual + JSON Auditing:** Numeric summary tables can hide both model activation spikes and bugs in measurement scripts. Rendering raw tensors into deterministic `hull` PNG/GIF visuals and passing them to a blind vision model (`Gemini Helium`) provides a second falsification check — whose own alerts are verified back against ground-truth code.

All four rules sit inside our **`FALSIFIED_BY` loop**: every experiment defines a numeric pass/fail threshold up front, rolls back automatically on failure, records the exact typed failure reason (`FALSIFIED_BY_PRESSURE`, `FALSIFIED_BY_PATCH`, `FALSIFIED_BY_L2`), and keeps dead ends in the permanent log.

## Reproduce the Verification Checks (CPU Only)

```bash
python3 -BO repro/eval_footgun_audit.py
```

Without flags, the script verifies all invariants (using explicit `ValueError`, never `assert`, plus in-memory negative controls) against [`repro/footgun_audit_summary.json`](repro/footgun_audit_summary.json). Pass both `--runs-dir <path>` and `--b4-repo <path>` to rebuild into `repro/footgun_audit_summary.rebuilt.json` (fail-closed if any required file or any of the 4 named coding arms is missing; pass `--update-checked-in` only to intentionally replace the checked-in summary).
