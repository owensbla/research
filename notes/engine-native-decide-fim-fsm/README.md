# Engine-Native `/v1/decide`, Backward Suffix-Stitch FIM, and Verbatim `edit_file` FSM

> **Plain-English Edition (ASD-STE100)** — For equations, Rust source locations, per-case live calibration data, and unit-test logs, see [`note.md`](note.md) and [`repro/`](repro/).

## The Short Story

A local coding or voice assistant needs three things that normal chat prompts handle poorly:
1. **A reliable yes/no safety score** that does not change when you swap the order of the two choices (`SAFE` vs `CONFIRM`).
2. **A way to pick the best code autocomplete** without running a slow compiler on every draft.
3. **A way to keep `edit_file` search blocks verbatim** so the model stops dropping a space or comma and breaking the patch.

Because we own the inference engine (`b4d`, a zero-dependency pure-Rust and raw Apple Metal engine), we built all three directly into the engine instead of fighting them with prompt tricks.

## Three Engine Primitives

### 1. Order-Invariant Decision Gate (`/v1/decide`)
Language models often favor whichever choice appears first (`A` over `B`). For a binary question, `/v1/decide` scores the prompt twice — once as `(A=SAFE, B=CONFIRM)` and once as `(A=CONFIRM, B=SAFE)` — and averages the centered log-odds (the log ratio of the two choice scores). Any constant preference for option `A` cancels out (`+bias - bias = 0`), so both option orders return the **exact same probability**.

- **Warm-session reuse (`fork_live`):** On an active session, `/v1/decide` forks the live GPU attention/recurrent state without copying the full cache, scores only the short question suffix, and rewinds cleanly (internally timed at `~0.4 ms`; not separately logged in `repro/`).
- **The `think_warmup=0` latency tradeoff:** By default, cold `/v1/decide` generated `384` hidden thinking tokens before scoring. Turning that warmup off (`"think_warmup": 0`) speeds up interactive safety checks by **`11.8×`** on Apple M1 Max (`8,338.8 ms -> 706.5 ms` pooled median; `8,518.4 ms -> 818.4 ms` cold-prefix `fwd` median = **`10.4×`**) at a small clear-case calibration cost (`0.000063 -> 0.000322` Brier error, i.e., probability squared error).

### 2. Verbatim Substring Constraint for `edit_file` (`constrain.rs`)
Coding agents often fail `edit_file` calls by misquoting whitespace or paraphrasing a comment inside the `old` text block. Our zero-dependency state machine (`EditFileConstrainer`) watches output text for `edit_file`, loads the target file safely (blocking `..` path traversal), and activates **only** inside the `old` block. At each token, it checks only the top `<= 128` highest-scoring tokens and masks out any token that cannot continue a real substring of the file.

*Important caveat:* If every token in the top-128 shortlist is rejected, the masker restores the original scores so sampling cannot crash with `NaN`. That means the masker strongly reduces bad quotes during decoding, **but** the tool executor must still verify the final `old` block before editing the file.

### 3. Execution-Free Best-of-N Code Completion (`run_fim_best_of_n`)
Instead of compiling every autocomplete draft, `b4d` prefills the Fill-in-the-Middle (FIM) prompt once, forks the GPU state to sample `N` candidate completions, and scores each candidate by how surprised the model is by the **next 60 tokens of the real file suffix** after the cursor. Candidates that drop a brace or mismatch the code below are expected to incur higher suffix surprise in this unbenchmarked design. *(Note: this section is an architecture description only; no Best-of-N FIM unit test or quality benchmark is checked into `repro/` yet.)*

## Verified Results (CPU Unit Tests + Live 16-Case Apple M1 Max Run)

- **CPU unit tests ([`repro/cargo_test_decide_constrain.txt`](repro/cargo_test_decide_constrain.txt)):**
  - `cargo test -p b4 decide` — **3/3 passed** (`0.00s`)
  - `cargo test -p b4d constrain` — **3/3 passed** (`0.00s`)
  - `cargo test -p b4d decide` — **1/1 passed** (`0.00s`, exact `symmetric_binary_probs` bias-cancellation proof)
- **Live Apple M1 Max (64 GB), `Qwen4-35B-A3B` (`b4-fast`), 16 cases (`8` clear + `8` borderline), BOTH orders scored ([`repro/m1max_decide_calib.json`](repro/m1max_decide_calib.json)):**
  - **Order-swing elimination (all 16 cases, 32 calls/mode):** Without symmetry (`symmetric=false, think_warmup=0`), swapping option order shifted `P(CONFIRM)` by up to **`25.9 pp`** (`delete_local_build_cache`: `0.6546` vs `0.9138`) and `14.0 pp` (`restart_staging_service`). With `symmetric=true`, max order difference dropped to **`0.0000`** on every case (pooled median `733.4 ms` vs `474.7 ms`).
  - **Cold-prefix vs. warm-prefix latency split:** Because the script sends `fwd` and `rev` consecutively on one `session_id`, `rev` reuses the KV prefix cache and runs `~230–255 ms` faster (`308.1 ms` vs `563.9 ms` asymmetric; `585.6 ms` vs `825.7 ms` symmetric). Single isolated production calls pay the **cold-prefix (`fwd`) latency**: `563.9 ms` asymmetric vs `825.7 ms` symmetric across all 16 cases (`1.46×`), or `543.9 ms` vs `818.4 ms` on the 8 clear cases (`1.50×`).
  - **Honest findings on flips and Brier error:** Across all 16 cases, **zero `argmax` (top-choice decision) order flips** occurred in either mode (`30/32 = 93.75%` calls correct in both; both modes misclassified `delete_local_build_cache`). On the **8 clear cases**, `symmetric=true` cut both-orders Brier error **`4.75×`** (`0.001530 -> 0.000322`). Across **all 16 cases**, overall Brier error rose slightly by **`+0.000603`** (`0.063631 -> 0.064234`) because log-odds averaging on the one misclassified borderline case pushed borderline Brier up (`0.125732 -> 0.128146`). Symmetric averaging guarantees order invariance under additive bias, **not** unconditionally lower Brier error on wrong predictions.
  - **Warmup tradeoff (8 clear cases):** `symmetric=true, think_warmup=384` reached **`0.000063`** Brier (`5.11×` lower than `think_warmup=0`) at **`8,338.8 ms`** pooled median (`11.8×` slower than `706.5 ms`; cold-prefix `fwd` median `8,518.4 ms` vs `818.4 ms`, `10.4×`).

## Reproduce

```bash
# Offline CPU verification of all 80 checked-in calls + negative controls:
python3 -BO repro/bench_decide_calibration.py --verify-archive

# Live run (writes repro/m1max_decide_calib.live.json by default without overwriting the checked-in archive):
python3 -B repro/bench_decide_calibration.py --server-url http://127.0.0.1:8080 --model b4-fast

# Add --include-warmup (--warmup-scope clear or all) to also measure think_warmup=384:
python3 -B repro/bench_decide_calibration.py --server-url http://127.0.0.1:8080 --model b4-fast --include-warmup --warmup-scope clear
```
