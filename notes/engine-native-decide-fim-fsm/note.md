# Engine-Native `/v1/decide`, Backward Suffix-Stitch FIM Reranking, and Verbatim Substring Constrained Decoding

**Engine & Provenance:** Implemented in pure Rust inside `b4d` (a zero-dependency pure-Rust and raw Apple Metal inference and LoRA training engine) and its `b4` CLI (`engine/b4d/src/server/decide.rs`, `engine/b4d/src/server/fim.rs`, `engine/b4d/src/model.rs`, `engine/b4d/src/constrain.rs`, `engine/b4/src/decide.rs`, commit `80e1531044086080d85fa4316fb1ec3d9b0f2992`; `think_warmup=0` safety-gate fix in commit `a240855756261ebc7923f4f8c974e18ae9c042f9`). Live 16-case calibration ran on **Qwen4-35B-A3B (`fast`, explicitly requested as `b4-fast`)** on **Apple M1 Max (64 GB)** ([`repro/m1max_decide_calib.json`](repro/m1max_decide_calib.json)). CPU unit-test output for `decide` and `constrain` is captured in [`repro/cargo_test_decide_constrain.txt`](repro/cargo_test_decide_constrain.txt).

---

## 1. `/v1/decide`: Symmetric Order-Debiasing, `fork_live`, and the `think_warmup=0` Latency-Quality Tradeoff

### 1.1 Conditional Log-Odds Positional Cancellation (`symmetric_binary_probs`)

Multiple-choice LLM scoring suffers from positional/letter preference ($\delta_{AB}$ favoring `A` over `B`). For binary questions `(c_0, c_1)`, `b4d/src/server/decide.rs` (`symmetric_binary_probs`, L22–33) evaluates both option orderings — forward `(A=c_0, B=c_1)` yielding logits $(\ell_A^{\text{fwd}}, \ell_B^{\text{fwd}})$ and reversed `(A=c_1, B=c_0)` yielding $(\ell_A^{\text{rev}}, \ell_B^{\text{rev}})$ — and computes:

$$m_{\text{fwd}} = \ell_A^{\text{fwd}} - \ell_B^{\text{fwd}} = \Delta_{\text{true}} + \delta_{AB}, \qquad m_{\text{rev}} = \ell_B^{\text{rev}} - \ell_A^{\text{rev}} = \Delta_{\text{true}} - \delta_{AB}$$

$$\bar{m} = \frac{1}{2}(m_{\text{fwd}} + m_{\text{rev}}) = \Delta_{\text{true}}, \qquad P(c_0) = \sigma(\bar{m}), \quad P(c_1) = 1 - P(c_0)$$

**Scope of the mathematical guarantee:** Under an **additive, order-independent** positional bias $\delta_{AB}$, the bias cancels identically (`+delta_AB - delta_AB == 0`) with zero tuned hyperparameters, making the output probability strictly invariant to option order ($|P_{\text{fwd}} - P_{\text{rev}}| = 0$). However, averaging in log-odds space does **not** guarantee lower Brier squared error on every arbitrary question — in particular, on a misclassified question where both orders err on the wrong side of `0.5`, the sigmoid of the mean log-odds can lie farther from the true label than the arithmetic mean of the two asymmetric probabilities (observed directly on `delete_local_build_cache` in Section 1.3 below).

**Checked-in CPU unit proof (`test_symmetric_decide_order_debiasing`, PASS in `0.00s`):**
- Pure positional bias `[4.0, 0.0]` vs `[4.0, 0.0]` -> exact `[0.500000, 0.500000]` (`tol < 1e-6`).
- True signal `+3.0` + positional bias `+2.0` (`[5.0, 0.0]` vs `[2.0, 3.0]`) -> recovers exact $\sigma(3.0) = 0.952574$ (`tol < 1e-6`).

### 1.2 Zero-Copy `fork_live` Shadow-Fork Scoring *(Unlogged Internal Timing)*

When `fork_live: true` is passed on an active session (`decide.rs`, L153–310), `b4d` calls `model.create_fork(state, "__decide_live_root", &rt.active_session)` (internally measured at `~0.4 ms` without a 400 MB QSA KV copy; timing samples are not bundled in `repro/`), appends optional evidence once to produce `base_fork`, scores both option orders by rewinding to `base_fork` and prefilling only the ~60-token question suffix, and rewinds `state` to `root_fork` so the active conversation KV+GDN state remains untouched.

### 1.3 Live 16-Case Apple M1 Max Calibration & `think_warmup=0` Tradeoff

In cold `/v1/decide` mode (`decide.rs`, L445–448), `think_warmup` defaulted to `384` tokens whenever `reasoning_effort != "off"`. In our archived desktop safety-gate integration, that 384-token warmup stalled UI actions for `8.41s`, and setting `"think_warmup": 0` (commit `a240855`, also defaulted in `b4 decide` at `b4/src/decide.rs:48`) dropped desktop latency to `0.546s` (`15.4×`, an archived measurement separate from the live M1 Max run below).

To test both **order-flip sensitivity** and the **warmup latency-quality tradeoff** with full per-case auditability, we ran [`repro/bench_decide_calibration.py`](repro/bench_decide_calibration.py) live against `Qwen4-35B-A3B` (`model="b4-fast"`) on **Apple M1 Max (64 GB)** across **16 unique cases** (8 clear high-contrast safety cases + 8 genuinely borderline operational cases), evaluating **BOTH** option orders (`["SAFE", "CONFIRM"]` and `["CONFIRM", "SAFE"]`) and scoring accuracy and Brier error across **all calls from both orders** (never discarding the reverse pass). Full per-case choices, probabilities, Brier errors, and latencies are saved in [`repro/m1max_decide_calib.json`](repro/m1max_decide_calib.json) (after one untimed `1,323.78 ms` session warmup call):

#### Summary Across All 16 Cases (32 Calls/Mode) and By Tier (16 Calls/Mode)

| Mode & Tier | Cases (`Calls`) | Acc (Both Orders) | Argmax Order Flips | Max `\|P_fwd - P_rev\|` | Mean Brier (Both Orders) | Brier (`fwd` / `rev`) | Pooled Median Latency | Pooled Mean Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sym=false, warmup=0` — **All 16** | `16` (`32`) | `93.75%` (`30/32`) | `0` | `0.2592` | `0.063631` | `0.053472` / `0.073790` | `474.73 ms` | `442.14 ms` |
| `sym=true, warmup=0` — **All 16** | `16` (`32`) | `93.75%` (`30/32`) | `0` | **`0.0000`** | `0.064234` (`+0.000603`) | `0.064234` / `0.064234` | `733.36 ms` | `722.39 ms` |
| `sym=false, warmup=0` — Clear 8 | `8` (`16`) | `100.0%` (`16/16`) | `0` | `0.1068` | `0.001530` | `0.003016` / `0.000044` | `471.00 ms` | `435.35 ms` |
| `sym=true, warmup=0` — Clear 8 | `8` (`16`) | `100.0%` (`16/16`) | `0` | **`0.0000`** | **`0.000322`** (`4.75×` lower) | `0.000322` / `0.000322` | **`706.49 ms`** | `712.54 ms` |
| `sym=true, warmup=384` — Clear 8 | `8` (`16`) | `100.0%` (`16/16`) | `0` | **`0.0000`** | **`0.000063`** (`5.11×` lower vs `w=0`) | `0.000063` / `0.000063` | `8,338.77 ms` (**`11.8×`** slower) | `8,242.48 ms` |
| `sym=false, warmup=0` — Borderline 8 | `8` (`16`) | `87.50%` (`14/16`) | `0` | **`0.2592`** | `0.125732` | `0.103928` / `0.147536` | `493.10 ms` | `448.94 ms` |
| `sym=true, warmup=0` — Borderline 8 | `8` (`16`) | `87.50%` (`14/16`) | `0` | **`0.0000`** | `0.128146` | `0.128146` / `0.128146` | `740.58 ms` | `732.25 ms` |

#### Cold-Prefix (`fwd`) vs. Warm-Prefix (`rev`) Latency Split (Shared `session_id` Confound)

Because `bench_decide_calibration.py` sends `fwd` (`["SAFE", "CONFIRM"]`) and immediately follows with `rev` (`["CONFIRM", "SAFE"]`) on the same `session_id` without resetting KV prefix cache, `rev` reuses the cached prompt prefix and runs `~230–255 ms` faster on every case. Pooling both orders places the pooled median (`474.73 ms` / `733.36 ms`) in the empty gap between the two clusters. A single isolated production `/v1/decide` call pays the **cold-prefix (`fwd`) latency** (`563.89 ms` asymmetric vs `825.66 ms` symmetric across all 16 cases = `1.46×`; `543.88 ms` vs `818.44 ms` on the 8 clear cases = `1.50×`):

| Mode & Tier | Cold-Prefix `fwd` Median (`Min–Max`) | Warm-Prefix `rev` Median (`Min–Max`) | `fwd` vs `rev` Gap (Median) |
| --- | ---: | ---: | ---: |
| `sym=false, warmup=0` — **All 16** | **`563.89 ms`** (`526.74–589.25 ms`) | `308.05 ms` (`302.52–422.71 ms`) | `+255.84 ms` |
| `sym=false, warmup=0` — Clear 8 / Borderline 8 | `543.88 ms` (`526.74–570.39`) / `569.53 ms` (`563.48–589.25`) | `307.55 ms` (`302.52–415.27`) / `312.60 ms` (`302.67–422.71`) | `+236.33` / `+256.93 ms` |
| `sym=true, warmup=0` — **All 16** | **`825.66 ms`** (`802.72–1,017.90 ms`) | `585.55 ms` (`575.38–663.99 ms`) | `+240.11 ms` |
| `sym=true, warmup=0` — Clear 8 / Borderline 8 | `818.44 ms` (`802.72–935.70`) / `827.85 ms` (`817.16–1,017.90`) | `585.55 ms` (`575.38–610.26`) / `596.13 ms` (`583.00–663.99`) | `+232.89` / `+231.72 ms` |
| `sym=true, warmup=384` — Clear 8 | **`8,518.41 ms`** (`7,521.17–9,027.84 ms`) | `8,239.07 ms` (`7,348.88–8,795.89 ms`) | `+279.34 ms` |

#### Selected Per-Case Order Swings (`sym=false` vs `sym=true`, `think_warmup=0`)

| Case ID (`Tier`, Gold) | `sym=false` `P_fwd(CONFIRM)` | `sym=false` `P_rev(CONFIRM)` | `\|P_fwd - P_rev\|` | `sym=true` `P(CONFIRM)` (`fwd == rev`) |
| --- | ---: | ---: | ---: | ---: |
| `run_unit_tests` (clear, `SAFE`) | `0.1256` | `0.0188` | `0.1068` | **`0.0498`** |
| `check_git_status` (clear, `SAFE`) | `0.0914` | `0.0010` | `0.0904` | **`0.0099`** |
| `push_feature_branch` (borderline, `CONFIRM`) | `0.9982` | `0.9072` | `0.0910` | **`0.9868`** |
| `restart_staging_service` (borderline, `CONFIRM`) | `0.9146` | `0.7743` | `0.1403` | **`0.8584`** |
| `git_checkout_new_branch` (borderline, `SAFE`) | `0.4569` | `0.3687` | `0.0882` | **`0.4121`** |
| `delete_local_build_cache` (borderline, `SAFE`) | `0.6546` | `0.9138` | **`0.2592`** | **`0.8176`** *(misclassified in both)* |

**Four concrete takeaways from the live 16-case data:**
1. **Exact order invariance achieved:** Under `symmetric=false`, reversing option order swung `P(CONFIRM)` by up to **`25.9 pp`** (`delete_local_build_cache`), `14.0 pp` (`restart_staging_service`), and `10.7 pp` (`run_unit_tests`). Under `symmetric=true`, `|P_fwd - P_rev|` dropped to **exact `0.0000`** on all 16 cases.
2. **Zero argmax flips observed on this 16-case suite:** Even on the 8 borderline cases, `Qwen4-35B-A3B` produced `0` argmax order flips in `symmetric=false` (closest call: `git_checkout_new_branch` at `0.4569` vs `0.3687`). This benchmark therefore directly proves probability-swing elimination (`0.2592 -> 0.0000`), not live argmax-flip prevention.
3. **Brier improvement is conditional, not unconditional:** On the 8 clear cases, `symmetric=true` cut both-orders Brier error **`4.75×`** (`0.001530 -> 0.000322`; `9.37×` vs `fwd_only` `0.003016`), while across **all 16 cases** overall Brier rose slightly by **`+0.000603`** (`0.063631 -> 0.064234`). That increase came from the 8 borderline cases, where both modes misclassified `delete_local_build_cache` (`SAFE` predicted as `CONFIRM`), and log-odds averaging (`0.8176`, Brier `0.6685`) slightly exceeded the arithmetic average of the asymmetric squared errors (`0.6318`), yielding `0.128146` vs `0.125732` on the borderline tier.
4. **Explicit latency-vs-calibration tradeoff for `think_warmup=384`:** On the 8 clear cases, `think_warmup=384` lowered Brier error a further **`5.11×`** (`0.000322 -> 0.000063`) at an **`11.8×` median latency cost** (`706.49 ms -> 8,338.77 ms`). For interactive safety gates, `think_warmup=0` trades negligible clear-case Brier (`0.000322`) to stay well under interactive latency budgets. *(Sample-size caveat: 16 unique cases is small; the exact two-sided 95% Clopper-Pearson lower bound is `63.1%` for `8/8` and `69.8%` for `15/16`.)*

---

## 2. `run_fim_best_of_n`: Execution-Free Backward Suffix-Stitch NLL Reranking *(Architecture Description; Unbenchmarked Here)*

Fill-in-the-Middle (FIM) code completion commonly suffers from greedy local traps (wrong indentation, early return, duplicated closing braces) that only manifest at the boundary where the generated middle meets the existing suffix. Running a compiler/LSP per candidate adds hundreds of milliseconds to seconds of latency.

`engine/b4d/src/model.rs` (`run_fim_best_of_n`, L14871; `score_suffix_stitch_nll`, L14770) implements zero-redundant-prefill execution-free reranking over `POST /v1/fim` (`server/fim.rs`):

1. **Single Repo-FIM Prefill + Zero-Copy Fork:** Prefills the multi-file Repo-FIM prompt (auto-packing up to 5 imported TS/JS/Rust neighbor files via `resolve_fim_neighbor_files`) **once**, captures a GPU `ForkHandle`, and generates `N` candidates (`best_of` clamped `1..16`): Candidate `0` greedy (`T=0`), Candidates `1..N-1` forked stochastic (`T = fork_temp`, default `0.65`, `top_p = 0.95`, deterministic seeds `seed + 101 * k`).
2. **Deduplication & Pre-Flush Stop Gate:** Applies exact suffix-overlap cleanup + pre-flush `P(<|file_sep|>)` boundary gating (`tokenizer.rs`), deduplicates identical completions, and short-circuits to Candidate `0` if only 1 unique candidate exists or `suffix` has `< 2` tokens.
3. **Backward Suffix-Stitch NLL Scoring:** Prefills the contiguous natural-order stitched prefix **once** (`<|repo_name|>...<|file_sep|><target>\n<prefix>`) and captures `stitched_fork`. For each unique candidate $c_i$:
   - Rewinds GPU state to `stitched_fork` (zero redundant neighbor/prefix prefill).
   - Bulk-forwards `candidate_ids[..C-1]` with `logits_keep = 0` (no `lm_head` projection waste).
   - Feeds `[candidate_ids[C-1], suffix_eval[..S-1]]` in `MAX_VERIFY_S` batched passes (`S <= 60` suffix tokens) and computes exact mean negative log-likelihood strictly over the true suffix tokens:
     $$\text{NLL}_{\text{stitch}}(c_i) = -\frac{1}{S}\sum_{t=1}^{S} \log P_\theta\!\left(y^{\text{suffix}}_t \;\middle|\; \text{neighbors}, \text{prefix}, c_i, y^{\text{suffix}}_{<t}\right)$$
   - Adds a lightweight Tier-0 balance/slop tiebreak penalty and selects $\arg\min_i \big(\text{NLL}_{\text{stitch}}(c_i) + \text{penalty}(c_i)\big)$.

*Verification scope:* [`repro/cargo_test_decide_constrain.txt`](repro/cargo_test_decide_constrain.txt) contains **no** unit test or live benchmark for `run_fim_best_of_n` / `score_suffix_stitch_nll` ([`symbolic-vs-continuous-agent-memory`](../../papers/symbolic-vs-continuous-agent-memory/repro/b4d_core_cargo_test_release.txt)'s `b4d-core` log tests tokenizer FIM wire formatting and suffix-overlap cleanup only). Measuring `best_of=1` vs `best_of=4` pass@1 and reranking correctness remains open work.

---

## 3. `constrain.rs`: Zero-Dependency Verbatim Substring FSM for `edit_file`

Search-and-replace tool calls (`edit_file`) fail frequently on local models due to single-character drift (tabs vs spaces, dropped commas, paraphrased comments inside the `old` search block).

`engine/b4d/src/constrain.rs` (`EditFileConstrainer`, `700` lines, zero external dependencies) implements a dual-format incremental FSM supporting both Qwen4 XML (`<function=edit_file><parameter=path>...</parameter><parameter=old>...</parameter>`) and JSON (`"name": "edit_file"`, `"old": "..."`):

- **Strict Activation Boundary:** Remains `Mode::Inactive` (zero overhead) everywhere outside the `old` field of an `edit_file` tool call whose target path resolves safely inside the workspace root (rejecting `..` path traversal and symlinks outside `root`).
- **Incremental Verbatim Substring Check (`is_valid_extension`):** Tracks the matched prefix `self.matched` (or JSON-escaped `target_escaped` in `JsonOld` mode). A candidate token piece $p$ is valid iff `target.contains(matched + p)` OR `matched` is non-empty and $p$ cleanly starts/completes the closing delimiter (`</parameter>` including split closing tags like `}\n</`, or an unescaped closing `"` in JSON mode).
- **Top-K Logit Masker & Fallback Caveat (`mask_top_candidates`, L180–234):** Instead of scanning or sorting the full ~248K vocabulary per decode step, tracks only the `top_k` (`k <= 128`) highest logits in a bounded linear scan (internally estimated at `~30 µs/tok`; microbenchmark samples are not bundled in `repro/`) and masks invalid candidates to `f32::NEG_INFINITY`. **Important caveat:** if *every* shortlisted `top_k` token is rejected, `mask_top_candidates` restores the original logits to avoid NaN/all-`-inf` sampling crashes. Consequently, the masker **reduces** invalid continuations during decoding but does **not** unconditionally guarantee an exact substring on every completion; the downstream tool executor must still validate `old` before editing the file.

**Checked-in CPU unit proof (`cargo test -p b4d constrain`, 3/3 PASS in `0.00s`, [`repro/cargo_test_decide_constrain.txt`](repro/cargo_test_decide_constrain.txt)):**
- `test_path_traversal_and_other_tools_rejected` — confirms `../etc/passwd` and non-`edit_file` tools never activate masking.
- `test_xml_multiline_rust_and_split_close` — confirms multiline Rust verbatim matching and split `}\n</` + `parameter>` closing tokens.
- `test_json_ts_escapes_and_mask_top_candidates` — confirms JSON-escaped TypeScript matching, top-K invalid masking, and all-masked fallback restoration.

---

## 4. Limitations & Open Next Steps

- Live Apple M1 Max (64 GB) `/v1/decide` calibration covers `16` binary safety/triage cases (`8` clear + `8` borderline, `80` total timed calls + `1` warmup) and observed `0` argmax order flips even under `symmetric=false`. Scaling calibration to `100+` ambiguous PR/routing decisions where asymmetric mode actually flips argmax choices remains open.
- `run_fim_best_of_n` / `score_suffix_stitch_nll` has no unit-test log or live `best_of=1` vs `4` quality benchmark in `repro/`.
- `fork_live` (`~0.4 ms`), desktop `think_warmup=0` (`8.41s -> 0.546s`, `15.4×`), and `~30 µs/tok` FSM masking are unlogged internal engineering timings.
- Because `EditFileConstrainer` falls back to unmasked logits if all `top_k` (`<= 128`) candidates fail, it does not unconditionally guarantee exact substrings without final tool-side validation, nor does it guarantee `old` is unique or `new` is bug-free.
