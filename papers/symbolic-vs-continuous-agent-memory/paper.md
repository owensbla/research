# Symbolic `.b4i` Indexes vs. Continuous KV and Direct NVMe Memory for Local Coding Agents

**Engine & Provenance:** Pure-Rust zero-dependency implementation in `b4d-core` (the core library of `b4d`, a zero-dependency pure-Rust and raw Apple Metal inference and LoRA training engine: `repo_index.rs`, `compaction.rs`, `nvme_l4.rs`, `cartridge.rs`, commit `80e1531044086080d85fa4316fb1ec3d9b0f2992`; core backport commit `d8c7eddb6288284bcf3ae0b00761ea95b689b811`). Models evaluated: **Muse-Glimmer-1.5-30B-INT4 (`deep`)** and **Qwen4-35B-A3B (`fast`)**. Codebases indexed: `b4`, `hull` (a Zig/TypeScript shader compiler and static prover), `effect-v4`, and `Monorepo-7.5K` (a 7,501-file TypeScript/Rust production monorepo). CPU proofs are runnable via [`repro/verify_p4_cpu.sh`](repro/verify_p4_cpu.sh) (non-destructive by default; writes to `repro/latest_run/` unless `--update-checked-in` is passed).

---

## Abstract

Coding agents require two fundamentally distinct kinds of memory: **exact discrete lookup** (symbol definitions, `file:start-end` locations, 1-hop caller graphs) and **long-horizon semantic/contextual continuity** (buried constraints, design idioms, and multi-file history across 32K–128K tokens). Treating both with continuous neural KV compression fails catastrophically on exact lookup.

We present an empirical systems study across four memory tiers implemented in pure Rust (`b4d-core`):
1. **Falsification of Continuous KV as a Symbol Store:** Compressing 50 real compiler files (`38,400 -> 400` slots, `96×`, `5.12 MB`) into a differentiable Global-NoPE `.b4g` cartridge yielded **`0/30`** passive exact file recall and **`1/30` (`3.3%`)** after 35 gradient-refinement steps — collapsing onto a single generic path (`packages/hull-emit/src/emit.zig`).
2. **Sub-Millisecond Symbolic `.b4i` Index:** On the identical 30-query suite, our pure-Rust AST/symbol + call-graph index (`B4IDX001`) reached **`22/30` (`73.3%`) at `top-1`** (the fairer single-answer comparison against `1/30` generated recall), **`29/30` (`96.7%`) at `top-5`**, and **`30/30` (`100.0%`) at `top-12`**, in **`0.872 ms` mean per query**. Injecting a `<1 ms` Turn-0 `.b4i` Repo Card lifted capped multi-turn solve rates by **`+35.0 pp`** (`60.0% -> 95.0%` on 20 `b4`+`hull` tasks, `-73.2%` explore calls, `-44.3%` tokens) and **`+37.5 pp`** (`56.2% -> 93.8%` on 16 `Monorepo-7.5K` tasks, `7,501` files). On uncapped `Monorepo-7.5K`, `fast` tied at **`16/16` (`100%`)** in both arms while `.b4i` cut wall time by **`-58.9%`** and tokens by **`-59.1%`**; uncapped `deep` rose `+18.8 pp` (`11/16 -> 14/16`) and halved wall time (`-54.6%`) but used `+29.2%` more aggregate tokens (`5.60M -> 7.24M`) due to one 446-turn stuck episode.
3. **Why Unweighted KV Eviction Fails (`6.65×10^4×` Error Gap):** At `8×` KV compaction (`128 -> 16`), local unweighted `DeltaS` and contrastive `DeltaKV` scorers scored `L2 = 0.1031` (failing a `0.05` kill bar) because dropping non-selected keys shrinks the softmax partition function. Combining **Attention Matching** NNLS log-mass bias $\beta = \ln B$ and regularized least-squares value refitting $C_2$ (`arXiv:2602.16284`) reduced L2 error to **`1.55×10^{-6}`** (`66,456.5×` lower than unweighted selection, `1.78×10^6×` lower than recency/sink). We deploy this inside hybrid `1×`-symbol / `4×`-body `.b4c` v4 cartridges (`B4CART01`, `-58.5%` QSA footprint vs uncompressed, lossless GDN recurrent state).
4. **Direct `F_NOCACHE` NVMe `L4` Paging with Quest-Style `DC-Box` Bounds:** For 64K–128K contexts, `nvme_l4.rs` stripes 64-token (`32 KiB`, `8×` 4 KiB aligned) BF16 KV pages directly to NVMe via macOS `fcntl(F_NOCACHE)` and indexes them with Quest-style per-page `[b_min, b_max]` bounds serialized conservatively (1-ULP BF16 floor/ceil). In our checked-in release-mode CPU test (`repro/b4d_core_cargo_test_release.txt`, `65,536` tokens × `1` layer × `2` KV heads = `2 × 1,024 × 32 KiB` = **`64 MiB`** NVMe payload + `1 MiB` index), cold open took **`0.98 ms`**, `DC-Box` scan + top-8 direct `pread` took **`1.24 ms`**, write took `110.8 ms`, sampled upper-bound checks had **`0` violations**, and the buried needle ranked **`#1/1,024`**.

---

## 1. Prior Art and Attribution

Every continuous-memory algorithmic primitive in `b4d-core` builds on published literature; our contribution is the **systems decomposition, falsification boundary, and zero-dependency pure-Rust implementation**:

- **Attention Matching (`arXiv:2602.16284`, Zweiger et al., 2026):** Defined the 3-step KV compaction algorithm — highest-attention key selection ($C_1$), NNLS partition-mass bias ($\beta = \ln B$), and regularized least-squares value refitting ($C_2$). Our `b4d-core/src/compaction.rs` implements this in pure Rust with golden-ratio self-study queries and `DeltaS` scoring.
- **Quest (`arXiv:2406.10774`, Tang et al., 2024):** Introduced per-page min-max key bounding boxes for upper-bound sparse attention selection over paged KV caches. Our `DC-Box` in `b4d-core/src/nvme_l4.rs` applies Quest-style min-max bounding to `F_NOCACHE` direct NVMe pages, extended with conservative BF16 floor/ceil serialization (`bf16_floor`/`bf16_ceil`) so BF16 quantization cannot shrink bounds inward, plus zero-extra-storage midpoint centroids (`0.5 * (b_min + b_max)`).
- **Published DeltaKV (`arXiv:2602.08005`) vs. local `DeltaS` / contrastive scorers:** Published *DeltaKV* (`arXiv:2602.08005`) investigates residual-based KV compression using long-range similarity. In Section 4.1, the unweighted `DeltaS` (Frobenius recurrent-state delta $\|\Delta S\|_F$) and contrastive `DeltaKV` selectors evaluated against our FP64 analytical attention oracle are **local experimental implementations** inside `b4d-core`, demonstrating that key selection alone — without Attention Matching's joint $(\beta, C_2)$ reweighting and value refitting — fails exact needle attention reconstruction by `6.65×10^4×`.

---

## 2. Falsification: `.b4g` Continuous KV (`1/30`) vs. `.b4i` Symbolic Index (`22/30` Top-1, `30/30` Top-12)

### 2.1 Controlled 30-Query Symbol Recall Failure

We compressed 50 real source files from the `hull` compiler (`38,400` source tokens -> `400` Global-NoPE prefix slots, `96.0×` compression, `5.122 MB`, `222.35s` build; `O(1)` single-file hot update in `4,662.1 ms`) and evaluated 30 `function name -> exact file path` queries (`seen` and `unseen`). Note the retrieval-budget distinction: continuous models emit a **single generated path**, whereas `.b4i` returns a **ranked candidate list**. We therefore report `.b4i` `top-1` (`22/30`) alongside `top-5` (`29/30`) and `top-12` (`30/30`):

| Memory Mechanism | Exact File Recall | Mean Latency per Query | Failure Mode / Behavior |
| --- | :---: | ---: | --- |
| Stock `deep` (`Muse-Glimmer-1.5-30B-INT4`, 1 generated path) | `0/30` (`0.0%`) | — | Hallucinates generic `.ts`/`.rs`/`.scala` paths |
| Passive `.b4g` (`DeltaS+AM` seeded, 1 generated path) | `0/30` (`0.0%`) | — | Learns `.zig` language prior (`src/lexer.zig`), wrong paths |
| Gradient-refined `.b4g` (`35` steps, `453.7s`, 1 generated path) | `1/30` (`3.3%`) | — | Learns `packages/hull-*/src/*.zig`, then mode-collapses onto `packages/hull-emit/src/emit.zig` |
| **Symbolic `.b4i` (`RepoIndex`, `B4IDX001`) — `top-1`** | **`22/30` (`73.3%`)** | **`0.872 ms`** | Single top-ranked candidate; zero hallucinated paths |
| **Symbolic `.b4i` (`RepoIndex`, `B4IDX001`) — `top-5` / `top-12`** | **`29/30` (`96.7%`) / `30/30` (`100.0%`)** | **`0.872 ms`** | Ranked candidate list; `100%` recall within 12 candidates |

**Systems conclusion:** Continuous low-rank/compressed KV attention slots encode distributional priors (language, idioms, coding conventions), **not** high-entropy associative hash tables (`symbol -> exact file:line`). Even under the strict 1-candidate budget (`22/30` vs `1/30`), symbolic indexing beats continuous KV by `+70.0 pp`.

### 2.2 Pure-Rust `.b4i` Architecture and Live CPU Benchmarks

`b4d-core/src/repo_index.rs` is a zero-dependency AST/lexer indexer supporting 7 languages (`.rs`, `.metal`, `.zig`, `.wgsl`, `.hull`, `.ts`/`.tsx`/`.js`/`.mjs`, `.py`), including Rust char-literal/generic stripping, block-comment handling, Effect v4 TypeScript declarations (`Effect.fn`, `Layer.*`, `S.Struct`, `S.TaggedUnion`), exact 1-hop caller/callee graphs, and incremental `update_file` preserving incoming caller edges.

**Live CPU Benchmarks (Release Mode, Zero GPU, [`repro/b4d_core_cargo_test_release.txt`](repro/b4d_core_cargo_test_release.txt) & [`repro/b4_review_pack_cpu_bench.json`](repro/b4_review_pack_cpu_bench.json)):**

| Benchmark Target | Scale | Build / Packet Time | Index Size / Compression | Exact Query / Update |
| --- | --- | ---: | ---: | ---: |
| `b4d-core` unit suite (checked-in release log) | `11` files, `463` syms, `1,366` calls | **`5.18 ms`** build · **`1.45 ms`** load | — | **`0.038 ms`** query · **`1.443 ms`** 1-file update |
| `b4` live `b4 review-pack HEAD~5...HEAD` | `4,651` source files (`297.7 MB` / `283.9 MiB` raw source) | **`494.37 ms`** median (3 runs) | `36,664` char packet (`63` sym+caller lines) | Full diff + 1-hop `.b4i` callers |
| `hull` live `b4 review-pack HEAD~5...HEAD` | `844` source files (`10,439,825 B` raw source) | **`256.46 ms`** median (3 runs) | `37,112` char packet (`86` sym+caller lines); archived `hull.b4i` **`1,074,281 B` (`1.025 MiB` / `1.074 MB`, `9.72×` vs raw)** | Full diff + 1-hop `.b4i` callers |
| Archived `hull` full index | `742` files, `7,183` syms, `21,750` calls | `202.21 ms` | `1.025 MiB` (`1,074,281 B`, `hull.b4i`) | **`0.872 ms`** mean/query (`22/30` top-1, `30/30` top-12) |
| Archived `Monorepo-7.5K` full index | `7,501` files, `29,943` syms, `15,727` calls | `499.90 ms` | — | `15/16` exact Turn-0 card recall |
| Archived `effect-v4` full index | `3,215` files, `29,836` syms, `26,756` calls | `345.56 ms` | — | Full Effect v4 symbol graph |

*(Note: The two `review-pack` medians above were captured against `HEAD~5...HEAD` on 2026-12-30; `verify_p4_cpu.sh` now records exact `base_commit` and `head_commit` SHAs alongside `HEAD~5...HEAD` on every fresh run so moving ranges remain auditable. Also note the corpus mismatch on `hull`: the `9.72×` ratio divides the `2026-12-30` `844`-file raw source total (`10,439,825 B`) by the historical `742`-file `hull.b4i` artifact (`1,074,281 B`), not a same-commit matched corpus.)*

---

## 3. End-to-End Multi-Turn Agent Navigation Wins (and Uncapped Ties / Failure Modes)

Injecting a deterministic `<1 ms` Turn-0 `.b4i` Repo Card (top matching symbols, exact `file:start-end`, signatures, and 1-hop callers) changes multi-turn agent trajectories across both 30B dense (`Muse-Glimmer-1.5-30B-INT4`, `deep`) and 35B-A3B MoE (`Qwen4-35B-A3B`, `fast`) models:

### 3.1 20-Task Multi-Turn Navigation Benchmark Across `b4` + `hull` (`max_turns = 6`, `Muse-Glimmer-1.5-30B-INT4`)

| Arm (20-task navigation suite) | Solved | Turn-1 Solved | Mean Turns | Mean Explore Calls | Total Tokens | Wall Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm 1: Stock `deep` (blind) | `12/20` (`60.0%`) | `0/20` (`0%`) | `4.80` | `4.10` | `129,565` | `443.4s` |
| **Arm 2: Stock `deep` + `.b4i` Turn-0 Card** | **`19/20` (`95.0%`, `+35.0 pp`)** | **`10/20` (`50%`)** | **`2.10` (`-56.3%`)** | **`1.10` (`-73.2%`)** | **`72,116` (`-44.3%`)** | **`351.0s` (`-20.8%`)** |
| Arm 3: `LoRA-Muon` + `.b4i` Turn-0 Card | `17/20` (`85.0%`) | `10/20` (`50%`) | `2.30` | `1.40` | `82,897` | `347.1s` |

*(Arm 3 solved `10/10` on `hull` with `-19%` generation tokens, but regressed `-2` `b4` tasks because the single-shot kernel LoRA disrupted multi-turn tool formatting.)*

### 3.2 16-Task Zero-Path Navigation Benchmark on `Monorepo-7.5K` (`7,501` Files, Capped vs Uncapped)

| Suite / Arm | Solved | Turn-1 | Mean Turns (Solved) | Mean Explore | Total Tokens | Wall Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Capped (`max_turns=6`): `fast` (`Qwen4-35B-A3B`) blind | `9/16` (`56.2%`) | `0/16` | `4.94` (`4.11`) | `4.12` | `91,710` | `107.1s` |
| **Capped: `fast + .b4i`** | **`15/16` (`93.8%`, `+37.5 pp`)** | `2/16` | **`2.94` (`2.73`)** | **`1.50` (`-63.6%`)** | **`64,987` (`-29.1%`)** | **`70.8s` (`-33.9%`)** |
| Capped: `deep` (`Muse-Glimmer-1.5-30B-INT4`) blind | `10/16` (`62.5%`) | `0/16` | `4.81` (`4.10`) | `4.19` | `86,040` | `284.2s` |
| **Capped: `deep + .b4i`** | **`13/16` (`81.2%`, `+18.8 pp`)** | **`6/16`** | **`2.88` (`2.15`)** | **`1.62` (`-61.3%`)** | **`68,293` (`-20.6%`)** | **`226.4s` (`-20.3%`)** |
| Uncapped: `fast` blind | **`16/16` (`100.0%`)** | `0/16` | `5.44` (`5.44`) | `4.25` | `311,404` | `226.9s` |
| **Uncapped: `fast + .b4i`** | **`16/16` (`100.0%`, tie)** | `2/16` | **`3.56` (`3.56`)** | **`2.06` (`-51.5%`)** | **`127,302` (`-59.1%`)** | **`93.2s` (`-58.9%`)** |
| Uncapped: `deep` blind | `11/16` (`68.8%`) | `0/16` | `27.12` (`5.27`) | `26.44` | `5,601,021` | `1,903.5s` |
| Uncapped: `deep + .b4i` | **`14/16` (`87.5%`, `+18.8 pp`)** | **`6/16`** | `30.19` (`2.43`) | `29.06` | `7,236,913` (`+29.2%`) | **`863.6s` (`-54.6%`)** |

**Two critical operational findings from the uncapped run:**
1. **Accuracy tie on uncapped `fast`:** Both `fast` blind and `fast + .b4i` solved **`16/16` (`100%`)** when `max_turns` was removed. Under that uncapped regime, `.b4i` delivered cost and latency gains (`-58.9%` wall time, `-59.1%` tokens, `-51.5%` explore calls) rather than an accuracy increase.
2. **Looping token blow-up on uncapped `deep`:** Removing `max_turns` entirely let `deep` enter repetitive tool loops on the few unsolved episodes (`max_turns_seen = 105` blind, `446` on one stuck `+b4i` episode), raising aggregate tokens by **`+29.2%`** (`5,601,021 -> 7,236,913`) even as solved tasks dropped to `2.43` turns and total wall time halved (`1,903.5s -> 863.6s`). Uncapping `max_tokens` is mandatory ([`falsified-by-agentic-rnd`](../../notes/falsified-by-agentic-rnd/note.md)), but multi-turn harnesses still require duplicate-call / no-progress loop detection.

---

## 4. Continuous Memory Tier: Why Unweighted Selection Fails, Hybrid `.b4c`, and `DC-Box` NVMe `L4`

### 4.1 Controlled `8×` KV Compaction Proof (`N=128 -> B=16`)

Using an FP64 analytical attention oracle (kill bar `L2 <= 0.05`):

| `8×` KV Compaction Method (`128 -> 16`) | Needle Attention L2 Error | Ratio vs AM-Reweighted | Kill Bar (`<= 0.05`) |
| --- | ---: | ---: | :---: |
| Recency only (`last 16`) | `2.757521` | `1.78 × 10^6 ×` worse | **FALSIFIED** |
| Sink-4 + Recency-12 | `2.757521` | `1.78 × 10^6 ×` worse | **FALSIFIED** |
| Local unweighted `DeltaS` ($\|\Delta S\|_F$) | `0.103085` | **`6.65 × 10^4 ×` worse** | **FALSIFIED** |
| Local unweighted contrastive `DeltaKV` | `0.103085` | **`6.65 × 10^4 ×` worse** | **FALSIFIED** |
| **`DeltaS` + Attention Matching ($\beta = \ln B$, Cholesky $C_2$)** | **`1.551 × 10^{-6}`** | **`1.0×` (baseline)** | **PASS** |

**Why unweighted selection fails (and causal scope):** Even when `DeltaS` selects the exact buried needle key, discarding 87.5% of background keys shrinks the softmax denominator $Z = \sum_j \exp(q \cdot k_j / \sqrt{d})$, inflating the needle's weight and distorting the output vector by `L2 = 0.1031`. Applying Attention Matching (`compaction.rs`) changes **both** the NNLS log-mass bias $\beta = \ln B$ and regularized least-squares value refitting $C_2$ together, cutting L2 error by **`66,456.5×`** to `1.551 × 10^{-6}` (this experiment evaluates the joint $(\beta, C_2)$ refit rather than isolating $\beta$ alone). *(Companion WGSL prototype note: in an experimental GPU scorer prototype, `build_ok=true` and `wgsl_check.ok=true` with `10` peak live scalars at `score_deltakv_gpu:41`, while the stricter `check_ok` static-prover pass returned `false` due to an unresolved static-analysis check in that prototype; production compaction runs on the verified Rust path in `compaction.rs`.)*

In `b4d-core`, this feeds **`.b4c` v4 Hybrid Cartridges (`B4CART01`)** (`cartridge.rs` + `model.rs::build_hybrid_cartridge`), whose fidelity properties are **architectural design guarantees** backed by unit serialization logic rather than a checked-in end-to-end GPU evaluation log in `repro/`:
- **Lossless GDN recurrent state (design guarantee):** Serializes the $O(1)$ GDN recurrent state directly without compaction across 30K–100K token contexts.
- **Uncompressed symbol prefix and recency tail (design guarantee):** Pins an exact `1×` exported symbol/invariant prefix (`sink_keep = prefix_tokens.len().max(64)`) and `1×` recency tail (`tail_keep = 512`, `beta = 0.0`).
- **Compacted middle body (`4×`):** Compacts the middle code body **`4×`** via windowed Attention Matching (`C_1, beta, C_2`), recording **`-58.5%`** QSA cache footprint reduction in hybrid mode. *(Evidence note: `-58.5%` is preserved as an archived scalar in `repro/b4_review_pack_cpu_bench.json` without a checked-in before/after byte breakdown or live GPU evaluation log; the `4×` hybrid body design is distinct from the synthetic `8×` `128 -> 16` L2 experiment above, and the `archived_b4i_zero_invented_symbols = true` flag verifies the `.b4i` 30-query index rather than measuring hybrid `.b4c` hallucination rate end-to-end.)*

### 4.2 Direct `F_NOCACHE` NVMe `L4` Paging + Quest-Style `DC-Box` Index (`nvme_l4.rs`)

When working context exceeds physical GPU KV capacity (64K–128K+ tokens), `nvme_l4.rs` archives cold 64-token KV pages directly to `.b4l4` files with macOS `fcntl(fd, F_NOCACHE, 1)` (`F_NOCACHE = 48`) so direct `pread`/`pwrite` bypasses the OS unified buffer cache with zero RAM bloat:
- **Per-head page size:** `64 tokens × 128 head_dim × 2 B (BF16) × 2 (K + V) = 32,768 bytes = 32 KiB` (`8×` 4 KiB NVMe page alignment).
- **Total 64K test payload (1 Global-NoPE layer, 2 KV heads, 1,024 pages/head):** `2 KV heads × 1,024 pages × 32,768 bytes = 67,108,864 bytes` (**`64 MiB`**), plus a `1 MiB` resident `DC-Box` index (`2 × 1,024 × 512 B`).

Each page stores a `512 B` resident BF16 `DC-Box` `[b_min, b_max]`:
- **Channel A (Quest-style Per-Page Upper Bound):** $\text{UB}(q, p) = \sum_d \max(q_d b_{\min,d}, q_d b_{\max,d}) \ge \max_{t \in p} q \cdot K_t$. Serializing `b_min` via 1-ULP `bf16_floor` and `b_max` via 1-ULP `bf16_ceil` ensures each page's computed upper bound does not fall below its maximum token inner product (up to FP32 dot-product rounding tolerance `1e-3`).
- **Channel B (Zero-Cost Midpoint Centroid):** $c_d = \tfrac{1}{2}(b_{\min,d} + b_{\max,d})$ for secondary ranking.
- **Important distinction (upper bound vs. top-k recall):** A valid per-page upper bound does **not** prove that selecting the top-8 pages by $\text{UB}(q, p)$ contains every true top-scoring token across arbitrary query/cache distributions, because loose bounding boxes can outrank tighter boxes holding higher-scoring keys. The unit test below verifies one synthetic temporal-locality needle workload, not a distribution-free zero-false-negative guarantee.

**Live Release-Mode CPU Proof (Checked-In Log [`repro/b4d_core_cargo_test_release.txt`](repro/b4d_core_cargo_test_release.txt), `65,536` tokens × `1` layer × `2` KV heads = `64 MiB`):**
- `write = 110.8 ms`
- `cold_open = 0.98 ms` (reads header + `1 MiB` `DC-Box` index only)
- `DC-Box + top-8 direct pread = 1.24 ms`
- **`UB_violations = 0`** across `33` sampled pages (`p % 32 == 0` plus `needle_page = 731`) × `8` queries (needle + 7 random; this `33 × 8` sampling geometry comes from external `b4d-core/src/nvme_l4.rs` source rather than being printed verbatim in `b4d_core_cargo_test_release.txt`); buried needle ranked **`#1 / 1,024`**.
- All **`40/40`** `b4d-core` release tests pass in **`0.12s`**.

---

## 5. Architectural Split & Open Next Step

| Memory Role | Right Primitive | Latency | Fidelity / Evidence Scope |
| --- | --- | ---: | --- |
| Exact file paths, signatures, 1-hop callers | **`.b4i` Symbolic Index (`RepoIndex`)** | `0.038–0.872 ms/query` | `22/30` top-1 · `30/30` top-12, `0` invented symbols (`repro/b4_review_pack_cpu_bench.json`) |
| Synthetic `8×` KV compaction (`128 -> 16` slots) | **Attention Matching (`DeltaS` + $\beta, C_2$)** | CPU oracle test | `1.55e-6` L2 (`66,456.5×` lower than unweighted `0.1031`) |
| Whole-repo warm context + idioms | **Hybrid `.b4c` v4 (`1×` sym + `4×` AM body + lossless GDN)** | `<150 ms` *(unbundled historical)* | `-58.5%` QSA footprint *(archived scalar; no checked-in raw byte breakdown or live lossless-state log)* |
| 64K–128K cold episodic recall | **`.b4l4` `F_NOCACHE` NVMe + Quest `DC-Box`** | `0.98 ms` open · `1.24 ms` top-8 read | `0` sampled UB violations (`33 × 8` in external `nvme_l4.rs`); `#1/1,024` needle example |
| Behavioral steering / domain idioms (zero weight edit) | **Upper Global-NoPE `.b4g` (`L15..51`)** | `121.2 µs` (`v2`) | `+8.3..+20.8 pp` `pass@4` ([`post-training-collapse-and-nope-cartridges`](../../notes/post-training-collapse-and-nope-cartridges/note.md)) |

**Explicit Open Next Step (Not Yet Executed Live):**
The live end-to-end 64K–128K multi-turn long-horizon benchmark harness — which pushes both `Qwen4-35B-A3B` (`fast`) and `Muse-Glimmer-1.5-30B-INT4` (`deep`) past `3×–5×` physical `max_seq` while testing automatic `DeltaS+AM` compaction, `.b4l4` archival, and model-callable `memory_pin` / `memory_recall` against 3 buried Turn-1 production invariants — is implemented externally and verified structurally, **but has not yet been executed on a live GPU server**. Existing CPU unit logs do not establish end-to-end agent memory quality, sustained decode throughput, or automatic compaction stability at 64K–128K.

---

## References

- Zweiger et al. (2026). *Fast KV Cache Compaction via Attention Matching* (`arXiv:2602.16284`).
- Tang et al. (2024). *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference* (`arXiv:2406.10774`).
- *DeltaKV* (`arXiv:2602.08005`, residual-based KV compression using long-range similarity; distinct from the local Frobenius `DeltaS` and contrastive selectors evaluated in Section 4.1).
