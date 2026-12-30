# Dual-Silicon Apple Metal LLM Serving and On-Device 30B/35B LoRA Training

**Engine:** `b4d`, a zero-dependency pure-Rust and raw Apple Metal inference and LoRA training engine (`owensbla/b4`, commits `930808c` through `d1ba24f`).

**Hardware Evaluated:**
- **Apple M4 Max:** 40-core Apple9 GPU with Dynamic Caching & HW BF16 AMX, 128 GB unified RAM, 546 GB/s.
- **Apple M1 Max (64 GB):** 32-core Apple7 GPU with fixed register file, 64 GB unified RAM, 400 GB/s.

**Models Evaluated:**
- **`Qwen4-35B-A3B` (`fast`, API alias `b4-fast`):** 40-layer hybrid (30 Gated DeltaNet + 10 Query-Shared Attention), 256-expert MoE (`top_k=8`), Q4G32 dense/MoE + Q8G64 HyperConnections/router, 12.8 GB `mmap` PLE N-gram sidecar, 5-layer DFlash-2 drafter.
- **`Muse-Glimmer-1.5-30B-INT4` (`deep`, API alias `b4-pro`):** 52-layer dense hybrid (39 Sliding-Window Attention `SWA-2048` + 13 Global NoPE layers, 2 KV heads, `head_dim=128`), Fractional-Q4 (`g256`), QAT INT4 DFlash-2 drafter.

---

## Abstract

Deploying 30B–35B quantized language models across heterogeneous Apple Silicon exposes microarchitectural cliffs that single-chip benchmarks miss. We present the kernel architecture, speculative decoding policies, CPU/storage co-processing primitives, and native Metal LoRA training stack of `b4d` across Apple7 (M1 Max 64 GB) and Apple9 (M4 Max 128 GB). Explicitly building on published prior art — Marlin/CUTLASS/`llama.cpp` `0x6400` FP16 nibble dequantization and DFlash-2 block-diffusion drafting — we report five engineering results backed by checked-in live M1 Max request logs (`repro/m1max_20prompt_bench.json`), bundled M4 Max benchmark JSON captures (`repro/archived_m4max_runs.json`), and archived single-host records (explicitly separated by evidence tier in Section 8):

1. **Apple7/8 vs. Apple9+ Register-Spill Cliff (Inferred Mechanism) & Dual-Silicon Verify Policies (Archived Historical + Commit-Pinned):** Replacing `linear_fq4_m4_tg64` with the zero-barrier streaming `M=4` kernel (`linear_fq4_m4_s32_4r`) speeds M4 Max by `+26.4%` throughput (`-20.9%` latency, `72.33 -> 57.21 ms`) but triggers a **`6.27×` slowdown between those two kernels on M1 Max** (`155.29 -> 973.05 ms`; register spilling is an inferred mechanism from Apple7's fixed register file, as no hardware spill counters are archived). Runtime dispatch on `MTLGPUFamilyApple9` (`supports_apple9()`) restores M1 Max latency (`154.18 ms`, `6.31×` recovery) and pairs each GPU family with its measured verify-cost curve (`1.00× / 1.50× / 2.23× / 3.13×` on M4 vs. `1.00× / 2.41× / 2.66× / 3.96×` on M1, yielding `+23.1%` archived live E2E decode on M1 Max).
2. **Sparse-MoE vs. Dense DFlash-2 Confidence-Floor Bifurcation (Bundled M4 JSON + Fresh Live M1 JSON):** In our controlled 3-prompt M4 Max ablation (`repro/archived_m4max_runs.json`), raising the cumulative selector confidence floor from `0.04` (dense default) to `0.55` on sparse-MoE `Qwen4-35B-A3B` — motivated by avoiding redundant expert reads at speculative slots `4..7` — lifted observed aggregate throughput (`480 tok / total_sec`) from `128.00` to **`144.14 tok/s`** (`+12.6%` from the floor change alone; **`+21.6%`** over `AR S=1` `118.52 tok/s`; arithmetic mean `128.83 -> 147.20 tok/s`, `+14.3%` from floor / `+24.3%` vs `AR S=1` `118.40`, peak `171.3 tok/s`), though all three arms diverged in greedy `sha256_prefix` outputs on all 3 prompts and no hardware expert-union or DRAM-traffic counters were archived (Section 3.2, Section 8). On a fresh 20-prompt, 4-domain sequential live suite on Apple M1 Max (64 GB) (`repro/m1max_20prompt_bench.json`, fixed `max_tokens=256` budget, no M1 AR baseline), `Qwen4-35B-A3B` (`fast`, run before lazy-loading `deep`) achieves **`69.31 tok/s` mean** (median `70.5`, peak `100.7`, `64.34%` accepted/emitted decode tokens, `2.776` pooled `tok/step`), and at `T=0.6` on 5 matched prompts achieves `63.32 tok/s` (`2.741` pooled `tok/step`, `-3.0%` vs `2.826` greedy pooled; `2.904` unweighted mean `tok/step`, `+1.0%` vs `2.876` greedy unweighted). Co-resident `Muse-Glimmer-1.5-30B-INT4` (`deep`, loaded after Arms 1–2) achieves **`18.84 tok/s` mean** (`39.45%` accepted/drafted tokens, peak `21.5 tok/s`).
3. **M4 Max BF16-AMX Prefill Kernels (Bundled M4 JSON + Archived Microbenchmarks):** Six BF16-AMX prefill kernels keeping threadgroup SRAM `<= 7.0 KB` (`repro/archived_m4max_runs.json`) beat MLX gather-matmul by **`2.23×` on sparse-MoE prefill** (`2.083 ms` vs `4.636 ms` Gate/Up; `1.040 ms` vs `2.318 ms` Down) and lift full 40-layer `S=256` prefill to `222.90 ms` (`1,148.5 tok/s` eq), while MLX remains faster on the dense `linear_q4_256x10240x2048` projection (`0.949 ms` vs `1.127 ms`, `0.84×`). Archived `fq4_bench` probing of 21 candidates reported a `14.60 TFLOPS` ceiling for `simdgroup_half8x8` and `simdgroup_bfloat8x8`.
4. **CPU/Storage Co-Processing (Archived Single-Host Benchmarks):** Falsifying synchronous macOS XNU `madvise(MADV_WILLNEED)` (`1,192 ms` cold vs `1,184 ms` baseline) motivated a persistent `PleGatherPool` (`7.0×–14.5×` cold NVMe gather speedup); sNaN-safe `aarch64` NEON `FMAX`/`FMAXV` top-k pre-filtering sped up `16 × 262,144` sampling by `6.11×` plain / `54.21×` penalized; and bit-exact NEON `Q8_32` KV parking (`4.52×` quant speedup, `-47%` RAM, `0.0%` multi-swap peak drift) enabled `37.8×` M1 Max (`>4,560`-tok wrap) and `360×` M4 Max (`7,401`-tok) session resume.
5. **Zero-Dependency Native Metal 30B/35B Training (Archived Runs; `review-v2` Corroborated in [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md)):** FP64-finite-difference-verified Metal backward kernels and FP32 AdamW train 30B dense Glimmer LoRAs inside `14.99–17.30 GB` VRAM (`37.8 -> 59.95 tok/s`; `review-v2` `17.30 GB` / `43.9 tok/s` independently logged in [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md)) and 35B sparse Qwen4 LoRAs inside `21.38–22.72 GB` VRAM (`748.5 tok/s` steady overfit; `361.3 tok/s` average / `1,016 tok/s` peak on WGSL kernel training) with `<0.02 ms` hot-swap into live serving.

---

## 1. Prior Art and Scope of Contribution

To avoid inflating novelty claims, we separate established techniques we reuse from the dual-silicon systems engineering deltas we measure. Direct links appear in the References section; exact line-level implementation correspondence with `llama.cpp` and SGLang was not independently audited in this repository.

| Primitive | Prior Art Credited | Our Engineering Delta |
| --- | --- | --- |
| **FP16 `0x6400` 4-bit nibble dequant** | Marlin [1], CUTLASS [2], `llama.cpp` [3] | Applied uniformly across Q4G32, Fractional-Q4 (`g256`), sparse-MoE `project_gu_bf16`, and backward `fq4_bwd_x` (`+12%..+16%` backward, `+29.8%` M4 / `+21.0%` M1 `M=1` decode), with exhaustive 16-nibble runtime GPU parity (`dea2e16`, `572b939`) and explicit `T <= 4` guard against Apple7 register cliffs (`ba58373`). |
| **Block-diffusion speculative drafting (`DFlash-2`)** | DFlash / DFlash-2 (RadixArk) [4], SGLang [5] | Pure Rust + Metal port (`dflash.rs`), lossless `q_sparse` penalty/nucleus alignment (`c0ce140`), **MoE vs. Dense confidence-floor bifurcation** (`0.55` vs `0.04`), and **GPU-family-aware verify caps & AR bypass thresholds** (`5cbf26b`). |
| **SIMD-group matrix GEMM on Apple Silicon** | MLX (`mlx.fast`) [6], `llama.cpp` Metal [3] | Empirical `14.60 TFLOPS` M4 Max AMX probing, `<= 7.0 KB` SRAM / `<= 8` accumulator sparse-MoE prefill kernels beating MLX by `2.23×` on MoE gather-matmuls (`repro/archived_m4max_runs.json`), plus Apple7/8 vs. Apple9+ small-`M` kernel dispatch (`e0b32fb`, `ba58373`). |
| **Q8 KV quantization & multi-session prefix caching** | SKVQ [7], `llama.cpp` `Q8_0` [3], vLLM [8] | Bit-exact `aarch64` NEON `Q8_32` BF16-scale codec with zero cumulative multi-swap peak drift across all 32,640 nonnegative finite BF16 magnitudes (`2ffae9c`, `a740f5f`), supporting hybrid SWA + Global NoPE + DFlash ring-buffer rewind (`4c9883b`). |
| **On-device quantized LoRA / RLVR training** | QLoRA [9], GRPO [10], DAPO [11], Dr. GRPO [12] | Zero-Python, zero-crate Rust + Metal activation-checkpointed trainer (`glimmer_train.rs`, `qwen4_train.rs`) running dense 30B inside `14.99–17.30 GB` VRAM and 35B MoE inside `21.38–22.72 GB` VRAM with `<0.02 ms` live hot-swap (`930808c`, `b42bb72`, `dd0a8c1`). |

---

## 2. Dual-Silicon Microarchitecture: The Apple7 vs. Apple9+ Register-Spill Cliff

### 2.1 Why a `+26.4%` M4 Max Optimization Caused a `6.27×` M1 Max Regression

On Apple9+ GPUs (M3/M4), **Dynamic Caching** allocates register file and threadgroup memory from a unified per-core on-chip SRAM pool dynamically at threadgroup launch. On Apple7/8 GPUs (M1/M2), the register file per core is statically partitioned; crossing the per-thread register threshold spills registers to device-backed thread-local memory. *(Note: hardware performance-counter spill traces are not bundled in this repository; the attribution rests on the architectural difference between Apple7 and Apple9 plus the measured latency cliff and recovery below.)*

In commit `6c8a569`, we replaced Glimmer's `M=2..4` Fractional-Q4 verify kernel (`linear_fq4_m4_tg64`: `2 KB` `threadgroup bfloat4 X_tile[4][64]`, `~26` registers/thread, two barriers per K-block) with `linear_fq4_m4_s32_4r` (zero barriers, zero threadgroup memory, 32 lanes per row, 4 output rows per simdgroup, holding 4 `uint4` weight rows + 4 `float4` accumulators + 4 `float4` activations live simultaneously).

- **On M4 Max (Apple9):** Eliminating barriers and threadgroup round-trips cut full-model `M=4` Fractional-Q4 matmul latency by **`-20.9%`** (**`+26.4%` throughput increase**, `72.33 -> 57.21 ms`; `+33.7%` throughput at `M=2`).
- **On Apple M1 Max (64 GB, Apple7):** Live serving immediately exposed a **`6.27×` latency cliff** (`973.05 / 155.29 = 6.266×`): `M=4` matmul time jumped from **`155.29 ms` to `973.05 ms`**, collapsing LoRA decode to `4.0 tok/s`.

### 2.2 Runtime `MTLGPUFamilyApple9` Dispatch (`e0b32fb`, `ba58373`)

We added `MetalDevice::supports_apple9()` querying `[MTLDevice supportsFamily:MTLGPUFamilyApple9]` (enum `1009`, verified `true` on M4 Max and `false` on Apple M1 Max (64 GB) in `tests.rs:7028`) and bifurcated both Glimmer (`glimmer.rs:283`) and Qwen4 (`model.rs:4935`, `select_q4_verify_kernel`) dispatch:

| Kernel / Workload | M4 Max (Apple9, `supports_apple9=true`) | Apple M1 Max (Apple7, `supports_apple9=false`) | Measured Result |
| --- | --- | --- | --- |
| **Glimmer `M=1` decode** (`dea2e16`) | `linear_fq4_s1_vec` (`0x6400` + `bfloat4`) | `linear_fq4_s1_vec` (`0x6400` + `bfloat4`) | M4: `49.30 -> 37.98 ms` (**+29.8%** throughput, `349.0 GB/s`); M1: `72.11 -> 59.62 ms` (**+21.0%**, `222.3 GB/s`) |
| **Glimmer `M=2..4` verify** (`e0b32fb`) | `linear_fq4_m4_s32_4r` (0 barrier, 4r/sg) | `linear_fq4_m4_tg64` (`2 KB` `X_tile`, `0x6400`) | M4: `72.33 -> 57.21 ms` (**-20.9%** latency / **+26.4%** throughput); M1: `973.05 -> 154.18 ms` (**6.31× recovery**, `+5.8%` vs `163.06 ms` baseline) |
| **Glimmer `M=5..8` verify** (`archived_m4max_runs.json`) | `linear_fq4_m8_k128_bf16` (`BN=32`, `10.56 KB`) | `linear_fq4_m8_k128_bf16` (`BN=32`, `0x6400`) | M4 3-prompt E2E: `36.23 -> 39.33 tok/s` arithmetic mean (`36.01 -> 39.09` aggregate, **+8.6%**, 100% SHA match) |
| **Glimmer `M=9..16` verify** (`572b939`) | `linear_fq4_m16_bf16` (double-buffered `13.06 KB`) | `linear_fq4_m16_bf16` | M4: `109.2 -> 104.0 ms` (**+5.0%**) |
| **Qwen4 `M=1` decode** (`dea2e16`) | `linear_q4_s1_vec` (`0x6400` + `bfloat4`) | `linear_q4_s1_vec` (`0x6400` + `bfloat4`) | M4: `3.40 -> 2.92 ms` (**+16.3%**) |
| **Qwen4 `M=2..4` verify** (`ba58373`) | `linear_q4_m4_s32_4r` | `linear_q4_m4_tg64` | M4 `S=4`: `gdn_proj +11.4%`, `qsa_proj +15.0%`, `lm_head +14.3%` (`1,521 GB/s`) |
| **Qwen4 `M=5..16` verify** (`ba58373`) | `M16N32Bf16` (`N >= 4096`) / `M16Fast` (`N < 4096`) | `M16Fast` FP16 AMX (`N <= 4096`) / `M16N32Bf16` (`N > 4096`) | M1: FP16 AMX `+20%..+49%` vs software BF16 at `N <= 4096`; `lm_head` shortlist always keeps full BF16 range (`select_q4_shortlist_verify_kernel`) |

### 2.3 Distinct Dual-Silicon DFlash-2 Verify-Cost Curves (`5cbf26b`)

Because Apple7 lacks Dynamic Caching and pays a higher relative latency jump from `M=1` to `M=4` (`154 ms / 64 ms = 2.41×`) while `M=8` (`169 ms = 2.66×`) costs only **`+10%`** more than `M=4`, using M4 Max's speculative verify thresholds on M1 Max leaves substantial throughput on the table.

Measured full-layer verify cost relative to `M=1` (plus `~0.25×` drafter overhead) in `glimmer.rs:556-586` (`adaptive_dflash_verify_cap_for_gpu`):

| GPU Family | `M=1` | `M=4` | `M=8` | `M=16` | AR Bypass (`cap=1`) | `S=4` Band | `S=8` Band | `S=16` Band | Reprobe Seed |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: |
| **Apple9+ (M3/M4)** | `1.00×` | **`1.50×`** | `2.23×` | `3.13×` | `accept_ema < 1.70` | `[1.70, 2.60)` | `[2.60, 4.50)` | `>= 4.50` | `2.0` |
| **Apple7/8 (M1/M2)** | `1.00×` | **`2.41×`** | **`2.66×`** | `3.96×` | **`accept_ema < 2.90`** | *(skipped)* | `[2.90, 4.50)` | `>= 4.50` | `3.0` |

*Economic break-even:* On Apple M1 Max (64 GB), running `M=8` + draft costs `2.66 + 0.25 = 2.91×` an AR step; running `M=4` + draft costs `2.66×` for half the maximum yield. Bypassing DFlash for 7 steps whenever `accept_ema < 2.90` and skipping `M=4` delivered a **`+23.1%` archived live E2E decode speedup on Apple M1 Max (64 GB)** (`5cbf26b`).

---

## 3. Sparse-MoE vs. Dense DFlash-2 Confidence-Floor Bifurcation

### 3.1 Why Sparse MoE Breaks Standard Dense Speculative Drafting

In a dense Transformer (`Muse-Glimmer-1.5-30B-INT4`), verifying `S=8` candidate tokens instead of `S=4` reads the exact same weight matrices from unified memory; extra candidate slots are nearly free in bandwidth-bound regimes. Thus a low cumulative selector confidence floor (`DEFAULT_DFLASH_CONF_FLOOR_DENSE = 0.04` in `dflash.rs:65`) maximizes expected tokens per step.

In a sparse 256-expert (`top_k=8`) MoE (`Qwen4-35B-A3B`), the union of activated experts grows rapidly with `S` (measured in `repro/archived_m4max_runs.json`):
- At `S=1`, a layer reads `<= 8` experts (`7.90 ms` true GPU time on M4 Max).
- At `S=4`, up to `32` distinct experts are fetched (`12.04 ms` true GPU time).
- At `S=8`, up to `64` distinct experts are fetched (`16.92 ms` true GPU time — `+4.88 ms` / `+40.5%` over `S=4`).

Gambling on low-confidence draft positions `4..7` therefore pays an immediate `~5 ms` expert DRAM penalty on tokens that will almost certainly reject.

### 3.2 Controlled M4 Max Ablation (Sparse-MoE Confidence-Floor Sweep)

All per-prompt timings, token counts, and SHA-256 digests for the controlled 3-prompt M4 Max experiment (`160` generated tokens per prompt = `480` total tokens per arm, 15s cooldowns) are archived in [`repro/archived_m4max_runs.json`](repro/archived_m4max_runs.json) (`qwen4_confidence_floor_ablation`). Because per-prompt decode rates have different durations, we report **both** aggregation conventions explicitly:
- **Aggregate throughput (`tok/s`):** $\text{Total Tokens} / \sum_i t_i = 480 / \text{Total Time}$ (matches `mean_tok_s` in the raw JSON capture).
- **Arithmetic mean (`tok/s`):** $\frac{1}{3}\sum_i r_i$ across the three displayed per-prompt rates.

We also separate the **controlled confidence-floor change** (holding tuned kernels fixed, `conf_floor=0.04 -> 0.55`) from the **historical pre-tuning baseline** (`100.5 tok/s`, which predated both kernel tuning and the confidence-floor split and has no per-prompt JSON capture):

| Arm (M4 Max, `Qwen4-35B-A3B`) | `rust_spsc` (`tok/s`, `s`) | `metal_rmsnorm` (`tok/s`, `s`) | `pde_swe` (`tok/s`, `s`) | Aggregate `tok/s` (`480/s`) | Arith. Mean `tok/s` | Total Time | vs. `AR S=1` (Agg / Mean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AR S=1` (no drafter) | `117.4` (`1.36s`) | `118.6` (`1.35s`) | `119.2` (`1.34s`) | **`118.5`** (`118.52`) | `118.40` | `4.05 s` | `1.00×` |
| Pre-tuning DFlash-2 baseline *(archived historical)* | — | — | — | `100.5` | — | — | **`-15.2%`** (compound: old kernels + old policy) |
| Tuned kernels + old `conf_floor=0.04` | `132.6` (`1.21s`) | `136.0` (`1.18s`) | `117.9` (`1.36s`) | `128.0` (`128.00`) | `128.83` | `3.75 s` | `+8.0%` / `+8.8%` |
| **Tuned default (`conf_floor=0.55`)** | `119.7` (`1.34s`) | **`150.6`** (`1.06s`) | **`171.3`** (`0.93s`) | **`144.1`** (`144.14`) | **`147.20`** | **`3.33 s`** | **`+21.6%`** / **`+24.3%`** |

- **Isolated confidence-floor effect (`0.04 -> 0.55`, same tuned kernels):** **`+12.6%`** aggregate throughput (`128.00 -> 144.14 tok/s`) and **`+14.3%`** arithmetic mean (`128.83 -> 147.20 tok/s`).
- **Combined gain over `AR S=1`:** **`+21.6%`** aggregate throughput (`118.52 -> 144.14 tok/s`) and **`+24.3%`** arithmetic mean (`118.40 -> 147.20 tok/s`).

**Greedy trajectory divergence & mechanism disclosure (`N=3` confound):** Unlike `glimmer_m5_8_tile_tuning_ab` (`exact_sha_parity_all_prompts: true`), in `qwen4_confidence_floor_ablation` **all three arms (`ar_s1`, `dflash_tuned_conf0.04`, `dflash_tuned_conf0.55`) produced different `sha256_prefix` output trajectories on all 3 prompts** (`rust_spsc`: `b154d1ff8e90` vs `7901ba6959fe` vs `9be2ba14979a`; `metal_rmsnorm`: `1cbdebadc6ed` vs `d3910296da91` vs `c78eea81efa4`; `pde_swe`: `d8d784c53873` vs `b0923beeb006` vs `ff845c5e7eca`), because BF16 batched verification (`S=1` vs `S=4` vs `S=8`) breaks close greedy logit ties differently and forks generation. Furthermore, nearly the entire `+12.6%` (`conf_floor=0.04 -> 0.55`) gain comes from `pde_swe` jumping **`117.9 -> 171.3 tok/s`** (`1.36s -> 0.93s`), alongside `metal_rmsnorm` rising `136.0 -> 150.6 tok/s`, while `rust_spsc` *slowed* **`132.6 -> 119.7 tok/s`** (`1.21s -> 1.34s`). We therefore separate the **observed end-to-end timing changes** (recorded in `repro/archived_m4max_runs.json` alongside `S=1/4/8` step timings) from the **proposed expert-union / DRAM-traffic mechanism**: the archive contains timings and digest prefixes only, with no hardware DRAM traffic or per-step active-expert union counters logged, and divergent greedy trajectories on `N=3` prompts can independently alter drafter predictability.

### 3.3 Fresh 20-Prompt Multi-Domain Live Benchmark on Apple M1 Max (64 GB)

To measure observed fixed-budget throughput across 4 domains on Apple7 silicon, we executed a fresh sequential live benchmark (`repro/bench_m1max_dflash.py`, `2026-12-30`) against `b4d` (`d1ba24f`) on Apple M1 Max (64 GB). As recorded in `health_before` and `health_after` of [`repro/m1max_20prompt_bench.json`](repro/m1max_20prompt_bench.json), **`Muse-Glimmer-1.5-30B-INT4` (`deep`) was unloaded (`deep_loaded=false`) during Arms 1–2** and loaded lazily before Arm 3 (`deep_loaded=true` afterward, both models co-resident during Arm 3):

- **Arm 1 (`Qwen4-35B-A3B` / `fast`, `conf_floor=0.55`, `effort=off`, `T=0.0`, `max_tokens=256`):** 20 prompts across 4 domains (5 Rust/systems, 5 TypeScript/debug, 5 math/reasoning, 5 concise prose; `5,025` generated tokens; `17/20` hit `max_tokens`). Per-token DFlash acceptance was extracted directly from `b4d`'s Tier-0 `.b4t` binary telemetry (`20/20` matched).
- **Arm 2 (`Qwen4-35B-A3B` / `fast`, stochastic `T=0.6`, `effort=off`, `max_tokens=256`):** 5 matched prompts (`rust_01`, `rust_02`, `ts_01`, `math_01`, `prose_01`; `1,263` tokens, `4/5` hit `max_tokens`, `5/5` `.b4t` matched).
- **Arm 3 (`Muse-Glimmer-1.5-30B-INT4` / `deep`, `conf_floor=0.04`, `effort=low`, `T=0.0`, `max_tokens=256`):** 10 prompts (3 Rust, 3 TypeScript, 2 math, 2 prose; `2,560` tokens, `10/10` hit `max_tokens`) after a separate 16-token warmup absorbing `--lazy-deep` cold load (`57.18 s`), running co-resident with `fast` in 64 GB RAM.

*Experimental scope caveat:* This live M1 Max run executed sequentially with no M1 `AR S=1` control arm, no alternate confidence floor, and no untouched timing control. It establishes observed fixed-budget throughput and acceptance under the deployed configuration, **not** causal isolation of the confidence floor or AR bypass on M1 Max.

#### Summary Across All Three Arms (Apple M1 Max, 64 GB)

Because Qwen4's `.b4t` frame logs per-emitted-token acceptance (`accepted / emitted_decode_tokens`) while Glimmer's server profile logs per-draft-token acceptance (`accepted / drafted_tokens`), we report the two denominators in **separate columns** — they are not interchangeable:

| Arm | Prompts | Total Tok | Prefill Mean (`tok/s`) | TTFT Median (`ms`) | Decode Mean (`tok/s`) | Decode Median (`tok/s`) | Decode Min–Max | `fast` Accepted / Emitted | `deep` Accepted / Drafted | Avg Tok / Step (Pooled / Unweighted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen4-35B-A3B` (`fast`) greedy (`T=0.0`)** | `20` | `5,025` | `181.38` | `432.9` | **`69.31`** | **`70.5`** | `52.3 – 100.7` | **`64.34%`** (`3,220/5,005`) | — | **`2.776`** / `2.937` |
| **`Qwen4-35B-A3B` (`fast`) stochastic (`T=0.6`)** | `5` | `1,263` | `211.92` | `353.7` | **`63.32`** | **`66.3`** | `46.8 – 78.6` | **`63.75%`** (`802/1,258`) | — | **`2.741`** / `2.904` |
| **`Muse-Glimmer-1.5-30B-INT4` (`deep`) greedy (`effort=low`)** | `10` | `2,560` | `76.35` | `1,020.7` | **`18.84`** | **`18.4`** | `17.7 – 21.5` | — | **`39.45%`** (`1,270/3,219`) | **`1.992`** *(tok/round)* |

#### Domain Stratification on Apple M1 Max (Entropy Correlates with Acceptance and Throughput)

| Domain | `Qwen4-35B-A3B` (`fast`) Greedy Mean (`tok/s`) | `fast` Accepted/Emitted · Pooled `tok/step` | `fast` Mean Entropy `H` | `Muse-Glimmer-1.5-30B-INT4` (`deep`, `effort=low`) Mean (`tok/s`) | `deep` Accepted/Drafted · `tok/round` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Math / Reasoning** (`n=5` / `2`) | **`84.24`** (peak **`100.7`**) | **`72.71%`** · **`3.612`** | `0.323` | **`20.75`** (peak **`21.5`**) | **`45.20%`** · **`2.898`** |
| **TypeScript / Debug** (`n=5` / `3`) | **`70.70`** (peak `84.1`) | **`66.82%`** · **`2.979`** | `0.416` | `17.97` | `36.39%` · `1.624` |
| **Rust / Systems** (`n=5` / `3`) | **`68.80`** (peak `75.1`) | **`66.20%`** · **`2.924`** | `0.398` | `19.10` (peak `19.4`) | `39.08%` · `2.383` |
| **Concise Prose** (`n=5` / `2`) | **`53.52`** (`52.3–55.2`) | **`50.59%`** · **`2.014`** | `0.758` | `17.85` | `36.94%` · `1.635` |

#### Matched 5-Prompt Greedy (`T=0.0`) vs. Stochastic (`T=0.6`) Check on `Qwen4-35B-A3B` (`fast`)

| Prompt | Greedy (`T=0.0`) `tok/s` | Greedy `tok/step` (`acc/emitted`) | Stochastic (`T=0.6`) `tok/s` | Stochastic `tok/step` (`acc/emitted`) |
| --- | ---: | ---: | ---: | ---: |
| `rust_01` | `72.6` | `3.59` (`72.5%`) | **`78.6`** | **`3.92`** (`74.9%`) |
| `rust_02` | `63.0` | `2.66` (`62.7%`) | `55.4` | `2.34` (`57.2%`) |
| `ts_01` | `69.3` | `2.93` (`66.3%`) | `66.3` | `3.07` (`67.5%`) |
| `math_01` | `74.8` | `3.15` (`68.6%`) | `69.5` | `3.27` (`69.8%`) |
| `prose_01` | `55.2` | `2.05` (`51.8%`) | `46.8` | `1.92` (`48.3%`) |
| **Unweighted 5-Prompt Mean** | **`66.98`** | **`2.876`** | **`63.32` (`-5.5%`)** | **`2.904` (`+1.0%`)** |
| **Pooled (`total_dec / total_rounds`)** | — | **`2.826`** (`1,215/430`) | — | **`2.741` (`-3.0%`)** (`1,258/459`) |

Two empirical observations stand out:
1. **Stochastic `T=0.6` `tok/step` depends on aggregation convention:** Across the 5 matched prompts, **pooled** `tok/step` (`total_decoded / total_rounds`, which weights higher-round prompts more heavily) dropped **`-3.0%`** (`2.826 -> 2.741`), while **unweighted per-prompt mean** `tok/step` ticked up **`+1.0%`** (`2.876 -> 2.904`, averaging the stored 3-decimal per-request `avg_tokens_per_step` rates; averaging unrounded raw `decode_tokens / rounds` counts gives `2.905`). Decode speed averaged `63.32` vs `66.98 tok/s` (`-5.5%`). Exact target-distribution preservation under `T=0.6` relies on the unit-tested rejection sampler (`c0ce140`) and was not statistically tested here.
2. **Observed `Muse-Glimmer-1.5-30B-INT4` (`deep`) draft depth drops on higher-entropy domains:** On TypeScript (`1.624 tok/round`) and prose (`1.635 tok/round`), `dflash_drafted / dflash_rounds` spanned **`1.47–2.00`** (`prose_01: 244/166 = 1.47`, `prose_02: 292/146 = 2.00`, `ts_01..03: 1.61–1.90`) with decode holding `17.7–18.2 tok/s`, while lower-entropy math prompts drafted `3.46–5.09` tokens/round (`2.66–3.19 tok/round` accepted+bonus) at `20.0–21.5 tok/s`.

---

## 4. M4 Max BF16-AMX Prefill Kernels & Archived Microbenchmarks (`9249288`)

### 4.1 Sparse-MoE & Qwen4 BF16-AMX Prefill (`repro/archived_m4max_runs.json`)

Archived out-of-process microbenchmarking of 21 Fractional-Q4 prefill GEMM candidates (`fq4_bench`, `9249288`; raw profiler captures not bundled) indicated that both `simdgroup_half8x8` and `simdgroup_bfloat8x8` on M4 Max saturate near `14.60 TFLOPS` (`17.68 ms/layer` raw AMX on Glimmer 30B), while larger tiles (`BM=64, BN=64`, `>16 KB` SRAM, or `>8` accumulator tiles per simdgroup) lost threadgroup residency.

Two prefill regimes were implemented; the 6-kernel Qwen4 BF16-AMX suite is backed directly by [`repro/archived_m4max_runs.json`](repro/archived_m4max_runs.json):

1. **Sparse-MoE & Qwen4 Prefill (6 BF16-AMX prefill kernels, `6.5–7.0 KB` TG SRAM, `<= 8` accumulators, hardware transpose `simdgroup_load(..., true)`, dynamic `m1/m2/m3` active-row skipping):**

| Kernel (`M4 Max`, BF16-AMX prefill suite) | Legacy `b4d` (`ms`) | New BF16-AMX (`ms`) | Speedup vs. Legacy | MLX Min (`ms`) | `b4d` vs. MLX |
| --- | ---: | ---: | ---: | ---: | ---: |
| `linear_q4_256x10240x2048` (`6.9 KB`) | `1.223` | `1.127` | `1.09×` | **`0.949`** | **`0.84×` (MLX faster)** |
| `linear_q8_g64_256x1281x2048` (`6.5 KB`) | `0.184` | **`0.158`** | `1.16×` | `0.229` | **`1.45×` faster** |
| `hc_down_inject_256x260x8192` (`6.5 KB`) | `0.293` | **`0.178`** | `1.65×` | `0.226` | **`1.27×` faster** |
| `hc_up_mix_256x2048x256x4` (single-pass 4-ch) | `0.151` | **`0.122`** | `1.23×` | — | — |
| `moe_gate_up_S256_E256` (`BM=32, BN=64, 2×4`) | `3.317` | **`2.083`** | `1.59×` | `4.636` (2× gather) | **`2.23×` faster** |
| `moe_down_S256_E256` (`BM=32, BN=64, 7.0 KB`) | `1.866` | **`1.040`** | `1.79×` | `2.318` (gather) | **`2.23×` faster** |

*Important scope note:* MLX remains faster on the large dense `linear_q4_256x10240x2048` projection (`0.949 ms` vs `1.127 ms`, `0.84×`). `b4d`'s `2.23×` advantage over MLX applies specifically to the sparse-MoE gather-matmul rows (`moe_gate_up_S256_E256` and `moe_down_S256_E256`), not across every prefill layer.

- **Untouched control sanity (`archived_m4max_runs.json`):** `control_s1_ms` stayed flat (`7.75 -> 7.73 ms`, `0.26%` drift); `gdn_core_30x` (`10.49 -> 10.42 ms`) and `qsa_attn_10x` (`5.94 -> 5.95 ms`) confirmed negligible thermal drift.
- **Full 40-layer `Qwen4-35B-A3B` `S=256` prefill (`archived_m4max_runs.json`):** `261.82 -> 223.93 ms` (`1.169×`, `1,143.2 tok/s` eq), further improved to **`222.90 ms` (`1,148.5 tok/s` eq)** after small-`M` verify-kernel tuning.
- **Real 3,407-token shader file prefill (`archived_m4max_runs.json`):** Default `chunk=64` jumped **`399.9 -> 588.0 tok/s` (`1.47×`)** (`386.4 -> 611.5 tok/s`, **`1.58×`** with DFlash-2); `chunk=256` reached **`1,029.7 tok/s`** (`1.30×` with MTP).

2. **Dense Glimmer 30B Prefill (Archived Run `9249288`):** For full interior tiles (`group_size=256`, `K%256==0`), `linear_fq4_m32_n64_bf16` (double-buffered `A_db[2][32][36]` + `B_u.h[2][64][36]`, `13.8 KB` SRAM, hoisted `g256` scale/offset reloads, `0x6400` FP16 nibble dequant) measured `20.54 ms/layer` (`12.16 TFLOPS`, `83%` of the archived `14.60 TFLOPS` probe), lifting real 4,157-token Glimmer 30B prefill on M4 Max from `175.4 -> 201.7 tok/s` (`+15.0%` E2E) with greedy parity (`197.8 tok/s` with `review` LoRA; `194.7 tok/s` with DFlash-2). In the bundled `archived_m4max_runs.json` 2,981-token capture, the fresh GPU run improved `179.1 -> 198.3 tok/s` (`1.107×`) while the warm GPU run measured `174.3 -> 172.3 tok/s` (`0.989×`) on prefill and `27.1 -> 28.2 tok/s` (`1.041×`) on decode.

3. **Recurrent Scan Kernel Superoptimization (Archived):** Out-of-process falsify-and-evolve search over rank-4 Householder DeltaNet scans on M4 Max progressed from scalar baseline (`1.57 ms` geomean, `25.73 GB/s`) -> deep unrolled sequential scan (`0.6612 ms`, `2.37×`) -> 4-thread-per-stream `float2` peeled-prefetch scan (`0.5237 ms` geomean, `3.00×` vs baseline, `151.2 GB/s` peak at `BH=512, L=1024`; an earlier archived comparison against a `102.5 ms` naive MLX loop reported `139.4×`, treated strictly as an **archived historical claim** because the raw MLX baseline capture is not bundled) -> chunked WY `chunk_C32_f2_tg64` (`0.3399 ms` geomean, `4.62×` vs baseline, `3.16×` vs sequential at long-context `BH=64, L=2048`: `0.9444 -> 0.2985 ms`, while honestly logging that chunked WY regressed `-7.2%` at large `BH=512, L=1024` and missed its `0.45 ms` / `45%` roofline kill bar).

---

## 5. CPU and Storage Co-Processing on Apple Silicon UMA *(Archived Single-Host Measurements)*

Even with tuned Metal shaders, three host-side bottlenecks dominated tail latency and session switching until fixed natively in Rust + `aarch64` NEON (raw host microbenchmark logs reside in `owensbla/b4` commit history and are not bundled here):

### 5.1 XNU `madvise(MADV_WILLNEED)` Falsification -> `PleGatherPool` (`5ad8fc5`)

`Qwen4-35B-A3B` backs per-layer embeddings with a 12.8 GB `MADV_RANDOM` memory-mapped file (`ngram-table.safetensors`). Literature (e.g., *PredictIO* [13]) recommends `madvise(MADV_WILLNEED)` to prefetch random pages asynchronously.

- **Empirical Falsification on macOS XNU:** Calling `madvise(MADV_WILLNEED)` per gathered row is **synchronous** in XNU: cold latency stayed `1,192 ms` vs. `1,184 ms` sequential (zero gain) and added a `+2.5×` warm syscall regression. We immediately abandoned `madvise`.
- **Solution (`PleGatherPool`, `model.rs:4579`):** A persistent zero-dependency pool of `8–16` OS threads (`b4d-ple-*`) faults distinct NVMe pages concurrently into unified memory using single-pointer derivation (Miri-clean) and strict `sidecar_rows` bounds:
  - Cold `S=8` (DFlash verify): `36.33 ms -> 5.22 ms` (`7.0×` speedup).
  - Cold `S=512` (prefill): `1,906.56 ms -> 131.46 ms` (`14.5×` speedup).
  - Warm cache: `0.088 ms` vs `0.084 ms` (parity, `~15–40 us` condvar wakeup at `S=4..8`).

### 5.2 sNaN-Safe `aarch64` NEON `FMAX`/`FMAXV` Top-K Pre-Filter (`27af1a3`)

During stochastic speculative verification (`S <= 16`, vocab `248,320–262,144`), scanning logits and checking `seen_tokens` penalties on CPU consumed up to `22.46 ms` per step.

- **Algorithm (`Sampler::sparse_probs`, `model.rs:13894`):** Because standard penalties (`presence >= 0.0`, `repetition >= 1.0`) are monotonically non-increasing (`v <= raw_v`), any 16-float chunk whose raw max is `<= min_val` of the current top-K heap can be skipped without touching `seen_tokens`.
- **ARMv8 sNaN Subtlety:** Using `vmaxnmq_f32` (`FMAXNM`) or letting LLVM `-O3` InstCombine fold scalar comparisons into `FMAXNM` silently suppresses signaling NaNs. Using NaN-propagating `vmaxq_f32` / `vmaxvq_f32` (`FMAX`/`FMAXV`) with inverted test `!(chunk_max <= min_val)` forces any chunk containing a quiet or signaling NaN into the exact scalar fallback — bit-exact with the scalar oracle (`test_sampler_sparse_probs_neon_bit_exact_and_penalties`).
- **Speedup (`16 × 262,144` logits, M4 Max):** Plain `2.36 -> 0.39 ms` (`6.11×`); penalized `22.46 -> 0.41 ms` (`54.21×`).

### 5.3 Bit-Exact NEON `Q8_32` KV Parking (`2ffae9c`, `a740f5f`, `4c9883b`)

Glimmer's 13 global NoPE layers consume `~44 MB` per 1K tokens in BF16. Parking inactive sessions in `GlimmerPrefixCache` with symmetric per-32-element `Q8_32` quantization (`int8` payload + BF16 scale) plus `std::thread::scope` dynamic work-stealing across hybrid SWA, Global, and DFlash ring buffers delivered:
- **NEON codec (`glimmer.rs:836-944`):** Order-preserving `u16` magnitude reduction (`bits & 0x7fff`), exact NaN/Inf scalar delegation, and `FCVTAS` (`vcvtaq_s32_f32`) ties-away rounding matching `f32::round` bit-for-bit. Release M4 Max `16 MB` 1-thread microbench: quant `9.70 -> 2.15 ms` (`4.52×`, `7.4 GB/s`/core), dequant `1.65 ms` (`9.7 GB/s`/core).
- **Zero cumulative drift:** Fixed multi-swap rounding drift (`12.4%` -> `0.0%` across all 32,640 nonnegative finite BF16 magnitudes + 32-cycle regression test).
- **Memory & resume speed:** Cut 7,401-token 2-session wrap snapshot RAM by `-47%` (`~330 MB -> 175 MB`), doubled resident prefix capacity from `4 -> 8` slots in 4 GiB, and achieved `37.8×` faster resume on Apple M1 Max (64 GB) (`>4,560`-tok SWA+DFlash wrap swap) and `360×` faster resume on M4 Max (`106–110 ms` swap vs `39.4 s` cold prefill) with exact greedy token parity (`EXACT_MATCH_VS_BF16: True`).

---

## 6. Zero-Dependency Native Metal 30B/35B LoRA Training (`glimmer_train.rs`, `qwen4_train.rs`)

Instead of relying on Python, PyTorch, or CUDA offload, `b4d train-lora` implements activation-checkpointed LoRA backpropagation (`r=16` BF16 LoRA + FP32 AdamW master/moments/grads, chunked `LM_HEAD_CHUNK=256`) directly over the same quantized inference weights in Metal (`930808c`, `572b939`, `b42bb72`, `dd0a8c1`).

### 6.1 Finite-Difference Verification & Performance *(Archived Runs; `review-v2` Corroborated in `post-training-collapse-and-nope-cartridges`)*

Every backward Metal kernel passed CPU FP64 finite-difference gates in `owensbla/b4` before live training (raw finite-difference logs and training curves are not bundled here; the `review-v2` training summary is corroborated in [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md)'s `repro/audit_summary.json`):
- **Glimmer 30B backward kernels (8 kernels):** `3.83e-8` to `6.72e-7` max error on F32 paths (`softcap_ce_bwd`, `lora_bwd_dA/dB/dX`, `rmsnorm_bwd`, `swiglu_bwd`, `gate_sigmoid_bwd`, `qkv_prep_bwd`, `gqa_swa_rope_bwd`, `adamw_step`); `2.43e-3` / `4.69e-3` on FQ4 BF16 `fq4_bwd_x`. Double-buffered `0x6400` `fq4_bwd_x` (`572b939`) added `+12%..+16%` backward speedup.
- **Glimmer 30B GRPO / DAPO / Dr. GRPO (`b42bb72`, `dd0a8c1`):** 13-row dual-config FP64 finite-difference test (`glimmer_softcap_grpo_bwd` with `clip_eps_low` / `clip_eps_high`) passed on both Apple M4 Max and Apple M1 Max (64 GB).
- **Qwen4-35B-A3B backward kernels (6 kernels):** `3.13e-8` to `7.17e-8` on HC/SwiGLU; `2.36e-3` (`q4_mlx_bwd_x`) / `4.15e-3` (`q8_mlx_bwd_x`).

Because steady-state, average, and peak training speeds belong to different runs and sequence-length distributions, we list each measurement separately:

| Native Metal Training Run (M4 Max) | Model & Scope | Peak Metal VRAM | Speed Measurement (Distinct Regimes) | Hot-Swap Latency / Logit Diff | Real Outcome |
| --- | --- | ---: | --- | --- | --- |
| **Glimmer 10-step overfit validation** | 30B INT4, `L16..51`, 288 mods, `r=16` | `14.99 GB` | `37.76 tok/s` mean | `0.0005 ms` / `0.00496` (exact argmax) | Loss `4.4415 -> 0.0258` in 10 steps |
| **Glimmer active `lm_head` optimization** | 30B INT4, `L16..51`, 288 mods, `r=16` | `15.24 GB` | `59.95 tok/s` mean (`1.58×`) | `0.0155 ms` / `0.00457` | Compute-bound at `S~256` |
| **Glimmer `review-v2` 142-row recovery run** *(corroborated in [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md))* | 30B INT4, `L16..51`, 288 mods, 142 rows | `17.30 GB` | `43.86 tok/s` overall (45m39s) | `0.0160 ms` / `0.00659` (exact argmax) | Val PPL `19.41 -> 7.43`; `effort=low` no server rescue (`39.3% -> 100.0%`, `26/28` non-empty answers after `</think>`; see [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md) for `trunc=4` caveat) |
| **Glimmer KL-free GRPO smoke (`b42bb72`)** | 30B INT4, `--grpo-clip` | `13.83 GB` | `126 tok/s` (short seq) | `0.00417` max diff (exact argmax) | Native on-device RLVR smoke |
| **Qwen4-35B-A3B overfit validation** | 35B MoE, `L20..39`, 80 mods, `r=16` | `21.38 GB` | `748.5 tok/s` steady (`700.0` run mean) | `0.00058 ms` / `0.000000` exact | Loss `1.888 -> 0.561` |
| **Qwen4-35B-A3B WGSL kernel adapter** | 35B MoE, CE + iSDPO, `8.4 MB` LoRA | `22.72 GB` | `361.3 tok/s` overall avg · `1,016 tok/s` peak step | Exact safetensors parity | Unseen `hull_hard` `pass@4` `45.8% -> 54.2%` |

---

## 7. Falsified Dead Ends (Retained for Future Implementers)

Following our `FALSIFIED_BY` discipline, every reverted optimization is documented so nobody repeats it:

1. **macOS `madvise(MADV_WILLNEED)` on random `mmap` tables (`5ad8fc5`):** Synchronous in XNU (`1,192 ms` vs `1,184 ms` cold; `+2.5×` warm regression). Replaced by `PleGatherPool`.
2. **260-TG fused `grouped_rmsnorm_hc_down_inject_q8_s1`:** Regressed `S=1` from `8.39 -> 8.90 ms` due to `260×` redundant L2 reads and 4 barriers.
3. **130-TG 64-thread `hc_down_inject_q8_s1_sg`:** Regressed `hc(80×)` from `1.38 -> 1.55 ms` due to `4×` lower memory-level parallelism.
4. **`o200k_base` 64K/96K contiguous drafter `lm_head` shortlist on Glimmer:** Dropped DFlash acceptance `2.96 -> 2.35/2.76 tok/step` and slowed decode `32.7 -> 27.5/28.8 tok/s`.
5. **Larger Glimmer verify tiles (`m16_n64`, `m8_n64_k64`, dual-acc `m8_k128`):** Slower (`29.5–35.0 tok/s` vs `36.1 tok/s` for `BN=32, BK=128`) due to halved TG occupancy and `2×` K-barriers.
6. **Post-hoc scalar `draft_temp_scale` (`0.50..1.20`) under LoRA shift:** Tested on Glimmer `review-v2` at `T=0.6`; `scale=1.00` won decisively (`30.9 tok/s`, `3.37 tok/step` vs `2.11–2.78`). Reverted cleanly.
7. **Chunked WY scan at large `BH=512, L=1024`:** Beat the sequential Metal scan by `3.16×` at `BH=64, L=2048` (`0.944 -> 0.299 ms`), but regressed `-7.2%` (`0.772 -> 0.828 ms`) when batch×head parallelism already saturated 40 GPU cores.

---

## 8. Limitations and Evidence Boundaries

1. **Evidence tiers across sections:**
   - *Raw request logs supplied:* Live M1 Max 20-prompt suite (`repro/m1max_20prompt_bench.json`).
   - *Bundled archived M4 Max JSON captures supplied:* 6-kernel BF16-AMX prefill + MLX comparison, small-`M` verify + 3,407-tok / 2,981-tok prefill/decode A/B, Glimmer `M=5..8` tile A/B, and Qwen4 3-prompt `conf_floor` ablation (`repro/archived_m4max_runs.json`).
   - *Archived single-host historical measurements without bundled raw logs:* Apple7 `M=4` streaming-kernel latency measurements (register spilling inferred from latency; no hardware spill counter traces archived; structured manuscript values indexed in `repro/historical_kernel_numbers.json`), `14.60 TFLOPS` 21-candidate probe table, `139.4×` naive-MLX sequential scan ratio, `PleGatherPool` / NEON top-k / `Q8_32` microbenchmarks, and native Metal finite-difference/training logs (except `review-v2` `17.30 GB` / `43.86 tok/s`, corroborated in [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md)).
2. **M4 Max `conf_floor` trajectory divergence & unmeasured DRAM/expert-union counters (`N=3`):** In `qwen4_confidence_floor_ablation`, all three arms (`ar_s1`, `dflash_tuned_conf0.04`, `dflash_tuned_conf0.55`) diverged in `sha256_prefix` outputs on all 3 prompts, and nearly the entire `+12.6%` (`conf_floor=0.04 -> 0.55`) gain came from `pde_swe` (`117.9 -> 171.3 tok/s`) while `rust_spsc` slowed (`132.6 -> 119.7 tok/s`). Because `archived_m4max_runs.json` stores timings and digest prefixes without hardware DRAM-traffic or per-step active-expert union counters, the end-to-end speedup is observed on `N=3` divergent trajectories while the expert-union DRAM explanation remains a proposed mechanism rather than a directly profiled counter proof.
3. **No M1 Max `AR S=1` baseline or end-to-end `llama.cpp` / `MLX-LM` head-to-head:** Neither `llama-bench`/`llama-cli` nor `mlx_lm.generate` nor matching GGUF checkpoints were installed on the Apple M1 Max (64 GB) test host, and `bench_m1max_dflash.py` ran sequentially without an `AR S=1` arm or alternate confidence floor. MLX comparisons rest on controlled M4 Max kernel benchmarks (`repro/archived_m4max_runs.json`).
4. **Co-residency timeline in M1 Max live capture:** `health_before` shows `deep_loaded=false`. Arms 1–2 (`fast`) ran before `deep` was lazy-loaded; Arm 3 (`deep`) ran with both models resident in 64 GB RAM.
5. **Fixed `max_tokens=256` budget on M1 Max:** `17/20` `fast` greedy prompts, `4/5` `fast` stochastic prompts, and `10/10` `deep` prompts hit `finish_reason="length"` at `256` tokens. This measures sustained decode throughput under a fixed budget, **not** task accuracy (`trunc=0` accuracy evaluations live in [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md) and [`falsified-by-agentic-rnd`](../falsified-by-agentic-rnd/note.md)).
6. **DFlash-2 acceptance under target LoRAs:** Aggressive target LoRAs (e.g., `review-v2`) shift target token distributions relative to the frozen drafter. Scalar draft temperature scaling failed to recover acceptance; lightweight LoRA adapters on the 5-layer drafter remain future work.

---

## References

1. Frantar, E., Castro, R. L., Chen, J., Hoefler, T., & Alistarh, D. (2024). *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models.* Source (`0x6400` nibble dequant): <https://github.com/IST-DASLab/marlin/blob/master/marlin/marlin_cuda_kernel.cu>
2. NVIDIA. *CUTLASS: CUDA Templates for Linear Algebra Subroutines* (`numeric_conversion.h`, `0x6400` integer-to-FP16 conversion): <https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/numeric_conversion.h>
3. Gerganov, G., et al. *llama.cpp* (GGML Metal backend & `Q8_0` quantization): <https://github.com/ggml-org/llama.cpp>
4. RadixArk. *Qwen4-35B-A3B-Dflash2* (DFlash-2 block-diffusion speculative drafter model card): <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/README.md>
5. Zheng, L., et al. *SGLang* (speculative decoding reference server): <https://github.com/sgl-project/sglang>
6. Hannun, A., et al. *MLX: An Array Framework for Apple Silicon*: <https://github.com/ml-explore/mlx>
7. Duanmu, H., et al. (2024). *SKVQ: Sliding-Window Key and Value Cache Quantization for Large Language Models.* `arXiv:2405.06219`.
8. Kwon, W., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM).* SOSP 2023, `arXiv:2309.06180`.
9. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023, `arXiv:2305.14314`.
10. Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO).* `arXiv:2402.03300`.
11. Yu, Q., et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale.* `arXiv:2503.14476`.
12. Liu, Z., et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO).* `arXiv:2503.20783`.
13. *PredictIO* — SSD prefetching guidance for memory-mapped ML tables (evaluated and falsified for macOS XNU `madvise(MADV_WILLNEED)` in Section 5.1).
14. Meta-Models. *Muse-Glimmer-1.5-30B* checkpoint configuration (`SWA-2048`, 2 KV heads, `head_dim=128`): <https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/config.json>
