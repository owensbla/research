# Dual-Silicon Apple Metal LLM Inference & On-Device Training

> **Plain-English Edition (ASD-STE100)** — For full kernel math, roofline tables, commit SHAs, and raw benchmark logs, see [note.md](note.md), [repro/m1max_20prompt_bench.json](repro/m1max_20prompt_bench.json), and [repro/archived_m4max_runs.json](repro/archived_m4max_runs.json).

![Streaming raises M1 Max latency from 155 to 973 ms but lowers M4 Max latency. DFlash-2 reaches 144.1 tokens per second on M4 Max.](visuals/dual_silicon_roofline.gif)

[Static PNG](visuals/dual_silicon_roofline.png) · [Hull source](visuals/dual_silicon_roofline.hull)

## The Short Story

Fast GPU code on one Apple chip can break on an older Apple chip. Small matrix batches (`M=4` tokens at once), speculative draft checks, and tight GPU register budgets behave differently on M4 Max and M1 Max.

We built `b4d`, a zero-dependency pure-Rust and raw Apple Metal inference and LoRA training engine. We tested it on two Apple Silicon machines:
- **Apple M4 Max:** 40-core Apple9 GPU with Dynamic Caching (on-the-fly register sizing) and hardware BF16 matrix math, 128 GB unified memory, 546 GB/s bandwidth.
- **Apple M1 Max (64 GB):** 32-core Apple7 GPU with a fixed register file, 64 GB unified memory, 400 GB/s bandwidth.

Both machines run the same two 30B–35B models:
- **Qwen4-35B-A3B (`fast`, API alias `b4-fast`):** A 40-layer sparse Mixture-of-Experts model (256 experts, top-8 active per token). It combines Gated DeltaNet (linear recurrent layers), Query-Shared Attention, a 12.8 GB memory-mapped PLE N-gram (per-layer embedding) sidecar, and a 5-layer DFlash-2 speculative drafter.
- **Muse-Glimmer-1.5-30B-INT4 (`deep`, API alias `b4-pro`):** A 52-layer dense model with 39 local Sliding-Window Attention layers (`SWA-2048`), 13 Global-NoPE (full-context, no positional embedding) layers, 2 KV heads (`head_dim=128`), Fractional-Q4 (4-bit grouped) weights, and a 4-bit DFlash-2 drafter.

## Prior Art We Built On

We reused two proven ideas and focused on dual-silicon engineering:
- **4-bit nibble unpacking (`0x6400` FP16 trick):** Comes from **Marlin**, **CUTLASS**, and **`llama.cpp`**.
- **DFlash-2 block-diffusion drafting:** Comes from RadixArk and the **SGLang** reference server.

## Five Findings

### 1. A Fast M4 Max Kernel Caused a `6.27×` Slowdown on M1 Max
Verifying 4 speculative tokens at once (`M=4` matrix multiply) is sensitive to GPU register pressure. Swapping from the shared-memory `M=4` kernel (`linear_fq4_m4_tg64`) to a zero-barrier streaming `M=4` kernel (`linear_fq4_m4_s32_4r`) cut M4 Max latency by **20.9%** (`72.33 -> 57.21 ms`, a **+26.4%** throughput gain).

On Apple M1 Max (64 GB), **that same two-kernel swap within M1 Max** jumped from `155.29 ms` to `973.05 ms` — a **`6.27×` slowdown**. Because Apple7 GPUs have a fixed register file (unlike Apple9 Dynamic Caching), we **infer register spilling** to slow thread-local memory as the mechanism (no hardware spill counters were archived; see `repro/historical_kernel_numbers.json`).

Checking `[MTLDevice supportsFamily:MTLGPUFamilyApple9]` at startup fixes this in one binary. It selects chip-specific kernels (`973.05 -> 154.18 ms`, `6.31×` recovery) and chip-specific verify rules:
- **M4 Max verify cost (`M=1/4/8/16`):** `1.00× / 1.50× / 2.23× / 3.13×`. Bypass DFlash below `1.70` accepted tokens/step; use `S=4` in `[1.70, 2.60)`.
- **M1 Max verify cost (`M=1/4/8/16`):** `1.00× / 2.41× / 2.66× / 3.96×`. Bypass DFlash below `2.90`, skip `S=4`, and jump straight to `S=8` (only `+10%` slower than `S=4` for twice the draft window).

### 2. Sparse-MoE and Dense Models Need Opposite Speculative Confidence Floors
On a dense model (`deep`), checking 8 draft tokens reads the same weights as checking 4. A low confidence floor (`0.04`) lets it gamble on longer drafts.

On a sparse Mixture-of-Experts model (`fast`), verifying larger draft blocks runs slower (`12.04 ms` at `S=4` vs `16.92 ms` at `S=8` on M4 Max), which motivated raising the confidence floor to avoid waking up extra experts on low-confidence tokens. In our 3-prompt M4 Max ablation ([repro/archived_m4max_runs.json](repro/archived_m4max_runs.json)), raising the MoE floor from `0.04` to `0.55` lifted observed aggregate throughput (`480 tok / total_sec`) from `128.00` to **`144.14 tok/s`** (**`+12.6%`** from the floor alone; **`+21.6%`** over plain autoregressive `118.52 tok/s`). By arithmetic mean of the 3 prompts, throughput rose from `128.83` to **`147.20 tok/s`** (**`+14.3%`** from the floor; **`+24.3%`** over autoregressive `118.40`, peak `171.3`). *Important caveat:* Unlike Glimmer (`exact_sha_parity_all_prompts: true`), all three Qwen4 arms (`ar_s1`, `conf0.04`, `conf0.55`) produced different `sha256_prefix` outputs on all 3 prompts, and nearly the entire `+12.6%` gain came from `pde_swe` jumping `117.9 -> 171.3 tok/s` while `rust_spsc` slowed `132.6 -> 119.7 tok/s`. The archive logs end-to-end timings rather than hardware DRAM-traffic or active-expert union counters, so the expert-union DRAM explanation is a proposed mechanism rather than a directly profiled counter measurement.

We also ran a fresh sequential **20-prompt, 4-domain live suite** on Apple M1 Max (64 GB) ([repro/m1max_20prompt_bench.json](repro/m1max_20prompt_bench.json)):
- **`fast` greedy (20 prompts, run before `deep` loaded):** **`69.31 tok/s`** mean (median `70.5`, peak **`100.7`** on math). Accepted/emitted decode fraction was **`64.34%`** (`3,220/5,005`), or **`2.776`** pooled tokens/step.
- **`fast` stochastic (`T=0.6`, 5 matched prompts):** **`63.32 tok/s`** mean vs `66.98` greedy (`-5.5%`). Pooled tokens/step changed **`-3.0%`** (`2.826 -> 2.741`); unweighted per-prompt mean changed **`+1.0%`** (`2.876 -> 2.904`).
- **`deep` greedy (`effort=low`, 10 prompts, co-resident with `fast`):** **`18.84 tok/s`** mean (peak **`21.5`** on math). Accepted/drafted fraction was **`39.45%`** (`1,270/3,219`, a different denominator from `fast`'s accepted/emitted metric).

### 3. Small Shared-Memory Tiles Beat MLX `2.23×` on Sparse-MoE Prefill
In our bundled M4 Max prefill benchmark ([repro/archived_m4max_runs.json](repro/archived_m4max_runs.json)), holding threadgroup memory to `<= 7.0 KB` beat MLX by **`2.23×`** on sparse-MoE Gate/Up (`2.083 ms` vs `4.636 ms`) and Down (`1.040 ms` vs `2.318 ms`). Full 40-layer `S=256` prefill reached **`1,148.5 tok/s`** equivalent (`222.90 ms`). MLX stayed faster on the dense `linear_q4_256x10240x2048` layer (`0.949 ms` vs `1.127 ms`, `0.84×`).

### 4. Three CPU and Storage Bottlenecks Hid Behind the GPU *(Archived Runs)*
- **macOS `madvise(MADV_WILLNEED)` blocks the caller:** Calling it on Qwen4's 12.8 GB `mmap` PLE N-gram table took `1,192 ms` vs `1,184 ms` without it. A fixed thread pool (`PleGatherPool`) sped up cold NVMe reads by **`7.0×`** at `S=8` (`36.33 -> 5.22 ms`) and **`14.5×`** at `S=512` (`1,906.56 -> 131.46 ms`).
- **CPU top-k sampling stalled on 262,144 logits:** An ARM NEON `FMAX`/`FMAXV` pre-filter safe against signaling NaNs (`sNaN`, invalid bit patterns) sped up sampling **`6.11×`** plain and **`54.21×`** with penalties (`22.46 -> 0.41 ms`).
- **Session switches wasted 39 seconds of re-prefill:** Bit-exact NEON `Q8_32` KV cache compression (`4.52×` faster quant) cut parked RAM by **`-47%`**, doubled cached slots (`4 -> 8`), and resumed long chats **`37.8×` faster** on M1 Max (`>4,560`-token ring-buffer wrap swap) and **`360×` faster** on M4 Max (`7,401` tokens in `106–110 ms` vs `39.4 s`).

### 5. Native Zero-Python 30B/35B LoRA Training Fits in `15–23 GB` VRAM *(Archived Runs)*
We added Metal backward kernels and FP32 AdamW directly inside `b4d` (`train-lora`) supporting RFT (rejection fine-tuning), iSDPO (self-distillation preference tuning), and GRPO / DAPO / Dr. GRPO (group reinforcement learning):
- **`deep` 30B dense LoRA:** `14.99–17.30 GB` peak VRAM, `37.8–59.95 tok/s`, `<0.02 ms` hot-swap (`review-v2` `17.30 GB` / `43.86 tok/s` corroborated in [`post-training-collapse-and-nope-cartridges`](../post-training-collapse-and-nope-cartridges/note.md)).
- **`fast` 35B MoE LoRA:** `21.38–22.72 GB` peak VRAM, `748.5 tok/s` steady overfit, `361.3 tok/s` average (`1,016 tok/s` peak step) on WGSL training, `0.000000` reloaded logit diff.

## Honest Limitations

- **Evidence split:** Live M1 Max requests are in [repro/m1max_20prompt_bench.json](repro/m1max_20prompt_bench.json), M4 Max prefill/verify/floor captures are in [repro/archived_m4max_runs.json](repro/archived_m4max_runs.json), and historical kernel cliff/verify numbers are recorded in [repro/historical_kernel_numbers.json](repro/historical_kernel_numbers.json) (`evidence_tier: "historical_manuscript_record"`). Hardware spill counters, DRAM/expert-union counters, `PleGatherPool`, NEON microbenchmarks, and most training logs are not bundled as raw captures here.
- **Divergent trajectories in the 3-prompt M4 `conf_floor` ablation:** All three Qwen4 arms produced different `sha256_prefix` outputs on all 3 prompts, and `pde_swe` (`117.9 -> 171.3 tok/s`) drove nearly all of the `+12.6%` gain while `rust_spsc` slowed (`132.6 -> 119.7 tok/s`).
- **No M1 Max `AR S=1` or external engine head-to-head:** The fresh M1 Max run was sequential with no M1 autoregressive control, and neither `llama.cpp` nor `MLX-LM` was installed on that host.
- **Fixed 256-token budget on M1 Max:** Most prompts stopped at `max_tokens=256`, measuring sustained speed rather than task accuracy.

## Files

- [note.md](note.md) — Full systems report with roofline tables, commit SHAs, references, falsified dead ends, and limitations.
- [repro/archived_m4max_runs.json](repro/archived_m4max_runs.json) — Scrubbed archived M4 Max JSON captures (BF16-AMX prefill, small-`M` verify, Glimmer tile A/B, Qwen4 `conf_floor` ablation).
- [repro/historical_kernel_numbers.json](repro/historical_kernel_numbers.json) — Structured historical M1/M4 kernel cliff, verify-ratio, and pre-tuning baseline measurements (`historical_manuscript_record`).
- [repro/bench_m1max_dflash.py](repro/bench_m1max_dflash.py) — Portable sequential 20-prompt benchmark script, fail-closed Tier-0 `.b4t` extractor, and `--verify-archive` offline verifier.
- [repro/m1max_20prompt_bench.json](repro/m1max_20prompt_bench.json) — Complete raw responses, timings, and `.b4t` telemetry from Apple M1 Max (64 GB).
- [repro/README.md](repro/README.md) — Exact commands, provenance, and pinned commit SHAs.
