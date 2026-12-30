# Reproduction & Artifact Index (Dual-Silicon Apple Metal LLM)

## 1. Fresh Live Apple M1 Max (64 GB) 20-Prompt Suite

- **Script:** [bench_m1max_dflash.py](bench_m1max_dflash.py)
- **Raw Output JSON:** [m1max_20prompt_bench.json](m1max_20prompt_bench.json) (captured `2026-12-30` against `b4d` at commit `d1ba24f`, sequential 1-request-at-a-time execution on Apple M1 Max 64 GB).
- **Offline archive verification (CPU only, zero GPU, fail-closed):**
  ```bash
  python3 -B notes/dual-silicon-metal-llm/repro/bench_m1max_dflash.py --verify-archive
  ```
- **Re-run command (against any live `b4d` server, default `http://127.0.0.1:8080`, writes `repro/m1max_20prompt_bench.live.json` by default without touching the checked-in archive):**
  ```bash
  python3 -B notes/dual-silicon-metal-llm/repro/bench_m1max_dflash.py \
    --server-url "${B4_BASE_URL:-http://127.0.0.1:8080}"
  ```
- **Enrich an existing JSON capture with read-only Tier-0 `.b4t` acceptance stats (fail-closed on missing/incomplete/ambiguous telemetry; never overwrites `--out` on failure):**
  ```bash
  python3 -B notes/dual-silicon-metal-llm/repro/bench_m1max_dflash.py \
    --enrich-only --input notes/dual-silicon-metal-llm/repro/m1max_20prompt_bench.live.json \
    --store-dir "${B4_STORE_DIR:-$HOME/.b4/store}"
  ```

## 2. Bundled Archived M4 Max JSON Captures

- **Scrubbed JSON Snapshot:** [archived_m4max_runs.json](archived_m4max_runs.json) (extracted verbatim from `owensbla/b4` idle-GPU M4 Max benchmark runs recorded Dec 25–29, 2026, with local paths/hostnames removed):
  - **`bf16_amx_prefill_suite`:** 6 BF16-AMX prefill kernels vs. legacy and MLX (`0.84×` on dense `linear_q4`, `2.23×` on sparse-MoE Gate/Up & Down), untouched `S=1` / `gdn_core` / `qsa_attn` controls, and 3,407-token shader file prefill (`chunk=64` and `chunk=256`).
  - **`small_m_verify_and_glimmer_ab`:** `S=4..16` and `S=256` GPU true timings, 3,407-token Qwen4 DFlash-2 bench, and 2,981-token Glimmer 30B fresh + warm A/B runs.
  - **`glimmer_m5_8_tile_tuning_ab`:** 3-prompt idle-GPU A/B (`36.23 -> 39.33 tok/s` arithmetic mean, `36.01 -> 39.09 tok/s` aggregate, 100% SHA parity).
  - **`qwen4_confidence_floor_ablation`:** Per-prompt timings, SHA digests, aggregate throughput (`118.52 -> 128.00 -> 144.14 tok/s`), arithmetic means (`118.40 -> 128.83 -> 147.20 tok/s`), and `S=1..256` GPU true timings.

## 3. Archived Historical Measurements Without Bundled Raw Logs

Structured manuscript values for the historical kernel cliff, dual-silicon verify-cost ratios, and pre-tuning baseline are recorded in [historical_kernel_numbers.json](historical_kernel_numbers.json) (`evidence_tier: "historical_manuscript_record"`). The following measurements cited in [../note.md](../note.md) come from archived single-host runs in `owensbla/b4` whose raw JSON/profiler captures are not bundled here:
- Apple7 vs Apple9 `M=4` register-spill latency cliff (`155.29 -> 973.05 -> 154.18 ms`, `6.27×`) and hardware-counter attribution.
- 21-candidate `fq4_bench` `14.60 TFLOPS` AMX ceiling probe and dense Glimmer 4,157-token `175.4 -> 201.7 tok/s` prefill run.
- `139.4×` sequential DeltaNet scan ratio vs. naive MLX (archived historical baseline).
- `PleGatherPool` (`7.0×–14.5×`), NEON `FMAX`/`FMAXV` top-k (`6.11×` / `54.21×`), and NEON `Q8_32` KV parking (`4.52×`, `37.8×` M1 / `360×` M4 resume).
- Native Metal finite-difference gradient tables and 30B/35B LoRA training runs (except `review-v2` `17.30 GB` / `43.86 tok/s`, corroborated in [`post-training-collapse-and-nope-cartridges`](../../post-training-collapse-and-nope-cartridges/note.md)'s `repro/audit_summary.json`).

## 4. Pinned `owensbla/b4` Commit SHAs Referenced

| Commit SHA | Contribution Verified |
| --- | --- |
| `930808c` | Native Metal LoRA trainer (`glimmer_train.rs`), BF16-AMX prefill & verify kernels, `0.55 / 0.04` MoE vs Dense `conf_floor` split |
| `4c9883b` | Multi-session `GlimmerPrefixCache`, SWA + DFlash ring-wrap rewind (`>4,500`-tok bit-exact) |
| `9249288` | Double-buffered `K=32` `linear_fq4_m32_n64_bf16` (`12.16 TFLOPS` / `83%` of `14.60 TFLOPS` probe, `+15.0%` E2E prefill) |
| `572b939` | Double-buffered `linear_fq4_m16_bf16` (`+5.0%`) & `0x6400` `fq4_bwd_x` (`+12%..+16%` backward) |
| `2ffae9c` | `Q8_32` parked KV snapshot compression (`-47%` RAM, 8 slots, `0.0%` multi-swap peak drift, `360×` M4 / `37.8×` M1 resume) |
| `6c8a569` | Glimmer small-`M` verify (`M=2 +33.7%` throughput, `M=4 +26.4%` full-model throughput / `-20.9%` latency on M4 Max) |
| `dea2e16` | Universal bit-exact `0x6400` `dot_q4_raw_u32` + `bfloat4` `s1_vec` (Glimmer `M=1` `+29.8%` M4 / `+21.0%` M1; Qwen4 `+16.3%` M4) |
| `e0b32fb` | `MetalDevice::supports_apple9()` (`MTLGPUFamilyApple9`) dispatch fixing M1 Max `6.27×` register-spill cliff (`973.05 -> 154.18 ms`) |
| `5cbf26b` | GPU-family-aware Glimmer DFlash verify cap & AR bypass (`1.70` M4 vs `2.90` M1, `+23.1%` live E2E decode on Apple M1 Max 64 GB) |
| `ba58373` | Dual-silicon Qwen4 small-`M` verify dispatch (`M4S32_4r` Apple9+, `M16Fast` FP16 AMX Apple7/8) & load-time quant dim checks |
| `b42bb72` / `dd0a8c1` | Native Metal KL-free GRPO (`--grpo-clip`), DAPO Clip-Higher (`--grpo-clip-high`), and Dr. GRPO (`--grpo-no-std`) |
| `5ad8fc5` | XNU `madvise(MADV_WILLNEED)` falsification -> `PleGatherPool` (`7.0×–14.5×` cold NVMe gather) |
| `a740f5f` | Bit-exact `aarch64` NEON `Q8_32` KV quant/dequant (`4.52×` quant speedup) |
| `27af1a3` | sNaN-safe `aarch64` NEON `FMAX`/`FMAXV` top-k pre-filter (`6.11×` plain, `54.21×` penalized) |
| `c0ce140` | Lossless DFlash `q_sparse` penalty/nucleus alignment (`+4.4%` E2E on Apple M1 Max 64 GB) |
| `d1ba24f` | Deployed Apple M1 Max (64 GB) `b4d` HEAD (`199/199` workspace tests green) |
