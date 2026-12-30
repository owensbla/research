# `owensbla/research`

> [!WARNING]
> **PSA (read-only curiosity dump):** This repo is a dumping ground for topics way over my head that my curiosity pulls me into exploring with coding agents. Everything here (code, experiments, figures, and writeups) is agentic, human-guided exploration, not peer-reviewed research. Expect small tests, rough edges, and mistakes; verify anything you care about yourself. **External PRs, issues, and outside contributions are not accepted**; read, reproduce, or fork freely under [Apache-2.0](LICENSE).

Local ML systems, Apple Silicon Metal kernels, visual mechanistic interpretability, weight-space programming (WSP), post-training stability, and hybrid symbolic-neural agent memory research built around `b4d` (a zero-dependency pure-Rust and Apple Metal inference and LoRA training engine) and `hull` (a static shader prover and visual renderer).

Read [**`APPROACH.md`**](APPROACH.md) first for our **Evidence Classification Labels** (distinguishing live reproducible runs, archived verified aggregates, historical measurements, and open next steps), `FALSIFIED_BY` negative-result policy, and independent sign-off audits ([`review/astra_6_3_signoff.md`](review/astra_6_3_signoff.md), [`review/helium_visual_qa.md`](review/helium_visual_qa.md)). Coding agents working in this repository should also read [**`AGENTS.md`**](AGENTS.md) for layout, slug naming, and publication gates.

**Artifact structure:** Each published entry provides a **plain-English (ASD-STE100) `README.md`**, a dense technical **`paper.md` / `note.md`**, and a **`repro/`** directory whose exact evidence tier is classified in [`APPROACH.md`](APPROACH.md). Visual packs compiled with `.hull` live in each entry's `visuals/` directory.

---

## Research Papers

High-novelty, live-reproducible flagship studies.

| Entry | Plain-English | Dense Paper | Visuals | Core Measured Finding & Key Caveat |
| :--- | :--- | :--- | :---: | :--- |
| **Visual X-Ray to Weight-Space Programming: Blind VLM Layer Localization & Causal Ablation on 30B INT4** | [README](papers/visual-xray-to-wsp/README.md) | [paper.md](papers/visual-xray-to-wsp/paper.md) | Yes | Intersecting blind VLM heatmap candidates with available `Thinkingless` `o_proj` sites isolated a 4-layer core (`L27,31,35,39`, `85 KB`) that kept `81.7%` of full 11-layer compression (`12/12` accuracy). Against a matched 4-site orthogonal control (`orth_b5b6_4`), the core won `10W/2L` overall (`p = 0.0386`; `9W/0L` non-canaries; `7W/1L`, `p = 0.0703` on 8 untouched prompts) and ran `19.9%` faster in the same session. On matched common prefixes (`N = 164`), signed effects were `23.09×` larger at `L47` and `11.38×` larger at `L51` attention-delta (`1.76×` vs `1.18×` per-head late/core shift). |
| **Separating Exact Symbolic Indexing (`.b4i`) from Continuous KV Compaction (`DeltaS+AM`) & `F_NOCACHE` NVMe Paging** | [README](papers/symbolic-vs-continuous-agent-memory/README.md) | [paper.md](papers/symbolic-vs-continuous-agent-memory/paper.md) | Yes | Continuous `.b4g` failed exact `fn -> file` recall (`1/30` = `3.3%`) vs symbolic `.b4i` (`22/30` top-1, `30/30` top-12 in `0.872 ms`/query mean), lifting capped solve rates `+35.0 pp` / `+37.5 pp` and cutting uncapped fast time/tokens `-59%` at `16/16`. Adding Attention Matching cut 8× KV L2 error `66,456.5×`. The checked-in 64K NVMe release test log (`40/40` passing) opens cold in `0.98 ms` and scans conservative bounds + top-8 pages in `1.24 ms` (`0` violations, needle `#1`). |

---

## Technical Notes

Engineering field reports, negative results, and narrower empirical notes.

| Entry | Plain-English | Technical Note | Visuals | Core Measured Finding & Key Caveat |
| :--- | :--- | :--- | :---: | :--- |
| **Dual-Silicon Apple Metal Inference & On-Device Training (`b4d`)** | [README](notes/dual-silicon-metal-llm/README.md) | [note.md](notes/dual-silicon-metal-llm/note.md) | Yes | Historical kernel measurements logged a `6.27×` slowdown between two `M=4` kernels **within M1 Max** (`155.29 -> 973.05 ms`, inferred register spill without archived hardware spill counters), whereas the same kernel swap sped up M4 Max (`72.33 -> 57.21 ms`); M4 sparse-MoE prefill beat MLX `2.23×` (MLX won dense). On M4 Max (`N=3` Qwen4 prompts, where greedy trajectories diverged across arms), confidence gating reached `144.1 tok/s` aggregate (`147.2` mean) vs `118.5` AR. Fresh M1 Max 20-prompt runs averaged `69.31 tok/s` (`64.34%` accepted/emitted on Qwen4 vs `39.45%` accepted/drafted on Glimmer). |
| **Post-Training Collapse (`</think>`, Diversity, Tool Inertia) & Global-NoPE Cartridges** | [README](notes/post-training-collapse-and-nope-cartridges/README.md) | [note.md](notes/post-training-collapse-and-nope-cartridges/note.md) | Yes | Non-thinking SFT+DPO (`review-v1`) left `40/40` diffs empty, cut valid diversity `-25.6%`, and dropped bash probes to `0`. A 142-row retrain (`review-v2`) reached `100%` no server rescue (`0/28`), restored `26/28` non-empty answers and `3` probes, but kept open `trunc` (`4` low / `1` off), `effort=low` rescued-accuracy (`24/28 -> 23/28`), and `effort=off` strict-semantic (`33.3% -> 16.7%`) regressions. Zero-weight-edit `.b4g` lifted `rust_metal` `pass@4` `+20.8 pp` (`11/24 -> 16/24`), while `17.09 -> 5.83` training PPL is a bundled multi-variable change and the 4B RLVR `0/24` mining floor is an external archived result (`hull_hard_rows = 0`). |
| **`FALSIFIED_BY` & Methodological Footguns in Autonomous Agentic R&D** | [README](notes/falsified-by-agentic-rnd/README.md) | [note.md](notes/falsified-by-agentic-rnd/note.md) | — | Documents evaluation bugs that distort model assessments: removing a `max_tokens=320` cap lifted fast-model scores from `37.5% -> 75.0%` (narrowing the gap to deep without reversing rank), empty-assertion rubrics masked boilerplate, and mandatory code probes outperformed tool-less diff review. |
| **Engine-Native `/v1/decide`, Backward Suffix-Stitch FIM, and Verbatim `edit_file` FSM** | [README](notes/engine-native-decide-fim-fsm/README.md) | [note.md](notes/engine-native-decide-fim-fsm/note.md) | — | Live Apple M1 Max `/v1/decide` calibration across 16 cases (`8` clear + `8` borderline, `80` timed calls): `symmetric=true, think_warmup=0` eliminated order-swap drift (`0.2592 -> 0.0000`) and cut clear-case Brier `4.75×` (`0.001530 -> 0.000322`) at `11.8×` lower pooled latency (`706.5` vs `8,338.8 ms`; `10.4×` on cold-prefix `fwd`, `818.4` vs `8,518.4 ms`) than `think_warmup=384`. Overall 16-case Brier ticked up slightly (`0.0636 -> 0.0642`, `+0.0006`; borderline `0.1257 -> 0.1281`) with `0` live argmax flips. |
