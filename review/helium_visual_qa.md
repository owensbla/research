# Visual QA Sign-Off (Blind Helium Review)

Scope: 8 published PNG figures after the unnumbered-slug restructure and header-badge regeneration (4 primary 1200 × 720 banners plus 4 high-resolution supplementary diagnostic charts in `papers/visual-xray-to-wsp/visuals/`).
Target render width: 830 px (GitHub README column) for 1200 × 720 banners; native click/zoom resolution for high-resolution supplementary diagnostic charts.
Privacy scan: **PASS** — zero absolute paths, home-directory prefixes, or private hostnames appear in any figure.

## Summary Matrix

| # | Figure (repo-relative path) | Role | Native size | Scale @ 830 px | Header badge | Verdict | Highest finding |
|---|---|---|---|---|---|---|---|
| 1 | `papers/visual-xray-to-wsp/visuals/wsp_causal_cascade.png` | README banner | 1200 × 720 | 0.69× | `PAPER + WEIGHT-SPACE PROGRAMMING` | **PASS** | — |
| 2 | `papers/visual-xray-to-wsp/visuals/xray_causal_diff.png` | Supplementary diagnostic | 1840 × 1996 | 0.45× | `PAPER / CAUSAL ACTIVATION DIFF & MATCHED-PREFIX CASCADE` | **PASS** | P2 polish |
| 3 | `papers/visual-xray-to-wsp/visuals/xray_stock_layer_profiles.png` | Supplementary diagnostic | 2080 × 1080 | 0.40× | `PAPER / POOLED 52-LAYER GEOMETRY` | **PASS** | P2 polish |
| 4 | `papers/visual-xray-to-wsp/visuals/wsp_7arm_results.png` | Supplementary diagnostic | 1952 × 1136 | 0.43× | `PAPER / 8-ARM CAUSAL ABLATION` | **PASS** | P2 polish |
| 5 | `papers/visual-xray-to-wsp/visuals/xray_stock_strips.png` | Supplementary diagnostic | 1780 × 2222 | 0.47× | `PAPER / STOCK ACTIVATION X-RAY` | **PASS** | P2 polish |
| 6 | `papers/symbolic-vs-continuous-agent-memory/visuals/memory_boundary.png` | README banner | 1200 × 720 | 0.69× | `PAPER + AGENT MEMORY / SYMBOLS AND CONTEXT` | **PASS** | — |
| 7 | `notes/dual-silicon-metal-llm/visuals/dual_silicon_roofline.png` | README banner | 1200 × 720 | 0.69× | `NOTE + APPLE SILICON / METAL` | **PASS** | — |
| 8 | `notes/post-training-collapse-and-nope-cartridges/visuals/collapse_and_nope_cliff.png` | README banner | 1200 × 720 | 0.69× | `NOTE + POST-TRAINING / GLOBAL-NoPE` | **WARN** | P1 tight spacing |

Totals: **7 PASS · 1 WARN · 0 FAIL**.

## Findings by Figure

1. **`papers/visual-xray-to-wsp/visuals/wsp_causal_cascade.png` — PASS**
   - Unnumbered `PAPER` badge present. Complete legends for top wall-time/token table and bottom matched-prefix cascade. Zero overlapping or clipped labels. Strong 830 px legibility.

2. **`papers/visual-xray-to-wsp/visuals/xray_causal_diff.png` — PASS**
   - Clean unnumbered `PAPER /` badge verified after regeneration (stale `PAPER 01` removed). Zero text overlap, zero clipping, zero private paths or hostnames. Fully readable at native resolution (1840 × 1996) for click/zoom layer-by-layer inspection.
   - **P2 (non-blocking polish):** High-resolution density shrinks labels at 830 px inline scale (0.45×). Top-left `logic_01_knights` x-axis ticks `800` and `886` sit close without colliding; arm labels vary in brevity across subpanels (`Helium B5+B6 (4 sites)` / `Helium B5+B6 (4)` / `Helium 4-site`; `Orth Ctrl 4-site` / `Orth Ctrl (4)` / `Orth 4-site`; `Orth Ctrl 11-site` / `Orth Ctrl (11)` / `Orth 11-site`); `L47 unedited valve` sits tight above the horizontal line.

3. **`papers/visual-xray-to-wsp/visuals/xray_stock_layer_profiles.png` — PASS**
   - Clean unnumbered `PAPER /` badge verified after regeneration (stale `PAPER 01` removed). Zero text overlap, zero clipping, zero private paths or hostnames. Legends (`Full-Attn NoPE`, `SWA-2048 RoPE`), colorbars, axis ticks, and label clearances are crisp and readable at native resolution (2080 × 1080).
   - **P2 (non-blocking polish):** High-resolution density shrinks subheaders, heatmap scale notes, and right-panel axis ticks at 830 px inline scale (0.40×), as expected for a click/zoom supplementary diagnostic chart.

4. **`papers/visual-xray-to-wsp/visuals/wsp_7arm_results.png` — PASS**
   - Clean unnumbered `PAPER /` badge verified after regeneration (stale `PAPER 01` removed). Zero text overlap, zero clipping, zero private paths or hostnames. Layout, legends, zoom-axis warning box, bar labels, `acc` lines, `DFlash-2` sub-labels, and both bottom footnotes are crisp and readable at native resolution (1952 × 1136).
   - **P2 (non-blocking polish):** High-resolution density shrinks fine sub-labels and footnotes at 830 px inline scale (0.43×), as expected for a click/zoom supplementary diagnostic chart. Filename retains `7arm` while the chart presents 8 arms.

5. **`papers/visual-xray-to-wsp/visuals/xray_stock_strips.png` — PASS**
   - Clean unnumbered `PAPER /` badge verified after regeneration (stale `PAPER 01` removed). Zero text overlap, zero clipping, zero private paths or hostnames. All 4 traces, per-strip headers, colorbars, mid-ticks (`0.825`, `0.275`), and `teal ticks` legend note are crisp and readable at native resolution (1780 × 2222).
   - **P2 (non-blocking polish):** High-resolution density shrinks dense strip headers and colorbar ticks at 830 px inline scale (0.47×), as expected for a click/zoom supplementary diagnostic chart. Trace 1 x-axis ticks `800` and `886` sit close without colliding.

6. **`papers/symbolic-vs-continuous-agent-memory/visuals/memory_boundary.png` — PASS**
   - Unnumbered `PAPER` badge present. Complete slot-recall and navigation legends, zero overlaps or clipping, strong 830 px legibility. (`66,456.5× lower L2 error vs unweighted selection` sits close to the right edge but remains well inside margins.)

7. **`notes/dual-silicon-metal-llm/visuals/dual_silicon_roofline.png` — PASS**
   - Unnumbered `NOTE` badge present. Complete `Original` / `Streaming` legend, accurate bar proportions, zero overlaps or clipping, strong 830 px legibility. Minor vertical tightness under `lower is better` / `higher is better` above `Position rate ratio = 4 ÷ latency ratio` and between `Streaming` and `M1 Max`, with zero collision.

8. **`notes/post-training-collapse-and-nope-cartridges/visuals/collapse_and_nope_cliff.png` — WARN**
   - Unnumbered `NOTE` badge present, zero overlaps/clipping, good 830 px legibility.
   - **P1:** Bottom-left spacing is tight: `Voice LoRA is a separate personal-voice adapter.` sits very close beneath `All outputs · 20 prompts`, and `Separate K=2 EAD test / review_v1 0.7229 → review_v2 0.7422` runs close to the center column divider. Color meanings (red/blue/teal) rely on context rather than a compact legend key.

## Sign-Off Decision

**Sign-off granted for `papers/visual-xray-to-wsp/` and the full 8-figure set (7 PASS · 1 WARN · 0 FAIL).** All 4 regenerated supplementary diagnostic charts now carry clean unnumbered `PAPER /` badges with zero overlap, clipping, or privacy leaks and are readable at native click/zoom resolution; their high-resolution inline density notes (plus minor tick/label consistency and the `7arm` filename) are non-blocking P2 polish. `notes/post-training-collapse-and-nope-cartridges/visuals/collapse_and_nope_cliff.png` remains **WARN** (P1 tight bottom-left spacing and implicit color key, non-blocking for publication unless tightened later).
