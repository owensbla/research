# Public release audit

PC verdict: ACCEPT

The sole release blocker from the [original visual review](helium_visual_qa.md) is closed. All four supplementary figures in `papers/visual-xray-to-wsp/visuals/` show an unnumbered `PAPER /` header at 830 px. Some secondary labels remain small at that width.

## Final verification

- All 10 files in `papers/visual-xray-to-wsp/repro/*.py` had zero matches for `PAPER 01`, including variations in whitespace.
- Pillow verified and fully decoded `wsp_7arm_results.png`, `xray_causal_diff.png`, `xray_stock_layer_profiles.png` and `xray_stock_strips.png`. All four matched isolated rebuilds byte for byte.
- `python3 -BO figures/render.py` rebuilt all four Hull packs in isolation. All eight outputs matched the published bytes. Pillow decoded 4/4 PNGs and 400/400 GIF frames.
- AST inspection found zero `assert` statements in 16 published Python files. The full repository contained no `__pycache__` directories or `*.pyc` files.
- All 156 relative links and image references in 21 published Markdown files resolved.

## Original audit

The Git index was empty. Scope was the non-ignored release tree listed by `git ls-files -co --exclude-standard`. All six commands passed.

```sh
python3 -BO papers/visual-xray-to-wsp/repro/eval_suite.py
python3 -BO papers/symbolic-vs-continuous-agent-memory/repro/verify_p4_archive.py --check-figure
python3 -BO notes/dual-silicon-metal-llm/repro/bench_m1max_dflash.py --verify-archive
python3 -BO notes/post-training-collapse-and-nope-cartridges/repro/verify_p3_data.py
python3 -BO notes/falsified-by-agentic-rnd/repro/eval_footgun_audit.py
python3 -BO notes/engine-native-decide-fim-fsm/repro/bench_decide_calibration.py --verify-archive
```

- `bash -n papers/symbolic-vs-continuous-agent-memory/repro/verify_p4_cpu.sh` passed.
- The renderer reads JSON and a test log without prose regexes. No links targeted excluded or legacy numbered paths.
- The scan found no private paths, hostnames, private repository references or session database references. Git confirmed the root ignore rule.

## Not verified

The shell harness was syntax-checked only. External experiments and the final Git snapshot were outside this audit.
