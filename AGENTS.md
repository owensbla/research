# `AGENTS.md` — Working in `owensbla/research`

Direct engineering rules for agents and contributors authoring, reviewing, or restructuring studies in this repository.

## 1. Repository Layout

- **`papers/<slug>/`** — High-novelty, live-reproducible flagship studies (`README.md`, `paper.md`, `repro/`, `visuals/`).
- **`notes/<slug>/`** — Engineering field reports, negative results, and narrower empirical notes (`README.md`, `note.md`, `repro/`, optional `visuals/`).
- **`.unpublished/<slug>/`** — Gitignored local lab lane (`/.unpublished/` in `.gitignore`) for drafts, speculative experiments, single-author audits, or early prototypes. **Never link to or mention `.unpublished/` entries from any published file** (`README.md`, `APPROACH.md`, `papers/`, `notes/`, or `figures/`).
- **`figures/`** — Deterministic `.hull` + Pillow + ffmpeg renderer (`figures/render.py`, `figures/raster.hull`, `figures/render.mjs`, `figures/compaction_reference.json`).
- **`review/`** — Archived independent peer-review and visual-QA transcripts (read-only historical audit log).

## 2. Slug Naming Rule

- Use **descriptive kebab-case only** (e.g., `visual-xray-to-wsp`, `dual-silicon-metal-llm`).
- **Zero `nn-` numeric prefixes** in directory names, headings, titles, tables, or figure badges. Adding, promoting, demoting, or unpublishing entries must never require renumbering sibling studies.

## 3. Promotion Bar (`.unpublished/` → `notes/` → `papers/`)

1. **Stay in `.unpublished/`** if the work relies on single-seed confounded sweeps without controls, deleted prototypes, `N=1` personal/subjective artifacts, or unverified external claims.
2. **Promote to `notes/`** when the study delivers concrete engineering measurements, an honest negative result / methodological footgun, or an archived verified aggregate with a fail-closed CPU verifier and clear scope boundaries.
3. **Promote to `papers/`** only for high-novelty flagship studies with bundled raw records or live reproducible deterministic oracles, matched controls, explicit statistical/evidence bounds, and `.hull`-compiled visual packs.

## 4. Dual-Layer Artifact Format & Fail-Closed `repro/`

Every published entry ships:
1. **`README.md` (ASD-STE100 plain-English):** Short sentences, inline glosses for domain terms, measured numbers up front, and honest limitations.
2. **`paper.md` (in `papers/`) or `note.md` (in `notes/`):** Dense technical write-up, exact equations/tables, prior-art attribution, falsified dead ends, and limitations.
3. **`repro/`:** Fail-closed offline verifier using explicit exceptions (`ValueError`, `RuntimeError`, `FileNotFoundError`) — **never Python `assert`**, so `python3 -BO` executes every gate. Run all Python commands with `python3 -B` or `python3 -BO` so zero `__pycache__` or `*.pyc` artifacts are created. Fresh live runs and rebuilds must write to separate paths (`*.live.json`, `*.rebuilt.json`, `repro/latest_run/`) by default and never overwrite checked-in archives unless an explicit overwrite flag is passed.

## 5. Evidence Tiers & Zero-Leak Hygiene

- Classify every claim under the four tiers in [`APPROACH.md`](APPROACH.md): **Live Reproducible Runs / Bundled Raw Records**, **Archived Verified Aggregates**, **Historical Measurements / External Implementation**, or **Open Next Steps (Unexecuted Controls)**. Never conflate historical logs or external checkpoints with bundled offline proofs.
- **Zero-leak hygiene:** Never commit private hostnames, local home-directory absolute paths, personal credentials, tokens, private repo names, or references to `.unpublished/` entries into published files or JSON archives.
- **No prose-parsing figures:** `figures/render.py` must resolve published entry paths explicitly by clean slug and read structured JSON/log inputs only (zero globbing on numbered prefixes, zero Markdown prose regexes, zero `assert`).

## 6. Publication Gate (`Astra 6.3` × Blind `Neon` × Blind `Helium`)

Before publishing or promoting a study:
1. **CPU verifiers & link hygiene:** Every published verifier passes under `python3 -BO`, zero AST `assert` nodes exist in published Python verifiers/renderers, zero broken relative Markdown links exist, and `git status` shows zero `__pycache__`, `*.pyc`, or `.unpublished/` leaks.
2. **Hostile technical review (`gpt-6.3-astra` + blind `Gemini Neon`):** Independent dual review checking math parity, control validity, confounds, evidence-tier honesty, and fail-closed verifier negative controls.
3. **Blind visual QA (`Gemini Helium`):** Regenerate `.hull` PNG + GIF packs via `python3 -B figures/render.py` (enforcing zero label-graphic overlap and strict PIL decode checks) and audit rendered pixels blindly for clipping, misalignment, or misleading scales before sign-off.
