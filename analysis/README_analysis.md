# Analysis code: "Which leads, not how many" (V8.1 FINAL)

These scripts produced every number, table and figure in the manuscript and the supplement.
Paths point to the analysis workspace (`/home/claude/...`) and to the training project
(`E:\reliable_anylead_ecg\...`); change them to your own folders before running.

## 1. GPU steps (run on the training machine; already done)

| Script | What it does | Output |
|---|---|---|
| `phase8_bn_diagnostic.py` | `scan`: label-free scan of the normalized cache for extreme and constant leads. `recal`: clipped vs unclipped BatchNorm re-estimation on six ERM checkpoints (validation data only) | `outputs\phase8_bn_diagnostic\` |
| `phase9_recal_eval.py` | Re-estimates BatchNorm statistics (inputs clipped to ±200, 400 batches, cumulative averages) for the 18 ERM checkpoints and evaluates the 27 fixed lead sets | `outputs\core72_bnrecal\` |
| `phase10_exhaustive255.py` | Evaluates all 255 subsets of I, II, V1–V6 with the repaired checkpoints (6 folds × seeds 42, 123, 2026) | `outputs\exhaustive255\` |
| `phase11_clean_retrain.py` | Retrains ERM with corrected preprocessing (constant leads and leads with any \|z\| > 200 treated as missing, remaining values clipped to ±200) for CPSC 2018, PTB-XL and Georgia held out (seed 42); audit and 256-mask evaluation | `outputs\clean_retrain\` |
| `phase12_gradient_attribution.py` | Integrated gradients, gradient × input, and leave-one-lead-out (removed vs zero-filled) for the repaired seed-42 models | `outputs\gradattr\` |

## 2. CPU analysis

| Script | What it does |
|---|---|
| `boot_ap.py`, `boot_run.py`, `boot_run_seed.py` | Patient-level bootstrap (1,000 resamples, exact weighted average precision) for all 255 subsets, per seed; the same resamples (RNG 20261119) are used for every seed |
| `combine_boot.py` | Checks that the resamples are paired across seeds and averages the bootstrap arrays over seeds |
| `make_seed_average.py` | Seed-averaged exhaustive table (input to the Shapley analysis; Shapley values are linear in the game) |
| `v81_seeds.py` | Per-seed Shapley summaries and seed stability |
| `v8_analysis.py` | Audit of the 72 checkpoints, reproducibility and variance partition, Shapley values, interaction indices, R², Kendall's W; writes `results/*.csv` and `key_numbers.json` (environment: `V8_OUT`, `EX_CSV`, `EX_SEEDS`, `BOOT_PATTERN`) |
| `v8_analysis_extra.py`, `v8_supp_extra.py` | Remaining numbers used in the text; AUROC-based Shapley shares |
| `v81_extra_analysis.py` | Seed stability by source, clean retraining vs repaired checkpoints, gradient vs Shapley, removed vs zero-filled leads, half-precision check |
| `v82_ranking_comparison.py` | Compares Shapley rankings with stand-alone, leave-one-out and greedy rankings (agreement across sources and seeds) and tests transfer of lead selection to the held-out source, including the fixed Challenge 2021 lead sets |
| `v8_figures.py` | Figures 1–5, Supplementary Figs S1–S2 and the graphical abstract (PNG, PDF, TIFF) |

## 3. Documents

`build_manuscript_v81.js`, `build_supplement_v81.js`, `build_highlights_v81.js` and `build_cover_letter_v81.js`
(with `docx_helpers.js`) generate the Word files. Every number is inserted from `key_numbers.json` and the result
tables, and the builders stop with an error if a sentence in the text no longer matches the data (for example, if a
leading lead or an agreement level changes). `postprocess_docx.py` sets equation function names upright.
Requires Node.js with the `docx` package.

## 4. Checks

`verify_v81.py` recomputes the headline results independently from the raw CSV and bootstrap files (42 checks,
including Table 1 support, pooled Shapley values, R² gains, Kendall's W, the clean-retraining comparison, the
per-seed leading leads, the half-precision deviation and the lead-selection results) and scans the text for leftovers, word and character limits,
and citation order.

## 5. One command

`run_v81.sh` runs everything after the GPU steps: seed averaging → analysis → figures → Word files → checks.

## Note for the public release (GitHub + Zenodo DOI)

Release the training code with the preprocessing fix built into the data loader (treat constant leads and leads with
any |z| > 200 as missing; clip to ±200, as in `phase11_clean_retrain.py`), the checkpoint audit (`phase8`, `phase9`),
and these analysis scripts; then archive the release on Zenodo and cite its DOI in the Code availability statement.
