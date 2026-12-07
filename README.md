# Which leads, not how many: reduced-lead ECG Shapley analysis

Code for the article *"Which leads, not how many: exhaustive Shapley attribution of reduced-lead ECG
classification across six held-out sources"* (submitted to *Computers in Biology and Medicine*).

A lead-aware classifier is trained with random lead subsets on the PhysioNet/Computing in Cardiology
Challenge 2021 data, evaluated leave-one-source-out in six held-out sources, and every one of the 255
subsets of the eight independent leads (I, II, V1–V6) is scored to compute exact Shapley values of AUPRC.

## Repository layout

| Folder / file | Contents |
|---|---|
| `train.py`, `evaluate.py` | Training and evaluation entry points |
| `src/` | Data loading (`data/`), model (`models/`), losses including group DRO (`losses/`), trainer, metrics |
| `scripts/` | Manifest building, label preparation, signal cache, leave-one-source-out splits, config generation, the 72-run driver |
| `configs/core72/` | The 72 configurations of the main experiment (4 training objectives × 6 held-out sources × 3 seeds) |
| `configs/clean/` | Example configuration with the corrected preprocessing switched on |
| `data/lodo_summary/` | Class support and audit tables of the leave-one-source-out folds |
| `analysis/` | Checkpoint audit and BatchNorm repair, exhaustive 255-subset evaluation, retraining with corrected preprocessing, gradient attribution, bootstrap, Shapley analysis, figures, document builders and verification (see `analysis/README_analysis.md`) |

## Setup

Python 3.11 recommended.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # install the CUDA build of PyTorch for your GPU first if needed
```

Check the pipeline without any ECG files (synthetic smoke test):

```bash
python train.py --config configs/smoke.yaml
```

## Model and training objectives

Each available lead is encoded by a shared 1-D ResNet, combined with a learned lead-identity embedding, and
aggregated by a Transformer, so the model accepts any subset of the 12 leads. Training objectives: ERM,
domain DRO, lead DRO and joint domain–lead DRO (groups = source × lead-count family: 1, 2, 3–4, 5–6, 7–9, 10–11,
12). The paper's lead analyses use the ERM models. The code also contains a diagnosis-specific reliability head
and selective prediction; they were switched off in the paper's runs (`reliability_loss_weight: 0`).

## Data

Download the Challenge 2021 training data from PhysioNet
(https://physionet.org/content/challenge-2021/). The data are public and de-identified; they are not included here.
Splits are patient-level: repeated recordings of one patient never cross train, validation and test, and the
held-out source is never used for model selection. Then run, in order: `scripts/build_manifest.py` → `scripts/prepare_scored26.py` → `scripts/build_ecg_cache.py` →
`scripts/make_lodo_splits.py`. Paths in the scripts and configs point to the original machine
(`E:\ECG_Datasets\...`); change them to your own folders first.

## Important: the normalization fault and its fix

Per-lead robust scaling divides by the median absolute deviation. When a lead is flat for more than half of a
recording, the MAD is zero and the scaled values explode (up to 3.3 × 10^10 in this data), which corrupts
BatchNorm running statistics. In the paper this disabled 28 of 72 checkpoints.

`CachedECGDataset` now has the corrected preprocessing built in:

```yaml
data:
  clean_extreme_leads: true   # constant leads or leads with |z| > clip_value are treated as missing
  clip_value: 200.0           # remaining values are clipped to ±clip_value
```

It is **off by default** so that the `configs/core72` runs reproduce the published checkpoints exactly.
Switch it on for any new work (see `configs/clean/`). The repaired checkpoints used in the paper were
obtained with `analysis/phase9_recal_eval.py` (BatchNorm re-estimation with clipped inputs).

## Reproducing the paper

1. Train: `python scripts/run_core72.py` (or `python train.py --config configs/core72/<name>.yaml`).
2. Audit and repair: `analysis/phase8_bn_diagnostic.py`, `analysis/phase9_recal_eval.py`.
3. Exhaustive evaluation: `analysis/phase10_exhaustive255.py` (seeds 42, 123, 2026).
4. Retraining with corrected preprocessing: `analysis/phase11_clean_retrain.py`.
5. Gradient and occlusion attribution: `analysis/phase12_gradient_attribution.py`.
6. Everything after the GPU steps (bootstrap, Shapley, figures, Word files, 39 checks): `analysis/run_v81.sh`.

Install with `pip install -r requirements.txt`.

## Citation

See `CITATION.cff`. The archived release has a Zenodo DOI: [add after the first release].

## Licence

MIT (see `LICENSE`).
