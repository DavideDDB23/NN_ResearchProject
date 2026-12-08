# Compute savings of early-exit networks under distribution shift

Neural Networks project (Sapienza University of Rome, prof. Simone Scardapane).

This repository contains the code to reproduce every number, external check, and figure in the final report:

- **Question:** how the compute savings of an early-exit network with label-free risk control (Fast yet Safe, Jazbec et al.,
  NeurIPS 2024) change under distribution shift, and whether a label-free adaptation phase recovers them net of its own
  compute cost.
- **Setup:** 24 multi-exit ResNet-20 models (9 exits, pooled heads following Kubaty et al. 2025) on CIFAR-10 and CIFAR-100
  across four training regimes (`joint`, `disjoint`, `mixed`, `joint_sd`) and 3 seeds, evaluated on the 15 standard
  corruptions and 4 extra corruptions of CIFAR-10-C / CIFAR-100-C, CIFAR-10.1, batch-1 eager latency, and a frozen
  ResNet-50 on ImageNet. Shared threshold λ calibrated with UCB-WSR (ε = 0.05, δ = 0.1) on consistency risk against exit 9
  using max softmax, with savings measured in MACs relative to the plain ResNet-20 without intermediate heads.
- **Main finding:** negative and well-supported. Under shift, certified savings fall sharply even after recalibrating λ
  (59% retained on CIFAR-10 and 53% on CIFAR-100 at severity 3), largely because the consistency certificate measures a
  shrinking share of harmful disagreement as exit 9 loses accuracy. Online, in a fair disjoint-pool comparison, label-free
  logit-map adaptation gives no robust net gain up to 30,000 inputs and recovers nothing offline on CIFAR-10.1; over the
  same horizon, a static cost-aware exit rule trained once on clean validation data matches or beats it at zero adaptation
  cost.

## Repository layout

```
src/eesavings/              Core Python package
  data.py                   CIFAR-10/100, CIFAR-C, and Fast yet Safe ImageNet logits loader
  models.py                 Multi-exit ResNet-20 with pooled heads, MAC counter, and predict()
  train.py                  Training losses and regimes (joint, disjoint, mixed, joint_sd)
  fys.py                    Fast yet Safe imported code (exit rule, losses, WSR-UCB, CRC) and helpers
  savings.py                ResNet-20 MAC costs and compute savings
  analysis.py               Splits, vectorized WSR-UCB, checkpoint/logit loaders, measurement
  adaptation.py             Offline head adaptation by distillation towards exit 9 (M8b)
  scores.py                 max_softmax and static cost-aware exit rule (M4h)
  online.py                 Disjoint-pool online stream simulator (M1, M2, M4, M4h, M7w, M7wg, M7wgd, M8c)

scripts/                    Linear reproduction pipeline (steps 01 → 06)
  01_setup/                 Fast yet Safe reproduction, training, and logit/feature export of the 24 models
  02_offline/               Offline M1/M2/M8b evaluation, M8b compute payback, per-input oracle, summary
  03_diagnosis/             E1/E2/E3 consistency decomposition, regime frontier, BN vs heads, E1 cert on BN
  04_online/                TV detector/guard calibration, online stream runner, full online summary
  05_reality_check/         CIFAR-10.1 natural shift, batch-1 eager latency, ImageNet ResNet-50
  06_figures/               Single script regenerating all 6 figures in docs/figures/

notebooks/                  Colab notebooks for GPU training (CIFAR ResNet-20 and ImageNet ResNet-50)
docs/figures/               The 6 figures of the final report
```

All generated artifacts (checkpoints, exported logits/features, CSV/NPZ intermediates) live under `outputs/` (excluded from
git).

## Environment

```bash
conda env create -f environment.yml
conda activate eesavings
```

Run all commands below from the repository root with `eesavings` active.

## Data

CIFAR-10 and CIFAR-100 are downloaded automatically by `torchvision` into `data/cifar10/` and `data/cifar100/`.
The remaining datasets should be downloaded manually and placed under `data/` with the layout below:

1. **CIFAR-10-C and CIFAR-100-C** (Hendrycks and Dietterich 2019, ~5.8 GB total):
   - CIFAR-10-C: `https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1`
     (MD5: `56bf5dcef84df0e2308c6dcbcbbd8499`) → extract into `data/CIFAR-10-C/`
   - CIFAR-100-C: `https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1`
     (MD5: `11f0ed0f1191edbf9fa23466ae6021d3`) → extract into `data/CIFAR-100-C/`
2. **Precomputed Fast yet Safe ImageNet logits** (Jazbec et al. 2024, `metodj/RC-EENN`, ~3.4 GB total):
   download each `.p` file from Google Drive and place it at `data/fys/<model>/imagenet.p`:
   - `msdnet`: `https://drive.google.com/uc?id=1FZhXaSigCbzt6IzfSIGitKef0d1WehJO` → `data/fys/msdnet/imagenet.p`
   - `dvit`: `https://drive.google.com/uc?id=1ZWJZDOxRMUmj5EC04i1cJMJsh2Vc17Pt` → `data/fys/dvit/imagenet.p`
   - `dynperc`: `https://drive.google.com/uc?id=16Az4vqekIIar5yfkdS_0Euo7LqlCjesH` → `data/fys/dynperc/imagenet.p`
   - `l2wden`: `https://drive.google.com/uc?id=119xDvSDx-cHDH70qsgGczLDLSDrKwCHU` → `data/fys/l2wden/imagenet.p`
3. **CIFAR-10.1 v6** (Recht et al. 2018, ~6 MB):
   download both files into `data/cifar10.1/`:
   - `https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_data.npy`
   - `https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_labels.npy`

## Reproducing everything from scratch (0 → 100)

### 1. Fast yet Safe reproduction, training, and export

```bash
python scripts/01_setup/reproduce_fys.py                        # Exact Fast yet Safe check (100 trials; --trials 5 for quick check)
python scripts/01_setup/run_trainings.py --seeds 0 1 2 --jobs 1 # Calls train_multiexit.py (or use notebooks/colab_training.ipynb)
python scripts/01_setup/export_outputs.py                       # Export val/test/CIFAR-C logits & seed-0 features
```

### 2. Offline savings under shift, M8b payback, and per-input oracle

```bash
python scripts/02_offline/run_offline.py --workers 4            # Clean, M1, M2, M8b across all 24 networks
python scripts/02_offline/adaptation_cost.py                    # M8b L-BFGS MAC cost & payback (81k / 1.7M)
python scripts/02_offline/per_input_oracle.py                   # Per-input oracle vs M2 at sev 3 (0.677/0.466 vs 0.311/0.123)
python scripts/02_offline/summarize_offline.py                  # M1 sev-5 risk, M2 retained share + CI, M8b recovery
```

### 3. Consistency risk decomposition and certificate distortion

```bash
python scripts/03_diagnosis/consistency_decomposition.py --workers 3  # M1/M2 -> E1, E2, E3, G
python scripts/03_diagnosis/regime_frontier.py                        # Accuracy-compute frontier across 4 regimes
python scripts/03_diagnosis/bn_vs_heads.py --workers 3                # BN vs head adaptation (seed 0, split 0)
python scripts/03_diagnosis/bn_e1_certificate.py                      # Consistency vs E1 certificate on BN
python scripts/03_diagnosis/summarize_diagnosis.py                    # Harmful share, disagreement ratios, inversions
```

### 4. Online controller, adaptation phase, guard, detector, and static cost-aware rule

```bash
python scripts/04_online/calibrate_detectors.py
python scripts/04_online/run_online.py --out outputs/online/step_shift
python scripts/04_online/run_online.py --out outputs/online/extra_corruptions --extra --methods M1 M2 M4 M7w M8c
python scripts/04_online/run_online.py --out outputs/online/return_to_clean --stream return --seeds 0 --severities 3 --t1 15000 --t2 15000 --reps 6 --methods M4 M7w M7wg M7wgd
python scripts/04_online/run_online.py --out outputs/online/mixed_corruptions --stream mixed --seeds 0 --severities 3 --reps 6 --methods M4 M7w M7wg M7wgd
python scripts/04_online/summarize_online.py
```

### 5. External checks: CIFAR-10.1, batch-1 latency, and ImageNet

CIFAR-10.1 (after placing `cifar10.1_v6_{data,labels}.npy` in `data/cifar10.1/`):

```bash
python scripts/05_reality_check/export_cifar101.py
python scripts/05_reality_check/cifar101_offline.py
python scripts/04_online/run_online.py --out outputs/online/cifar101 --datasets cifar10 --domains cifar101 --methods M1 M2 M4
python scripts/04_online/summarize_online.py
```

Batch-1 eager latency on CPU and MPS (run with the machine idle):

```bash
python scripts/05_reality_check/latency.py
```

ImageNet (8 linear heads on frozen ResNet-50): run `notebooks/colab_imagenet.ipynb` on Google Colab (clones this repo,
requires a Hugging Face token for `ILSVRC/imagenet-1k`, and runs `scripts/05_reality_check/imagenet_colab.py` on clean
val plus 4 ImageNet-C severity-3 corruptions). To reproduce both ImageNet runs reported in the document:

- **Train-fitted heads (5% clean savings, default in the notebook):** run with `--train /content/train`.
- **Val-fitted heads (3% clean savings):** skip the train-set download cell and drop `--train /content/train`.

Unzip the downloaded `imagenet_results.zip` into `outputs/reality_check/imagenet/`, then run locally:

```bash
python scripts/05_reality_check/imagenet_analysis.py
```

### 6. Regenerating all 6 figures

```bash
python scripts/06_figures/make_figures.py
```

## Mapping from final report to code

| Report section / Figure | Output / Artifact | Script |
|---|---|---|
| Fast yet Safe exact reproduction | `outputs/fys/trials100/` | `scripts/01_setup/reproduce_fys.py` |
| **Figure 1** (M1, M2, M8b savings vs severity) | `docs/figures/fig1_savings_by_method.png` | `scripts/02_offline/run_offline.py`, `scripts/06_figures/make_figures.py` |
| M1 risk (0.127, 0.070), M2 retained share & CI (59%, 53%), M8b recovery (11–25%, `joint_sd` 2/3 seeds) | stdout | `scripts/02_offline/summarize_offline.py` |
| M8b compute payback (81k, 1.7M) | `outputs/offline/adaptation_cost_payback.csv` | `scripts/02_offline/adaptation_cost.py` |
| Per-input oracle (0.677, 0.466 vs 0.311, 0.123) | `outputs/offline/per_input_oracle.csv` | `scripts/02_offline/per_input_oracle.py` |
| **Figure 2** (E1/E2/E3 decomposition), harmful share, disagreement ratios (5.4→2.3, 4.4→1.9), M1 viol vs G & recalibration trade-off | `docs/figures/fig2_consistency_decomposition.png` | `scripts/03_diagnosis/consistency_decomposition.py`, `summarize_diagnosis.py`, `make_figures.py` |
| **Figure 3** (CIFAR-100 sev 3 regime frontier inversion) | `docs/figures/fig3_regime_frontier_inversion.png` | `scripts/03_diagnosis/regime_frontier.py`, `summarize_diagnosis.py`, `make_figures.py` |
| **Figure 4** (BN vs head adaptation frontier), head error copying & E1 certificate on BN | `docs/figures/fig4_bn_vs_heads_frontier.png`, `outputs/diagnosis/bn_e1.csv` | `scripts/03_diagnosis/bn_vs_heads.py`, `bn_e1_certificate.py`, `summarize_diagnosis.py`, `make_figures.py` |
| **Figure 5** (online step shift), **Figure 6** (return to clean), mixed stream, 4 extra corruptions, M4h, M7wgd | `docs/figures/fig5_online_step_shift.png`, `docs/figures/fig6_online_return_to_clean.png` | `scripts/04_online/calibrate_detectors.py`, `run_online.py`, `summarize_online.py`, `make_figures.py` |
| CIFAR-10.1 natural shift (M1 risk 0.066, M2 74%, M4 risk 0.050, maps 0.000) | `outputs/reality_check/cifar101/`, `outputs/online/cifar101/` | `scripts/05_reality_check/export_cifar101.py`, `cifar101_offline.py`, `scripts/04_online/run_online.py`, `summarize_online.py` |
| Batch-1 eager latency (CPU & MPS) | stdout | `scripts/05_reality_check/latency.py` |
| ImageNet ResNet-50 (3% / 5% clean savings, exit 8 0.756→0.674, M1 < ε, disagreement ratios 0.83 / 0.77) | `outputs/reality_check/imagenet/` | `notebooks/colab_imagenet.ipynb`, `scripts/05_reality_check/{imagenet_exits.py, imagenet_colab.py, imagenet_analysis.py}` |

## Imported third-party code and references

Code taken directly from upstream repositories is kept unmodified and marked in place:

- **Fast yet Safe** (`metodj/RC-EENN`, commit `3db9a52`, Jazbec et al., NeurIPS 2024):
  - `src/eesavings/fys.py`: `compute_risk`, `conf_measures`, `compute_exits`, `brier_score`, `hellinger_distance`,
    `get_preds_per_exit`, `get_acc_per_exit`, `softmax` (from `img_cls/utils.py`); `ucb_wsr` (from `rc/bounds.py`,
    originally adapted from `aangelopoulos/rcps/blob/main/core/bounds.py`); `crc_lam`, `find_first_gap` (from
    `rc/risk_control.py`).
  - `src/eesavings/data.py`: `read_img_cls_data` (from `img_cls/utils.py`).
- **CIFAR ResNet-20 backbone** (Yerlan Idelbayev, `akamaster/pytorch_resnet_cifar10`, `resnet.py`; Pomponi et al. 2022,
  `jaryP/ConfidenceBranchNetwok`, `models/resnet.py`, commit `405d273`, derive their ResNet-20 backbone from the same
  code with matching layer names):
  - `src/eesavings/models.py`: `_weights_init`, `LambdaLayer`, `BasicBlock`.
- **Architecture and methods followed from literature (implemented here):**
  - Pooled SDN exit heads and training regimes (`joint`, `disjoint`, `mixed`): Kubaty et al. 2025
    (`kamadforge/early-exit-benchmark`).
  - Self-distillation (`joint_sd`): Zhang et al. 2019; Phuong and Lampert 2019.
  - Online threshold controller with random audits: Kiyani et al. 2026; Gibbs et al. 2026.
  - Per-class vector scaling logit maps: Guo et al. 2017.
