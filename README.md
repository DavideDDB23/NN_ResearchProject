# Compute savings of early-exit networks under distribution shift

Neural Networks project (Sapienza University of Rome, prof. Simone Scardapane).

This repository contains the minimal, end-to-end codebase required to reproduce every number, external check, and figure
in the submitted final report:

- **Question:** how the compute savings of an early-exit network with label-free risk control (Fast yet Safe, Jazbec et al.,
  NeurIPS 2024) change under distribution shift, and whether a label-free adaptation phase recovers them net of its own
  compute cost.
- **Setup:** 24 multi-exit ResNet-20 models (9 exits, pooled heads of Kubaty et al. 2025) on CIFAR-10 and CIFAR-100 across
  four training regimes (`joint`, `disjoint`, `mixed`, `joint_sd`) and 3 seeds, evaluated on the 15 standard corruptions and
  4 extra corruptions of CIFAR-10-C / CIFAR-100-C, CIFAR-10.1, batch-1 eager latency, and a frozen ResNet-50 on ImageNet.
  Shared threshold λ calibrated with UCB-WSR (ε = 0.05, δ = 0.1) on consistency risk against exit 9 using max softmax, with
  savings measured in MACs relative to the plain ResNet-20 without intermediate heads.
- **Main finding:** negative and well-supported. Under shift, certified savings fall sharply even after recalibrating λ
  (59% retained on CIFAR-10 and 53% on CIFAR-100 at severity 3), largely because the consistency certificate measures a
  shrinking share of harmful disagreement as exit 9 loses accuracy. Online, in a fair disjoint-pool comparison, label-free
  logit-map adaptation gives no robust net gain up to 30,000 inputs and recovers nothing offline on CIFAR-10.1; over the
  same horizon, a static cost-aware exit rule trained once on clean validation data matches or beats it at zero adaptation
  cost. The Freedman long-run bound proof for the online controller is in [`docs/controller_bound.md`](docs/controller_bound.md).

## Repository layout

```
src/eesavings/              Core Python package
  data.py                   CIFAR-10/100, CIFAR-C, and Fast yet Safe ImageNet logits
  models.py                 Multi-exit ResNet-20 with pooled heads, MAC counter, and predict()
  train.py                  Training losses and regimes (joint, disjoint, mixed, joint_sd)
  fys.py                    Fast yet Safe port (exit rule, losses, WSR-UCB, CRC)
  savings.py                ResNet-20 MAC costs and compute savings
  analysis.py               Splits, vectorized WSR-UCB, checkpoint/logit loaders, measurement
  adaptation.py             Offline head adaptation by distillation towards exit 9 (M8b)
  scores.py                 max_softmax and static cost-aware exit rule (M4h)
  controller.py             Online threshold controller and Freedman long-run bound
  online.py                 Disjoint-pool online stream simulator (M1, M2, M4, M4h, M7w, M7wg, M7wgd, M8c)

scripts/                    Linear reproduction pipeline (steps 01 → 06)
  01_setup/                 Data downloads, Fast yet Safe reproduction, training and export of the 24 models
  02_offline/               Offline M1/M2/M8b evaluation, M8b compute payback, per-input oracle, summary
  03_diagnosis/             E1/E2/E3 consistency decomposition, regime frontier, BN vs heads, E1 cert on BN
  04_online/                TV detector/guard calibration, online stream runner, full online summary
  05_reality_check/         CIFAR-10.1 natural shift, batch-1 eager latency, ImageNet ResNet-50
  06_figures/               Single script regenerating all 6 figures in docs/figures/

notebooks/                  Colab notebooks for GPU training (CIFAR ResNet-20 and ImageNet ResNet-50)
docs/                       Freedman bound proof (controller_bound.md) and the 6 report figures (docs/figures/)
tests/                      Unit, upstream-equivalence, Freedman-bound, and simulator-invariant tests
```

All generated artifacts (checkpoints, exported logits/features, CSV/NPZ intermediates) live under `outputs/` (excluded from
git).

## Environment

```bash
conda env create -f environment.yml
conda activate eesavings
pytest
```

Run all commands below from the repository root with `eesavings` active.

## Reproducing everything from scratch (0 → 100)

### 1. Setup, Fast yet Safe reproduction, training and export

```bash
bash scripts/01_setup/download_data.sh                          # CIFAR-10-C, CIFAR-100-C, Fast yet Safe logits, CIFAR-10.1
python scripts/01_setup/reproduce_fys.py --trials 100           # Exact Fast yet Safe check on ImageNet logits
python scripts/01_setup/run_trainings.py --seeds 0 1 2 --jobs 1 # Or notebooks/colab_training.ipynb on Colab
bash scripts/01_setup/export_all.sh                             # Export val/test/CIFAR-C logits & seed-0 features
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
bash scripts/04_online/run_all_online.sh                        # Calibrate TV thresholds + run all 4 online jobs
python scripts/04_online/summarize_online.py                    # Steady state, 30k payback, M4h, return, mixed, Freedman bound
```

### 5. External checks: CIFAR-10.1, batch-1 latency, and ImageNet

CIFAR-10.1 (`data/cifar10.1/` is downloaded by `scripts/01_setup/download_data.sh`, or with `bash scripts/01_setup/download_data.sh cifar101`):

```bash
python scripts/05_reality_check/export_cifar101.py
python scripts/05_reality_check/cifar101_offline.py
python scripts/04_online/run_online.py --out outputs/online/cifar101 --stream jump --methods M1 M2 M4 \
    --runs cifar10/{joint,disjoint,mixed,joint_sd}/seed{0,1,2} --domains cifar101 --reps 10 --gamma 0.0002
python scripts/04_online/summarize_online.py
```

Batch-1 eager latency on CPU and MPS (run with the machine idle):

```bash
python scripts/05_reality_check/latency.py
```

ImageNet (8 linear heads on frozen ResNet-50): run `notebooks/colab_imagenet.ipynb` on Google Colab (requires a Hugging Face
token for `ILSVRC/imagenet-1k`, rebuilt via `python scripts/05_reality_check/imagenet_make_notebook.py`) and unzip
`imagenet_risultati.zip` into `outputs/reality_check/imagenet/`. Then run locally:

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
| M1 risk (0.127, 0.070), M2 retained share & CI (59%, 53%), M8b recovery (11–25%) | stdout | `scripts/02_offline/summarize_offline.py` |
| M8b compute payback (81k, 1.7M) | `outputs/offline/adaptation_cost_payback.csv` | `scripts/02_offline/adaptation_cost.py` |
| Per-input oracle (0.677, 0.466 vs 0.311, 0.123) | `outputs/offline/per_input_oracle.csv` | `scripts/02_offline/per_input_oracle.py` |
| **Figure 2** (E1/E2/E3 decomposition), harmful share, disagreement ratios (5.4→2.3, 4.4→1.9), M1 viol vs G | `docs/figures/fig2_consistency_decomposition.png` | `scripts/03_diagnosis/consistency_decomposition.py`, `summarize_diagnosis.py`, `make_figures.py` |
| **Figure 3** (CIFAR-100 sev 3 regime frontier inversion) | `docs/figures/fig3_regime_frontier_inversion.png` | `scripts/03_diagnosis/regime_frontier.py`, `summarize_diagnosis.py`, `make_figures.py` |
| **Figure 4** (BN vs head adaptation frontier) & E1 certificate on BN | `docs/figures/fig4_bn_vs_heads_frontier.png`, `outputs/diagnosis/bn_e1.csv` | `scripts/03_diagnosis/bn_vs_heads.py`, `bn_e1_certificate.py`, `summarize_diagnosis.py`, `make_figures.py` |
| **Figure 5** (online step shift), **Figure 6** (return to clean), mixed stream, 4 extra corruptions, M4h, M7wgd, Freedman bound | `docs/figures/fig5_online_step_shift.png`, `docs/figures/fig6_online_return_to_clean.png` | `scripts/04_online/run_all_online.sh`, `summarize_online.py`, `make_figures.py` |
| CIFAR-10.1 natural shift | `outputs/reality_check/cifar101/` | `scripts/05_reality_check/export_cifar101.py`, `cifar101_offline.py`, `scripts/04_online/run_online.py` |
| Batch-1 eager latency (CPU & MPS) | stdout | `scripts/05_reality_check/latency.py` |
| ImageNet ResNet-50 & disagreement-rate inversion (0.83, 0.77) | `outputs/reality_check/imagenet/` | `notebooks/colab_imagenet.ipynb`, `scripts/05_reality_check/imagenet_analysis.py` |
