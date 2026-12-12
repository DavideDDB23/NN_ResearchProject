# Compute savings of early-exit networks under distribution shift

How much computation can a nine-exit ResNet-20 save under distribution shift? Does label-free adaptation recover enough savings to pay for itself?

At CIFAR-C severity 3, recalibration retains **59% of clean savings on CIFAR-10 and 53% on CIFAR-100**. Most of the loss already occurs at the original threshold. Online adaptation shows a clear net gain over the controller at severity 5, while the severity 3 intervals include zero.

## Verify the results

Run from the repository root. The summaries read the four tables in [results/](results/) without downloading data or training models.

```bash
conda create -n eesavings python=3.11
conda activate eesavings
pip install -e .
python scripts/02_offline/summarize_offline.py
python scripts/03_online/summarize_online.py
```

To regenerate the figures, run `python scripts/04_figures/make_figures.py`. This overwrites the three PNGs in [docs/figures/](docs/figures/).

## Experiment

We trained 24 models across two datasets, four training regimes (`joint`, `disjoint`, `mixed`, `joint_sd`) and three seeds. Each model has eight intermediate heads and its original final classifier (exit 9). We simulate exit decisions from saved logits across 15 CIFAR-C corruptions.

- **Savings** measure the fraction of convolution and linear-layer MACs saved relative to a plain ResNet-20. We include all heads evaluated along the way. These are theoretical costs, not measured latency.
- **Consistency risk** is the probability that the selected prediction differs from exit 9. Fast yet Safe uses UCB-WSR with ε = 0.05 and δ = 0.1. Certification requires a fixed model and independent calibration data from the target distribution. Threshold selection and adaptation use no ground-truth labels.
- **Net savings** include the extra cost of online audits and the main operations of fitting the maps. Compute estimates omit score computation, holdout checks and optimizer overhead.

## Offline results

[Figure 1 · Savings by method](docs/figures/fig1_savings_by_method.png) compares the original threshold (`clean_threshold`), recalibration on shifted data (`recalibrated_threshold`) and adaptation of the eight linear classifiers followed by recalibration (`head_adaptation`).

| Severity 3 | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| Clean savings | 52.6% | 23.1% |
| Shifted savings at the clean threshold | 38.6% | 13.4% |
| Risk at the clean threshold | 8.6% | 5.5% |
| Shifted savings after recalibration | 31.1% | 12.3% |
| Share of clean savings retained (95% bootstrap CI) | 59% [52%, 67%] | 53% [44%, 62%] |
| Accuracy change from recalibration | +0.7 pp | 0.0 pp |
| Additional inputs to repay head adaptation | ≈86,000 | ≈1.6 million |

[Figure 2 · Disagreement breakdown](docs/figures/fig2_consistency_decomposition.png) uses labels after evaluation. A disagreement can hurt accuracy (E1), help (E2) or leave both predictions wrong (E3). Risk counts all three. The accuracy loss relative to exit 9 is E1 − E2. The harmful share falls from 62% to 45% on CIFAR-10 and from 31% to 20% on CIFAR-100 between clean data and severity 3.

Each split reserves 4,000 images for adaptation, 3,000 for calibration and 3,000 for evaluation. Figure 1 adds the paired gain on three splits to the five-split recalibrated mean. At severities 3–5, median recovery ranges from 11% to 25% across datasets and regimes. We include cases with a savings drop of at least one percentage point. Payback divides mean extra teacher and fit cost by mean gain on the same three splits, assuming that gain persists.

On clean data, empirical risk exceeded ε in 11 of 120 trials. This is a sanity check because δ concerns population risk. On **CIFAR-10.1**, the original threshold gives 6.6% risk. With matched calibration folds, recalibration retains 73% of clean savings. Offline logit maps add less than 0.001 on average.

## Online results

[Figure 3 · Step shift at severity 3](docs/figures/fig3_online_step_shift.png) follows 10,000 clean and 30,000 shifted inputs per stream, with ten repetitions. The controller tracks ε without an online certificate.

- `controller` audits 5% of early exits and updates the threshold after every input.
- `controller_cost_aware` uses an agreement score learned on clean validation data and held fixed during the stream.
- `controller_maps_oracle` knows the shift time. It raises audits to 25%, collects 3,000 fit observations outside the holdout, fits per-class logit maps toward exit 9 and returns to 5% audits.

| Maps minus controller over 30,000 shifted inputs | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| Severity 3, net gain [95% CI] | +0.0003 [−0.0083, +0.0092] | +0.0023 [−0.0009, +0.0062] |
| Severity 5, net gain [95% CI] | +0.0170 [+0.0022, +0.0355] | +0.0120 [+0.0049, +0.0221] |

At severity 3, the static cost-aware score gains 0.0135 over the maps on CIFAR-100, with higher risk (0.0508 versus 0.0485). On CIFAR-10, the maps lead the static score over the last 10,000 inputs at both severities.

The stream samples with replacement and switches to a disjoint pool at step 25,000. The full window includes the adaptation cost and possible repeats of fit images. The final window measures later performance. Its separation from fitting assumes the fit finished before the pool switch.

## Reproduce from scratch

Use a fresh checkout. Scripts cache intermediate files in `outputs/` and overwrite the tables in `results/`. Training took about 22 GPU hours. GPU nondeterminism, the current batch order (changed since the original checkpoints) and feature extraction on different devices can affect the exact numbers.

Torchvision downloads CIFAR-10 and CIFAR-100 automatically. Extract [CIFAR-10-C](https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1) and [CIFAR-100-C](https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1) under `data/`, with corruption files directly in `data/CIFAR-10-C/` and `data/CIFAR-100-C/`. Place [cifar10.1_v6_data.npy](https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_data.npy) in `data/cifar10.1/`.

```bash
python scripts/01_setup/train_multiexit.py
python scripts/01_setup/export_outputs.py
python scripts/02_offline/run_offline.py
python scripts/02_offline/cifar101.py
python scripts/02_offline/summarize_offline.py
python scripts/03_online/run_online.py
python scripts/03_online/summarize_online.py
python scripts/04_figures/make_figures.py
```

## Code and method credits

- [fys.py](src/eesavings/fys.py) adapts [Fast yet Safe](https://github.com/metodj/RC-EENN/tree/3db9a52dfbbe8edb5d9b787b6f0712d4e580b9f4) (Jazbec et al., 2024). It preserves the original `softmax` and `ucb_wsr` computations and stops testing at the first failed bound.
- [models.py](src/eesavings/models.py) adapts the option A block from [Yerlan Idelbayev’s CIFAR ResNet](https://github.com/akamaster/pytorch_resnet_cifar10), with layer names matching [Pomponi et al.](https://github.com/jaryP/ConfidenceBranchNetwok). The pooled heads follow [Kaya et al.](https://proceedings.mlr.press/v97/kaya19a.html) and the [Kubaty et al. benchmark](https://proceedings.mlr.press/v267/kubaty25a.html).
- [Training](src/eesavings/train.py) uses the benchmark regimes and a self-distillation variant inspired by Zhang et al. (2019) and Phuong & Lampert (2019).
- [Online control](src/eesavings/online.py) adapts selective auditing ideas from [Kiyani et al.](https://arxiv.org/abs/2602.17633) and [Gibbs et al.](https://arxiv.org/abs/2610.31662) to disagreement with exit 9. The maps use [Guo et al.’s vector scaling](https://proceedings.mlr.press/v70/guo17a.html) with a label-free distillation objective.

## Use of AI tools

I designed the comparisons and interpreted the results. I used AI assistants to help implement and review code, clarify methods, prepare figures, and draft comments and parts of the report. During development I reproduced a published baseline, compared optimized routines with reference implementations, checked compute estimates with a separate profiler and reran affected analyses after correcting confirmed issues.
