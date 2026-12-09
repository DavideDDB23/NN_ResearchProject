# Compute Savings of Early-Exit Networks Under Distribution Shift

Neural Networks project

This project asks how distribution shift changes the compute savings of risk-controlled early-exit networks, and whether label-free adaptation pays back its own compute cost. 

We train 24 nine-exit ResNet-20 models on CIFAR-10 and CIFAR-100, control early-exit disagreement with exit 9 via Fast yet Safe (ε = 0.05, δ = 0.1), and test corruptions, CIFAR-10.1, batch-1 latency, and a frozen ImageNet ResNet-50. At corruption severity 3, offline recalibration retains only 59% of clean-data compute savings on CIFAR-10 and 53% on CIFAR-100, largely because a weaker exit 9 turns most consistency penalties into non-harmful disagreements. Over 30,000 shifted inputs online, label-free logit-map adaptation gives no robust net compute gain and offline logit maps recover zero savings on CIFAR-10.1; a static cost-aware exit rule fitted once on clean data matches or beats it at zero adaptation cost.

## Install the environment

Run all commands in this README from the repository root. Create and activate the Conda environment from [environment.yml](environment.yml):

```bash
conda env create -f environment.yml
conda activate eesavings
```

This installs Python 3.11, PyTorch, `scikit-learn >= 1.8`, and the local `eesavings` package ([pyproject.toml](pyproject.toml)) in editable mode.

## Verify a result quickly

We excluded `data/` and `outputs/` because checkpoints and cached features exceed 100 GB. Pick the quick check below that matches what you have on disk. Both quick checks are distinct from [reproducing the full pipeline from scratch](#reproduce-the-full-pipeline-from-scratch), which downloads all datasets (~9 GB) and trains 24 networks.

### Option A: Regenerate all six figures
- **Prerequisite:** the lightweight pipeline summaries (~220 MB total) must exist under `outputs/offline/`, `outputs/diagnosis/`, and `outputs/online/`. No raw dataset download or model checkpoint is required.
- **Run from:** repository root with `eesavings` active.

```bash
python scripts/06_figures/make_figures.py
```

- **Expected output:** the script prints six `saved docs/figures/...` lines and writes [fig1_savings_by_method.png](docs/figures/fig1_savings_by_method.png) through [fig6_online_return_to_clean.png](docs/figures/fig6_online_return_to_clean.png).
- To print the matching offline, diagnostic, and online summary tables from the same `outputs/` directory, run:

```bash
python scripts/02_offline/summarize_offline.py
python scripts/03_diagnosis/summarize_diagnosis.py
python scripts/04_online/summarize_online.py
```

### Option B: Verify the Fast yet Safe baseline from a bare clone

If you cloned only Git without `outputs/`, verify the upstream risk-control baseline on one precomputed ImageNet model (`msdnet`).

- **Prerequisite download (before running):** download the `msdnet` logit file (~954 MB) from [Google Drive](https://drive.google.com/uc?id=1FZhXaSigCbzt6IzfSIGitKef0d1WehJO) and save it at `data/fys/msdnet/imagenet.p` (create parent folders if needed).
- **Run from:** repository root with `eesavings` active.

```bash
python scripts/01_setup/reproduce_fys.py --models msdnet --trials 5
```

- **Expected output:** the script prints five per-exit accuracies (`[0.566 0.651 0.684 0.698 0.713]`) and a UCB-WSR violation-rate table, then writes `fys_reproduction.csv`, `models.json`, and `fys_reproduction.png` under `outputs/fys/trials5/`.

## Key results and how to interpret them

### Metrics and references

- **Compute savings:** fraction of multiply-accumulate operations (MACs) saved relative to the plain ResNet-20 backbone without intermediate exit heads. Clean-data baselines at `eps = 0.05`, `delta = 0.1` (mean over 12 models per dataset, `max_softmax` score) save **52.6%** of plain ResNet-20 MACs on CIFAR-10 and **23.1%** on CIFAR-100.
- **Retained savings:** shifted-domain compute savings divided by clean-data compute savings. "Retains 59%" means 59% of the clean-data savings remain, not 59% of total MACs saved.
- **Consistency risk:** fraction of inputs where the chosen early exit disagrees with exit 9 (`E1 + E2 + E3`), calibrated with UCB-WSR at `eps = 0.05`, `delta = 0.1`.
- **Harmful share (`E1 / cons`):** fraction of realized consistency disagreements where the chosen exit is wrong and exit 9 is right.
- **Net compute savings (online):** gross MAC savings minus both random-audit compute (5% audit rate) and adaptation compute.

### Method codes used in figures and scripts

- `M1`: keep the clean-data threshold `lambda` unchanged under shift.
- `M2`: recalibrate `lambda` offline on shifted data with UCB-WSR.
- `M4`: online threshold controller with 5% random audits to exit 9.
- `M4h`: `M4` using a static cost-aware exit rule fitted once on clean validation data.
- `M7w`: `M4` plus an online label-free vector-scaling adaptation phase triggered at shift onset (oracle start).
- `M7wg`: `M7w` plus a total-variation guard that rolls back stale logit maps after domain changes.
- `M7wgd`: `M7wg` triggered by a label-free total-variation start detector instead of an oracle start.
- `M8b`: offline distillation of intermediate exit heads toward exit 9, followed by `M2` recalibration.
- `M8c`: oracle upper-bound reference that swaps in offline vector-scaling logit maps at shift onset at zero online adaptation cost, then runs `M4`.

### Main quantitative findings

- **Offline savings drop under shift ([Figure 1](docs/figures/fig1_savings_by_method.png)):** keeping the clean threshold (`M1`) violates the 5% consistency target. Mean consistency risk reaches **0.086** at severity 3 and **0.127** at severity 5 on CIFAR-10 (**0.055** and **0.070** on CIFAR-100). Recalibrating offline (`M2`) restores risk control, but lowers MAC savings at severity 3 to **31.1%** on CIFAR-10 (**59%** of clean savings, 95% CI `[52%, 67%]`) and **12.3%** on CIFAR-100 (**53%** of clean savings, CI `[44%, 62%]`).
- **Certificate distortion ([Figure 2](docs/figures/fig2_consistency_decomposition.png), [Figure 3](docs/figures/fig3_regime_frontier_inversion.png)):** as exit-9 accuracy drops under shift, the harmful share `E1 / cons` shrinks from **62%** (clean) to **45%** (severity 3) and **32%** (severity 5) on CIFAR-10, and from **31%** to **20%** and **14%** on CIFAR-100. On CIFAR-100 at severity 3, `joint_sd` certifies the highest `M2` savings (**16.5%** vs **7.3%** of plain ResNet-20 MACs for `disjoint`). However, `disjoint` achieves higher system accuracy at every matched compute level up to 20% MAC savings across all three seeds.
- **Offline head adaptation vs BatchNorm ([Figure 4](docs/figures/fig4_bn_vs_heads_frontier.png)):** across severities 3–5, `M8b` recovers a median **11%–25%** of the `clean - M2` savings drop. Only CIFAR-10 `joint_sd` meets the ≥ 25% recovery criterion in ≥ 50% of cases, passing on 2 of 3 seeds. At severity 3, paying back its incremental L-BFGS MAC cost takes **81,403** shifted inputs on CIFAR-10 and **1,669,064** on CIFAR-100. On seed 0, BatchNorm updates raise system accuracy at `M2` compute by **+7.7 to +16.3** percentage points, whereas head adaptation copies exit-9 errors in **42.7%–88.5%** of newly gained agreements.
- **Online streams ([Figure 5](docs/figures/fig5_online_step_shift.png), [Figure 6](docs/figures/fig6_online_return_to_clean.png)):** over 30,000 shifted inputs at severity 3, `M7w` adds **0.00** percentage points of plain ResNet-20 MACs (`0.000`) over `M4` on CIFAR-10 (pays back in **48%** of pairs) and **+0.2** points (`+0.002`) on CIFAR-100 (**57%** of pairs). On the four extra corruptions at severity 3, mean net gain is **-1.0** percentage points (`-0.010`) on CIFAR-10 and **-0.3** points (`-0.003`) on CIFAR-100. Adding the detector and guard (`M7wgd`) produces **0** pre-shift false alarms across 7,160 starts and prevents post-return risk spikes. Over the same 30,000 shifted inputs, `M4h` matches or beats `M7w` by **+0.7** percentage points (`+0.0074`) on CIFAR-10 and **+1.4** points (`+0.0135`) on CIFAR-100 at severity 3, at zero adaptation cost.

### Scope and limits

- **Natural shift (CIFAR-10.1):** `M1` reaches **0.066** mean consistency risk. `M2` retains **74%** of clean-data savings (**37.6%** vs **50.6%** of plain ResNet-20 MACs saved on matched 1,000-image calibration folds), and offline logit maps recover **0.000** savings.
- **ImageNet ResNet-50:** eight linear heads on a frozen ResNet-50 reach only **3%–5%** clean MAC savings at `eps = 0.05`. Exit-8 accuracy drops from **0.756** on held-out head-training data to **0.674** on ImageNet val, and the harmful share drops under shift (**0.574** clean to **0.372** on `gaussian_noise` severity 3).
- **Hardware latency:** primary savings measure theoretical MACs relative to plain ResNet-20. Batch-1 PyTorch eager latency saves less than MACs due to per-layer overhead;
- **Horizon and supervision:** online findings cover label-free consistency control against exit 9 up to 30,000 shifted inputs. Much longer stationary shifts or labeled target feedback lie outside this evaluation.

## Reproduce the full pipeline from scratch

### Download datasets first

`torchvision` downloads CIFAR-10 and CIFAR-100 automatically into `data/cifar10/` and `data/cifar100/`. Download the remaining datasets manually before running the pipeline:

1. **CIFAR-10-C and CIFAR-100-C**:
   - CIFAR-10-C: download [CIFAR-10-C.tar](https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1) and extract into `data/CIFAR-10-C/`.
   - CIFAR-100-C: download [CIFAR-100-C.tar](https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1) and extract into `data/CIFAR-100-C/`.
2. **Precomputed Fast yet Safe ImageNet logits**: save each file at `data/fys/<model>/imagenet.p`:
   - `msdnet`: [Google Drive](https://drive.google.com/uc?id=1FZhXaSigCbzt6IzfSIGitKef0d1WehJO) -> `data/fys/msdnet/imagenet.p`
   - `dvit`: [Google Drive](https://drive.google.com/uc?id=1ZWJZDOxRMUmj5EC04i1cJMJsh2Vc17Pt) -> `data/fys/dvit/imagenet.p`
   - `dynperc`: [Google Drive](https://drive.google.com/uc?id=16Az4vqekIIar5yfkdS_0Euo7LqlCjesH) -> `data/fys/dynperc/imagenet.p`
   - `l2wden`: [Google Drive](https://drive.google.com/uc?id=119xDvSDx-cHDH70qsgGczLDLSDrKwCHU) -> `data/fys/l2wden/imagenet.p`
3. **CIFAR-10.1 v6**: download [cifar10.1_v6_data.npy](https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_data.npy) and [cifar10.1_v6_labels.npy](https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_labels.npy) into `data/cifar10.1/`.

### Step 1: Reproduce Fast yet Safe, train 24 models, and export logits

Training all 24 ResNet-20 models requires a GPU (use [notebooks/colab_training.ipynb](notebooks/colab_training.ipynb) on Google Colab, or run locally below).

```bash
python scripts/01_setup/reproduce_fys.py
python scripts/01_setup/run_trainings.py --seeds 0 1 2 --jobs 1
python scripts/01_setup/export_outputs.py
```

### Step 2: Run offline evaluation, payback, and oracle

```bash
python scripts/02_offline/run_offline.py --workers 4
python scripts/02_offline/adaptation_cost.py
python scripts/02_offline/per_input_oracle.py
python scripts/02_offline/summarize_offline.py
```

### Step 3: Run consistency and adaptation diagnostics

```bash
python scripts/03_diagnosis/consistency_decomposition.py --workers 3
python scripts/03_diagnosis/regime_frontier.py
python scripts/03_diagnosis/bn_vs_heads.py --workers 3
python scripts/03_diagnosis/bn_e1_certificate.py
python scripts/03_diagnosis/summarize_diagnosis.py
```

### Step 4: Run online stream experiments

```bash
python scripts/04_online/calibrate_detectors.py
python scripts/04_online/run_online.py --out outputs/online/step_shift
python scripts/04_online/run_online.py --out outputs/online/extra_corruptions --extra --methods M1 M2 M4 M7w M8c
python scripts/04_online/run_online.py --out outputs/online/return_to_clean --stream return --seeds 0 --severities 3 --t1 15000 --t2 15000 --reps 6 --methods M4 M7w M7wg M7wgd
python scripts/04_online/run_online.py --out outputs/online/mixed_corruptions --stream mixed --seeds 0 --severities 3 --reps 6 --methods M4 M7w M7wg M7wgd
python scripts/04_online/summarize_online.py
```

### Step 5: Run external checks (CIFAR-10.1, latency, ImageNet)

CIFAR-10.1:

```bash
python scripts/05_reality_check/export_cifar101.py
python scripts/05_reality_check/cifar101_offline.py
python scripts/04_online/run_online.py --out outputs/online/cifar101 --datasets cifar10 --domains cifar101 --methods M1 M2 M4
python scripts/04_online/summarize_online.py
```

Batch-1 eager latency on CPU and MPS (run on an idle machine):

```bash
python scripts/05_reality_check/latency.py
```

ImageNet ResNet-50: run [notebooks/colab_imagenet.ipynb](notebooks/colab_imagenet.ipynb) on a Colab GPU with a Hugging Face token granting access to `ILSVRC/imagenet-1k`. Use `--train /content/train` for the train-fitted heads (5% clean savings, default in the notebook) or drop `--train /content/train` for the val-fitted heads (3% clean savings). Unzip `imagenet_results.zip` into `outputs/reality_check/imagenet/`, then run:

```bash
python scripts/05_reality_check/imagenet_analysis.py
```

### Step 6: Regenerate all six figures

```bash
python scripts/06_figures/make_figures.py
```

## Use of AI tools

I used AI assistants to help implement and review the experimental code, clarify methods in the reference papers, prepare figures, and draft code comments and parts of the report. I designed the experimental comparisons and interpreted the results.

During development, I checked the implementation by reproducing a published baseline on data released by its authors, comparing optimized routines with their reference implementations, and checking computational cost estimates with a separate profiling tool. I also used a second AI assistant to flag potential issues during code review. I investigated those issues, corrected the ones I confirmed, and reran the affected analyses before drawing conclusions.

## Third-party code and references

Code copied directly from external repositories stays unmodified and is marked in place:

- **Fast yet Safe** (`metodj/RC-EENN`; Jazbec et al., NeurIPS 2024).
- **CIFAR ResNet-20 backbone** (`akamaster/pytorch_resnet_cifar10`, Yerlan Idelbayev; matching layer names in Pomponi et al., 2022, `jaryP/ConfidenceBranchNetwok`):

### Literature methods implemented in this project

- Pooled SDN exit heads and training regimes (`joint`, `disjoint`, `mixed`): Kubaty et al. (2025, `kamadforge/early-exit-benchmark`).
- Self-distillation (`joint_sd`): Zhang et al. (2019); Phuong & Lampert (2019).
- Online threshold controller with random audits: Kiyani et al. (2026); Gibbs et al. (2026).
- Per-class vector scaling logit maps: Guo et al. (2017).
