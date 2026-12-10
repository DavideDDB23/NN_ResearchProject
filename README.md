# Compute Savings of Early-Exit Networks Under Distribution Shift

Neural Networks project

This project asks how distribution shift changes the compute savings of risk-controlled early-exit networks, and whether label-free adaptation pays back its own compute cost.

We train 24 nine-exit ResNet-20 models on CIFAR-10 and CIFAR-100, control early-exit disagreement with exit 9 via Fast yet Safe (ε = 0.05, δ = 0.1), and test the CIFAR-C corruptions and CIFAR-10.1. At corruption severity 3, recalibrating the threshold offline retains only 59% of clean-data compute savings on CIFAR-10 and 53% on CIFAR-100. Most of this loss appears already at the clean threshold, where fewer inputs are confident enough to leave early; restoring the risk guarantee costs the rest for at most +0.7 accuracy points, because a weaker exit 9 makes a growing share of the certified disagreements harmless. Label-free adaptation pays back slowly: adapting the exit heads offline needs about 86,000 shifted inputs on CIFAR-10 and 1.6 million on CIFAR-100 to repay its compute, and online logit maps break even over 30,000 shifted inputs at severity 3 and gain only 1.2–1.7% of the MACs at severity 5. Over the same horizon, a static cost-aware exit rule fitted once on clean data matches or beats them without any adaptation cost; the maps pull ahead only over the last 10,000 inputs on CIFAR-10.

## Install the environment

Run all commands in this README from the repository root:

```bash
conda create -n eesavings python=3.11
conda activate eesavings
pip install -e .
```

This installs PyTorch, `scikit-learn >= 1.8` and the other dependencies listed in [pyproject.toml](pyproject.toml), together with the local `eesavings` package in editable mode.

## Repository layout

- `src/eesavings/`: the package. `fys.py` holds the Fast yet Safe functions the project uses, copied unmodified; `data.py` loads CIFAR and CIFAR-C; `models.py` and `train.py` define and train the multi-exit ResNet-20; `analysis.py` holds the shared constants, the consistency loss and the UCB-WSR threshold; `adaptation.py` adapts the exit heads offline; `online.py` simulates the online stream; `scores.py` is the cost-aware exit rule.
- `scripts/01_setup/`: training and export of logits and features.
- `scripts/02_offline/`: offline evaluation under shift, with the consistency risk decomposition and the adaptation payback (Figures 1 and 2), and CIFAR-10.1.
- `scripts/03_online/`: online stream with a step shift (Figure 3).
- `scripts/04_figures/`: the three figures in `docs/figures/`.
- `results/`: the small tables written by the scripts above. The summaries and the figures read only these tables.

## Verify the results quickly

`data/` and `outputs/` are not in the repository because the datasets and the exported logits and features take about 100 GB. The tables in `results/` are enough to print every number below and to redraw the three figures from a bare clone:

```bash
python scripts/02_offline/summarize_offline.py
python scripts/03_online/summarize_online.py
python scripts/04_figures/make_figures.py
```

The last command prints three `saved docs/figures/...` lines and rewrites [fig1_savings_by_method.png](docs/figures/fig1_savings_by_method.png), [fig2_consistency_decomposition.png](docs/figures/fig2_consistency_decomposition.png) and [fig3_online_step_shift.png](docs/figures/fig3_online_step_shift.png).

## Key results and how to interpret them

### Metrics

- **Compute savings:** fraction of multiply-accumulate operations (MACs) saved relative to the plain ResNet-20 backbone without intermediate exit heads. On clean data at ε = 0.05, δ = 0.1 (mean over 12 models per dataset) the networks save **52.6%** of plain ResNet-20 MACs on CIFAR-10 and **23.1%** on CIFAR-100.
- **Retained savings:** shifted-domain savings divided by clean-data savings. "Retains 59%" means 59% of the clean-data savings remain, not 59% of total MACs saved.
- **Consistency risk:** fraction of inputs where the chosen early exit disagrees with exit 9 (`E1 + E2 + E3`), certified with UCB-WSR.
- **Harmful share (`E1 / risk`):** fraction of the disagreements where the chosen exit is wrong and exit 9 is right.
- **Net compute savings (online):** MAC savings minus the compute of random audits (5% of the early exits, 25% during an adaptation phase) and of the adaptation fit.

### Methods

Each method has the same name in the code, the tables in `results/` and the figures:

- `clean` (reference): the clean-data threshold `lambda` on clean test data.
- `clean_threshold`: keep the clean-data threshold `lambda` under shift.
- `recalibrated_threshold`: recalibrate `lambda` offline on the shifted data with UCB-WSR.
- `head_adaptation`: distil the intermediate exit heads toward exit 9 on unlabeled shifted data, then recalibrate as `recalibrated_threshold`. It runs on 3 of the 5 splits; Figure 1 adds its paired gain to the `recalibrated_threshold` curve.
- `controller`: online threshold controller with 5% random audits to exit 9.
- `controller_cost_aware`: `controller` with a static cost-aware exit rule fitted once on clean validation data.
- `controller_maps_oracle`: `controller` plus a label-free adaptation phase started exactly at the shift (oracle start): it audits 25% of the early exits until it has collected 3,000 inputs with their exit-9 outputs, then fits per-class vector-scaling maps on their logits.

### Main findings

- **Offline savings drop under shift ([Figure 1](docs/figures/fig1_savings_by_method.png)):** keeping the clean threshold (`clean_threshold`) violates the 5% target: mean consistency risk reaches **0.086** at severity 3 and **0.127** at severity 5 on CIFAR-10 (**0.055** and **0.070** on CIFAR-100). Recalibrating (`recalibrated_threshold`) restores risk control but lowers savings at severity 3 to **31.1%** on CIFAR-10 (**59%** of clean savings, 95% CI `[52%, 67%]`) and **12.3%** on CIFAR-100 (**53%**, CI `[44%, 62%]`).
- **Why ([Figure 2](docs/figures/fig2_consistency_decomposition.png)):** most of the drop appears before recalibrating. At severity 3, fewer inputs clear the clean threshold at the early exits, so `clean_threshold` already lowers savings from **52.6%** to **38.6%** on CIFAR-10 and from **23.1%** to **13.4%** on CIFAR-100. Recalibrating then costs **0.076** of savings on CIFAR-10 and **0.011** on CIFAR-100, for only **+0.7** accuracy points on CIFAR-10 and none on CIFAR-100, because of what the certificate counts: as exit-9 accuracy drops, the harmful share `E1 / risk` shrinks from **62%** (clean) to **45%** (severity 3) and **32%** (severity 5) on CIFAR-10, and from **31%** to **20%** and **14%** on CIFAR-100. On CIFAR-10 `clean_threshold` exceeds ε in **79%** and **90%** of the cases at severity 3 and 5, but its net accuracy gap `E1 - E2` stays within ε in **97%** and **99%** of them (always on CIFAR-100).
- **Offline adaptation ([Figure 1](docs/figures/fig1_savings_by_method.png)):** across severities 3–5, `head_adaptation` recovers a median **11%–25%** of the `clean - recalibrated_threshold` savings drop; only CIFAR-10 `joint_sd` recovers ≥ 25% in ≥ 50% of cases, on 2 of 3 seeds. At severity 3, its adaptation compute (the L-BFGS fit plus the extra MACs of running the 4,000 adaptation images to exit 9 instead of stopping them at the recalibrated threshold) is paid back after about **86,000** shifted inputs on CIFAR-10 and **1.6 million** on CIFAR-100, with cost and gain averaged over the same 12 networks × 15 corruptions × 3 splits per dataset.
- **Online stream ([Figure 3](docs/figures/fig3_online_step_shift.png)):** over 30,000 shifted inputs at severity 3, `controller_maps_oracle` breaks even with `controller`: **+0.000** of plain ResNet-20 MACs on CIFAR-10 (95% CI `[-0.008, +0.009]`, positive in **48%** of cases) and **+0.002** on CIFAR-100 (`[-0.001, +0.006]`, **57%**). At severity 5 it gains **+0.017** (`[+0.002, +0.035]`) and **+0.012** (`[+0.005, +0.022]`), and over the last 10,000 inputs, after its fit, **+0.033 to +0.044** on CIFAR-10 and **+0.011 to +0.021** on CIFAR-100. Over 30,000 shifted inputs at severity 3, `controller_cost_aware` matches the maps on CIFAR-10 (**+0.007**, `[-0.003, +0.017]`) and beats them on CIFAR-100 (**+0.014**, `[+0.007, +0.019]`) with no adaptation cost, but its gain over `controller` is already there before the shift (**+0.006** and **+0.020**): it is a better exit score, not an adaptation to the shift. At severity 5 the two are within noise (**-0.009** and **+0.004**), and over the last 10,000 inputs on CIFAR-10 the fitted maps beat it (by **0.025** at severity 3 and **0.036** at severity 5).

### Scope and limits

- **Certificate check:** on clean test data, the empirical consistency risk on the 3,000 evaluation rows exceeds ε at the certified threshold in **11** of the 120 trials (24 networks × 5 random calibration/evaluation splits; **7** of 60 on CIFAR-10, **4** of 60 on CIFAR-100). δ = 0.1 bounds the probability that the population risk exceeds ε, so this count is a sanity check, not a test of δ.
- **Natural shift (CIFAR-10.1):** `clean_threshold` reaches **0.066** mean consistency risk; `recalibrated_threshold` retains **73%** of clean-data savings (**37.6%** vs **51.6%** on matched 1,000-image calibration folds); offline logit maps recover **0.000** savings, even when both the original and the mapped logits use the best threshold of each evaluation fold.
- **Online risk:** the online controllers track ε rather than certify it. Over the 30,000 shifted inputs their mean risk is **0.055–0.059** on CIFAR-10 and up to **0.054** on CIFAR-100, because they need time to raise `lambda` after the shift; over the last 10,000 inputs it is **0.049–0.051**.
- **Online evaluation:** the stream draws from an adaptation pool until input 25,000 and from a disjoint evaluation pool afterwards, so the maps of `controller_maps_oracle`, fitted before input 25,000, are evaluated out of sample over the last 10,000 inputs.
- **Coverage:** one architecture (ResNet-20) and synthetic corruptions, plus CIFAR-10.1 offline.
- **Compute measure:** savings are theoretical MACs relative to plain ResNet-20, not measured latency.
- **Horizon and supervision:** online results cover label-free consistency control against exit 9 up to 30,000 shifted inputs; longer shifts or labeled target feedback are outside this evaluation.

## Reproduce the full pipeline from scratch

Each compute script below keeps its per-network files under `outputs/` and writes its tables to `results/`.

### Download datasets first

`torchvision` downloads CIFAR-10 and CIFAR-100 into `data/cifar10/` and `data/cifar100/`. Download the rest manually:

1. **CIFAR-10-C and CIFAR-100-C:** [CIFAR-10-C.tar](https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1) into `data/CIFAR-10-C/` and [CIFAR-100-C.tar](https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1) into `data/CIFAR-100-C/`.
2. **CIFAR-10.1 v6:** [cifar10.1_v6_data.npy](https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_data.npy) and [cifar10.1_v6_labels.npy](https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_labels.npy) into `data/cifar10.1/`.

### Step 1: Train the 24 models, export logits

Training needs a GPU and took about 22 GPU hours in total. The script trains the 24 models one after another and skips those that already have a checkpoint, so an interrupted run resumes where it stopped. Retrained models are equivalent but not bit-identical to ours: GPU training is not deterministic, and our checkpoints predate the current data-loader setting, which changes the order of the training batches. The numbers can therefore differ slightly from the tables in `results/`.

```bash
python scripts/01_setup/train_multiexit.py
python scripts/01_setup/export_outputs.py
```

### Step 2: Offline evaluation and CIFAR-10.1

```bash
python scripts/02_offline/run_offline.py
python scripts/02_offline/cifar101.py
python scripts/02_offline/summarize_offline.py
```

### Step 3: Online stream

```bash
python scripts/03_online/run_online.py
python scripts/03_online/summarize_online.py
```

### Step 4: Figures

```bash
python scripts/04_figures/make_figures.py
```

## Use of AI tools

I used AI assistants to help implement and review the experimental code, clarify methods in the reference papers, prepare figures, and draft code comments and parts of the report. I designed the experimental comparisons and interpreted the results.

During development, I checked the implementation by reproducing a published baseline on data released by its authors, comparing optimized routines with their reference implementations, and checking computational cost estimates with a separate profiling tool. I also used a second AI assistant to flag potential issues during code review. I investigated those issues, corrected the ones I confirmed, and reran the affected analyses before drawing conclusions.

## Third-party code and references

Code copied directly from external repositories stays unmodified and is marked in place:

- **Fast yet Safe** (`metodj/RC-EENN`; Jazbec et al., NeurIPS 2024).
- **CIFAR ResNet-20 backbone** (`akamaster/pytorch_resnet_cifar10`, Yerlan Idelbayev; matching layer names in Pomponi et al., 2022, `jaryP/ConfidenceBranchNetwok`).

### Literature methods implemented in this project

- Pooled SDN exit heads and training regimes (`joint`, `disjoint`, `mixed`): Kubaty et al. (2025, `kamadforge/early-exit-benchmark`).
- Self-distillation (`joint_sd`): Zhang et al. (2019); Phuong & Lampert (2019).
- Online threshold controller with random audits: Kiyani et al. (2026); Gibbs et al. (2026).
- Per-class vector scaling logit maps: Guo et al. (2017).
