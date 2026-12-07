"""Core unit and upstream-equivalence tests for eesavings."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from eesavings import adaptation, analysis, data, fys, models, savings, scores, train

ROOT = Path(__file__).resolve().parent.parent
RC_EENN = ROOT / "third_party" / "RC-EENN"
POMPONI = ROOT / "third_party" / "ConfidenceBranchNetwok"
FYS_DATA = ROOT / "data" / "fys"

BACKBONE_CUM_MACS = [5160960, 9879552, 14598144, 18137088, 22855680, 27574272, 31113216, 35831808, 40550400]


def _synthetic_logits(n=400, n_exits=5, n_classes=10, seed=0):
    rng = np.random.default_rng(seed)
    targets = rng.integers(0, n_classes, size=n)
    logits = rng.normal(scale=0.8, size=(n, n_exits, n_classes))
    for l in range(n_exits):
        logits[np.arange(n), l, targets] += 0.6 + 0.5 * l
    return logits.astype(np.float32), targets


def _tiny_loaders(n=16, num_classes=10):
    g = torch.Generator().manual_seed(0)
    ds = TensorDataset(torch.randn(n, 3, 32, 32, generator=g), torch.randint(0, num_classes, (n,), generator=g))
    return DataLoader(ds, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0)), DataLoader(ds, batch_size=8)


def _split_state(model):
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    return ({k: v for k, v in sd.items() if not k.startswith("heads.")},
            {k: v for k, v in sd.items() if k.startswith("heads.")})


# ---------------- data ----------------

def test_train_val_split_and_readonly_mmap_tensor():
    tr, va = data.train_val_indices()
    assert len(tr) == 45000 and len(va) == 5000
    assert len(np.intersect1d(tr, va)) == 0 and len(np.union1d(tr, va)) == 50000
    tr2, va2 = data.train_val_indices()
    assert np.array_equal(tr, tr2) and np.array_equal(va, va2)

    raw = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    raw.setflags(write=False)
    x = data.to_tensor_batch(raw, "cifar10")
    assert x.shape == (4, 3, 32, 32) and x.dtype == torch.float32
    with pytest.raises(ValueError):
        data.cifar_arrays("cifar10", "train")


# ---------------- models & MACs ----------------

def test_model_shapes_causality_and_frozen_backbone():
    torch.manual_seed(0)
    model = models.MultiExitResNet20(100).eval()
    x = torch.randn(4, 3, 32, 32)
    logits, conf, feats = model(x, return_features=True)
    assert logits.shape == (4, 9, 100) and conf.shape == (4, 9)
    assert [f.shape[1] for f in feats] == models.FEATURE_DIMS and sum(models.FEATURE_DIMS) == 4352
    assert torch.all(conf[:, -1] == 1) and torch.all((conf >= 0) & (conf <= 1))

    # Changing block l leaves exits < l unchanged and changes exit l
    for l in [0, 4, 8]:
        m = models.MultiExitResNet20(10).eval()
        before = m(x)[0]
        with torch.no_grad():
            for p in m.blocks()[l].parameters():
                p.add_(1.0)
        after = m(x)[0]
        assert torch.allclose(before[:, :l], after[:, :l])
        assert not torch.allclose(before[:, l], after[:, l])

    model.freeze_backbone()
    model.train()
    assert not model.bn1.training and not model.layer2[0].bn1.training and not model.fc.training
    assert model.heads[0].training
    assert all(not p.requires_grad for p in model.backbone_parameters())
    assert all(p.requires_grad for p in model.head_parameters())


@pytest.mark.parametrize("dataset,num_classes", [("cifar10", 10), ("cifar100", 100)])
def test_exact_macs_match_constants(dataset, num_classes):
    model = models.MultiExitResNet20(num_classes).eval()
    block_macs, head_macs, fc_macs = models.exit_macs(model)
    assert np.cumsum(block_macs).tolist() == BACKBONE_CUM_MACS
    assert fc_macs == 64 * num_classes
    assert head_macs == [d * num_classes + d for d in models.FEATURE_DIMS]
    costs, full = models.exit_costs(model)
    assert costs == savings.RESNET20_EXIT_MACS[dataset].tolist()
    assert full == savings.RESNET20_FULL_MACS[dataset]


@pytest.mark.skipif(not POMPONI.exists(), reason="third_party/ConfidenceBranchNetwok not present")
def test_backbone_matches_pomponi():
    sys.path.insert(0, str(POMPONI))
    try:
        from models.resnet import resnet20
    finally:
        sys.path.remove(str(POMPONI))
    torch.manual_seed(0)
    ours = models.MultiExitResNet20(10).eval()
    theirs = resnet20().eval()
    backbone = {k: v for k, v in ours.state_dict().items() if not k.startswith(("heads", "fc"))}
    missing, unexpected = theirs.load_state_dict(backbone, strict=False)
    assert not missing and not unexpected
    outputs = []
    hooks = [b.register_forward_hook(lambda m, i, o: outputs.append(o)) for b in ours.blocks()]
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        ours(x)
        their_out = theirs(x)
    for h in hooks:
        h.remove()
    for l in range(8):
        assert torch.allclose(outputs[l], their_out[l + 1], atol=1e-5)
    assert torch.allclose(F.avg_pool2d(outputs[8], 8), their_out[9], atol=1e-5)


# ---------------- training regimes ----------------

def test_training_losses_freezing_and_budgets(tmp_path):
    logits, y = torch.randn(8, 9, 10), torch.randint(0, 10, (8,))
    assert torch.isclose(train.phase_loss("backbone", logits, y), F.cross_entropy(logits[:, -1], y))
    assert torch.isclose(train.phase_loss("all", logits, y), train.joint_loss(logits, y))
    assert torch.isclose(train.phase_loss("all_sd", logits, y), train.self_distillation_loss(logits, y))
    assert torch.isclose(train.phase_loss("heads", logits, y), train.joint_loss(logits, y, exits=range(8)))

    loaders = _tiny_loaders()
    torch.manual_seed(0)
    m = models.MultiExitResNet20(10)
    bb_before, heads_before = _split_state(m)
    train.train_phase(m, "heads", *loaders, 1, "cpu", seed=0)
    bb_after, heads_after = _split_state(m)
    assert all(torch.equal(v, bb_after[k]) for k, v in bb_before.items())
    assert any(not torch.equal(v, heads_after[k]) for k, v in heads_before.items() if "classifier" in k)

    for regime in train.REGIMES:
        train.train_regime(lambda: models.MultiExitResNet20(10), regime, *loaders, 2, "cpu",
                           str(tmp_path / regime), str(tmp_path / "backbone"), seed=0)
    rows = {r: len(pd.read_csv(tmp_path / r / "log.csv")) for r in train.REGIMES + ["backbone"]}
    assert rows == {"joint": 4, "joint_sd": 4, "disjoint": 2, "mixed": 2, "backbone": 2}


# ---------------- Fast yet Safe & analysis ----------------

def test_wsr_crc_and_fast_ucb_equivalence():
    assert fys.find_first_gap(np.array([])) == 0
    assert fys.find_first_gap(np.array([0, 1, 2, 5, 6])) == 2
    assert fys.find_first_gap(np.array([2, 3])) == 0

    logits, _ = _synthetic_logits(n=600, n_exits=9, n_classes=10, seed=1)
    conf = scores.max_softmax(logits)
    losses, exits = analysis.consistency_losses(logits, conf)
    cal = losses[:, :300]
    ucbs = np.array([fys.ucb_wsr(cal[k], delta=0.1) for k in range(len(cal))])
    for eps in [0.05, 0.1, 0.2]:
        ref_k = fys.find_first_gap((ucbs < eps).nonzero()[0])
        assert analysis.ucb_index_fast(cal, eps, 0.1) == ref_k
    assert analysis.ucb_index_fast(np.array([np.zeros(200), np.zeros(200), np.ones(200), np.zeros(200)]), 0.1, 0.1) == 1

    m = analysis.measure(losses, exits, 0, np.arange(300, 600), analysis.fractions_of("cifar10"))
    assert m["risk"] == 0.0 and abs(sum(m[f"pi_{l}"] for l in range(1, 10)) - 1.0) < 1e-12


@pytest.mark.skipif(not (RC_EENN.exists() and (FYS_DATA / "msdnet" / "imagenet.p").exists()),
                    reason="third_party/RC-EENN or data/fys/msdnet not present")
def test_fys_exact_equivalence_with_upstream():
    sys.path.insert(0, str(RC_EENN))
    try:
        from img_cls import utils as up_utils
        from rc import risk_control as up_rc
    finally:
        sys.path.remove(str(RC_EENN))
    lambdas = np.arange(0.0, 1.001, 0.01)[::-1]
    eps = np.arange(0.01, 0.51, 0.05)
    logits, targets = data.read_img_cls_data(str(FYS_DATA), "msdnet", "imagenet")
    ours_l, ours_e = fys.losses_and_exits(logits, targets, lambdas, "prediction-consistency")
    theirs_l, theirs_e = up_utils.img_cls_main("msdnet", "imagenet", str(FYS_DATA), lambdas, "prediction-consistency")
    assert np.array_equal(ours_l, theirs_l) and np.array_equal(ours_e, theirs_e)
    kw = dict(eps_grid=eps, rcp_types=["ucb-wsr", "crc"], loss_bound=1, n_trials=3, n_cal=100, delta=0.1, seed=7)
    ours_rc = fys.rc_main_fast(ours_l, ours_e.mean(axis=1), **kw)
    theirs_rc = up_rc.rc_main(ours_l, ours_e.mean(axis=1), **kw)
    for a, b in zip(ours_rc[:3], theirs_rc):
        for k in a:
            assert np.allclose(np.array(a[k]), np.array(b[k]))


# ---------------- adaptation, scores, hierarchical bootstrap ----------------

def test_adaptation_and_cost_aware_scores():
    rng = np.random.default_rng(0)
    n, c = 80, 5
    feats = rng.normal(size=(n, sum(models.FEATURE_DIMS))).astype(np.float32)
    w0 = [rng.normal(scale=0.01, size=(c, d)).astype(np.float32) for d in models.FEATURE_DIMS]
    b0 = [np.zeros(c, dtype=np.float32) for _ in models.FEATURE_DIMS]
    exit9 = (feats[:, :c] * 3.0).astype(np.float32)
    nw, nb, chosen = adaptation.adapt_heads(feats[:60], exit9[:60], feats[60:], exit9[60:], w0, b0, l2_grid=[1e-2, 1.0])
    assert len(nw) == 8 and len(chosen) == 8
    out = adaptation.head_logits(feats, nw, nb)
    assert out.shape == (n, 8, c)
    w, b, count = adaptation.fit_head_counted(
        torch.as_tensor(adaptation.split_by_exit(feats[:60])[0]),
        F.softmax(torch.as_tensor(exit9[:60]), dim=1), w0[0], b0[0], 1e-2,
    )
    assert w.shape == w0[0].shape and b.shape == b0[0].shape
    assert 1 <= count <= 1.25 * adaptation.MAX_ITER

    val_logits, _ = _synthetic_logits(n=400, n_exits=9, n_classes=10, seed=2)
    fr = analysis.fractions_of("cifar10")
    m4h_models = scores.fit_cost_aware(val_logits)
    sc = scores.cost_aware_scores(m4h_models, val_logits[:50], fr)
    assert sc.shape == (50, 8) and sc.dtype == np.float32 and sc.min() >= 0.0 and sc.max() <= 1.0


def test_hierarchical_bootstrap_vectorized():
    spec = importlib.util.spec_from_file_location("summarize_offline", ROOT / "scripts/02_offline/summarize_offline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(0)
    assert np.allclose(mod.hierarchical_bootstrap(np.full((4, 3, 15, 5), 0.3), np.full((4, 3, 5), 0.6), rng, 200),
                       [0.5, 0.5])
    # Crossed corruptions shared across networks: interval width matches single-factor corruption bootstrap
    effects = rng.uniform(0.1, 0.9, size=15)
    shared = np.broadcast_to(effects[None, None, :, None], (4, 3, 15, 5)).copy()
    lo, hi = mod.hierarchical_bootstrap(shared, np.ones((4, 3, 5)), np.random.default_rng(0), 5000)
    ref = np.percentile([effects[rng.integers(0, 15, size=15)].mean() for _ in range(5000)], [2.5, 97.5])
    assert 0.85 < (hi - lo) / (ref[1] - ref[0]) < 1.15
