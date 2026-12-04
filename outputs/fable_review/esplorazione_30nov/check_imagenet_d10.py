# Check of 4 December 2026 (external review): does the base-rate reading of section 1.1 of RISULTATI_esplorazione_v2.md
# hold on the ImageNet tables of phase D (entry D.10: linear heads on a frozen ResNet50, ImageNet val, V2, R and four
# corruptions at severity 3)? Same split and thresholds as fase_d/imagenet/imagenet_offline.py (half to calibrate,
# half to evaluate, permutation with seed 0; M2 = UCB on the calibration half of the domain itself, M1 = on the clean
# one). On the evaluation half, at the threshold: realized consistency risk, share of it from harmful disagreements
# (E1: exit used wrong, exit 9 right), accuracy of exit 9 (the share E1 would have if a disagreement did not depend on
# whether exit 9 is right) and the ratio P(disagreement | exit 9 wrong) / P(disagreement | exit 9 right).
# Usage (from the repository root):
#   python outputs/fable_review/esplorazione_30nov/check_imagenet_d10.py > outputs/fable_review/esplorazione_30nov/check_imagenet_d10.log

import os
import sys

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, "outputs/fable_review/fase_d/imagenet")
from eesavings.analysis import LAMBDAS, ucb_index_fast  # noqa: E402
from imagenet_offline import EPS, DELTA, OUT, exits_of, losses  # noqa: E402


def split(name):
    d = np.load(os.path.join(OUT, "tables", f"{name}.npz"))
    perm = np.random.default_rng(0).permutation(len(d["labels"]))
    half = len(perm) // 2
    return {k: (d["scores"].astype(np.float32)[idx], d["preds"].astype(np.int64)[idx], d["labels"][idx])
            for k, idx in [("cal", perm[:half]), ("eval", perm[half:])]}


def decompose(scores, preds, labels, lam):
    e = exits_of(scores, lam)
    used = preds[np.arange(len(e)), e]
    right9 = preds[:, 8] == labels
    z = used != preds[:, 8]
    e1 = z & (used != labels) & right9
    return {"risk": z.mean(), "share_e1": e1.sum() / max(z.sum(), 1), "acc9": right9.mean(),
            "ratio": z[~right9].mean() / max(z[right9].mean(), 1e-12), "early": (e < 8).mean()}


def main():
    names = [n[:-4] for n in sorted(os.listdir(os.path.join(OUT, "tables")))]
    data = {n: split(n) for n in names}
    lam1 = float(LAMBDAS[ucb_index_fast(losses(*data["clean"]["cal"][:2]), EPS, DELTA)])
    print(f"{'domain':18s} {'thr':>4s} {'lambda':>7s} {'early':>6s} {'risk':>6s} {'share E1':>8s} {'acc 9':>6s} "
          f"{'P(dis|9 wrong)/P(dis|9 right)':>30s}")
    for n in ["clean"] + [n for n in names if n != "clean"]:
        lam2 = float(LAMBDAS[ucb_index_fast(losses(*data[n]["cal"][:2]), EPS, DELTA)])
        for tag, lam in [("M2", lam2), ("M1", lam1)]:
            r = decompose(*data[n]["eval"], lam)
            print(f"{n:18s} {tag:>4s} {lam:7.4f} {r['early']:6.3f} {r['risk']:6.3f} {r['share_e1']:8.3f} "
                  f"{r['acc9']:6.3f} {r['ratio']:30.2f}")


if __name__ == "__main__":
    main()
