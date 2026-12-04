# Tests of the online simulator of phase C (outputs/fable_review/fase_c/sim.py) after the fixes of 4 December 2026
# (outputs/fable_review/fase_c_v3/SPEC.md): three disjoint pools of images, a stream that moves to the evaluation
# pool, the holdout of the restart decided by image, and the controller without an upper clip on lambda.
import importlib.util

import numpy as np

from conftest import ROOT
from eesavings.controller import long_run_bound


def _load_sim():
    spec = importlib.util.spec_from_file_location("sim", ROOT / "outputs" / "fable_review" / "fase_c" / "sim.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SIM = _load_sim()


def test_the_three_pools_are_disjoint_and_cover_the_test_set():
    cal, stream = SIM.pools_v3()
    adapt, ev = stream[:SIM.N_ADAPT], stream[SIM.N_ADAPT:]
    assert (len(cal), len(adapt), len(ev)) == (4000, 3000, 3000)
    assert len(set(cal) | set(adapt) | set(ev)) == 10000


def test_the_stream_moves_to_the_evaluation_pool():
    jump = SIM.Stream([("clean", 10000), ("q", 30000)], n_rep=4, seed=0)
    assert jump.t_switch == 25000
    assert (jump.idx[:, :25000] < SIM.N_ADAPT).all() and (jump.idx[:, 25000:] >= SIM.N_ADAPT).all()
    ret = SIM.Stream([("clean", 10000), ("q", 15000), ("clean", 15000)], n_rep=2, seed=0)
    mixed = SIM.Stream([("clean", 10000), ("a", 10000), ("b", 10000), ("c", 10000)], n_rep=2, seed=0)
    assert (ret.t_switch, mixed.t_switch) == (25000, 20000)


def test_the_restart_holdout_is_a_property_of_the_image():
    rows = np.arange(SIM.N_POOL)
    hold = SIM.is_holdout(rows, 4)
    assert abs(hold.mean() - 0.25) < 0.001
    # a row drawn many times is always on the same side
    again = np.random.default_rng(0).integers(SIM.N_POOL, size=20000)
    assert (SIM.is_holdout(again, 4) == hold[again]).all()


def test_the_controller_keeps_the_long_run_bound_without_the_clip():
    # every input is very confident at exit 1 (top softmax 0.99995) and disagrees with exit 9: with lambda clipped at
    # 1 the threshold cannot close the early exit and the risk stays far above the bound of docs/controller_bound.md
    n, c, T = SIM.N_POOL, 10, 40000
    logits = np.zeros((n, 9, c), np.float32)
    logits[:, 0, 0] = np.log(9 * 0.99995 / 0.00005)
    logits[:, 8, 1] = 5.0
    base = {"logits": {"clean": logits}, "labels": {"clean": np.zeros(n, int)}, "cal": {"clean": logits[:4000]}}
    stream = SIM.Stream([("clean", T)], n_rep=1, seed=0)
    fr = np.linspace(0.13, 1.0, 9)
    bound = long_run_bound(T, 0.05, 2e-4, 0.05, 0.1)
    free, _ = SIM.simulate(stream, base, fr, "cifar10", {"controller": True}, 0.5, 0.05, 2e-4, seed=1)
    clipped, _ = SIM.simulate(stream, base, fr, "cifar10", {"controller": True}, 0.5, 0.05, 2e-4, seed=1, lam_max=1.0)
    assert free["z"].mean() <= bound < clipped["z"].mean()


def _two_domains(n_classes=10):
    # exit 1 confident on class 0 on clean and on class 1 on the shifted domain; exit 9 always on class 0
    n = SIM.N_POOL
    clean = np.zeros((n, 9, n_classes), np.float32)
    clean[:, :, 0] = 4.0
    shifted = clean.copy()
    shifted[:, 0, 0], shifted[:, 0, 1] = 0.0, 4.0
    labels = np.zeros(n, int)
    return {"logits": {"clean": clean, "q": shifted}, "labels": {"clean": labels, "q": labels},
            "cal": {"clean": clean[:4000], "q": shifted[:4000]}}


def test_the_tv_trigger_starts_the_phase_only_after_the_shift():
    # added on 4 December 2026 with M7wgd: the phase starts when the moving average of the exit-1 probabilities moves
    # away from its clean mean, never on the clean part of the stream
    base = _two_domains()
    stream = SIM.Stream([("clean", 3000), ("q", 3000)], n_rep=3, seed=0)
    phase = {"trigger": "tv", "kappa": 0.3, "window": 100, "t_min": 0, "pi_a": 0.25, "n_target": 10 ** 9,
             "rows": "both", "restart": False}
    _, events = SIM.simulate(stream, base, np.linspace(0.13, 1.0, 9), "cifar10", {"controller": True, "phase": phase},
                             0.5, 0.05, 2e-4, seed=1)
    starts = [e["t"] for e in events if e["kind"] == "phase_start"]
    assert len(starts) == 3 and all(3000 <= t < 3200 for t in starts)


def test_static_scores_replace_the_max_softmax():
    # M1h, M2h, M4h: the exits follow the given scores, and the scores cannot be combined with maps
    base = _two_domains()
    stream = SIM.Stream([("clean", 2000)], n_rep=2, seed=0)
    fr = np.linspace(0.13, 1.0, 9)
    never = {"lam_segments": [0.5], "score_tables": {"clean": np.zeros((SIM.N_POOL, 8), np.float32)}}
    always = {"lam_segments": [0.5], "score_tables": {"clean": np.full((SIM.N_POOL, 8), 0.9, np.float32)}}
    out_never, _ = SIM.simulate(stream, base, fr, "cifar10", never, 0.5, 0.05, 2e-4, seed=1)
    out_always, _ = SIM.simulate(stream, base, fr, "cifar10", always, 0.5, 0.05, 2e-4, seed=1)
    assert (out_never["exit"] == 8).all() and (out_always["exit"] == 0).all()
    try:
        SIM.simulate(stream, base, fr, "cifar10", {**always, "maps_segments": [None]}, 0.5, 0.05, 2e-4, seed=1)
    except ValueError:
        pass
    else:
        raise AssertionError("score_tables with maps must be refused")
