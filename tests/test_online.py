"""Tests for the online threshold controller, Freedman bound, and disjoint-pool simulator."""

import numpy as np
import pytest

from eesavings.controller import controller_step, long_run_bound
from eesavings import online


# ---------------- controller & Freedman bound ----------------

def _run_controller(T, eps, gamma, pi_min, rng, adversary):
    lam, lams, zs, weighted = 0.5, [], [], []
    for t in range(T):
        z = adversary(lam, t) if lam < 1 else 0
        pi = rng.uniform(pi_min, 0.5)
        audited = rng.random() < pi
        lams.append(lam)
        zs.append(z)
        weighted.append(audited * z / pi)
        lam = controller_step(lam, audited, z, pi, eps, gamma)
    return np.array(lams), np.array(zs), np.array(weighted)


def test_controller_deterministic_part_and_closed_form():
    eps, gamma, pi_min, T, delta = 0.05, 0.01, 0.05, 5000, 0.1
    for seed in range(10):
        lams, _, weighted = _run_controller(T, eps, gamma, pi_min, np.random.default_rng(seed), lambda lam, t: 1)
        assert lams.max() <= 1 + gamma / pi_min + 1e-12
        assert weighted.mean() <= eps + (1 + gamma / pi_min) / (gamma * T) + 1e-12

    det = (1 + gamma / pi_min) / (gamma * 1e5)
    mart = np.sqrt(2 * (1 - pi_min) * np.log(1 / delta) / (pi_min * 1e5)) + 2 * np.log(1 / delta) / (3 * 1e5)
    assert np.isclose(long_run_bound(1e5, eps, gamma, pi_min, delta), eps + det + mart)


def test_controller_freedman_bound_against_adaptive_adversary():
    eps, gamma, pi, T, delta = 0.05, 0.01, 0.05, 5000, 0.1
    bound = long_run_bound(T, eps, gamma, pi, delta)
    violations = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        lam, prev_audited, total = 0.5, True, 0
        for _ in range(T):
            z = int(not prev_audited) if lam < 1 else 0
            audited = rng.random() < pi
            total += z
            lam = controller_step(lam, audited, z, pi, eps, gamma)
            prev_audited = audited
        violations += total / T > bound
    assert violations / 100 <= delta

    # Broken condition 1 (adversary peeks at audit coin) must violate the bound
    rng = np.random.default_rng(0)
    lam, total = 0.5, 0
    for _ in range(T):
        audited = rng.random() < pi
        z = int(not audited) if lam < 1 else 0
        total += z
        lam = controller_step(lam, audited, z, pi, eps, gamma)
    assert total / T > bound


# ---------------- online simulator invariants ----------------

def _two_domains(n_classes=10):
    n = online.N_POOL
    clean = np.zeros((n, 9, n_classes), np.float32)
    clean[:, :, 0] = 4.0
    shifted = clean.copy()
    shifted[:, 0, 0], shifted[:, 0, 1] = 0.0, 4.0
    labels = np.zeros(n, int)
    return {"logits": {"clean": clean, "q": shifted}, "labels": {"clean": labels, "q": labels},
            "cal": {"clean": clean[:4000], "q": shifted[:4000]}}


def test_three_disjoint_pools_and_stream_switch():
    cal, stream = online.disjoint_pools()
    adapt, ev = stream[:online.N_ADAPT], stream[online.N_ADAPT:]
    assert (len(cal), len(adapt), len(ev)) == (4000, 3000, 3000)
    assert len(set(cal) | set(adapt) | set(ev)) == 10000

    a, b = online.half_pools()
    assert (len(a), len(b)) == (5000, 5000) and len(set(a) | set(b)) == 10000
    a_small, b_small = online.half_pools(n=2000)
    assert (len(a_small), len(b_small)) == (1000, 1000) and len(set(a_small) | set(b_small)) == 2000

    jump = online.Stream([("clean", 10000), ("q", 30000)], n_rep=4, seed=0)
    assert jump.t_switch == 25000
    assert (jump.idx[:, :25000] < online.N_ADAPT).all() and (jump.idx[:, 25000:] >= online.N_ADAPT).all()
    ret = online.Stream([("clean", 10000), ("q", 15000), ("clean", 15000)], n_rep=2, seed=0)
    mixed = online.Stream([("clean", 10000), ("a", 10000), ("b", 10000), ("c", 10000)], n_rep=2, seed=0)
    assert (ret.t_switch, mixed.t_switch) == (25000, 20000)


def test_restart_holdout_is_image_level():
    rows = np.arange(online.N_POOL)
    hold = online.is_holdout(rows, 4)
    assert abs(hold.mean() - 0.25) < 0.001
    draws = np.random.default_rng(0).integers(online.N_POOL, size=20000)
    assert (online.is_holdout(draws, 4) == hold[draws]).all()


def test_unclipped_controller_keeps_freedman_bound():
    # Exit 1 is 0.99995 confident and always disagrees with exit 9: lambda must climb > 1 to hold the bound
    n, c, T = online.N_POOL, 10, 40000
    logits = np.zeros((n, 9, c), np.float32)
    logits[:, 0, 0] = np.log(9 * 0.99995 / 0.00005)
    logits[:, 8, 1] = 5.0
    base = {"logits": {"clean": logits}, "labels": {"clean": np.zeros(n, int)}, "cal": {"clean": logits[:4000]}}
    stream = online.Stream([("clean", T)], n_rep=1, seed=0)
    fr = np.linspace(0.13, 1.0, 9)
    out, _ = online.simulate(stream, base, fr, "cifar10", {"controller": True}, 0.5, 0.05, 2e-4, seed=1)
    assert out["lam"].max() > 1.0
    assert out["z"].mean() <= long_run_bound(T, 0.05, 2e-4, 0.05, 0.1)


def test_tv_trigger_and_guard_fire_after_domain_change():
    base = _two_domains()
    fr = np.linspace(0.13, 1.0, 9)
    stream = online.Stream([("clean", 3000), ("q", 3000), ("clean", 3000)], n_rep=2, seed=0)
    phase = {"trigger": "tv", "kappa": 0.3, "window": 100, "t_min": 0, "pi_a": 0.25, "n_target": 200,
             "restart": True, "restart_holdout": 0.25, "restart_test": 2.0, "weighted": True}
    spec = {"controller": True, "phase": phase, "guard": {"kappa": 0.3, "window": 100}}
    _, events = online.simulate(stream, base, fr, "cifar10", spec, 0.5, 0.05, 2e-4, seed=1)
    starts = [e["t"] for e in events if e["kind"] == "phase_start"]
    fits = [e["t"] for e in events if e["kind"] == "fit"]
    guards = [e["t"] for e in events if e["kind"] == "guard_fire"]
    assert len(starts) == 2 and all(3000 <= t < 3200 for t in starts)
    assert len(fits) == 2 and all(3000 < t < 6000 for t in fits)
    assert len(guards) == 2 and all(6000 <= t < 6300 for t in guards)


def test_static_scores_replace_max_softmax_and_refuse_maps():
    base = _two_domains()
    stream = online.Stream([("clean", 1000)], n_rep=2, seed=0)
    fr = np.linspace(0.13, 1.0, 9)
    never = {"lam_segments": [0.5], "score_tables": {"clean": np.zeros((online.N_POOL, 8), np.float32)}}
    always = {"lam_segments": [0.5], "score_tables": {"clean": np.full((online.N_POOL, 8), 0.9, np.float32)}}
    out_never, _ = online.simulate(stream, base, fr, "cifar10", never, 0.5, 0.05, 2e-4, seed=1)
    out_always, _ = online.simulate(stream, base, fr, "cifar10", always, 0.5, 0.05, 2e-4, seed=1)
    assert (out_never["exit"] == 8).all() and (out_always["exit"] == 0).all()
    with pytest.raises(ValueError):
        online.simulate(stream, base, fr, "cifar10", {**always, "guard": {"kappa": 0.1, "window": 100}},
                        0.5, 0.05, 2e-4, seed=1)
