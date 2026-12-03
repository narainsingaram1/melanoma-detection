import numpy as np

from src.conformal import (alphas_for, class_thresholds, evaluate_sets, prediction_sets)
from src.utils import CLASSES

C = len(CLASSES)


def _fake(n, rng, sharp=2.0):
    y = rng.integers(0, C, n)
    logits = rng.normal(size=(n, C))
    logits[np.arange(n), y] += sharp
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True), y


def test_class_conditional_coverage_holds():
    rng = np.random.default_rng(0)
    alphas = alphas_for(0.10, 0.03)
    cov = []
    for _ in range(200):
        pc, yc = _fake(1400, rng)
        pt, yt = _fake(1400, rng)
        sets = prediction_sets(pt, class_thresholds(pc, yc, alphas))
        cov.append([sets[yt == c, c].mean() for c in range(C)])
    cov = np.mean(cov, 0)
    # averaged over calibration draws, coverage must be at least 1 - alpha_c (small MC slack)
    assert np.all(cov >= 1 - alphas - 0.005), cov


def test_too_few_calibration_points_means_always_include():
    p = np.full((3, C), 1.0 / C)
    y = np.array([0, 0, 0])
    q = class_thresholds(p, y, [0.01] * C)
    assert q[0] == 1.0 and np.all(q[1:] == 1.0)       # classes with no data are always included


def test_triage_flags_every_malignant_when_alpha_zero():
    rng = np.random.default_rng(1)
    pc, yc = _fake(2000, rng)
    pt, yt = _fake(2000, rng)
    q = class_thresholds(pc, yc, alphas_for(0.1, 0.0))
    r = evaluate_sets(prediction_sets(pt, q), yt, pt)
    assert r['malignant_sensitivity'] == 1.0 and r['missed_malignant'] == 0
