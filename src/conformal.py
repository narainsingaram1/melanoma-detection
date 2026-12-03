"""
Class-conditional (Mondrian) split conformal prediction and the triage rule built on it.

Given calibrated probabilities p(x) and a held-out calibration set, each class c gets a
threshold q_c computed only from calibration images whose true label is c:

    s_c(x)  = 1 - p_c(x)                                   (nonconformity score)
    q_c     = the ceil((n_c + 1)(1 - alpha_c))-th smallest s_c over the n_c images of class c
    C(x)    = { c : s_c(x) <= q_c }                         (prediction set)

If calibration and test images of class c are exchangeable, then for a new image whose
true class is c,  P(c in C(X)) >= 1 - alpha_c  (Vovk 2012; Sadinle, Lei & Wasserman 2019).
The guarantee is *per class*, so alpha can be stricter for melanoma than for a benign mole;
a marginal guarantee would let the rare, dangerous classes be under-covered.

Triage: an image is "low risk" only if its set contains no malignant / pre-malignant
class. A malignant lesion of class c is wrongly cleared only if c is missing from its set,
which by the guarantee happens with probability <= alpha_c.
"""
from typing import Dict, Sequence

import numpy as np

from src.utils import CLASSES

MALIGNANT = ('mel', 'bcc', 'akiec')


def class_thresholds(probs: np.ndarray, y: np.ndarray, alphas: Sequence[float]) -> np.ndarray:
    """q_c per class. Returns 1.0 (always include) when n_c is too small for the requested alpha."""
    q = np.ones(probs.shape[1])
    for c, a in enumerate(alphas):
        s = np.sort(1.0 - probs[y == c, c])
        n = len(s)
        k = int(np.ceil((n + 1) * (1 - a)))
        if n and k <= n:
            q[c] = s[k - 1]
    return q


def prediction_sets(probs: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Boolean [N, C]: class c is in the set iff 1 - p_c <= q_c."""
    return (1.0 - probs) <= q[None, :] + 1e-12


def alphas_for(alpha: float, alpha_malignant: float) -> np.ndarray:
    return np.array([alpha_malignant if c in MALIGNANT else alpha for c in CLASSES])


def evaluate_sets(sets: np.ndarray, y: np.ndarray, probs: np.ndarray) -> Dict:
    """Coverage, set sizes and triage outcomes on a labelled test set."""
    n = len(y)
    size = sets.sum(1)
    covered = sets[np.arange(n), y]
    mal = np.array([c in MALIGNANT for c in CLASSES])
    is_mal = mal[y]
    flagged = (sets & mal[None, :]).any(1) | (size == 0)    # empty set = atypical image -> refer
    single = size == 1
    pred = probs.argmax(1)
    return {
        'n': int(n),
        'coverage': float(covered.mean()),
        'coverage_per_class': {c: float(covered[y == i].mean()) for i, c in enumerate(CLASSES) if (y == i).any()},
        'mean_set_size': float(size.mean()),
        'set_size_hist': {int(k): int((size == k).sum()) for k in range(sets.shape[1] + 1) if (size == k).any()},
        'singleton_rate': float(single.mean()),
        'singleton_accuracy': float((sets[single].argmax(1) == y[single]).mean()) if single.any() else float('nan'),
        'argmax_accuracy': float((pred == y).mean()),
        # triage
        'malignant_sensitivity': float(flagged[is_mal].mean()) if is_mal.any() else float('nan'),
        'mel_sensitivity': float(flagged[y == CLASSES.index('mel')].mean()),
        'benign_cleared': float((~flagged[~is_mal]).mean()) if (~is_mal).any() else float('nan'),
        'referral_rate': float(flagged.mean()),
        'missed_malignant': int((~flagged & is_mal).sum()),
        'missed_by_class': {c: int((~flagged & (y == i)).sum()) for i, c in enumerate(CLASSES) if c in MALIGNANT},
    }


def selective_curve(probs: np.ndarray, y: np.ndarray, n_points: int = 50) -> Dict:
    """Accuracy and balanced accuracy when the model answers only its most confident fraction."""
    from sklearn.metrics import balanced_accuracy_score
    conf = probs.max(1)
    order = np.argsort(-conf)
    pred = probs.argmax(1)
    out = {'coverage': [], 'accuracy': [], 'balanced_accuracy': []}
    for frac in np.linspace(0.05, 1.0, n_points):
        k = max(int(round(frac * len(y))), 1)
        idx = order[:k]
        out['coverage'].append(float(k / len(y)))
        out['accuracy'].append(float((pred[idx] == y[idx]).mean()))
        out['balanced_accuracy'].append(float(balanced_accuracy_score(y[idx], pred[idx])))
    return out
