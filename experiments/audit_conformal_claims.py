"""
Self-audit of the v3 conformal claims, from saved deployed-model logits only.

1. Like-for-like triage baselines: argmax-any-malignant, and a single threshold on
   p(mel)+p(bcc)+p(akiec) chosen on validation. (Melanoma recall of the argmax label is
   not comparable with "melanoma referred for any malignant reason".)
2. Re-split coverage with whole LESIONS assigned to a half (the published check split
   images, so photos of one lesion could sit in both halves).
3. Lesion-bootstrap CI for melanoma set coverage at the primary alphas.

  python -m experiments.audit_conformal_claims
"""
import json
import os

import numpy as np

from src.conformal import MALIGNANT, alphas_for, class_thresholds, prediction_sets
from src.utils import CLASSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEL = CLASSES.index('mel')
MAL = np.array([c in MALIGNANT for c in CLASSES])


def triage(flag, y):
    m = MAL[y]
    return {'mel_referred': float(flag[y == MEL].mean()), 'malignant_referred': float(flag[m].mean()),
            'benign_cleared': float((~flag[~m]).mean()), 'missed_mel': int((~flag & (y == MEL)).sum()),
            'missed_malignant': int((~flag & m).sum())}


def main():
    d = np.load(os.path.join(ROOT, 'results/conformal/deployed/probs.npz'), allow_pickle=True)

    def soft(z):
        z = z / float(d['temperature'])
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    pv, pt, yv, yt = soft(d['val_logits']), soft(d['test_logits']), d['val_y'], d['test_y']
    les_v, les_t = d['val_lesion_id'], d['test_lesion_id']
    al = alphas_for(0.10, 0.05)
    out = {'triage': {}}

    sets = prediction_sets(pt, class_thresholds(pv, yv, al))
    out['triage']['conformal_sets'] = triage((sets & MAL).any(1) | (sets.sum(1) == 0), yt)
    out['triage']['argmax_any_malignant'] = triage(MAL[pt.argmax(1)], yt)
    rv, rt = pv[:, MAL].sum(1), pt[:, MAL].sum(1)
    for name, pool in (('threshold_all_malignant_a0.05', MAL[yv]), ('threshold_melanoma_a0.05', yv == MEL)):
        s = np.sort(rv[pool])
        t = s[int(np.floor(0.05 * (len(s) + 1))) - 1]
        out['triage'][name] = triage(rt >= t, yt)
    # benign cleared by the single score at exactly the conformal rule's test melanoma sensitivity
    s = np.sort(rt[yt == MEL])
    t = s[out['triage']['conformal_sets']['missed_mel']]
    out['triage']['single_score_matched_on_test_mel (descriptive)'] = triage(rt >= t, yt)

    P, Y, L = np.concatenate([pv, pt]), np.concatenate([yv, yt]), np.concatenate([les_v, les_t])
    uniq, inv = np.unique(L, return_inverse=True)
    rng, cov, ref = np.random.default_rng(0), [], []
    for _ in range(2000):
        half = (rng.permutation(len(uniq)) < len(uniq) // 2)[inv]
        S = prediction_sets(P[~half], class_thresholds(P[half], Y[half], al))
        yy = Y[~half]
        cov.append([S[yy == c, c].mean() for c in range(7)])
        ref.append(triage((S & MAL).any(1) | (S.sum(1) == 0), yy)['mel_referred'])
    cov = np.array(cov)
    out['lesion_resplit'] = {'reps': 2000, 'mean': dict(zip(CLASSES, cov.mean(0).tolist())),
                             'p05_p95': {c: np.percentile(cov[:, i], [5, 95]).tolist() for i, c in enumerate(CLASSES)},
                             'mel_referred_mean': float(np.mean(ref)),
                             'mel_referred_p05_p95': np.percentile(ref, [5, 95]).tolist()}
    u, iv = np.unique(les_t[yt == MEL], return_inverse=True)
    hit = sets[yt == MEL, MEL]
    k, n = np.bincount(iv, hit), np.bincount(iv)
    pick = rng.integers(0, len(u), (5000, len(u)))
    out['test_mel_coverage'] = {'point': float(hit.mean()), 'n_images': int(len(hit)), 'n_lesions': int(len(u)),
                                'ci95': np.percentile(k[pick].sum(1) / n[pick].sum(1), [2.5, 97.5]).tolist()}
    out['n_lesions_per_class'] = {s: {c: int(len(np.unique(l[y == i]))) for i, c in enumerate(CLASSES)}
                                  for s, y, l in (('val', yv, les_v), ('test', yt, les_t))}
    with open(os.path.join(ROOT, 'results/audit/conformal_claims.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
