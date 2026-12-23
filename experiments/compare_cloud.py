"""
Paired lesion-bootstrap differences, same test images: each cloud configuration against the deployed
model (HAM10000) and with vs without BCN20000 (all test sets). Seeds are averaged WITHIN each
resample, so intervals cover test-set sampling; per-seed values show training variation.

  python -m experiments.compare_cloud
"""
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from src.metrics import sensitivity_at_specificity, tune_tau

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEL, B = 4, 1000


def soft(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def load():
    R = {}
    for c in ('ham', 'hambcn'):
        R[c] = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(ROOT, f'results/cloud/*_{c}_s*/predictions.npz')))]
    d = np.load(os.path.join(ROOT, 'results/conformal/deployed/probs.npz'), allow_pickle=True)
    return R, d


def views(R, d, site):
    """model -> list over seeds of (natural probabilities, decisions, threshold for 95% val melanoma sensitivity)"""
    out = {}
    lpn = 'bcn' if site == 'bcn_test' else 'ham'
    for c, ps in list(R.items()) + [(c + '_ens', ps) for c, ps in R.items()]:
        L = []
        lp = ps[0][f'lp_{lpn}']
        nat = lambda p, k: np.log(soft(p[f'{k}_raw'] + lp))  # noqa: E731
        groups = [ps] if c.endswith('_ens') else [[p] for p in ps]
        for g in groups:
            v, t = (np.mean([nat(p, k) for p in g], 0) for k in (f'{lpn}_val', site))
            tau = tune_tau(g[0][f'{lpn}_val_y'], v, lp)
            s = np.sort(soft(v)[g[0][f'{lpn}_val_y'] == MEL, MEL])
            L.append((soft(t), (t - tau * lp).argmax(1), s[int(.05 * (len(s) + 1)) - 1]))
        out[c] = L
    if site == 'ham_test':
        T = float(d['temperature'])
        pv, pt = soft(d['val_logits'].astype(float) / T), soft(d['test_logits'].astype(float) / T)
        s = np.sort(pv[d['val_y'] == MEL, MEL])
        out['deployed'] = [(pt, pt.argmax(1), s[int(.05 * (len(s) + 1)) - 1])]
    return out


def stats(L, y, i, full):
    r, yy = [], y[i]
    for P, dec, th in L:
        p, m = P[i], yy == MEL
        o = {'mel_auroc': roc_auc_score(m, p[:, MEL]), 'mel_sens_at_90spec': sensitivity_at_specificity(m.astype(int), p[:, MEL]),
             'mel_caught_at_val95': (p[m, MEL] >= th).mean(), 'others_cleared_at_val95': (p[~m, MEL] < th).mean()}
        if full:
            o['balanced_accuracy'] = balanced_accuracy_score(yy, dec[i])
            o['macro_auroc'] = np.mean([roc_auc_score(yy == c, p[:, c]) for c in range(7) if (yy == c).any()])   # rare classes can vanish in a resample
        r.append(o)
    return {k: float(np.mean([o[k] for o in r])) for k in r[0]}


def job(site):
    R, d = load()
    V, p0 = views(R, d, site), R['ham'][0]
    y, les, full = p0[f'{site}_y'], p0[f'{site}_lesion_id'], site != 'external'
    _, inv = np.unique(les, return_inverse=True)
    G = np.split(np.argsort(inv, kind='stable'), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(0)
    pt = {m: stats(L, y, np.arange(len(y)), full) for m, L in V.items()}
    bs = {m: [] for m in V}
    for _ in range(B):
        i = np.concatenate([G[g] for g in rng.integers(0, len(G), len(G))])
        for m, L in V.items():
            bs[m].append(stats(L, y, i, full))
    pairs = [('hambcn', 'ham'), ('hambcn_ens', 'ham_ens')] + ([(m, 'deployed') for m in ('ham', 'hambcn', 'ham_ens', 'hambcn_ens')] if 'deployed' in V else [])
    diff = {f'{a} - {b}': {k: [pt[a][k] - pt[b][k], *np.percentile([u[k] - w[k] for u, w in zip(bs[a], bs[b])], [2.5, 97.5])] for k in pt[a]} for a, b in pairs}
    return site, {'point': pt, 'diff': {q: {k: [round(float(x), 4) for x in v] for k, v in z.items()} for q, z in diff.items()}}


if __name__ == '__main__':
    with ProcessPoolExecutor(3) as ex:
        out = dict(ex.map(job, ('ham_test', 'bcn_test', 'external')))
    with open(os.path.join(ROOT, 'results/cloud/comparison.json'), 'w') as f:
        json.dump(out, f, indent=1)
    for s, o in out.items():
        print('\n==', s)
        for m, v in o['point'].items():
            print(f'{m:11s}', ' '.join(f'{k}={x:.3f}' for k, x in v.items()))
        for q, v in o['diff'].items():
            print(f'  {q:24s}', ' | '.join(f'{k} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]' for k, x in v.items()))
