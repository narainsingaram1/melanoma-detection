"""
Extra statistics for the write-up that no earlier script saved. Uses saved predictions only (one view per photo, as on the website) and changes no model, threshold or choice.

  A  distilled vs same model without teachers, on the three test sets: the website's run (_s0), each other run, and the mean of
     three training runs per version (_3s; ConvNeXt-Nano only). Runs are averaged inside each resample.
  B  triage rates with intervals: HAM10000 settings everywhere, then settings refitted on Barcelona validation photos
  C  displayed probabilities: accuracy, balanced accuracy, calibration, recall per class, confusion matrix

Intervals: 1,000 paired bootstrap resamples of whole lesions.

  python -m experiments.paper_stats      ->  results/paper_stats.json
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments.compare_cloud import ROOT, soft, stats, views
from experiments.conformal_report import ece, fit_temperature
from experiments.small_test import one_view
from src.conformal import MALIGNANT, alphas_for, class_thresholds, prediction_sets
from src.constants import CLASSES

B, PARTS, C = 1000, 4, len(CLASSES)
SITES = ('ham_test', 'bcn_test', 'external')
MAL = np.array([c in MALIGNANT for c in CLASSES])
MEL = CLASSES.index('mel')


def run(name):
    folder = 'cloud_distil' if name.endswith('_s0') else 'distil_seeds'      # later seeds stay out of the folder the model was chosen from
    return one_view(dict(np.load(os.path.join(ROOT, f'results/{folder}/{name}/predictions.npz'))))


def settings(p, val, lp):
    """prior + temperature + class thresholds + a single threshold on total malignant probability, from one validation set"""
    z, y = p[f'{val}_raw'] + lp, p[f'{val}_y']
    T = fit_temperature(z, y)
    P = soft(z / T)
    s = np.sort(P[MAL[y]][:, MAL].sum(1))
    return lp, T, class_thresholds(P, y, alphas_for(.10, .05)), s[int(.05 * (len(s) + 1)) - 1]


def triage(P, q):
    S = prediction_sets(P, q)
    return S, (S & MAL).any(1) | (S.sum(1) == 0)


def rates(flag, y, i):
    f, yy = flag[i], y[i]
    o = {'mel_flagged': f[yy == MEL].mean(), 'malignant_flagged': f[MAL[yy]].mean(), 'benign_cleared': (~f[~MAL[yy]]).mean(), 'referred': f.mean()}
    return {k: float(v) for k, v in o.items()}


def label_stats(P, y, i):
    pred, yy = P[i].argmax(1), y[i]
    rec = [float((pred[yy == c] == c).mean()) for c in range(C) if (yy == c).any()]
    return {'accuracy': float((pred == yy).mean()), 'balanced_accuracy': float(np.mean(rec)), 'ece': float(ece(P[i], yy))}


def job(a):
    site, part = a
    kd, y = run('nano_288_384_hambcn_kd_s0'), None
    y, full = kd[f'{site}_y'], site != 'external'
    d = np.load(os.path.join(ROOT, 'results/conformal/deployed/probs.npz'), allow_pickle=True)
    R = {k: [run(f'{k}_s0')] for k in ('effb0_288_384_hambcn_kd', 'effb0_288_384_hambcn_ctl')}
    for k in ('nano_288_384_hambcn_kd', 'nano_288_384_hambcn_ctl'):
        R[k + '_3s'] = [run(f'{k}_s{s}') for s in range(3)]
        for p in R[k + '_3s']:
            assert all((p[f'{site}_{c}'] == kd[f'{site}_{c}']).all() for c in ('image_id', 'y'))
    V = {k: v for k, v in views(R, d, site).items() if not k.endswith('_ens') and k != 'deployed'}
    for k in ('nano_288_384_hambcn_kd', 'nano_288_384_hambcn_ctl'):
        V.update({k + (f'_s{s}' if s else ''): [V[k + '_3s'][s]] for s in range(3)})
    probs, flags = {}, {}
    fits = {'ham_settings': settings(kd, 'ham_val', kd['lp_ham'])}
    if site == 'bcn_test':
        fits['bcn_settings'] = settings(kd, 'bcn_val', kd['lp_bcn'])
    for k, (lp, T, q, t) in fits.items():
        P = probs[k] = soft((kd[f'{site}_raw'] + lp) / T)
        flags[k] = triage(P, q)[1]
        flags[k + '|single_threshold'] = P[:, MAL].sum(1) >= t
        flags[k + '|top_label'] = MAL[P.argmax(1)]
    if site == 'ham_test':
        T = float(d['temperature'])
        pv, probs['previous'] = soft(d['val_logits'].astype(float) / T), soft(d['test_logits'].astype(float) / T)
        flags['previous'] = triage(probs['previous'], class_thresholds(pv, d['val_y'], alphas_for(.10, .05)))[1]
    _, inv = np.unique(kd[f'{site}_lesion_id'], return_inverse=True)
    G = np.split(np.argsort(inv, kind='stable'), np.cumsum(np.bincount(inv))[:-1])

    def everything(i):
        return {**{f'A|{m}|{k}': v for m, L in V.items() for k, v in stats(L, y, i, full).items()},
                **{f'B|{m}|{k}': v for m, f in flags.items() for k, v in rates(f, y, i).items()},
                **{f'C|{m}|{k}': v for m, P in probs.items() for k, v in label_stats(P, y, i).items()}}
    rng = np.random.default_rng([1, part])
    bs = [everything(np.concatenate([G[g] for g in rng.integers(0, len(G), len(G))])) for _ in range(B // PARTS)]
    extra = {}
    for m, P in probs.items():
        cm = np.zeros((C, C), int)
        np.add.at(cm, (y, P.argmax(1)), 1)
        extra[m] = {'confusion': cm.tolist()}
        if m in fits:
            S = prediction_sets(P, fits[m][2])
            extra[m].update(coverage_per_class={c: float(S[y == i, i].mean()) for i, c in enumerate(CLASSES) if (y == i).any()},
                            mean_set_size=float(S.sum(1).mean()), temperature=fits[m][1])
    return site, everything(np.arange(len(y))), bs, extra


def main():
    out = {}
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(job, [(s, k) for s in SITES for k in range(PARTS)]))
    pairs = [(f'A|nano_288_384_hambcn_kd{x}', f'A|nano_288_384_hambcn_ctl{x}') for x in ('', '_s1', '_s2', '_3s')] + [
             ('A|effb0_288_384_hambcn_kd', 'A|effb0_288_384_hambcn_ctl'),
             ('B|ham_settings', 'B|previous'), ('C|ham_settings', 'C|previous'), ('B|bcn_settings', 'B|ham_settings'), ('C|bcn_settings', 'C|ham_settings'),
             ('B|ham_settings', 'B|ham_settings|single_threshold')]
    for s in SITES:
        pt, extra = next((r[1], r[3]) for r in res if r[0] == s)
        bs = {k: np.array([b[k] for r in res if r[0] == s for b in r[2]]) for k in pt}
        iv = lambda v, x: [round(v, 4), *np.percentile(x, [2.5, 97.5]).round(4).tolist()]  # noqa: E731
        diff = {}
        for a, b in pairs:
            for k in pt:
                m, key = k.rsplit('|', 1)
                if m == a and f'{b}|{key}' in pt:
                    diff[f'{a} - {b}|{key}'] = iv(pt[k] - pt[f'{b}|{key}'], bs[k] - bs[f'{b}|{key}'])
        out[s] = {'value': {k: iv(pt[k], bs[k]) for k in pt}, 'diff': diff, 'extra': extra}
        print('\n==', s)
        for k, v in {**out[s]['value'], **diff}.items():
            print(f'{k:100s} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]')
    with open(os.path.join(ROOT, 'results/paper_stats.json'), 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
