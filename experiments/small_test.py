"""
Test-set check of the small distilled model, chosen on validation (experiments/pick_round.py), against the
7-model combination and the deployed model. "_1view" = no test-time augmentation, as a browser would run it.
Same paired lesion bootstrap as experiments/final_test.py.

  python -m experiments.small_test
"""
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments.compare_cloud import ROOT, stats, views
from experiments.final_test import B, PARTS, load as load_big
from experiments.pick_round import load_val, val_score

SMALL = os.path.join(ROOT, 'results/cloud_distil/nano_288_384_hambcn_kd_s0/predictions.npz')


def one_view(p):
    return {**p, **{k[:-len('_no_tta')]: v for k, v in p.items() if k.endswith('_no_tta')}}


def load():
    R, d = load_big()
    p = dict(np.load(SMALL))
    return {'small': [p], 'small_1view': [one_view(p)], 'big7': R['new']}, d


def job(a):
    site, part = a
    R, d = load()
    p0 = R['small'][0]
    for p in R['big7']:
        assert (p[f'{site}_image_id'] == p0[f'{site}_image_id']).all()
    if site == 'ham_test':
        assert (p0['ham_test_image_id'] == d['test_image_id'].astype(str)).all()
    V = {k.replace('_ens', ''): v for k, v in views(R, d, site).items() if k.endswith('_ens') or k == 'deployed'}
    y, full = p0[f'{site}_y'], site != 'external'
    _, inv = np.unique(p0[f'{site}_lesion_id'], return_inverse=True)
    G = np.split(np.argsort(inv, kind='stable'), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng([0, part])
    bs = []
    for _ in range(B // PARTS + 1):
        i = np.concatenate([G[g] for g in rng.integers(0, len(G), len(G))])
        bs.append({m: stats(L, y, i, full) for m, L in V.items()})
    return site, {m: stats(L, y, np.arange(len(y)), full) for m, L in V.items()}, bs


def main():
    print('validation, 1 view per photo:')
    for f in sorted(glob.glob(os.path.join(ROOT, 'results/cloud_distil/*/predictions.npz'))):
        with np.load(f) as z:
            p = one_view({k: z[k] for k in z.files if '_test_' not in k and not k.startswith('external')})
        print(f"  {f.split('/')[-2]:32s} {val_score([p])[0]:.4f}  (8 views {val_score([load_val(f)])[0]:.4f})")
    sites, out = ('ham_test', 'bcn_test', 'external'), {}
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(job, [(s, k) for s in sites for k in range(PARTS)]))
    for s in sites:
        pt = next(r[1] for r in res if r[0] == s)
        bs = [b for r in res if r[0] == s for b in r[2]]
        ci = lambda a, b=None: {k: [round(pt[a][k] - (pt[b][k] if b else 0), 4), *np.percentile([x[a][k] - (x[b][k] if b else 0) for x in bs], [2.5, 97.5]).round(4).tolist()] for k in pt[a]}  # noqa: E731,B023
        pairs = [(a, b) for a in ('small', 'small_1view') for b in ('big7', 'deployed') if b in pt]
        out[s] = {'value': {m: ci(m) for m in pt}, 'diff': {f'{a} - {b}': ci(a, b) for a, b in pairs}}
        print('\n==', s)
        for kind in out[s].values():
            for m, v in kind.items():
                print(f'{m:23s}', ' | '.join(f'{k} {x[0]:.3f} [{x[1]:.3f},{x[2]:.3f}]' for k, x in v.items()))
    with open(os.path.join(ROOT, 'results/cloud_distil/small_test.json'), 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
