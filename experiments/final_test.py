"""
Test-set comparison for the combination already chosen on validation (experiments/pick_round.py):
3 x DINOv2-B @280 + DINOv2-B @378 + 3 x ConvNeXt-B @384, against round 1's ensemble and the deployed model.
Paired lesion bootstrap; same definitions as experiments/compare_cloud.py.

  python -m experiments.final_test
"""
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments.compare_cloud import ROOT, stats, views

CHOSEN = ('dinov2_base_288_hambcn_r2_s*', 'dinov2_base_378_384_hambcn_r2_s*', 'convnext_base_22k_384_hambcn_r2_s*')
B, PARTS = 1000, 3


def load():
    get = lambda pats: [dict(np.load(f)) for p in pats for f in sorted(glob.glob(os.path.join(ROOT, f'results/cloud*/{p}/predictions.npz')))]  # noqa: E731
    R = {'new': get(CHOSEN), 'round1': get(('convnext_tiny_288_hambcn_s*',))}
    assert len(R['new']) == 7 and len(R['round1']) == 3
    return R, np.load(os.path.join(ROOT, 'results/conformal/deployed/probs.npz'), allow_pickle=True)


def job(a):
    site, part = a
    R, d = load()
    p0 = R['new'][0]
    for p in R['new'] + R['round1']:
        assert (p[f'{site}_image_id'] == p0[f'{site}_image_id']).all()
    if site == 'ham_test':
        assert (p0['ham_test_image_id'] == d['test_image_id'].astype(str)).all()
    V = {k: v for k, v in views(R, d, site).items() if k.endswith('_ens') or k == 'deployed'}
    y, les, full = p0[f'{site}_y'], p0[f'{site}_lesion_id'], site != 'external'
    _, inv = np.unique(les, return_inverse=True)
    G = np.split(np.argsort(inv, kind='stable'), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng([0, part])
    bs = []
    for _ in range(B // PARTS + 1):
        i = np.concatenate([G[g] for g in rng.integers(0, len(G), len(G))])
        bs.append({m: stats(L, y, i, full) for m, L in V.items()})
    return site, {m: stats(L, y, np.arange(len(y)), full) for m, L in V.items()}, bs


def main():
    sites, out = ('ham_test', 'bcn_test', 'external'), {}
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(job, [(s, k) for s in sites for k in range(PARTS)]))
    for s in sites:
        pt = next(r[1] for r in res if r[0] == s)
        bs = [b for r in res if r[0] == s for b in r[2]]
        ci = lambda a, b=None: {k: [round(pt[a][k] - (pt[b][k] if b else 0), 4), *np.percentile([x[a][k] - (x[b][k] if b else 0) for x in bs], [2.5, 97.5]).round(4).tolist()] for k in pt[a]}  # noqa: E731,B023
        out[s] = {'value': {m: ci(m) for m in pt}, 'diff': {f'new - {m}': ci('new_ens', m) for m in pt if m != 'new_ens'}}
        print('\n==', s)
        for kind in out[s].values():
            for m, v in kind.items():
                print(f'{m:18s}', ' | '.join(f'{k} {x[0]:.3f} [{x[1]:.3f},{x[2]:.3f}]' for k, x in v.items()))
    with open(os.path.join(ROOT, 'results/cloud_round3/final_test.json'), 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
