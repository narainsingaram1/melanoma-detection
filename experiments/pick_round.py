"""
Rank finished cloud runs on VALIDATION data only (HAM10000 + Barcelona). Test arrays are never read,
so running this does not spend the test sets. Same score as training-time selection, with 8-view TTA:
mean over both hospitals of (balanced accuracy at tuned tau + macro AUROC).

  python -m experiments.pick_round
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

from experiments.backbones import TIMM
from src.metrics import adjusted_metrics, tune_tau

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ('balanced_accuracy', 'macro_auroc', 'mel_auroc', 'mel_sens_at_90spec')


def soft(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def load_val(path):
    with np.load(path) as z:
        return {k: z[k] for k in ('ham_val_raw', 'ham_val_y', 'bcn_val_raw', 'bcn_val_y', 'lp_ham', 'lp_bcn')}


def val_score(ps):
    """One or more runs (more = averaged log-probabilities) -> score and per-site metrics."""
    o = {}
    for s in ('ham', 'bcn'):
        lp, y = ps[0][f'lp_{s}'], ps[0][f'{s}_val_y']
        nat = np.mean([np.log(soft(p[f'{s}_val_raw'] + lp)) for p in ps], 0)
        m = adjusted_metrics(y, nat, lp, tune_tau(y, nat, lp))
        o[s] = {k: float(m[k]) for k in KEYS}
    return float(np.mean([o[s]['balanced_accuracy'] + o[s]['macro_auroc'] for s in o])), o


def main():
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(ROOT, 'results/cloud*/*hambcn*/metrics.json'))):
        with open(f) as h:
            m = json.load(h)
        groups[m['name'].rsplit('_s', 1)[0]].append((m, load_val(f.replace('metrics.json', 'predictions.npz'))))
    out = {}
    for g, rs in groups.items():
        one = [val_score([p]) for _, p in rs]
        arch = rs[0][0]['config']['arch']
        out[g] = {'seeds': len(rs), 'deployable': TIMM.get(arch, (0, 0, True))[2], 'score': float(np.mean([s for s, _ in one])),
                  'score_by_seed': [s for s, _ in one], 'best_epochs': [m['best_epoch'] for m, _ in rs],
                  'ensemble_score': val_score([p for _, p in rs])[0] if len(rs) > 1 else None,
                  **{s: {k: float(np.mean([o[s][k] for _, o in one])) for k in KEYS} for s in ('ham', 'bcn')}}
    rank = sorted(out, key=lambda g: -out[g]['score'])
    print('| Run | Seeds | Val score | Best epochs | HAM bal / AUROC / mel AUROC | BCN bal / AUROC / mel AUROC | Deployable |\n' + '|---' * 7 + '|')
    for g in rank:
        r = out[g]
        c = [' / '.join(f'{r[s][k]:.3f}' for k in KEYS[:3]) for s in ('ham', 'bcn')]
        print(f"| {g} | {r['seeds']} | {r['score']:.4f} | {r['best_epochs']} | {c[0]} | {c[1]} | {'yes' if r['deployable'] else 'no'} |")
    best = next(g for g in rank if out[g]['deployable'])
    print('\nChosen on validation:', best)
    with open(os.path.join(ROOT, 'results/cloud/validation_ranking.json'), 'w') as f:
        json.dump({'chosen': best, 'runs': {g: out[g] for g in rank}}, f, indent=1)


if __name__ == '__main__':
    main()
