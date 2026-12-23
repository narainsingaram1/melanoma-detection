"""
Compare cloud runs with the deployed model. Writes <dir>/summary.{md,json}.

Averages and spread are over training seeds. The winner is chosen on VALIDATION score only
(HAM validation, which both configurations share); test columns are for reporting.

  python -m experiments.summarize_cloud --dir results/cloud
"""
import argparse
import glob
import json
import os

import numpy as np

from src.constants import CLASSES
from src.metrics import adjusted_metrics, compute_metrics, tune_tau

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = [('accuracy', 'Accuracy'), ('balanced_accuracy', 'Balanced acc'), ('macro_auroc', 'Macro AUROC'), ('mel_auroc', 'Mel AUROC'),
     ('mel_recall', 'Mel recall'), ('mel_sens_at_90spec', 'Mel sens @90% spec')]


def soft(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def ham_val_score(P, lp):
    y, nat = P['ham_val_y'], np.mean([np.log(soft(p['ham_val_raw'] + lp)) for p in P['all']], 0)
    m = adjusted_metrics(y, nat, lp, tune_tau(y, nat, lp))
    return m['balanced_accuracy'] + m['macro_auroc']


def ensemble(ps, site):
    lp = ps[0][f'lp_{site}']
    v, t = (np.mean([np.log(soft(p[f'{site}_{s}_raw'] + lp)) for p in ps], 0) for s in ('val', 'test'))
    return adjusted_metrics(ps[0][f'{site}_test_y'], t, lp, tune_tau(ps[0][f'{site}_val_y'], v, lp))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default=os.path.join(ROOT, 'results', 'cloud'))
    a = p.parse_args()
    runs = {}
    for f in sorted(glob.glob(os.path.join(a.dir, '*', 'metrics.json'))):
        with open(f) as h:
            m = json.load(h)
        d = dict(np.load(os.path.join(os.path.dirname(f), 'predictions.npz')))
        runs.setdefault(m['config']['data'], []).append((m, d))
    assert runs, f'no finished runs in {a.dir}'
    dep = np.load(os.path.join(ROOT, 'results/conformal/deployed/probs.npz'), allow_pickle=True)
    for rs in runs.values():
        for _, d in rs:
            full = len(d['ham_test_y']) == len(dep['test_y'])
            assert not full or (d['ham_test_image_id'] == dep['test_image_id'].astype(str)).all(), 'different HAM test images'
    old = compute_metrics(dep['test_y'], soft(dep['test_logits'].astype(float)))
    names = {'ham': 'ConvNeXt, HAM10000 only', 'hambcn': 'ConvNeXt, HAM10000 + BCN20000'}
    val = {}
    out, md = {'deployed': {k: old[k] for k, _ in K}}, ['# Cloud training results', '',
        'Mean ± sample SD over training seeds. All rows use the same HAM10000 test images as the deployed model.', '',
        '## HAM10000 test', '', '| Model | Seeds | ' + ' | '.join(h for _, h in K) + ' |', '|---' * (len(K) + 2) + '|',
        '| Deployed EfficientNet-B0 | 1 | ' + ' | '.join(f'{old[k]:.3f}' for k, _ in K) + ' |']

    def cell(v):
        return f'{np.mean(v):.3f}' + (f' ± {np.std(v, ddof=1):.3f}' if len(v) > 1 else '')
    for site, title in (('ham', None), ('bcn', 'BCN20000 test (Barcelona)')):
        if title:
            md += ['', f'## {title}', '', '| Model | Seeds | ' + ' | '.join(h for _, h in K) + ' |', '|---' * (len(K) + 2) + '|']
        for c, rs in runs.items():
            t = [m['tta'][f'{site}_test'] for m, _ in rs]
            note = ' (never saw this hospital)' if site == 'bcn' and c == 'ham' else ''
            md.append(f'| {names[c]}{note} | {len(rs)} | ' + ' | '.join(cell([x[k] for x in t]) for k, _ in K) + ' |')
            out[f'{c}_{site}'] = {k: [x[k] for x in t] for k, _ in K}
            if len(rs) > 1:
                e = ensemble([d for _, d in rs], site)
                out[f'{c}_{site}_ensemble'] = {k: e[k] for k, _ in K}
                md.append(f'| {names[c]}, {len(rs)}-seed ensemble | | ' + ' | '.join(f'{e[k]:.3f}' for k, _ in K) + ' |')
    ek = [('mel_auroc', 'Mel AUROC'), ('mel_sens_at_90spec', 'Mel sens @90% spec'), ('sens_at_ham95_threshold', 'Mel caught at the HAM 95% threshold'),
          ('spec_at_ham95_threshold', 'Others cleared at that threshold')]
    md += ['', '## Outside test: 2,903 ISIC archive images no model trained on', '', '| Model | Seeds | ' + ' | '.join(h for _, h in ek) + ' |', '|---' * (len(ek) + 2) + '|']
    for c, rs in runs.items():
        t = [m['tta']['external_melanoma'] for m, _ in rs]
        out[f'{c}_external'] = {k: [x[k]['value'] for x in t] for k, _ in ek}
        md.append(f'| {names[c]} | {len(rs)} | ' + ' | '.join(cell([x[k]['value'] for x in t]) for k, _ in ek) + ' |')
        ps = [d for _, d in rs]
        val[c] = ham_val_score({'all': ps, 'ham_val_y': ps[0]['ham_val_y']}, ps[0]['lp_ham'])
    best = max(val, key=val.get)
    out['ham_validation_score'], out['selected_on_validation'] = val, best
    md += ['', '## HAM10000 test recall by class (mean)', '', '| Model | ' + ' | '.join(CLASSES) + ' |', '|---' * 8 + '|',
           '| Deployed | ' + ' | '.join(f"{old['per_class'][c]['recall']:.2f}" for c in CLASSES) + ' |']
    for c, rs in runs.items():
        md.append(f'| {names[c]} | ' + ' | '.join(f"{np.mean([m['tta']['ham_test']['per_class'][q]['recall'] for m, _ in rs]):.2f}" for q in CLASSES) + ' |')
    md += ['', '**Chosen on validation:** ' + names[best] + ' (' + ', '.join(f'{names[c]}: {v:.4f}' for c, v in val.items()) + ')']
    with open(os.path.join(a.dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    with open(os.path.join(a.dir, 'summary.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
