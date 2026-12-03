"""
Compare the strong-recipe runs (and their ensemble) with the v2 ablation models on the
same lesion-level test split. Writes results/strong/summary.{md,json}.

  python -m experiments.summarize_strong
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.metrics import bootstrap_ci, compute_metrics  # noqa: E402

KEYS = [('accuracy', 'Accuracy'), ('balanced_accuracy', 'Balanced acc'), ('macro_f1', 'Macro F1'),
        ('macro_auroc', 'Macro AUROC'), ('mel_auroc', 'Mel AUROC'), ('mel_recall', 'Mel recall'),
        ('mel_sens_at_90spec', 'Mel sens @90% spec')]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    out_dir = os.path.join(ROOT, 'results', 'strong')
    rows, ref = [], None
    for v in ('plain', 'weighted_loss', 'dcgan'):
        d = np.load(os.path.join(ROOT, 'results', 'ablation', v, 'seed0', 'test_predictions.npz'), allow_pickle=True)
        rows.append((f'v2 `{v}` (EfficientNet-B0 @224)', d['probs'], d['y_true'], d['lesion_id'], d['image_id']))

    runs = sorted(glob.glob(os.path.join(out_dir, '*', 'predictions.npz')))
    logps = []
    for path in runs:
        d = np.load(path, allow_pickle=True)
        name = os.path.basename(os.path.dirname(path))
        rows.append((f'v3 `{name}` no TTA', softmax(d['test_logits_no_tta']), d['test_y'], d['test_lesion_id'],
                     d['test_image_id']))
        rows.append((f'v3 `{name}` + TTA', softmax(d['test_logits']), d['test_y'], d['test_lesion_id'],
                     d['test_image_id']))
        logps.append(d['test_logits'])
        ref = d
    if len(logps) > 1:
        rows.append((f'**v3 ensemble ({len(logps)} models) + TTA**', softmax(np.mean(logps, 0)), ref['test_y'],
                     ref['test_lesion_id'], ref['test_image_id']))

    order = rows[0][4]
    res = []
    for name, p, y, les, ids in rows:
        assert (ids == order).all(), f'{name}: test image order differs'
        m = compute_metrics(y, p)
        ci = bootstrap_ci(y, p, groups=les, n_boot=1000, seed=0)
        res.append({'name': name, **{k: m[k] for k, _ in KEYS}, 'ci95': ci,
                    'per_class_recall': {c: v['recall'] for c, v in m['per_class'].items()}})

    md = ['# v3: strong recipe vs v2 ablation (same lesion-level test split)', '',
          'v3 rows predict with raw logit-adjusted logits (class-balanced decision rule). '
          'TTA = mean log-probability over the 8 flips/rotations. Ensemble = mean of the members\' TTA log-probabilities.',
          '', '| Model | ' + ' | '.join(h for _, h in KEYS) + ' |', '|---' * (len(KEYS) + 1) + '|']
    for r in res:
        md.append(f"| {r['name']} | " + ' | '.join(f"{r[k]:.3f}" for k, _ in KEYS) + ' |')
    md += ['', '## 95% CI (lesion-level bootstrap)', '', '| Model | Balanced acc | Macro AUROC | Mel sens @90% spec |',
           '|---|---|---|---|']
    for r in res:
        c = r['ci95']
        md.append(f"| {r['name']} | " + ' | '.join(
            f"{r[k]:.3f} [{c[k]['lo']:.3f}, {c[k]['hi']:.3f}]" for k in
            ('balanced_accuracy', 'macro_auroc', 'mel_sens_at_90spec')) + ' |')
    md += ['', '## Per-class recall', '', '| Model | ' + ' | '.join(res[0]['per_class_recall']) + ' |',
           '|---' * (len(res[0]['per_class_recall']) + 1) + '|']
    for r in res:
        md.append(f"| {r['name']} | " + ' | '.join(f'{v:.2f}' for v in r['per_class_recall'].values()) + ' |')
    with open(os.path.join(out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
