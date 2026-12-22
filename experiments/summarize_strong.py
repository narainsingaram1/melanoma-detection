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

from src.metrics import RANK_KEYS, adjusted_metrics, bootstrap_ci, compute_metrics, tune_tau  # noqa: E402

KEYS = [('accuracy', 'Accuracy'), ('balanced_accuracy', 'Balanced acc'), ('macro_f1', 'Macro F1'),
        ('macro_auroc', 'Macro AUROC'), ('mel_auroc', 'Mel AUROC'), ('mel_recall', 'Mel recall'),
        ('mel_sens_at_90spec', 'Mel sens @90% spec')]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    out_dir = os.path.join(ROOT, 'results', 'strong')
    rows = []   # (name, metrics-fn inputs)
    for v in ('plain', 'weighted_loss', 'dcgan'):
        d = np.load(os.path.join(ROOT, 'results', 'ablation', v, 'seed0', 'test_predictions.npz'), allow_pickle=True)
        rows.append((f'v2 `{v}` (EfficientNet-B0 @224)', np.log(np.clip(d['probs'], 1e-12, 1)), None, 0.0,
                     d['y_true'], d['lesion_id'], d['image_id']))

    runs = sorted(glob.glob(os.path.join(out_dir, '*', 'predictions.npz')))
    val_nat, test_nat = [], []
    for path in runs:
        d = np.load(path, allow_pickle=True)
        name = os.path.basename(os.path.dirname(path))
        lp = d['log_prior']
        tau = float(d['tau'])
        rows.append((f'v3 `{name}` no TTA', d['test_logits_no_tta'] + lp, lp, tau, d['test_y'], d['test_lesion_id'],
                     d['test_image_id']))
        rows.append((f'v3 `{name}` + TTA', d['test_logits'] + lp, lp, tau, d['test_y'], d['test_lesion_id'],
                     d['test_image_id']))
        val_nat.append(np.log(softmax(d['val_logits'] + lp)))
        test_nat.append(np.log(softmax(d['test_logits'] + lp)))
        ref = d
    if len(runs) > 1:
        v, t = np.mean(val_nat, 0), np.mean(test_nat, 0)
        tau = tune_tau(ref['val_y'], v, ref['log_prior'])
        rows.append((f'**v3 ensemble ({len(runs)} models) + TTA**', t, ref['log_prior'], tau, ref['test_y'],
                     ref['test_lesion_id'], ref['test_image_id']))

    order = rows[0][6]
    res = []
    for name, nat, lp, tau, y, les, ids in rows:
        assert (ids == order).all(), f'{name}: test image order differs'
        if lp is None:          # v2 rows: probabilities used as they are (plain argmax)
            m = compute_metrics(y, softmax(nat))
            ci = bootstrap_ci(y, softmax(nat), groups=les, n_boot=1000, seed=0)
        else:
            m = adjusted_metrics(y, nat, lp, tau)
            ci = bootstrap_ci(y, softmax(nat - tau * lp), groups=les, n_boot=1000, seed=0)
            ci.update({k: v for k, v in bootstrap_ci(y, softmax(nat), groups=les, n_boot=1000, seed=0).items()
                       if k in RANK_KEYS})
        res.append({'name': name, 'tau': tau, **{k: m[k] for k, _ in KEYS}, 'ci95': ci,
                    'per_class_recall': {c: v['recall'] for c, v in m['per_class'].items()}})

    md = ['# v3: strong recipe vs v2 ablation (same lesion-level test split)', '',
          'v3 rows: AUROC-type metrics use natural-prior probabilities; argmax metrics subtract tau * log(prior) '
          'with tau tuned on validation balanced accuracy (shown per row). TTA = mean log-probability over the 8 '
          'flips/rotations. Ensemble = mean of the members\' TTA natural log-probabilities, tau re-tuned on validation.',
          '', '| Model | τ | ' + ' | '.join(h for _, h in KEYS) + ' |', '|---' * (len(KEYS) + 2) + '|']
    for r in res:
        md.append(f"| {r['name']} | {r['tau']:.1f} | " + ' | '.join(f"{r[k]:.3f}" for k, _ in KEYS) + ' |')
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
