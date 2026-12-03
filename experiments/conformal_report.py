"""
Conformal prediction sets + triage for a trained model (or an ensemble).

Calibration uses the validation split; everything is reported on the untouched test split.
Sources:
  deployed                    models/classifier.pth (+ its temperature), run on the 224px cache
  path/to/predictions.npz     one or more experiments/train_strong.py runs (averaged = ensemble)

  python -m experiments.conformal_report --source deployed --name deployed
  python -m experiments.conformal_report --source results/strong/*/predictions.npz --name ensemble

Writes results/conformal/<name>/{report.json, *.png, conformal_web.json}.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.conformal import (MALIGNANT, alphas_for, class_thresholds, evaluate_sets,  # noqa: E402
                           prediction_sets, selective_curve)
from src.metrics import compute_metrics  # noqa: E402
from src.utils import CLASSES  # noqa: E402

PRIMARY = (0.10, 0.05)                  # (alpha for benign classes, alpha for mel/bcc/akiec)
GRID = [(0.10, 0.10), (0.10, 0.05), (0.10, 0.03), (0.05, 0.02)]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits, y):
    nll = lambda t: -np.log(softmax(logits / t)[np.arange(len(y)), y] + 1e-12).mean()  # noqa: E731
    return float(minimize_scalar(nll, bounds=(0.3, 5.0), method='bounded').x)


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def deployed_probs():
    """Val/test probabilities of the served model, cached under results/conformal/deployed/."""
    out = os.path.join(ROOT, 'results', 'conformal', 'deployed', 'probs.npz')
    if os.path.exists(out):
        d = np.load(out, allow_pickle=True)
        return {k: d[k] for k in d.files}
    import torch
    from experiments.run_ablation import SPLIT_SEED, find_metadata
    from src.data_cache import build_image_cache, get_tensor_transforms
    from src.dataset import prepare_data
    from src.inference import TorchLesionClassifier
    torch.set_num_threads(4)
    clf = TorchLesionClassifier(os.path.join(ROOT, 'models'))
    meta = find_metadata(os.path.join(ROOT, 'data', 'ham10000'))
    cache, id_to_row = build_image_cache(meta, os.path.dirname(meta), os.path.join(ROOT, 'data', 'cache'))
    _, val_df, test_df = prepare_data(meta, seed=SPLIT_SEED)
    tf = get_tensor_transforms()[1]
    res = {}
    for split, df in (('val', val_df), ('test', test_df)):
        rows = [id_to_row[i] for i in df['image_id']]
        logits = []
        with torch.no_grad():
            for i in range(0, len(rows), 64):
                x = tf(torch.from_numpy(np.array(cache[rows[i:i + 64]])).permute(0, 3, 1, 2))
                logits.append(clf.model(x).numpy())
        res[f'{split}_logits'] = np.concatenate(logits)
        res[f'{split}_y'] = df['label_idx'].to_numpy()
        res[f'{split}_lesion_id'] = df['lesion_id'].to_numpy()
        res[f'{split}_image_id'] = df['image_id'].to_numpy()
    res['temperature'] = np.array(clf.post.temperature)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **res)
    return res


def load_source(sources):
    """Returns calibrated natural-prior probabilities for val and test (+ labels, lesion ids)."""
    if sources == ['deployed']:
        d = deployed_probs()
        t = float(d['temperature'])
        return {'val': softmax(d['val_logits'] / t), 'test': softmax(d['test_logits'] / t),
                'val_y': d['val_y'], 'test_y': d['test_y'], 'test_lesion_id': d['test_lesion_id'],
                'members': ['deployed (plain EfficientNet-B0 @224)'], 'temperatures': [t]}
    vals, tests, temps, members = [], [], [], []
    for path in sources:
        d = np.load(path, allow_pickle=True)
        # train_strong logits are logit-adjusted (balanced posterior); add log prior back
        lv, lt = d['val_logits'] + d['log_prior'], d['test_logits'] + d['log_prior']
        t = fit_temperature(lv, d['val_y'])
        vals.append(softmax(lv / t))
        tests.append(softmax(lt / t))
        temps.append(t)
        members.append(os.path.basename(os.path.dirname(path)))
        ref = d
    return {'val': np.mean(vals, 0), 'test': np.mean(tests, 0), 'val_y': ref['val_y'], 'test_y': ref['test_y'],
            'test_lesion_id': ref['test_lesion_id'], 'members': members, 'temperatures': temps}


def lesion_bootstrap(sets, y, probs, lesions, keys, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(lesions, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        r = evaluate_sets(sets[idx], y[idx], probs[idx])
        for k in keys:
            samples[k].append(r[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in samples.items()}


def resplit_check(pv, yv, pt, yt, alphas, n=500, seed=0):
    """Pool val+test, re-draw random cal/test halves, average coverage per class.
    Split conformal promises coverage >= 1 - alpha on average over such draws."""
    rng = np.random.default_rng(seed)
    P, Y = np.concatenate([pv, pt]), np.concatenate([yv, yt])
    cov = []
    for _ in range(n):
        perm = rng.permutation(len(Y))
        cal, te = perm[:len(Y) // 2], perm[len(Y) // 2:]
        s = prediction_sets(P[te], class_thresholds(P[cal], Y[cal], alphas))
        cov.append([s[Y[te] == c, c].mean() for c in range(len(CLASSES))])
    return {c: float(v) for c, v in zip(CLASSES, np.mean(cov, 0))}


def plots(out_dir, primary, alphas, tradeoff, sel, name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('default')

    fig, ax = plt.subplots(figsize=(7, 3.6))
    cov = [primary['coverage_per_class'][c] for c in CLASSES]
    ax.bar(CLASSES, cov, color=['#b23a48' if c in MALIGNANT else '#5b7a99' for c in CLASSES])
    for i, a in enumerate(alphas):
        ax.plot([i - 0.4, i + 0.4], [1 - a, 1 - a], color='black', lw=1.5)
    ax.set_ylim(0.6, 1.01)
    ax.set_ylabel('test coverage')
    ax.set_title(f'{name}: class-conditional coverage (bars) vs guaranteed floor (lines)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'coverage_per_class.png'), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.plot([t['benign_cleared'] for t in tradeoff], [t['mel_sensitivity'] for t in tradeoff],
            'o-', ms=3, label='melanoma')
    ax.plot([t['benign_cleared'] for t in tradeoff], [t['malignant_sensitivity'] for t in tradeoff],
            's-', ms=3, label='all malignant (mel+bcc+akiec)')
    ax.set_xlabel('benign lesions cleared as low-risk')
    ax.set_ylabel('sensitivity (referred)')
    ax.set_title(f'{name}: conformal triage trade-off')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'triage_tradeoff.png'), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.plot(sel['coverage'], sel['accuracy'], label='accuracy')
    ax.plot(sel['coverage'], sel['balanced_accuracy'], label='balanced accuracy')
    ax.set_xlabel('fraction of images the model answers (rest referred)')
    ax.set_ylabel('score on answered images')
    ax.set_title(f'{name}: selective prediction')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'selective_prediction.png'), dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', nargs='+', default=['deployed'])
    p.add_argument('--name', default='deployed')
    p.add_argument('--n-boot', type=int, default=1000)
    a = p.parse_args()
    out_dir = os.path.join(ROOT, 'results', 'conformal', a.name)
    os.makedirs(out_dir, exist_ok=True)

    d = load_source(a.source)
    pv, yv, pt, yt = d['val'], d['val_y'], d['test'], d['test_y']
    base = compute_metrics(yt, pt)

    grid = {}
    for alpha, alpha_mal in GRID:
        al = alphas_for(alpha, alpha_mal)
        q = class_thresholds(pv, yv, al)
        grid[f'{alpha}/{alpha_mal}'] = {'alpha': alpha, 'alpha_malignant': alpha_mal, 'thresholds': q.tolist(),
                                        **evaluate_sets(prediction_sets(pt, q), yt, pt)}

    al = alphas_for(*PRIMARY)
    q = class_thresholds(pv, yv, al)
    sets = prediction_sets(pt, q)
    primary = grid[f'{PRIMARY[0]}/{PRIMARY[1]}']
    ci = lesion_bootstrap(sets, yt, pt, d['test_lesion_id'],
                          ['mel_sensitivity', 'malignant_sensitivity', 'benign_cleared', 'coverage',
                           'singleton_rate', 'singleton_accuracy'], n_boot=a.n_boot)

    tradeoff = []
    for am in np.r_[np.linspace(0.005, 0.05, 10), np.linspace(0.06, 0.4, 18)]:
        qq = class_thresholds(pv, yv, alphas_for(0.10, am))
        r = evaluate_sets(prediction_sets(pt, qq), yt, pt)
        tradeoff.append({'alpha_malignant': float(am), **{k: r[k] for k in
                         ('mel_sensitivity', 'malignant_sensitivity', 'benign_cleared', 'mean_set_size')}})
    sel = selective_curve(pt, yt)

    report = {
        'members': d['members'], 'temperatures': d['temperatures'],
        'calibration_set': 'validation split (lesion-level, split seed 42)', 'n_cal': int(len(yv)),
        'test_metrics_argmax': {k: v for k, v in base.items() if k != 'per_class'},
        'test_ece': ece(pt, yt),
        'primary': {'alpha': PRIMARY[0], 'alpha_malignant': PRIMARY[1], 'thresholds': q.tolist(),
                    **primary, 'ci95_lesion_bootstrap': ci},
        'grid': grid,
        'resplit_mean_coverage': resplit_check(pv, yv, pt, yt, al),
        'triage_tradeoff': tradeoff,
        'selective': sel,
    }
    with open(os.path.join(out_dir, 'report.json'), 'w') as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out_dir, 'conformal_web.json'), 'w') as f:
        json.dump({'classes': CLASSES, 'malignant': list(MALIGNANT), 'alpha': PRIMARY[0],
                   'alpha_malignant': PRIMARY[1], 'thresholds': q.tolist(),
                   'test': {k: primary[k] for k in ('mel_sensitivity', 'malignant_sensitivity', 'benign_cleared',
                                                    'coverage', 'mean_set_size', 'singleton_rate',
                                                    'singleton_accuracy', 'coverage_per_class')}}, f, indent=1)
    plots(out_dir, primary, al, tradeoff, sel, a.name)

    print(f"[{a.name}] members={d['members']}")
    print(f"argmax: acc={base['accuracy']:.3f} bal_acc={base['balanced_accuracy']:.3f} "
          f"AUROC={base['macro_auroc']:.3f} ECE={report['test_ece']:.3f}")
    print('alpha/alpha_mal | coverage | per-class coverage | set size | singleton (acc) | mel sens | malig sens | benign cleared')
    for k, r in grid.items():
        pc = ' '.join(f"{c}:{v:.2f}" for c, v in r['coverage_per_class'].items())
        print(f"{k:>10} | {r['coverage']:.3f} | {pc} | {r['mean_set_size']:.2f} | "
              f"{r['singleton_rate']:.2f} ({r['singleton_accuracy']:.3f}) | {r['mel_sensitivity']:.3f} | "
              f"{r['malignant_sensitivity']:.3f} | {r['benign_cleared']:.3f}")
    print('primary CI:', json.dumps(ci))
    print('re-split mean coverage:', json.dumps({k: round(v, 3) for k, v in report['resplit_mean_coverage'].items()}))


if __name__ == '__main__':
    main()
