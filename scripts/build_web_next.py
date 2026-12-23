"""
Build the preview website in web_next/ around the distilled ConvNeXt-Nano. web/ (the live site) is not touched.

Needs build/kaggle/web_out/web (experiments/export_web_assets.py, run on Kaggle) and the model's best_ema.pth.
  python -m scripts.build_web_next
"""
import json
import os
import shutil
import tarfile

import markdown
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.covariance import LedoitWolf

from experiments.backbones import build
from experiments.conformal_report import ece, fit_temperature
from experiments.export_web_assets import MEAN, STD, prepare_image
from scripts.web_next_model import WebModel, store_float16
from src.conformal import MALIGNANT, alphas_for, class_thresholds, evaluate_sets, prediction_sets
from src.constants import CLASSES
from src.metrics import compute_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB, ASSETS = os.path.join(ROOT, 'web_next'), os.path.join(ROOT, 'build/kaggle/web_out/web')
RUN = 'nano_288_384_hambcn_kd_s0'
WEIGHTS = os.path.join(ROOT, 'build/kaggle/distil_out/results/cloud', RUN, 'best_ema.pth')
PCT, PCT_FAINT = 98, 1                         # OOD limits: percentiles of the validation lesions


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def mahalanobis(f, means, P):
    return np.stack([np.einsum('ij,jk,ik->i', f - m, P, f - m) for m in means], 1).min(1)


def normalise(f):
    s = f.std(1, keepdims=True)
    return (f - f.mean(1, keepdims=True)) / s, s[:, 0]


def tensor(rgb):
    x = (rgb.astype(np.float32) / 255 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def results_md(ood, r):
    with open(os.path.join(ROOT, 'results/cloud_distil/ood_fresh.json')) as f:          # experiments/ood_fresh.py
        fresh = json.load(f)
    with open(os.path.join(ROOT, 'results/cloud_distil/small_test.json')) as f:
        t = json.load(f)
    a, b = t['ham_test']['value']['small_1view'], t['ham_test']['value']['deployed']
    rows = [('Melanoma AUROC', 'mel_auroc'), ('Macro AUROC', 'macro_auroc'), ('Melanoma sensitivity at 90% specificity', 'mel_sens_at_90spec')]
    cell = lambda v: f'{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]'  # noqa: E731
    with open(os.path.join(ROOT, 'results/conformal/deployed/report.json')) as f:
        old = json.load(f)
    om, op = old['test_metrics_argmax'], old['primary']
    h, m = r['ham_test'], r['ham_test_metrics']
    out = ['## Current model\n\nConvNeXt-Nano (15M parameters) taught by three larger models, compared with this site\'s previous EfficientNet-B0 '
           'on the same 1,502 HAM10000 test images. Neither model trained on these lesions. Brackets: 95% lesion-level bootstrap intervals.\n\n'
           '| | Current model | Previous model |\n|---|---|---|\n'
           + '\n'.join(f'| {n} | {cell(a[k])} | {cell(b[k])} |' for n, k in rows)
           + f"\n| Accuracy of the top class | {m['accuracy']:.1%} | {om['accuracy']:.1%} |"
           + f"\n| Balanced accuracy of the top class | {m['balanced_accuracy']:.1%} | {om['balanced_accuracy']:.1%} |"
           + f"\n| Melanomas flagged by triage | {h['mel_sensitivity']:.1%} | {op['mel_sensitivity']:.1%} |"
           + f"\n| Benign lesions cleared by triage | {h['benign_cleared']:.1%} | {op['benign_cleared']:.1%} |"
           + f"\n| Calibration error of the probabilities | {r['ece']['ham_test']:.3f} | {old['test_ece']:.3f} |",
           '## Photos from other sources\n\nThe same settings, applied to images from elsewhere. Performance drops, which is why the triage text quotes these numbers too.\n\n'
           '| Test set | Images | Melanoma AUROC | Melanomas flagged | Benign cleared |\n|---|---|---|---|---|\n'
           + '\n'.join(f"| {n} | {r[k]['n']:,} | {t[k]['value']['small_1view']['mel_auroc'][0]:.3f} | {r[k]['mel_sensitivity']:.1%} | {r[k]['benign_cleared']:.1%} |"
                       for n, k in (('HAM10000 (Vienna, Queensland)', 'ham_test'), ('BCN20000 (Barcelona)', 'bcn_test'), ('Other ISIC 2019 images (never trained on)', 'external')))
           + '\n\nTraining the same small model without teachers scored lower on validation (1.681 vs 1.717; balanced accuracy plus macro AUROC, one run each).',
           '## Rejecting pictures that are not lesions\n\n' + '\n'.join(f"- {k.replace('_', ' ')}: {v:.1%} rejected" for k, v in ood.items())
           + '\n\nHAM10000 test lesions wrongly rejected, by type: ' + ', '.join(f'{c} {a} of {b}' for c, (a, b) in r['wrongly_rejected'].items())
           + '. Rare types are turned away more often. Triage figures above are computed before this check.'
           + '\n\nThe check was adjusted after a first version let the four generated patterns above through, so those rates are optimistic. '
             'On new kinds of pictures it had not been adjusted for:\n\n'
           + '\n'.join(f"- {k.replace('_', ' ')}: {v['rejected']:.1%} rejected" for k, v in fresh.items())]
    with open(os.path.join(ROOT, 'results/leakage_report.json')) as f:
        v1 = json.load(f)['v1_image_split']
    with open(os.path.join(ROOT, 'results/ablation/summary.md')) as f:
        ab = f.read().replace('# Ablation results (lesion-level split, test set)', '## Earlier experiment: imbalance strategies (EfficientNet-B0)', 1)
    out.append(ab.replace('\n## ', '\n### '))
    out.append(f"## Data leakage fixed\n\nThe first version's image-level split had {v1['test_images_whose_lesion_is_in_train']} of {v1['test_images']} test images "
               f"({v1['pct_test_images_leaked']}%) sharing a lesion with training. All numbers here use lesion-level splits with no overlap.")
    return '\n\n'.join(out)


def main():
    torch.set_num_threads(2)
    z = np.load(os.path.join(ASSETS, 'features.npz'))
    p = np.load(os.path.join(ROOT, 'results/cloud_distil', RUN, 'predictions.npz'))
    lp, sp, y, feat, raw = p['lp_ham'], z['split'], z['label_idx'], z['feat'].astype(np.float64), z['raw'].astype(np.float64)
    for k in ('ham_val', 'ham_test', 'bcn_val', 'bcn_test', 'external'):       # same images, same answers as the scored run
        m = sp == k
        assert (z['image_id'][m] == p[k + '_image_id']).all()
        d = np.abs(softmax(raw[m]) - softmax(p[k + '_raw_no_tta'])).max(1)
        print(f'{k}: vs scored run, largest probability difference {d.max():.4f}, median {np.median(d):.1e}')
        assert np.quantile(d, .99) < 0.02

    nat = {k: raw[sp == k] + lp for k in ('ham_val', 'ham_test', 'bcn_test', 'external')}
    T = fit_temperature(nat['ham_val'], y[sp == 'ham_val'])
    P = {k: softmax(v / T) for k, v in nat.items()}
    q = class_thresholds(P['ham_val'], y[sp == 'ham_val'], alphas_for(0.10, 0.05))
    r = {k: evaluate_sets(prediction_sets(P[k], q), y[sp == k], P[k]) for k in ('ham_test', 'bcn_test', 'external')}
    r['ece'] = {k: ece(P[k], y[sp == k]) for k in ('ham_test', 'bcn_test', 'external')}
    r['ham_test_metrics'] = {k: v for k, v in compute_metrics(y[sp == 'ham_test'], P['ham_test']).items() if k != 'per_class'}

    tr = np.isin(sp, ['ham_train', 'bcn_train']) & ~z['drop']
    unit, strength = normalise(feat)
    means = np.stack([unit[tr & (y == c)].mean(0) for c in range(7)])
    prec = LedoitWolf().fit(unit[tr] - means[y[tr]]).precision_
    dist, vals = mahalanobis(unit, means, prec), [sp == 'ham_val', sp == 'bcn_val']
    limit = float(max(np.percentile(dist[v], PCT) for v in vals))
    floor = float(min(np.percentile(strength[v], PCT_FAINT) for v in vals))
    thr = 1.0
    s = np.maximum(dist / limit, floor / strength)

    def score(f):
        u, st = normalise(f.astype(np.float64))
        return np.maximum(mahalanobis(u, means, prec) / limit, floor / st)
    o = np.load(os.path.join(ASSETS, 'ood.npz'))
    ood = {'HAM10000 test lesions (wrongly)': (s[sp == 'ham_test'] > thr).mean(), 'Barcelona test lesions (wrongly)': (s[sp == 'bcn_test'] > thr).mean(),
           'other ISIC lesions (wrongly)': (s[sp == 'external'] > thr).mean(),
           **{k[:-5]: (score(o[k]) > thr).mean() for k in o.files if k.endswith('_feat')}}
    ood = {k: float(v) for k, v in ood.items()}
    out = (s > thr) & (sp == 'ham_test')
    r['wrongly_rejected'] = {c: [int(out[y == i].sum()), int(((sp == 'ham_test') & (y == i)).sum())] for i, c in enumerate(CLASSES)}
    print('T', T, 'OOD limits', limit, floor, json.dumps(ood, indent=1))

    for d in ('model', 'data', 'test', 'samples', 'check'):
        shutil.rmtree(os.path.join(WEB, d), ignore_errors=True)
    for d in ('model', 'data', 'test', 'check'):
        os.makedirs(os.path.join(WEB, d))
    net = build('nano_288', pretrained=False)
    net.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    web = WebModel(net.net, lp, T, means, prec, limit, floor).eval()
    path = os.path.join(WEB, 'model/lesion.onnx')
    with torch.no_grad():
        torch.onnx.export(web, torch.zeros(1, 3, 384, 384), path, dynamo=False, input_names=['image'], output_names=['probs', 'ood', 'cam'], opset_version=17)
    store_float16(path)
    print('model', round(os.path.getsize(path) / 1e6, 1), 'MB')

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    with tarfile.open(os.path.join(ASSETS, 'pool.tar')) as t:
        t.extractall(os.path.join(WEB, 'test'), filter='data')
    # the finished file against the Kaggle run, on every 5th test image
    te = np.flatnonzero(sp == 'ham_test')
    e_p, e_o, same = [], [], []
    for n, i in enumerate(te):
        if n % 5:
            continue
        rgb = np.asarray(Image.open(os.path.join(WEB, 'test', z['image_id'][i] + '.webp')).convert('RGB'))
        pr, od, _ = sess.run(None, {'image': tensor(rgb)})
        e_p.append(np.abs(pr[0] - P['ham_test'][n]).max()); e_o.append(abs(od[0] - s[i]) / s[i]); same.append(pr[0].argmax() == P['ham_test'][n].argmax())
    print(f'ONNX vs GPU run on {len(e_p)} test images: max probability difference {max(e_p):.4f}, max relative OOD difference {max(e_o):.4f}, same top class {np.mean(same):.1%}')
    assert max(e_p) < 0.01 and max(e_o) < 0.01

    ref, src = {}, os.path.join(ROOT, 'assets/samples')
    shutil.copytree(src, os.path.join(WEB, 'samples'))
    with tarfile.open(os.path.join(ASSETS, 'originals.tar')) as t:
        t.extractall(os.path.join(WEB, 'check'), filter='data')                 # local browser check only, git-ignored
    for folder in ('samples', 'check'):
        for f in sorted(os.listdir(os.path.join(WEB, folder))):
            if not f.endswith('.jpg'):
                continue
            with Image.open(os.path.join(WEB, folder, f)) as im:
                pr, od, cam = sess.run(None, {'image': tensor(prepare_image(im))})
            k = int(pr[0].argmax())
            ref[(folder, f)] = {'probs': [round(float(v), 6) for v in pr[0]], 'ood': float(od[0]), 'pred': CLASSES[k], 'cam': np.round(cam[0, k], 5).flatten().tolist()}
    pick = lambda d: {f: {k: v for k, v in x.items() if d == 'check' or k != 'cam'} for (g, f), x in ref.items() if g == d}  # noqa: E731
    dump = lambda n, o: json.dump(o, open(os.path.join(WEB, n), 'w'), indent=1)  # noqa: E731
    dump('data/model.json', {'classes': CLASSES, 'model': 'ConvNeXt-Nano · distilled from 3 larger models', 'temperature': T, 'ood_threshold': thr,
                             'mean': MEAN, 'std': STD, 'reference': pick('samples')})
    dump('check/reference.json', pick('check'))
    keys = ('mel_sensitivity', 'malignant_sensitivity', 'benign_cleared', 'coverage')
    dump('data/conformal.json', {'classes': CLASSES, 'malignant': list(MALIGNANT), 'alpha': 0.10, 'alpha_malignant': 0.05, 'thresholds': q.tolist(),
                                 'test': {k: r['ham_test'][k] for k in keys},
                                 'elsewhere': {n: {k: r[f][k] for k in keys} for n, f in (('bcn', 'bcn_test'), ('external', 'external'))}})
    dump('data/test_pool.json', {'classes': CLASSES, 'images': [[str(z['image_id'][i]), int(y[i])] for i in te]})
    with open(os.path.join(WEB, 'data/results.html'), 'w') as f:
        f.write(markdown.markdown(results_md(ood, r), extensions=['tables']))
    shutil.copy(os.path.join(ROOT, 'web/data/inferno.json'), os.path.join(WEB, 'data/inferno.json'))
    json.dump({'temperature': T, 'ood_distance_limit': limit, 'ood_strength_floor': floor, 'ood_rejection': ood, 'triage': r, 'thresholds': q.tolist()},
              open(os.path.join(ROOT, 'results/cloud_distil/web_settings.json'), 'w'), indent=1)
    print('pool', round(sum(os.path.getsize(os.path.join(WEB, 'test', f)) for f in os.listdir(os.path.join(WEB, 'test'))) / 1e6), 'MB; web_next/ written')


if __name__ == '__main__':
    main()
