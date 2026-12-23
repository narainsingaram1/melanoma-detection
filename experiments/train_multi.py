"""
Cloud-GPU training on HAM10000 alone (`ham`) or HAM10000 + BCN20000 (`hambcn`).

Same recipe as experiments/train_strong.py, plus:
  * logit adjustment with the prior of EACH IMAGE'S OWN SITE. BCN has far more melanoma than HAM;
    one pooled prior would reward recognising the hospital instead of the lesion. Raw logits still
    target the class-balanced posterior, and a site's natural probabilities are softmax(raw + log prior_site).
    Mixed images use lam * loss(label a, site a) + (1 - lam) * loss(label b, site b).
  * mixed precision on CUDA; full state saved every epoch and resumed automatically.
  * selection on validation only: mean over the training sites of (balanced accuracy at tuned tau
    + macro AUROC). Test sets are scored once, at the end.

  python -m experiments.train_multi prepare --root /kaggle/input --work /tmp/work
  python -m experiments.train_multi train --data hambcn --seed 0 --work /tmp/work --out results/cloud
"""
import argparse
import contextlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from experiments import backbones
from experiments.train_strong import EMA, augment, build_model, mix_inputs, predict_logits, softmax_np
from src.constants import CLASSES
from src.metrics import (RANK_KEYS, adjusted_metrics, bootstrap_ci, sensitivity_at_specificity, tune_tau)
from src.multi_site import build_splits, class_prior, crop_dark_border, nearest_similarity, thumbnails
from src.utils import get_device, set_seed

MEL, C = CLASSES.index('mel'), len(CLASSES)
DUP_SIM = 0.98      # on HAM test images: 0 of 1,502 different-lesion pairs exceed 0.97; altered copies score 0.97-1.00
EVAL = ('ham_val', 'ham_test', 'bcn_val', 'bcn_test', 'external')


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['prepare', 'train'])
    p.add_argument('--root', default='/kaggle/input')
    p.add_argument('--work', default='/tmp/work')
    p.add_argument('--out', default='results/cloud')
    p.add_argument('--data', choices=['ham', 'hambcn'], default='ham')
    p.add_argument('--arch', default='convnext_tiny')
    p.add_argument('--res', type=int, default=288)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--smoothing', type=float, default=0.1)
    p.add_argument('--mix-prob', type=float, default=0.5)
    p.add_argument('--ema', type=float, default=0.998)
    p.add_argument('--layer-decay', type=float, default=0.9, help='timm backbones only')
    p.add_argument('--drop-path', type=float, default=0.2, help='timm backbones only')
    p.add_argument('--clip', type=float, default=0.0, help='gradient-norm limit, 0 = off')
    p.add_argument('--accum', type=int, default=1, help='split each batch into this many pieces to save memory')
    p.add_argument('--teachers', default='', help='comma-separated run folders (metrics.json + best_ema.pth) to distil from')
    p.add_argument('--kd', type=float, default=0.8, help='weight of the teacher term when distilling')
    p.add_argument('--tag', default='', help='added to the run name')
    p.add_argument('--hide-test', action='store_true', help='save test predictions but do not score or print them')
    p.add_argument('--no-state', action='store_true', help='do not save resumable state (very large models)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n-boot', type=int, default=1000)
    p.add_argument('--limit', type=int, default=0, help='images per class and split, for smoke tests')
    p.add_argument('--stop-after', type=int, default=0, help='stop after this many epochs (tests resuming)')
    p.add_argument('--random-init', action='store_true', help='skip the ImageNet download (tests only)')
    p.add_argument('--device', default='', help='default: cuda, then mps, then cpu')
    return p.parse_args(argv)


# ------------------------------------------------------------------ data
def index_images(root):
    """image id -> path. Both datasets hold the HAM10000 images; always use the HAM10000 copy, which is
    what the deployed model was trained and scored on. Sorted, so the choice is reproducible."""
    found = []
    for d, _, files in os.walk(root, followlinks=True):
        found += [os.path.join(d, f) for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    out = {}
    for p in sorted(found, key=lambda p: ('ham10000' not in p.lower(), p)):
        out.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    return out


def prepare(a):
    os.makedirs(a.work, exist_ok=True)
    splits = build_splits(a.root)
    if a.limit:
        splits = {k: v.groupby('label_idx').head(a.limit).reset_index(drop=True) for k, v in splits.items()}
    man = pd.concat([v.assign(split=k) for k, v in splits.items()], ignore_index=True)
    paths = index_images(a.root)
    missing = [i for i in man.image_id if i not in paths]
    assert not missing, f'{len(missing)} images missing, e.g. {missing[:3]}'
    arr = np.lib.format.open_memmap(os.path.join(a.work, 'images.npy'), mode='w+', dtype=np.uint8,
                                    shape=(len(man), a.res, a.res, 3))
    t0 = time.time()

    cropped = np.zeros(len(man), bool)

    def load(i):      # as deployed (decode, RGB, PIL bilinear to a square), plus cropping of black circular frames
        with Image.open(paths[man.image_id[i]]) as im:
            im = im.convert('RGB')
            c = crop_dark_border(im)
            cropped[i] = c is not im
            arr[i] = np.asarray(c.resize((a.res, a.res), Image.BILINEAR))
    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        for n, _ in enumerate(ex.map(load, range(len(man))), 1):
            if n % 5000 == 0:
                print(f'cached {n}/{len(man)} ({time.time() - t0:.0f}s)', flush=True)
    arr.flush()

    man['cropped'] = cropped
    print('black frame cropped:', man.groupby('split').cropped.mean().round(3).to_dict(), flush=True)
    th = thumbnails(arr)
    man['drop'] = False
    idx = {k: np.flatnonzero(man.split == k) for k in splits}
    report = {}
    held = np.concatenate([idx[k] for k in EVAL])
    for tr in ('ham_train', 'bcn_train'):
        sim, j = nearest_similarity(th[idx[tr]], th[held])
        hit = sim >= DUP_SIM
        # HAM's own split is left as published so results stay comparable; its hits are only reported.
        same = (man.source.to_numpy()[held[j]] == 'ham') & (tr == 'ham_train')
        man.loc[idx[tr][hit & ~same], 'drop'] = True
        report[tr] = {'similar_to_heldout': int(hit.sum()), 'dropped': int((hit & ~same).sum()),
                      'similarity_p99_max': [float(np.percentile(sim, 99)), float(sim.max())],
                      'pairs': [[man.image_id[idx[tr][q]], man.image_id[held[j[q]]], man.split[held[j[q]]], round(float(sim[q]), 4)]
                                for q in np.flatnonzero(hit)[:200]]}
        print(f"{tr}: {report[tr]['similar_to_heldout']} near-duplicates of held-out images, dropped {report[tr]['dropped']}", flush=True)
    man.to_csv(os.path.join(a.work, 'manifest.csv'), index=False)
    os.makedirs(a.out, exist_ok=True)
    man.to_csv(os.path.join(a.out, 'manifest.csv'), index=False)
    with open(os.path.join(a.out, 'near_duplicates.json'), 'w') as f:
        json.dump({'threshold': DUP_SIM, **report}, f, indent=1)
    print(man.groupby(['split', 'label_idx']).size().unstack(fill_value=0).to_string(), flush=True)


# ------------------------------------------------------------------ scoring
def melanoma_metrics(y_mel, score, lesions, n_boot, thr=None, seed=0):
    from sklearn.metrics import roc_auc_score

    def core(i):
        o = {'mel_auroc': roc_auc_score(y_mel[i], score[i]), 'mel_sens_at_90spec': sensitivity_at_specificity(y_mel[i], score[i])}
        if thr is not None:
            r = score[i] >= thr
            o.update(sens_at_ham95_threshold=r[y_mel[i] == 1].mean(), spec_at_ham95_threshold=(~r[y_mel[i] == 0]).mean())
        return o
    pt = core(np.arange(len(score)))
    _, inv = np.unique(lesions, return_inverse=True)
    order = np.argsort(inv, kind='stable')
    groups = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    rng, S = np.random.default_rng(seed), []
    for _ in range(n_boot):
        S.append(core(np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])))
    return {k: {'value': float(v), 'ci95': np.percentile([s[k] for s in S], [2.5, 97.5]).tolist()} for k, v in pt.items()}


def score_all(raw, frames, lps, n_boot):
    """raw: split -> raw logits. tau and the 95%-sensitivity threshold come from validation splits only."""
    res = {}
    pm = {k: softmax_np(v + lps['bcn' if k.startswith('bcn') else 'ham'])[:, MEL] for k, v in raw.items()}
    yv = frames['ham_val'].label_idx.to_numpy()
    s = np.sort(pm['ham_val'][yv == MEL])
    k = int(np.floor(0.05 * (len(s) + 1)))
    thr = float(s[k - 1]) if k else float('-inf')
    for site in ('ham', 'bcn'):
        lp = lps[site]
        tau = tune_tau(frames[f'{site}_val'].label_idx.to_numpy(), raw[f'{site}_val'] + lp, lp)
        f, nat = frames[f'{site}_test'], raw[f'{site}_test'] + lp
        y = f.label_idx.to_numpy()
        m = adjusted_metrics(y, nat, lp, tau)
        ci = bootstrap_ci(y, softmax_np(nat - tau * lp), groups=f.lesion_id.to_numpy(), n_boot=n_boot)
        ci.update({q: v for q, v in bootstrap_ci(y, softmax_np(nat), groups=f.lesion_id.to_numpy(), n_boot=n_boot).items() if q in RANK_KEYS})
        res[f'{site}_test'] = {**m, 'ci95': ci}
    for k in ('ham_test', 'bcn_test', 'external'):
        res[f'{k}_melanoma'] = melanoma_metrics((frames[k].label_idx == MEL).to_numpy().astype(int), pm[k],
                                                frames[k].lesion_id.to_numpy(), n_boot, thr)
    res['ham_val_95sens_threshold'] = thr
    return res


# ------------------------------------------------------------------ training
class Teacher:
    """Class-balanced log-probabilities averaged over finished runs (raw logits, so independent of the hospital)."""

    def __init__(self, dirs, dev):
        self.models = []
        for d in dirs:
            with open(os.path.join(d, 'metrics.json')) as f:
                arch = json.load(f)['config']['arch']
            assert backbones.TIMM[arch][2], f'{arch} may not be used as a teacher (licence)'
            m = backbones.build(arch, pretrained=False)
            m.load_state_dict(torch.load(os.path.join(d, 'best_ema.pth'), map_location='cpu', weights_only=True))
            self.models.append(m.to(dev).eval().requires_grad_(False))

    @torch.no_grad()
    def __call__(self, x):
        return torch.stack([F.log_softmax(m(x).float(), 1) for m in self.models]).mean(0).softmax(1)


def train(a):
    name = f'{a.arch}_{a.res}_{a.data}{a.tag}_s{a.seed}'
    out = os.path.join(a.out, name)
    if os.path.exists(os.path.join(out, 'metrics.json')):
        print(f'{name}: already finished')
        return
    os.makedirs(out, exist_ok=True)
    set_seed(a.seed)
    dev = torch.device(a.device) if a.device else torch.device('cuda') if torch.cuda.is_available() else get_device()
    cuda = dev.type == 'cuda'
    torch.backends.cudnn.benchmark = cuda
    amp = (lambda: torch.autocast('cuda', dtype=torch.float16)) if cuda else contextlib.nullcontext

    man = pd.read_csv(os.path.join(a.work, 'manifest.csv'))
    images = np.load(os.path.join(a.work, 'images.npy'), mmap_mode='r')
    assert len(man) == len(images) and images.shape[1] == a.res
    rows = {k: np.flatnonzero((man.split == k) & ~man['drop']) for k in man.split.unique()}
    frames = {k: man.iloc[rows[k]] for k in EVAL}
    sites = ['ham'] + (['bcn'] if a.data == 'hambcn' else [])
    tr = np.concatenate([rows[f'{s}_train'] for s in sites])
    y_tr, site = man.label_idx.to_numpy()[tr], np.repeat(np.arange(len(sites)), [len(rows[f'{s}_train']) for s in sites])
    # BCN's prior is only used to score BCN when the model never trained there.
    lps = {s: np.log(class_prior(man.iloc[rows[f'{s}_train']])) for s in ('ham', 'bcn')}
    LP = torch.tensor(np.stack([lps[s] for s in sites]), dtype=torch.float32, device=dev)
    y_t, site_t = torch.from_numpy(y_tr), torch.from_numpy(site)

    if a.arch in backbones.TIMM:
        model = backbones.build(a.arch, pretrained=not a.random_init, drop_path=a.drop_path).to(dev)
        opt = torch.optim.AdamW(backbones.param_groups(model, a.lr, a.wd, a.layer_decay))
    else:
        model = build_model(a.arch, pretrained=not a.random_init).to(dev)
        head = [p for n, p in model.named_parameters() if n.startswith('classifier')]
        body = [p for n, p in model.named_parameters() if not n.startswith('classifier')]
        opt = torch.optim.AdamW([{'params': body, 'lr': a.lr}, {'params': head, 'lr': a.lr * 10}], weight_decay=a.wd)
    base = [g['lr'] for g in opt.param_groups]
    teach = Teacher(a.teachers.split(','), dev) if a.teachers else None
    ema, scaler = EMA(model, a.ema), torch.amp.GradScaler('cuda', enabled=cuda)
    gen = torch.Generator().manual_seed(a.seed)
    spe = len(tr) // a.batch_size
    assert spe, 'fewer training images than one batch'
    total, warm = a.epochs * spe, spe
    cfg_teachers = [os.path.basename(t) for t in a.teachers.split(',') if t]
    cfg = {k: v for k, v in vars(a).items() if k not in ('cmd', 'root', 'work', 'out', 'stop_after', 'n_boot', 'device', 'hide_test', 'no_state', 'teachers')}
    cfg['teachers'] = cfg_teachers
    st = {'epoch': 0, 'step': 0, 'hist': [], 'best': -1.0, 'best_epoch': None}
    state, ckpt = os.path.join(out, 'state.pt'), os.path.join(out, 'best_ema.pth')
    if os.path.exists(state):
        z = torch.load(state, map_location='cpu', weights_only=False)      # our own file
        assert z['cfg'] == cfg, 'saved state belongs to a different configuration'
        model.load_state_dict(z['model']); ema.model.load_state_dict(z['ema']); opt.load_state_dict(z['opt'])
        scaler.load_state_dict(z['scaler']); gen.set_state(z['gen']); torch.set_rng_state(z['rng']); st = z['st']
        if cuda:
            torch.cuda.set_rng_state(z['cuda_rng'])
        print(f"{name}: resuming after epoch {st['epoch']}", flush=True)
    print(f"{name}: {len(tr)} training images from {sites}, {spe} steps/epoch, {torch.cuda.get_device_name() if cuda else dev}", flush=True)

    def predict(split, tta):
        with amp():
            return predict_logits(ema.model, images, rows[split], dev, tta=tta).astype(np.float64)

    for ep in range(st['epoch'], a.epochs):
        model.train()
        t0, tot = time.time(), torch.zeros((), device=dev)
        perm = torch.randperm(len(tr), generator=gen)
        for b in range(spe):
            idx = perm[b * a.batch_size:(b + 1) * a.batch_size].sort().values
            x = torch.from_numpy(np.array(images[tr[idx.numpy()]])).permute(0, 3, 1, 2).to(dev)
            x = augment(x, gen)
            y = F.one_hot(y_t[idx], C).float().to(dev) * (1 - a.smoothing) + a.smoothing / C
            lp, lam, pm = LP[site_t[idx].to(dev)], 1.0, None
            if torch.rand(1, generator=gen).item() < a.mix_prob:
                x, lam, pm = mix_inputs(x, gen)
            step = st['step']
            sc = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))
            for g, lr0 in zip(opt.param_groups, base):
                g['lr'] = lr0 * max(sc, 1e-3)
            opt.zero_grad(set_to_none=True)
            for c in torch.arange(len(x), device=dev).chunk(a.accum):       # same gradient, less memory (no batch norm here)
                with amp():
                    z = model(x[c])
                z = z.float()
                loss = -(y[c] * F.log_softmax(z + lp[c], 1)).sum()
                if pm is not None:
                    q = pm[c]
                    loss = lam * loss - (1 - lam) * (y[q] * F.log_softmax(z + lp[q], 1)).sum()
                if teach:
                    with amp():
                        t = teach(x[c])
                    kl = (t * (t.clamp_min(1e-8).log() - F.log_softmax(z, 1))).sum()
                    loss = (1 - a.kd) * loss + a.kd * kl
                loss = loss / len(x)
                scaler.scale(loss).backward()
                tot += loss.detach()
            if a.clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            scaler.step(opt)
            scaler.update()
            ema.update(model, step)
            st['step'] += 1
        loss_mean = float(tot) / spe
        assert math.isfinite(loss_mean), 'training loss is not finite'
        h = {'epoch': ep + 1, 'train_loss': loss_mean, 'sec': 0.0}
        for s in sites:
            yv, nat = frames[f'{s}_val'].label_idx.to_numpy(), predict(f'{s}_val', False) + lps[s]
            tau = tune_tau(yv, nat, lps[s])
            m = adjusted_metrics(yv, nat, lps[s], tau)
            h[s] = {'tau': tau, **{k: m[k] for k in ('balanced_accuracy', 'macro_auroc', 'mel_auroc', 'mel_sens_at_90spec')}}
        h['score'] = float(np.mean([h[s]['balanced_accuracy'] + h[s]['macro_auroc'] for s in sites]))
        h['sec'] = time.time() - t0
        st['hist'].append(h)
        st['epoch'] = ep + 1
        if h['score'] > st['best']:
            st['best'], st['best_epoch'] = h['score'], ep + 1
            torch.save(ema.model.state_dict(), ckpt)
        if not a.no_state:
            torch.save({'cfg': cfg, 'model': model.state_dict(), 'ema': ema.model.state_dict(), 'opt': opt.state_dict(),
                        'scaler': scaler.state_dict(), 'gen': gen.get_state(), 'rng': torch.get_rng_state(),
                        'cuda_rng': torch.cuda.get_rng_state() if cuda else None, 'st': st}, state + '.tmp')
            os.replace(state + '.tmp', state)
        print(f"{name} ep {ep + 1}/{a.epochs} loss={loss_mean:.4f} " + ' '.join(
            f"{s}_val[bal={h[s]['balanced_accuracy']:.4f} auroc={h[s]['macro_auroc']:.4f} mel@90={h[s]['mel_sens_at_90spec']:.4f}]"
            for s in sites) + f" ({h['sec']:.0f}s)", flush=True)
        if a.stop_after and ep + 1 >= a.stop_after and ep + 1 < a.epochs:
            print(f'{name}: stopping early as asked', flush=True)
            return

    ema.model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
    raw = {k: predict(k, True) for k in EVAL}
    raw1 = {k: predict(k, False) for k in EVAL}
    res = {'name': name, 'config': cfg, 'train_sites': sites, 'n_train': len(tr), 'best_epoch': st['best_epoch'], 'best_val_score': st['best'],
           'history': st['hist'],
           'train_min': sum(h['sec'] for h in st['hist']) / 60, 'torch': torch.__version__,
           'peak_gpu_gb': torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
           'device': torch.cuda.get_device_name() if cuda else str(dev)}
    if not a.hide_test:
        res.update(tta=score_all(raw, frames, lps, a.n_boot), no_tta=score_all(raw1, frames, lps, 50))
    np.savez_compressed(os.path.join(out, 'predictions.npz'), lp_ham=lps['ham'], lp_bcn=lps['bcn'],
                        **{f'{k}_raw': v for k, v in raw.items()}, **{f'{k}_raw_no_tta': v for k, v in raw1.items()},
                        **{f'{k}_y': f.label_idx.to_numpy() for k, f in frames.items()},
                        **{f'{k}_image_id': f.image_id.to_numpy().astype(str) for k, f in frames.items()},
                        **{f'{k}_lesion_id': f.lesion_id.to_numpy().astype(str) for k, f in frames.items()})
    with open(os.path.join(out, 'metrics.json.tmp'), 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(os.path.join(out, 'metrics.json.tmp'), os.path.join(out, 'metrics.json'))
    if os.path.exists(state):
        os.remove(state)
    print(f"{name}: done, best epoch {st['best_epoch']}, val score {st['best']:.4f}, {res['train_min']:.0f} min, peak GPU {res['peak_gpu_gb'] or 0:.1f} GB", flush=True)
    if a.hide_test:
        return
    t = res['tta']
    for s in ('ham_test', 'bcn_test'):
        print(f"{name} {s}: bal={t[s]['balanced_accuracy']:.4f} auroc={t[s]['macro_auroc']:.4f} mel@90={t[s]['mel_sens_at_90spec']:.4f}")
    print(f"{name} external melanoma AUROC={t['external_melanoma']['mel_auroc']['value']:.4f}", flush=True)


if __name__ == '__main__':
    args = parse_args()
    prepare(args) if args.cmd == 'prepare' else train(args)
