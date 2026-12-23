"""
Strong-recipe classifier training on the same lesion-level split as the ablation.

What changes relative to `experiments/run_ablation.py` (whose recipe is Adam, plateau LR,
light augmentation at 224px):

  * backbone      ConvNeXt-Tiny or EfficientNet-B0/V2-S (torchvision, ImageNet weights)
  * resolution    the cache is built at the training resolution (PIL bilinear from the
                  original JPEG, exactly what deployment does), e.g. 288 or 320
  * augmentation  on the GPU, per sample: full-circle rotation, flips, scale and shift
                  (one affine resample, reflection padding), brightness / contrast /
                  saturation / per-channel white-balance jitter, then MixUp or CutMix
  * loss          logit-adjusted cross-entropy (Menon et al., ICLR 2021) with label
                  smoothing: train on logits + tau * log(prior), predict with raw logits.
                  Raw logits then target the class-balanced posterior, which is what
                  balanced accuracy rewards; adding tau * log(prior) back recovers the
                  natural-prior posterior for calibrated probabilities.
  * optimisation  AdamW, 1-epoch warmup + cosine, weight EMA (evaluated and saved)
  * evaluation    8-way dihedral test-time augmentation (lesions have no canonical
                  orientation); logits for val and test are saved for ensembling and
                  conformal calibration.

Usage:
  python -m experiments.train_strong --arch convnext_tiny --res 288
  python -m experiments.train_strong --arch efficientnet_b0 --res 320
  python -m experiments.train_strong --arch convnext_tiny --res 288 --smoke
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_ablation import SPLIT_SEED, find_metadata, subsample  # noqa: E402
from src.data_cache import IMAGENET_MEAN, IMAGENET_STD, build_image_cache  # noqa: E402
from src.dataset import prepare_data  # noqa: E402
from src.evaluate import plot_confusion_matrix  # noqa: E402
from src.metrics import RANK_KEYS, adjusted_metrics, bootstrap_ci, compute_metrics, tune_tau  # noqa: E402
from src.utils import CLASSES, get_device, set_seed  # noqa: E402

ARCHS = {
    'convnext_tiny': ('convnext_tiny', 'ConvNeXt_Tiny_Weights'),
    'efficientnet_b0': ('efficientnet_b0', 'EfficientNet_B0_Weights'),
    'efficientnet_v2_s': ('efficientnet_v2_s', 'EfficientNet_V2_S_Weights'),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--arch', default='convnext_tiny', choices=list(ARCHS))
    p.add_argument('--res', type=int, default=288)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=None, help='default: 1e-4 convnext, 4e-4 efficientnet')
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--tau', type=float, default=1.0, help='logit-adjustment strength')
    p.add_argument('--smoothing', type=float, default=0.1)
    p.add_argument('--mix-prob', type=float, default=0.5, help='fraction of batches with MixUp/CutMix')
    p.add_argument('--ema', type=float, default=0.998)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n-boot', type=int, default=1000)
    p.add_argument('--data-dir', default=os.path.join(ROOT, 'data', 'ham10000'))
    p.add_argument('--cache-dir', default=os.path.join(ROOT, 'data', 'cache'))
    p.add_argument('--out', default=None)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args(argv)
    if a.lr is None:
        a.lr = 1e-4 if a.arch.startswith('convnext') else 4e-4
    if a.out is None:
        a.out = os.path.join(ROOT, 'results', 'strong' + ('_smoke' if a.smoke else ''),
                             f'{a.arch}_{a.res}_s{a.seed}')
    return a


def build_model(arch, num_classes=7, pretrained=True):
    fn, weights = ARCHS[arch]
    m = getattr(tvm, fn)(weights=getattr(tvm, weights).DEFAULT if pretrained else None)
    if arch.startswith('convnext'):
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    else:
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, num_classes))
    return m


# ---------------------------------------------------------------- GPU augmentation
MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def normalize(x_uint8):
    x = x_uint8.float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x_uint8, gen):
    """x: uint8 [N,3,H,W] on device -> augmented float [0,1]. Randomness from a CPU generator."""
    n, dev = x_uint8.shape[0], x_uint8.device
    x = x_uint8.float() / 255.0

    def U(lo, hi, *shape):
        return (torch.rand(*(shape or (n,)), generator=gen) * (hi - lo) + lo).to(dev)

    ang = U(0, 2 * math.pi)
    scale = U(0.8, 1.2)                       # >1 zooms out (with reflection), <1 zooms in
    flip = (torch.rand(n, generator=gen) < 0.5).float().mul(2).sub(1).to(dev)
    tx, ty = U(-0.1, 0.1), U(-0.1, 0.1)
    cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                         torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)

    x = x * U(0.8, 1.2).view(n, 1, 1, 1)                                  # brightness
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * U(0.8, 1.2).view(n, 1, 1, 1) + m                        # contrast
    g = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = (x - g) * U(0.8, 1.2).view(n, 1, 1, 1) + g                        # saturation
    x = x * U(0.95, 1.05, n, 3).view(n, 3, 1, 1)                          # white balance
    x = x.clamp(0, 1)
    return (x - MEAN.to(dev)) / STD.to(dev)


def mix_inputs(x, gen):
    """CutMix or MixUp (50/50) with a permuted batch. Returns mixed x, weight of the original label, permutation."""
    n = x.shape[0]
    perm = torch.randperm(n, generator=gen).to(x.device)
    if torch.rand(1, generator=gen).item() < 0.5:
        lam = float(np.random.default_rng(int(torch.randint(1 << 30, (1,), generator=gen))).beta(0.2, 0.2))
        x = lam * x + (1 - lam) * x[perm]
    else:
        lam = float(np.random.default_rng(int(torch.randint(1 << 30, (1,), generator=gen))).beta(1.0, 1.0))
        H, W = x.shape[2:]
        rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
        cy, cx = int(torch.randint(H, (1,), generator=gen)), int(torch.randint(W, (1,), generator=gen))
        y0, y1 = max(cy - rh // 2, 0), min(cy + rh // 2, H)
        x0, x1 = max(cx - rw // 2, 0), min(cx + rw // 2, W)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm][:, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    return x, lam, perm


def mix(x, y_soft, gen):
    x, lam, perm = mix_inputs(x, gen)
    return x, lam * y_soft + (1 - lam) * y_soft[perm]


# ---------------------------------------------------------------- evaluation
DIHEDRAL = [(k, f) for f in (False, True) for k in range(4)]


@torch.no_grad()
def predict_logits(model, cache, rows, device, tta=True, bs=64):
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        x = normalize(torch.from_numpy(np.array(cache[rows[i:i + bs]]))
                      .permute(0, 3, 1, 2).to(device))
        views = DIHEDRAL if tta else DIHEDRAL[:1]
        acc = 0
        for k, f in views:
            v = torch.rot90(x, k, (2, 3))
            if f:
                v = torch.flip(v, (3,))
            acc = acc + torch.log_softmax(model(v).float(), 1)
        out.append((acc / len(views)).cpu())   # mean log-prob = geometric-mean ensemble over views
    return torch.cat(out).numpy()


def softmax_np(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class EMA:
    def __init__(self, model, decay):
        self.model = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        for e, m in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    device = get_device()
    meta = find_metadata(a.data_dir)
    cache, id_to_row = build_image_cache(meta, os.path.dirname(meta), a.cache_dir, size=a.res)
    train_df, val_df, test_df = prepare_data(meta, seed=SPLIT_SEED)
    if a.smoke:
        train_df, val_df, test_df = (subsample(s, 24 if i == 0 else 8, SPLIT_SEED)
                                     for i, s in enumerate((train_df, val_df, test_df)))
        a.epochs, a.n_boot = 2, 20

    rows = {k: np.array([id_to_row[i] for i in d['image_id']]) for k, d in
            (('train', train_df), ('val', val_df), ('test', test_df))}
    y_train = train_df['label_idx'].to_numpy()
    prior = np.bincount(y_train, minlength=len(CLASSES)) / len(y_train)
    lp_np = np.log(prior)
    log_prior = torch.tensor(lp_np, dtype=torch.float32, device=device)

    # Batches are read straight from the memory-mapped cache (sorted indices per batch for
    # locality). Holding the whole training set in RAM instead thrashes a 16 GB machine.
    train_rows, y_t = rows['train'], torch.from_numpy(y_train)

    model = build_model(a.arch).to(device)
    head = [p for n, p in model.named_parameters() if n.startswith('classifier')]
    body = [p for n, p in model.named_parameters() if not n.startswith('classifier')]
    opt = torch.optim.AdamW([{'params': body, 'lr': a.lr}, {'params': head, 'lr': a.lr * 10}],
                            weight_decay=a.wd)
    base_lrs = [g['lr'] for g in opt.param_groups]
    steps_per_epoch = len(train_rows) // a.batch_size
    total, warm = a.epochs * steps_per_epoch, steps_per_epoch
    ema = EMA(model, a.ema)
    gen = torch.Generator().manual_seed(a.seed)

    hist, best, step = [], (-1.0, None), 0
    ckpt = os.path.join(a.out, 'best_ema.pth')
    t_start = time.time()
    for epoch in range(a.epochs):
        model.train()
        t0, loss_sum = time.time(), 0.0
        perm = torch.randperm(len(train_rows), generator=gen)
        for b in range(steps_per_epoch):
            idx = perm[b * a.batch_size:(b + 1) * a.batch_size].sort().values
            batch = torch.from_numpy(np.array(cache[train_rows[idx.numpy()]]))
            x = augment(batch.permute(0, 3, 1, 2).to(device), gen)
            y = F.one_hot(y_t[idx], len(CLASSES)).float().to(device)
            y = y * (1 - a.smoothing) + a.smoothing / len(CLASSES)
            if torch.rand(1, generator=gen).item() < a.mix_prob:
                x, y = mix(x, y, gen)
            lr_scale = (step + 1) / warm if step < warm else \
                0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))
            for g_, lr0 in zip(opt.param_groups, base_lrs):
                g_['lr'] = lr0 * max(lr_scale, 1e-3)
            logits = model(x)
            loss = -(y * F.log_softmax(logits + a.tau * log_prior, 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ema.update(model, step)
            loss_sum += loss.item()
            step += 1

        val_logits = predict_logits(ema.model, cache, rows['val'], device, tta=False)
        # Rank with natural-prior probabilities (raw logit-adjusted logits distort per-class
        # rankings); decide with the validation-tuned prior correction tau.
        nat = val_logits + lp_np
        yv = val_df['label_idx'].to_numpy()
        tau = tune_tau(yv, nat, lp_np)
        vm = adjusted_metrics(yv, nat, lp_np, tau)
        hist.append({'epoch': epoch + 1, 'train_loss': loss_sum / steps_per_epoch, 'tau': tau,
                     'val_balanced_accuracy': vm['balanced_accuracy'], 'val_macro_auroc': vm['macro_auroc'],
                     'val_mel_sens_at_90spec': vm['mel_sens_at_90spec'], 'sec': time.time() - t0})
        h = hist[-1]
        print(f"ep {epoch + 1}/{a.epochs} loss={h['train_loss']:.4f} val_bal_acc={h['val_balanced_accuracy']:.4f} "
              f"(tau {tau:.1f}) val_auroc={h['val_macro_auroc']:.4f} val_mel@90={h['val_mel_sens_at_90spec']:.4f} "
              f"({h['sec']:.0f}s)", flush=True)
        torch.save(ema.model.state_dict(), os.path.join(a.out, 'last_ema.pth'))
        # selection: balanced accuracy (at tuned tau) + natural macro AUROC
        score = vm['balanced_accuracy'] + vm['macro_auroc']
        if score > best[0]:
            best = (score, epoch + 1)
            torch.save(ema.model.state_dict(), ckpt)
        if device.type == 'mps':
            torch.mps.empty_cache()

    ema.model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    out = {'val': val_df, 'test': test_df}
    preds = {}
    for split, df in out.items():
        preds[split] = {'tta': predict_logits(ema.model, cache, rows[split], device, tta=True),
                        'plain': predict_logits(ema.model, cache, rows[split], device, tta=False)}

    y_test = test_df['label_idx'].to_numpy()
    tau = tune_tau(val_df['label_idx'].to_numpy(), preds['val']['tta'] + lp_np, lp_np)
    test = {k: adjusted_metrics(y_test, v + lp_np, lp_np, tau) for k, v in preds['test'].items()}
    les = test_df['lesion_id'].to_numpy()
    ci = bootstrap_ci(y_test, softmax_np(preds['test']['tta'] + (1 - tau) * lp_np), groups=les,
                      n_boot=a.n_boot, seed=a.seed)
    ci.update({k: v for k, v in bootstrap_ci(y_test, softmax_np(preds['test']['tta'] + lp_np), groups=les,
                                             n_boot=a.n_boot, seed=a.seed).items() if k in RANK_KEYS})
    np.savez_compressed(os.path.join(a.out, 'predictions.npz'),
                        val_logits=preds['val']['tta'], val_y=val_df['label_idx'].to_numpy(),
                        val_image_id=val_df['image_id'].to_numpy(), val_lesion_id=val_df['lesion_id'].to_numpy(),
                        test_logits=preds['test']['tta'], test_logits_no_tta=preds['test']['plain'],
                        test_y=y_test, test_image_id=test_df['image_id'].to_numpy(),
                        test_lesion_id=test_df['lesion_id'].to_numpy(), log_prior=lp_np, tau=tau)
    plot_confusion_matrix(y_test, (preds['test']['tta'] + (1 - tau) * lp_np).argmax(1), os.path.join(a.out, 'confusion_matrix.png'),
                          title=f'{a.arch} @ {a.res}px (TTA) - test')
    result = {'arch': a.arch, 'res': a.res, 'seed': a.seed, 'split_seed': SPLIT_SEED,
              'config': {k: v for k, v in vars(a).items()}, 'best_epoch': best[1],
              'logits': 'raw logits target the class-balanced posterior; add log_prior for the natural one',
              'tau': tau, 'metrics_note': 'AUROC-type metrics from natural probabilities; argmax metrics after '
                                          'subtracting tau*log_prior (tau tuned on validation)',
              'test_tta': test['tta'], 'test_no_tta': test['plain'], 'test_tta_ci95': ci,
              'history': hist, 'total_min': (time.time() - t_start) / 60}
    with open(os.path.join(a.out, 'metrics.json'), 'w') as f:
        json.dump(result, f, indent=2)
    for k in ('plain', 'tta'):
        t = test[k]
        print(f"TEST[{k}] acc={t['accuracy']:.4f} bal_acc={t['balanced_accuracy']:.4f} macroF1={t['macro_f1']:.4f} "
              f"(tau {tau:.1f}) AUROC={t['macro_auroc']:.4f} mel_auroc={t['mel_auroc']:.4f} mel@90={t['mel_sens_at_90spec']:.4f}",
              flush=True)


if __name__ == '__main__':
    main()
