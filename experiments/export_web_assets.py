"""
Runs on Kaggle (scripts/build_kaggle_web.py): everything the website needs from the original photos.

  features.npz   pooled features + raw logits (1 view, float32) for every image of the split manifest
  ood.npz        the same for non-lesion pictures (synthetic patterns, Imagenette photos)
  pool.tar       HAM10000 test images, prepared as the model sees them (384 px, lossless WebP)
  originals.tar  a few untouched validation photos, to check the browser's own photo preparation
"""
import argparse
import glob
import io
import os
import tarfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from experiments import backbones
from experiments.train_multi import index_images
from src.multi_site import crop_dark_border

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def prepare_image(im, res=384):
    return np.asarray(crop_dark_border(im.convert('RGB')).resize((res, res), Image.BILINEAR))


def synthetic(n=60, seed=0):
    rng, out = np.random.default_rng(seed), {'uniform_noise': [], 'solid_color': [], 'gradient': [], 'checkerboard': []}
    for _ in range(n):
        out['uniform_noise'].append(Image.fromarray(rng.integers(0, 256, (450, 600, 3), dtype=np.uint8)))
        out['solid_color'].append(Image.new('RGB', (600, 450), tuple(int(v) for v in rng.integers(0, 256, 3))))
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        out['gradient'].append(Image.fromarray(np.broadcast_to(a + (b - a) * np.linspace(0, 1, 600)[None, :, None], (450, 600, 3)).astype(np.uint8)))
        k = int(rng.integers(10, 80))
        yy, xx = np.mgrid[:450, :600]
        out['checkerboard'].append(Image.fromarray(np.stack([(((yy // k) + (xx // k)) % 2 * 255).astype(np.uint8)] * 3, -1)))
    return out


def main():
    p = argparse.ArgumentParser()
    for k in ('root', 'work', 'weights', 'photos', 'out'):
        p.add_argument('--' + k, required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = pd.read_csv(os.path.join(a.work, 'manifest.csv'))
    images = np.load(os.path.join(a.work, 'images.npy'), mmap_mode='r')
    model = backbones.build('nano_288', pretrained=False)
    model.load_state_dict(torch.load(a.weights, map_location='cpu', weights_only=True))
    model = model.cuda().eval()
    m, s = (torch.tensor(v, device='cuda').view(1, 3, 1, 1) for v in (MEAN, STD))

    @torch.no_grad()
    def run(arr):
        fs, zs = [], []
        for i in range(0, len(arr), 64):
            x = torch.from_numpy(np.array(arr[i:i + 64])).cuda().permute(0, 3, 1, 2).float() / 255
            x = F.interpolate((x - m) / s, size=(288, 288), mode='bilinear', antialias=True, align_corners=False)
            h = model.net.forward_features(x)
            fs.append(h.mean((2, 3)).cpu().numpy())
            zs.append(model.net.forward_head(h).cpu().numpy())
        return np.concatenate(fs), np.concatenate(zs)

    f, z = run(images)
    np.savez_compressed(os.path.join(a.out, 'features.npz'), feat=f, raw=z, **{k: man[k].to_numpy().astype(str if man[k].dtype == object else man[k].dtype)
                        for k in ('image_id', 'lesion_id', 'label_idx', 'split', 'drop', 'cropped')})
    print('features', f.shape, flush=True)

    sets = synthetic()
    files = sorted(glob.glob(os.path.join(a.photos, '**', '*.JPEG'), recursive=True))
    sets['natural_photos'] = [Image.open(files[i]) for i in np.random.default_rng(0).choice(len(files), 500, replace=False)]
    o = {}
    for k, ims in sets.items():
        o[k + '_feat'], o[k + '_raw'] = run(np.stack([prepare_image(im) for im in ims]))
    np.savez_compressed(os.path.join(a.out, 'ood.npz'), **o)

    def add(tar, name, data):
        t = tarfile.TarInfo(name)
        t.size = len(data)
        tar.addfile(t, io.BytesIO(data))
    with tarfile.open(os.path.join(a.out, 'pool.tar'), 'w') as tar:
        for i in np.flatnonzero(man.split == 'ham_test'):
            b = io.BytesIO()
            Image.fromarray(images[i]).save(b, 'WEBP', lossless=True, quality=75, method=4)
            add(tar, man.image_id[i] + '.webp', b.getvalue())
    paths = index_images(a.root)
    with tarfile.open(os.path.join(a.out, 'originals.tar'), 'w') as tar:
        for sp, crop, n in (('bcn_val', True, 25), ('bcn_val', False, 10), ('ham_val', False, 10)):
            for i in man[(man.split == sp) & (man.cropped == crop)].sample(n, random_state=0).image_id:
                with open(paths[i], 'rb') as h:
                    add(tar, f'{sp}_{int(crop)}_{i}.jpg', h.read())
    print({n: os.path.getsize(os.path.join(a.out, n)) // 10**6 for n in os.listdir(a.out)}, 'MB', flush=True)


if __name__ == '__main__':
    main()
