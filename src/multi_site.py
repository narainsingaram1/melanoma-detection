"""
HAM10000 + ISIC 2019, combined without leaking HAM10000's validation or test lesions.

Facts this relies on (checked against the official label files, and asserted at run time):
  * ISIC 2019 (25,331 images) CONTAINS all 10,015 HAM10000 images under the same ids.
  * Its other sources are BCN20000 (12,413 images, lesion ids BCN_*) and 2,903 older ISIC
    archive images (MSK_* or no lesion id).
  * HAM10000's `akiec` equals ISIC's AK plus SCC (130 + 197 images), so both map to akiec.
    BCN SCC may include more invasive tumours than HAM's, which is a small label difference.

Roles:
  ham_train / ham_val / ham_test   the project's lesion-level split (seed 42), unchanged
  bcn_train / bcn_val / bcn_test   lesion-level 75 / 10 / 15
  external                         the 2,903 other images: never trained on, never used for selection.
                                   Only mel, nv and bkl occur there, so it is scored as melanoma vs rest.
"""
import hashlib
import os

import numpy as np
import pandas as pd

from src.constants import CLASSES
from src.dataset import prepare_data, split_by_lesion

ISIC_TO_HAM = {'MEL': 'mel', 'NV': 'nv', 'BCC': 'bcc', 'AK': 'akiec', 'SCC': 'akiec', 'BKL': 'bkl', 'DF': 'df', 'VASC': 'vasc'}
# sha256 of the sorted image ids behind every number published for the deployed model
HAM_VAL_SHA = '5341790ccbe2c6cdc6be89b3300c524b2a67a0884c9b6c2fd5c3d08fae241802'
HAM_TEST_SHA = 'b787f548dff6515eb8105629136517d70c929e3a1f5226600da9f60309fc4b03'
COLS = ['image_id', 'lesion_id', 'label_idx', 'source']


def ids_sha(ids):
    return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()


def find(root, name):
    for d, _, files in os.walk(root, followlinks=True):
        if name in files:
            return os.path.join(d, name)
    raise FileNotFoundError(f'{name} not found under {root}')


def load_isic2019(root):
    gt = pd.read_csv(find(root, 'ISIC_2019_Training_GroundTruth.csv'))
    meta = pd.read_csv(find(root, 'ISIC_2019_Training_Metadata.csv'))
    df = meta.merge(gt, on='image', validate='one_to_one')
    labels = list(ISIC_TO_HAM)
    assert len(df) == 25331 and (df[labels].sum(1) == 1).all(), 'unexpected ISIC 2019 label file'
    df['label_idx'] = df[labels].idxmax(axis=1).map(ISIC_TO_HAM).map(CLASSES.index)
    df['source'] = np.where(df.lesion_id.str.startswith('BCN', na=False), 'bcn',
                            np.where(df.lesion_id.str.startswith('HAM', na=False), 'ham', 'external'))
    df['image_id'] = df.image
    df['lesion_id'] = df.lesion_id.fillna('img_' + df.image)       # no lesion id: the image is its own unit
    return df[COLS]


def build_splits(root, check=True):
    ham = dict(zip(('ham_train', 'ham_val', 'ham_test'), prepare_data(find(root, 'HAM10000_metadata.csv'), seed=42)))
    ham = {k: v.assign(source='ham')[COLS].reset_index(drop=True) for k, v in ham.items()}
    if check:
        assert ids_sha(ham['ham_val'].image_id) == HAM_VAL_SHA, 'HAM validation split changed'
        assert ids_sha(ham['ham_test'].image_id) == HAM_TEST_SHA, 'HAM test split changed'
    isic = load_isic2019(root)
    ham_ids = set(pd.concat(ham.values()).image_id)
    assert set(isic[isic.source == 'ham'].image_id) == ham_ids, 'HAM10000 and ISIC 2019 ids disagree'
    bcn = split_by_lesion(isic[isic.source == 'bcn'].reset_index(drop=True), val_frac=0.10, test_frac=0.15, seed=42)
    out = {**ham, **dict(zip(('bcn_train', 'bcn_val', 'bcn_test'), bcn)),
           'external': isic[isic.source == 'external'].reset_index(drop=True)}
    assert_disjoint(out)
    return out


def assert_disjoint(splits):
    names = list(splits)
    for i, a in enumerate(names):
        assert splits[a].image_id.is_unique, a
        for b in names[i + 1:]:
            for col in ('image_id', 'lesion_id'):
                shared = set(splits[a][col]) & set(splits[b][col])
                assert not shared, f'{len(shared)} {col}s shared by {a} and {b}'


def class_prior(df):
    n = np.bincount(df.label_idx, minlength=len(CLASSES)).astype(float)
    assert (n > 0).all(), 'a class is missing from the training split'
    return n / n.sum()


def thumbnails(images_uint8, size=24):
    """[N, H, W, 3] uint8 -> unit-norm thumbnails of the central 60% for near-duplicate search. The
    centre avoids circular black frames; removing each channel's mean ignores overall skin tone."""
    out, H = [], images_uint8.shape[1]
    s = int(H * 0.6) // size
    o = (H - s * size) // 2
    for i in range(0, len(images_uint8), 512):
        x = np.asarray(images_uint8[i:i + 512, o:o + s * size, o:o + s * size], dtype=np.float32)
        x = x.reshape(len(x), size, s, size, s, 3).mean((2, 4))
        x -= x.mean((1, 2), keepdims=True)
        x = x.reshape(len(x), -1)
        out.append(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6))
    return np.concatenate(out)


def nearest_similarity(query, ref, block=1024):
    """For each query thumbnail: highest cosine similarity over ref in 8 orientations, and its index."""
    n, size = len(query), int(round((query.shape[1] / 3) ** 0.5))
    best, arg = np.full(n, -1.0, np.float32), np.zeros(n, int)
    img = ref.reshape(len(ref), size, size, 3)
    for flip in (False, True):
        for k in range(4):
            r = np.rot90(img[:, :, ::-1] if flip else img, k, (1, 2)).reshape(len(ref), -1)
            for i in range(0, n, block):
                sim = query[i:i + block] @ r.T
                j = sim.argmax(1)
                v = sim[np.arange(len(j)), j]
                m = v > best[i:i + block]
                best[i:i + block][m], arg[i:i + block][m] = v[m], j[m]
    return best, arg


def dark_border_box(img, dark=30, min_gain=0.80):
    """Bounding box (left, top, right, bottom) of the lit area when a photo is a lit circle on black,
    else None. Requires three dark corners and a box under `min_gain` of the frame, so ordinary
    full-frame photos (nearly all of HAM10000) are left untouched."""
    w, h = img.size
    s = max(1, max(w, h) // 256)
    g = np.asarray(img.convert('L').resize((max(1, w // s), max(1, h // s)), 2), dtype=np.float32)   # 2 = bilinear
    c = max(2, min(g.shape) // 20)
    corners = [g[:c, :c], g[:c, -c:], g[-c:, :c], g[-c:, -c:]]
    if sum(float(np.median(q)) < dark for q in corners) < 3:
        return None
    lit = g > dark
    rows, cols = np.flatnonzero(lit.mean(1) > 0.05), np.flatnonzero(lit.mean(0) > 0.05)
    if len(rows) == 0 or len(cols) == 0:
        return None
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    frac = (y1 - y0) * (x1 - x0) / g.size
    if frac > min_gain or frac < 0.05:
        return None
    sx, sy = w / g.shape[1], h / g.shape[0]
    return int(x0 * sx), int(y0 * sy), int(round(x1 * sx)), int(round(y1 * sy))


def crop_dark_border(img):
    box = dark_border_box(img)
    return img.crop(box) if box else img
