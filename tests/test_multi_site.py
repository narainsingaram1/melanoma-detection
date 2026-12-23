import numpy as np
import pandas as pd
import pytest

from src.multi_site import ISIC_TO_HAM, assert_disjoint, nearest_similarity, thumbnails


def _df(ids, lesions):
    return pd.DataFrame({'image_id': ids, 'lesion_id': lesions})


def test_shared_image_or_lesion_is_rejected():
    ok = {'a': _df(['1', '2'], ['x', 'x']), 'b': _df(['3'], ['y'])}
    assert_disjoint(ok)
    with pytest.raises(AssertionError):
        assert_disjoint({**ok, 'c': _df(['1'], ['z'])})
    with pytest.raises(AssertionError):
        assert_disjoint({**ok, 'c': _df(['9'], ['x'])})


def test_both_ak_and_scc_map_to_akiec():
    assert ISIC_TO_HAM['AK'] == ISIC_TO_HAM['SCC'] == 'akiec' and set(ISIC_TO_HAM.values()) == {
        'akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'}


def test_near_duplicates_found_in_any_orientation_and_brightness():
    rng = np.random.default_rng(0)
    ref = np.repeat(np.repeat(rng.integers(0, 200, (20, 16, 16, 3)), 4, 1), 4, 2).astype(np.uint8)
    q = np.stack([np.rot90(ref[3], 1), ref[7][:, ::-1] + 20, np.rot90(ref[11][::-1], 3)])
    sim, idx = nearest_similarity(thumbnails(q), thumbnails(ref))
    assert idx.tolist() == [3, 7, 11] and (sim > 0.99).all()
    other = np.repeat(np.repeat(rng.integers(0, 200, (5, 16, 16, 3)), 4, 1), 4, 2).astype(np.uint8)
    assert (nearest_similarity(thumbnails(other), thumbnails(ref))[0] < 0.9).all()


def test_ham_copy_of_an_image_is_preferred(tmp_path):
    from experiments.train_multi import index_images
    for d in ('andrewmvd/isic-2019', 'kmader/skin-cancer-mnist-ham10000'):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / 'ISIC_1.jpg').write_bytes(b'x')
    (tmp_path / 'andrewmvd/isic-2019/ISIC_2.jpg').write_bytes(b'x')
    got = index_images(str(tmp_path))
    assert 'ham10000' in got['ISIC_1'] and 'isic-2019' in got['ISIC_2']


def test_black_frame_is_cropped_and_full_frame_photos_are_not():
    from PIL import Image, ImageDraw
    from src.multi_site import crop_dark_border
    circ = Image.new('RGB', (1024, 1024))
    ImageDraw.Draw(circ).ellipse((180, 200, 820, 840), fill=(220, 170, 150))
    w, h = crop_dark_border(circ).size
    assert abs(w - 640) < 40 and abs(h - 640) < 40
    full = Image.new('RGB', (600, 450), (220, 170, 150))
    ImageDraw.Draw(full).ellipse((250, 180, 350, 280), fill=(20, 10, 10))        # dark lesion, no frame
    assert crop_dark_border(full) is full
    assert crop_dark_border(Image.new('RGB', (100, 100))).size == (100, 100)     # all black
