"""Extra training pictures, and keeping a packet's proportions when it is shown to the network."""

import numpy as np
import pytest

from shelfledger.vision import augment
from shelfledger.vision.embed import _fit


def picture(h=120, w=60):
    rng = np.random.default_rng(1)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_a_copy_has_the_same_size_and_type_but_other_pixels():
    img = picture()
    out = augment.augment(img, np.random.default_rng(0))
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)


def test_the_same_seed_gives_the_same_copies_and_another_seed_other_ones():
    img = picture()
    a, b = augment.augmented(img, 3, seed=5), augment.augmented(img, 3, seed=5)
    c = augment.augmented(img, 3, seed=6)
    assert len(a) == 3 and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0], c[0])
    assert not np.array_equal(a[0], a[1])  # the copies of one picture differ from each other
    assert augment.augmented(img, 0, seed=1) == []


def test_copies_are_softer_than_the_original_on_average():
    """Shrinking and enlarging again loses detail: that is what distance does."""
    img = picture(200, 100)

    def detail(x):
        return float(np.abs(np.diff(x.astype(np.int16), axis=1)).mean())

    copies = augment.augmented(img, 20, seed=0)
    assert np.mean([detail(c) for c in copies]) < 0.8 * detail(img)


def test_light_stays_inside_the_picture_range():
    img = np.full((40, 40, 3), 250, np.uint8)
    for c in augment.augmented(img, 10, seed=3):
        assert c.min() >= 0 and c.max() <= 255


def test_a_tiny_crop_still_works():
    out = augment.augment(np.full((10, 10, 3), 90, np.uint8), np.random.default_rng(0))
    assert out.shape == (10, 10, 3)


def test_stretching_fills_the_square_but_padding_keeps_the_proportions():
    tall = np.full((200, 50, 3), 255, np.uint8)  # a white strip, 1 wide : 4 tall
    stretched = _fit(tall, 64, pad_square=False)
    padded = _fit(tall, 64, pad_square=True)
    assert stretched.shape == padded.shape == (64, 64, 3)
    assert (stretched == 255).all()  # the strip was stretched over everything
    white_columns = (padded == 255).all(axis=(0, 2)).sum()
    assert white_columns == 16  # 64 high x 16 wide: the shape of the strip, grey either side
    assert (padded[:, 0] == 124).all() and (padded[:, -1] == 124).all()
    assert (padded[:, 24:40] == 255).all()  # centred


@pytest.mark.parametrize("shape", [(30, 120), (120, 30), (64, 64), (5, 400)])
def test_padding_handles_any_shape_and_sizes_below_and_above(shape):
    crop = np.full((*shape, 3), 200, np.uint8)
    for size in (32, 224):
        out = _fit(crop, size, pad_square=True)
        assert out.shape == (size, size, 3) and out.dtype == np.uint8
