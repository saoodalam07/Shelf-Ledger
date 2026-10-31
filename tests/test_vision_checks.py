"""The helpers that give a second opinion: they may only veto a name, never create one."""

from __future__ import annotations

from uuid import UUID

import numpy as np
import pytest

from shelfledger.vision.checks import CheckError, LookCheck, TextCheck, product_words
from shelfledger.vision.embed import ColorGridEmbedder
from shelfledger.vision.gallery import Gallery
from shelfledger.vision.recognize import Recognizer

A = UUID("00000000-0000-0000-0000-00000000000a")
B = UUID("00000000-0000-0000-0000-00000000000b")
CROP = np.zeros((40, 40, 3), np.uint8)
VEC = np.ones(4) / 2


def test_words_shared_by_two_products_are_not_used():
    words = product_words({A: "Nimcos Salty Sticks", B: "Sooper Salty Biscuit"})
    assert words[A] == ["nimcos", "sticks"] and words[B] == ["sooper", "biscuit"]


def test_short_words_are_not_used():
    assert product_words({A: "Big Nimcos"})[A] == ["nimcos"]


def test_text_check_names_the_product_whose_word_it_reads_even_with_a_small_misread():
    check = TextCheck(lambda c: ["NIMC0S", "salty"], {A: ["nimcos"], B: ["sooper"]})
    assert check.opinion(CROP, VEC) == A


def test_unreadable_text_gives_no_opinion():
    check = TextCheck(lambda c: ["xq", "###"], {A: ["nimcos"], B: ["sooper"]})
    assert check.opinion(CROP, VEC) is None


def test_words_of_two_products_at_once_give_no_opinion():
    check = TextCheck(lambda c: ["nimcos", "sooper"], {A: ["nimcos"], B: ["sooper"]})
    assert check.opinion(CROP, VEC) is None


def test_a_reader_that_fails_does_not_stop_anything():
    def broken(crop):
        raise RuntimeError("no gpu")

    assert TextCheck(broken, {A: ["nimcos"]}).opinion(CROP, VEC) is None


def test_reading_only_every_nth_picture():
    calls = []
    check = TextCheck(lambda c: calls.append(1) or ["nimcos"], {A: ["nimcos"]}, every=3)
    said = [check.opinion(CROP, VEC) for _ in range(6)]
    assert len(calls) == 2 and said[0] == A and said[1] is None


def test_text_check_needs_something_to_look_for():
    with pytest.raises(CheckError):
        TextCheck(lambda c: [], {A: []})


def _two_clusters():
    rng = np.random.default_rng(0)
    a = rng.normal([1, 0, 0, 0], 0.05, (20, 4))
    b = rng.normal([0, 1, 0, 0], 0.05, (20, 4))
    x = np.vstack([a, b])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x, [A] * 20 + [B] * 20


def test_look_check_learns_two_products_from_the_gallery_pictures():
    x, y = _two_clusters()
    check = LookCheck.train(x, y)
    assert check.opinion(CROP, np.array([1.0, 0.02, 0, 0])) == A
    assert check.opinion(CROP, np.array([0.02, 1.0, 0, 0])) == B


def test_look_check_is_silent_when_it_is_unsure():
    x, y = _two_clusters()
    check = LookCheck.train(x, y)
    assert check.opinion(CROP, np.array([0.7, 0.7, 0, 0])) is None


def test_look_check_will_not_train_on_too_little():
    with pytest.raises(CheckError):
        LookCheck.train(np.ones((3, 4)), [A, A, B])


class _Says:
    name = "fake"

    def __init__(self, sku):
        self.sku = sku

    def opinion(self, crop, vector):
        return self.sku


def _recognizer(*checks):
    emb = ColorGridEmbedder()
    gallery = Gallery(emb.name, emb.dim)
    red = np.zeros((20, 20, 3), np.uint8)
    red[:] = (0, 0, 255)
    blue = np.zeros((20, 20, 3), np.uint8)
    blue[:] = (255, 0, 0)
    gallery.add(A, emb.embed([red]))
    gallery.add(B, emb.embed([blue]))
    return Recognizer(emb, gallery, checks=checks), red


def test_without_helpers_the_answer_is_the_galleries():
    rec, red = _recognizer()
    [ranked] = rec.recognize([red])
    assert ranked[0][0] == A and ranked[0][1] > 0.9


def test_a_helper_that_agrees_changes_nothing():
    plain, red = _recognizer()
    helped, _ = _recognizer(_Says(A))
    assert helped.recognize([red]) == plain.recognize([red])
    assert helped.stats["fake_agrees"] == 1


def test_a_helper_that_disagrees_makes_the_picture_count_as_dont_know():
    rec, red = _recognizer(_Says(B))
    [ranked] = rec.recognize([red])
    assert ranked[0][0] == A and ranked[0][1] < 0.60  # below the naming floor: no vote for A
    assert rec.stats["fake_disagrees"] == 1


def test_a_helper_with_no_opinion_changes_nothing():
    plain, red = _recognizer()
    helped, _ = _recognizer(_Says(None))
    assert helped.recognize([red]) == plain.recognize([red])
    assert helped.stats["fake_no_opinion"] == 1
