"""Naming beside the video: the picture never waits for an answer."""

from __future__ import annotations

import time

import pytest

from shelfledger.vision.pipeline import Pipeline
from tests.vision_scene import (
    IDENTITY,
    SKU_A,
    SLOTS_1,
    FakeIds,
    Stage,
    config,
    item,
    scripted_recognize,
)

DELAY = 0.25


def slow(dets, image):
    time.sleep(DELAY)
    return scripted_recognize(dets, image)


def _stage(workers):
    st = Stage(cfg=config())
    st.pipeline = Pipeline(
        st.cfg,
        ids=FakeIds(),
        recognize=slow,
        calibrator=IDENTITY,
        background_naming=workers,
    )
    return st


def _packet(st, seconds=1.0):
    st.run(seconds, lambda t: [item(*SLOTS_1[0], SKU_A)])


def test_pictures_do_not_wait_for_slow_answers():
    st = _stage(3)
    began = time.perf_counter()
    _packet(st)
    took = time.perf_counter() - began
    frames = st.frame
    assert took < frames * DELAY / 4  # waiting for each answer would take frames * DELAY
    st.pipeline.close()


def test_answers_that_come_back_later_are_used():
    st = _stage(3)
    _packet(st, seconds=0.5)
    time.sleep(DELAY * 4)
    _packet(st, seconds=0.2)  # one more picture takes in what came back
    [tr] = st.pipeline._items.confirmed()
    assert tr.extra["it"].voter.frames > 0
    st.pipeline.close()


def test_one_packet_never_has_more_than_three_answers_on_their_way():
    st = _stage(3)
    _packet(st, seconds=0.5)
    assert max(st.pipeline._in_flight.values()) <= 3
    st.pipeline.close()


def test_a_failed_naming_job_stops_the_run_as_it_did_before():
    def broken(dets, image):
        raise RuntimeError("no network")

    st = _stage(2)
    st.pipeline._recognize = broken
    _packet(st, seconds=0.3)
    time.sleep(0.2)
    with pytest.raises(RuntimeError):
        _packet(st, seconds=0.3)
    st.pipeline.close()


def test_without_background_naming_nothing_changes():
    st = _stage(0)
    assert st.pipeline._pool is None
    _packet(st, seconds=1.0)
    [tr] = st.pipeline._items.confirmed()
    assert tr.extra["it"].voter.frames > 0


def test_a_silly_number_of_helpers_is_refused():
    with pytest.raises(ValueError):
        Pipeline(config(), ids=FakeIds(), background_naming=99)
