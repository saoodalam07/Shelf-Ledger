"""The stock arithmetic and the audit verdict, with no database."""

import pytest

from shelfledger.ledger import calc


def test_the_example_1000_lays_100_on_rack_30_sold():
    # 1000 in the godown, 100 moved to the rack, 30 sold
    godown = calc.godown_stock(
        received=1000, restocked=100, pulled_back=0, written_off_from_godown=0
    )
    expected = calc.shelf_expected(
        openings=0, restocked=100, pulled_back=0, written_off_from_racks=0, sold=30
    )
    assert godown == 900
    assert expected == 70
    assert godown + expected == 970


def test_pulling_back_and_writing_off_change_the_right_place():
    assert calc.godown_stock(1000, 100, 10, 5) == 905
    assert calc.shelf_expected(20, 100, 10, 3, 30) == 77


def test_gap_is_expected_minus_observed():
    assert calc.gap(70, 70) == 0
    assert calc.gap(70, 69) == 1  # one unit missing from the rack
    assert calc.gap(70, 72) == -2  # more on the rack than the books say


@pytest.mark.parametrize(
    ("gap", "unresolved", "expected"),
    [
        (None, 0, ("incomplete", None)),
        (None, 3, ("incomplete", None)),
        (0, 0, ("ok", 0)),
        (2, 2, ("explained", 0)),
        (1, 0, ("mismatch", 1)),  # a unit is missing and no entry knows about it
        (0, 1, ("mismatch", -1)),  # an entry is open but the shelf is not short
        (3, 1, ("mismatch", 2)),
        (-1, 0, ("mismatch", -1)),  # more on the shelf than expected
        (-2, 1, ("mismatch", -3)),
    ],
)
def test_audit_verdict(gap, unresolved, expected):
    assert calc.audit_verdict(gap, unresolved) == expected


def test_candidate_ranks_share_a_place_on_equal_scores():
    assert calc.rank_candidates([0.6, 0.3, 0.1]) == [1, 2, 3]
    assert calc.rank_candidates([0.4, 0.4, 0.2]) == [1, 1, 3]
    assert calc.rank_candidates([0.5]) == [1]
    assert calc.rank_candidates([]) == []
