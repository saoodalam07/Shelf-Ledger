"""The stock arithmetic, kept free of the database so it can be read and tested on its own.

Two places hold stock: the godown (back room) and the rack lanes.

    godown        = received - restocked + pulled_back - written_off_from_godown
    shelf expected = opening counts + restocked - pulled_back - written_off_from_racks - sold

The camera counts what is really on the racks (`observed`). Then:

    gap = shelf expected - shelf observed          (units missing from the rack)

Every missing unit should be explained by an open ledger entry (picked but not yet billed,
misplaced, or under review). `unresolved` is the number of such units. Billed units are
already inside `sold`, and returned units are back on the rack, so neither adds to the gap.

    unexplained = gap - unresolved                 (should be 0)
"""

OK = "ok"  # nothing missing, nothing open
EXPLAINED = "explained"  # units are missing, and open entries account for every one
MISMATCH = "mismatch"  # the camera count and the entries disagree: investigate
INCOMPLETE = "incomplete"  # some lane has no camera count yet, so no verdict is possible


def godown_stock(
    received: int, restocked: int, pulled_back: int, written_off_from_godown: int
) -> int:
    return received - restocked + pulled_back - written_off_from_godown


def shelf_expected(
    openings: int, restocked: int, pulled_back: int, written_off_from_racks: int, sold: int
) -> int:
    return openings + restocked - pulled_back - written_off_from_racks - sold


def gap(expected: int, observed: int) -> int:
    return expected - observed


def audit_verdict(gap_units: int | None, unresolved: int) -> tuple[str, int | None]:
    """Return (status, unexplained units) for one SKU. `gap_units` is None when incomplete."""
    if gap_units is None:
        return INCOMPLETE, None
    unexplained = gap_units - unresolved
    if gap_units == 0 and unresolved == 0:
        return OK, 0
    if unexplained == 0:
        return EXPLAINED, 0
    return MISMATCH, unexplained


def rank_candidates(scores: list[float]) -> list[int]:
    """Rank 1 is the highest score; equal scores share a rank (an honest tie)."""
    return [1 + sum(1 for other in scores if other > score) for score in scores]
