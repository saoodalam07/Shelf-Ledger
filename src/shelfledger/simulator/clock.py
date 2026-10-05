"""A clock the simulator moves by hand, so a whole shopping day runs in seconds."""

from datetime import UTC, datetime, timedelta

DAY_START = datetime(2026, 10, 5, 9, 0, tzinfo=UTC)


class SimClock:
    def __init__(self, start: datetime = DAY_START) -> None:
        self.now = start
        self._start = start

    def __call__(self) -> datetime:
        return self.now

    def at(self, seconds: float) -> datetime:
        """The moment `seconds` after the start of the day."""
        return self._start + timedelta(seconds=seconds)

    def set(self, seconds: float) -> datetime:
        self.now = self.at(seconds)
        return self.now
