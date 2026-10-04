"""Database connection helpers."""

from collections.abc import Callable
from contextlib import AbstractContextManager

import psycopg

# A callable that gives a connection usable in a `with` block: it commits when the block ends
# normally, rolls back on an error and releases the connection. Both `psycopg.connect(...)` and
# a psycopg_pool `pool.connection()` fit, so a pool can replace this later without code changes.
ConnectionFactory = Callable[[], AbstractContextManager[psycopg.Connection]]


def normalise_url(url: str) -> str:
    """SQLAlchemy-style URLs carry a driver suffix that plain psycopg does not understand."""
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def connect_with(url: str) -> ConnectionFactory:
    target = normalise_url(url)

    def factory() -> AbstractContextManager[psycopg.Connection]:
        return psycopg.connect(target)

    return factory
