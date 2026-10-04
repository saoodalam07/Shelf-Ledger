"""Audit trail writer (SEC-AUD). Rows can be added but never changed or deleted: the database
refuses UPDATE, DELETE and TRUNCATE on audit_log for every role."""

import ipaddress
from uuid import UUID

import psycopg


def _clean_ip(ip: str | None) -> str | None:
    if ip is None:
        return None
    try:
        return str(ipaddress.ip_address(ip.strip()))
    except ValueError:
        return None  # a bad header must never stop the audit row from being written


def record(
    conn: psycopg.Connection,
    *,
    action: str,
    object: str,  # noqa: A002 - matches the audit_log column name
    user_id: UUID | None = None,
    reason: str | None = None,
    ip: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO audit_log (user_id, action, object, reason, ip) VALUES (%s, %s, %s, %s, %s)",
        (user_id, action, object, reason, _clean_ip(ip)),
    )
