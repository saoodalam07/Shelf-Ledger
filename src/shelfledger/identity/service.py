"""Identity service: login, sessions, permissions, user management and device events.

Every outcome that matters is written to the audit log, including refusals. Failed-login and
refusal records are committed before the error is raised, so they survive the rollback that
follows an exception.
"""

import hashlib
import re
import secrets
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID

import psycopg
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from shelfledger.identity import audit
from shelfledger.identity.db import ConnectionFactory
from shelfledger.identity.errors import (
    AuthenticationFailed,
    Conflict,
    EventRejected,
    InvalidInput,
    NotFound,
    PermissionDenied,
    SessionInvalid,
)
from shelfledger.identity.events import (
    MAX_PAYLOAD_BYTES,
    NONCE_RE,
    SignedEvent,
    VerifiedEvent,
    signing_input,
)
from shelfledger.identity.models import (
    Actor,
    DeviceView,
    IdentitySettings,
    LoginResult,
    UserView,
)
from shelfledger.identity.passwords import (
    burn_time,
    hash_password,
    needs_rehash,
    validate_password,
    verify_password,
)
from shelfledger.identity.roles import Permission, Role, is_allowed

_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,31}$")
_STORE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
_MAX_TOKEN_LENGTH = 200
_KEEP_ENDED_SESSIONS = timedelta(days=7)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _token_digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


class IdentityService:
    def __init__(
        self,
        connect: ConnectionFactory,
        *,
        settings: IdentitySettings | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._connect = connect
        self._s = settings or IdentitySettings()
        self._clock = clock

    # ------------------------------------------------------------------ helpers

    def _audit(
        self,
        *,
        action: str,
        object: str,  # noqa: A002
        user_id: UUID | None = None,
        reason: str | None = None,
        ip: str | None = None,
    ) -> None:
        """Write one audit row on its own connection and commit it."""
        with self._connect() as conn:
            audit.record(conn, action=action, object=object, user_id=user_id, reason=reason, ip=ip)

    @staticmethod
    def _audit_and_commit(conn: psycopg.Connection, **fields) -> None:
        audit.record(conn, **fields)
        conn.commit()

    @staticmethod
    def _clean_username(username: str) -> str:
        return username.strip().lower()

    def _valid_username(self, username: str) -> str:
        cleaned = self._clean_username(username)
        if not _USERNAME_RE.match(cleaned):
            raise InvalidInput(
                "Username must be 3-32 characters: lowercase letters, digits, '.', '_' or '-'."
            )
        return cleaned

    @staticmethod
    def _valid_store(store_id: str) -> str:
        if not isinstance(store_id, str) or not _STORE_RE.match(store_id):
            raise InvalidInput("Store ID must be 1-32 letters, digits, '.', '_' or '-'.")
        return store_id

    @staticmethod
    def _valid_role(role: Role | str) -> Role:
        try:
            return Role(role)
        except ValueError:
            raise InvalidInput("Unknown role.") from None

    def _revoke_sessions(self, conn: psycopg.Connection, user_id: UUID, now: datetime) -> None:
        conn.execute(
            "UPDATE user_session SET revoked_at = %s WHERE user_id = %s AND revoked_at IS NULL",
            (now, user_id),
        )

    def _register_failure(
        self, conn: psycopg.Connection, user_id: UUID, attempts: int, now: datetime, ip: str | None
    ) -> None:
        """Count a wrong password and lock the account when the limit is reached."""
        attempts += 1
        locked = attempts >= self._s.max_failed_attempts
        locked_until = now + timedelta(minutes=self._s.lockout_minutes) if locked else None
        conn.execute(
            "UPDATE user_account SET failed_attempts = %s, locked_until = %s WHERE user_id = %s",
            (attempts, locked_until, user_id),
        )
        if locked:
            audit.record(
                conn,
                action="account.locked",
                object=f"user_account:{user_id}",
                user_id=user_id,
                reason=f"{attempts} failed attempts, locked until {locked_until.isoformat()}",
                ip=ip,
            )

    # -------------------------------------------------------------------- login

    def login(self, username: str, password: str, *, ip: str | None = None) -> LoginResult:
        now = self._clock()
        name = self._clean_username(username)[:64]
        with self._connect() as conn:
            # The row lock makes concurrent guesses for one account take turns, so the
            # failed-attempt counter is exact and parallel guessing cannot beat the lockout.
            row = conn.execute(
                "SELECT user_id, username, role, store_id, password_hash, active, "
                "failed_attempts, locked_until FROM user_account WHERE username = %s FOR UPDATE",
                (name,),
            ).fetchone()

            if row is None:
                burn_time(password)
                # The typed name is not logged: people sometimes type a password into this box.
                self._audit_and_commit(
                    conn, action="login.failed", object="login", reason="unknown_user", ip=ip
                )
                raise AuthenticationFailed

            user_id, db_username, role, store_id, pw_hash, active, attempts, locked_until = row
            who = f"user_account:{user_id}"

            if locked_until is not None and locked_until <= now:
                # lock has run out: start counting from zero
                attempts, locked_until = 0, None
                conn.execute(
                    "UPDATE user_account SET failed_attempts = 0, locked_until = NULL "
                    "WHERE user_id = %s",
                    (user_id,),
                )

            if locked_until is not None:
                burn_time(password)
                self._audit_and_commit(
                    conn,
                    action="login.blocked",
                    object=who,
                    user_id=user_id,
                    reason="account_locked",
                    ip=ip,
                )
                raise AuthenticationFailed

            if not active:
                burn_time(password)
                self._audit_and_commit(
                    conn,
                    action="login.failed",
                    object=who,
                    user_id=user_id,
                    reason="inactive",
                    ip=ip,
                )
                raise AuthenticationFailed

            if not verify_password(pw_hash, password):
                self._register_failure(conn, user_id, attempts, now, ip)
                self._audit_and_commit(
                    conn,
                    action="login.failed",
                    object=who,
                    user_id=user_id,
                    reason="bad_password",
                    ip=ip,
                )
                raise AuthenticationFailed

            if needs_rehash(pw_hash):
                conn.execute(
                    "UPDATE user_account SET password_hash = %s WHERE user_id = %s",
                    (hash_password(password), user_id),
                )
            conn.execute(
                "UPDATE user_account SET failed_attempts = 0, locked_until = NULL "
                "WHERE user_id = %s",
                (user_id,),
            )

            token = secrets.token_urlsafe(32)
            expires_at = now + timedelta(hours=self._s.session_ttl_hours)
            session_id = conn.execute(
                "INSERT INTO user_session (user_id, token_hash, created_at, last_seen_at, "
                "expires_at) VALUES (%s, %s, %s, %s, %s) RETURNING session_id",
                (user_id, _token_digest(token), now, now, expires_at),
            ).fetchone()[0]
            audit.record(
                conn,
                action="login.success",
                object=f"user_session:{session_id}",
                user_id=user_id,
                ip=ip,
            )
            actor = Actor(user_id, db_username, Role(role), store_id)
            return LoginResult(token=token, actor=actor, expires_at=expires_at)

    # ----------------------------------------------------------------- sessions

    def authenticate_session(self, token: str, *, ip: str | None = None) -> Actor:
        """Turn a session token into an Actor, or raise SessionInvalid.

        Role and active status are read fresh from the database on every call, so a
        deactivated user or a changed role takes effect on the very next request.
        """
        if not isinstance(token, str) or not token or len(token) > _MAX_TOKEN_LENGTH:
            raise SessionInvalid
        now = self._clock()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT s.session_id, s.last_seen_at, s.expires_at, s.revoked_at, "
                "u.user_id, u.username, u.role, u.store_id, u.active "
                "FROM user_session s JOIN user_account u ON u.user_id = s.user_id "
                "WHERE s.token_hash = %s FOR UPDATE OF s",
                (_token_digest(token),),
            ).fetchone()
            if row is None:
                # Not logged: anyone can send random tokens, and that must not flood the audit log.
                raise SessionInvalid
            session_id, last_seen, expires_at, revoked_at, user_id, name, role, store, active = row

            reason = None
            if revoked_at is not None:
                reason = "revoked"
            elif expires_at <= now:
                reason = "expired"
            elif last_seen + timedelta(minutes=self._s.session_idle_minutes) <= now:
                reason = "idle_timeout"
            elif not active:
                reason = "user_inactive"
            if reason is not None:
                self._audit_and_commit(
                    conn,
                    action="session.rejected",
                    object=f"user_session:{session_id}",
                    user_id=user_id,
                    reason=reason,
                    ip=ip,
                )
                raise SessionInvalid

            conn.execute(
                "UPDATE user_session SET last_seen_at = %s WHERE session_id = %s",
                (now, session_id),
            )
            return Actor(user_id, name, Role(role), store)

    def logout(self, token: str, *, ip: str | None = None) -> None:
        """End a session. Safe to call twice or with an unknown token."""
        if not isinstance(token, str) or not token or len(token) > _MAX_TOKEN_LENGTH:
            return
        now = self._clock()
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE user_session SET revoked_at = %s "
                "WHERE token_hash = %s AND revoked_at IS NULL RETURNING session_id, user_id",
                (now, _token_digest(token)),
            ).fetchone()
            if row is not None:
                audit.record(
                    conn,
                    action="logout",
                    object=f"user_session:{row[0]}",
                    user_id=row[1],
                    ip=ip,
                )

    # ------------------------------------------------------------ authorization

    def authorize(
        self,
        actor: Actor,
        permission: Permission,
        *,
        object: str,  # noqa: A002
        store_id: str | None = None,
        reason: str | None = None,
        ip: str | None = None,
        audit_allowed: bool = True,
    ) -> None:
        """Allow the action or raise PermissionDenied. Both outcomes are audited.

        A refusal is written as `permission.denied` (the permission goes in `reason`). An
        approval is written under the permission's own name, for example `case.decide`.
        Pass `store_id` when the action touches data of one store: staff may only act in
        their own store.
        """
        if not is_allowed(actor.role, permission):
            why = f"{permission.value}: role {actor.role.value} not allowed"
        elif store_id is not None and store_id != actor.store_id:
            why = f"{permission.value}: store mismatch"
        else:
            if audit_allowed:
                self._audit(
                    action=permission.value,
                    object=object,
                    user_id=actor.user_id,
                    reason=reason,
                    ip=ip,
                )
            return
        self._audit(
            action="permission.denied", object=object, user_id=actor.user_id, reason=why, ip=ip
        )
        raise PermissionDenied

    # ---------------------------------------------------------- user management

    def bootstrap_admin(
        self, *, username: str, password: str, store_id: str, ip: str | None = None
    ) -> UUID:
        """Create the first admin of a store. Refused if the store already has an active admin.

        This is the only way in without an existing admin; it is meant to be run once by the
        operator from the command line (see bootstrap.py).
        """
        name = self._valid_username(username)
        store = self._valid_store(store_id)
        validate_password(password, name)
        pw_hash = hash_password(password)
        lock_key = int.from_bytes(hashlib.sha256(f"bootstrap:{store}".encode()).digest()[:8], "big")
        with self._connect() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key >> 1,))
            existing = conn.execute(
                "SELECT count(*) FROM user_account "
                "WHERE store_id = %s AND role = 'admin' AND active",
                (store,),
            ).fetchone()[0]
            if existing:
                self._audit_and_commit(
                    conn,
                    action="user.bootstrap_refused",
                    object=f"store:{store}",
                    reason="store already has an active admin",
                    ip=ip,
                )
                raise Conflict("This store already has an active admin.")
            try:
                user_id = conn.execute(
                    "INSERT INTO user_account (username, role, store_id, password_hash) "
                    "VALUES (%s, 'admin', %s, %s) RETURNING user_id",
                    (name, store, pw_hash),
                ).fetchone()[0]
            except psycopg.errors.UniqueViolation:
                raise Conflict("That username is already taken.") from None
            audit.record(
                conn,
                action="user.bootstrap_admin",
                object=f"user_account:{user_id}",
                user_id=user_id,
                reason=f"store={store}",
                ip=ip,
            )
            return user_id

    def create_user(
        self,
        actor: Actor,
        *,
        username: str,
        password: str,
        role: Role | str,
        store_id: str,
        ip: str | None = None,
    ) -> UUID:
        self.authorize(
            actor,
            Permission.USER_MANAGE,
            object="user_account:new",
            store_id=store_id,
            ip=ip,
            audit_allowed=False,
        )
        name = self._valid_username(username)
        store = self._valid_store(store_id)
        new_role = self._valid_role(role)
        validate_password(password, name)
        pw_hash = hash_password(password)
        with self._connect() as conn:
            try:
                user_id = conn.execute(
                    "INSERT INTO user_account (username, role, store_id, password_hash) "
                    "VALUES (%s, %s, %s, %s) RETURNING user_id",
                    (name, new_role.value, store, pw_hash),
                ).fetchone()[0]
            except psycopg.errors.UniqueViolation:
                raise Conflict("That username is already taken.") from None
            audit.record(
                conn,
                action="user.create",
                object=f"user_account:{user_id}",
                user_id=actor.user_id,
                reason=f"role={new_role.value} store={store}",
                ip=ip,
            )
            return user_id

    def _load_target(self, conn: psycopg.Connection, actor: Actor, user_id: UUID, ip: str | None):
        """Lock and return (role, store_id, active) of the user being changed.

        The caller has already passed the role check; this adds the same-store check without
        revealing whether a user in another store exists.
        """
        row = conn.execute(
            "SELECT role, store_id, active FROM user_account WHERE user_id = %s FOR UPDATE",
            (user_id,),
        ).fetchone()
        if row is None:
            raise NotFound("User not found.")
        role, store_id, active = row
        self.authorize(
            actor,
            Permission.USER_MANAGE,
            object=f"user_account:{user_id}",
            store_id=store_id,
            ip=ip,
            audit_allowed=False,
        )
        return Role(role), store_id, active

    @staticmethod
    def _other_active_admins(conn: psycopg.Connection, store_id: str, user_id: UUID) -> int:
        rows = conn.execute(
            "SELECT user_id FROM user_account "
            "WHERE store_id = %s AND role = 'admin' AND active FOR UPDATE",
            (store_id,),
        ).fetchall()
        return sum(1 for (uid,) in rows if uid != user_id)

    def deactivate_user(self, actor: Actor, user_id: UUID, *, ip: str | None = None) -> None:
        self.authorize(
            actor,
            Permission.USER_MANAGE,
            object=f"user_account:{user_id}",
            ip=ip,
            audit_allowed=False,
        )
        if user_id == actor.user_id:
            raise Conflict("You cannot deactivate your own account.")
        now = self._clock()
        with self._connect() as conn:
            role, store_id, active = self._load_target(conn, actor, user_id, ip)
            if not active:
                return
            if role is Role.ADMIN and self._other_active_admins(conn, store_id, user_id) == 0:
                raise Conflict("A store must keep at least one active admin.")
            conn.execute("UPDATE user_account SET active = false WHERE user_id = %s", (user_id,))
            self._revoke_sessions(conn, user_id, now)
            audit.record(
                conn,
                action="user.deactivate",
                object=f"user_account:{user_id}",
                user_id=actor.user_id,
                ip=ip,
            )

    def change_role(
        self, actor: Actor, user_id: UUID, new_role: Role | str, *, ip: str | None = None
    ) -> None:
        self.authorize(
            actor,
            Permission.USER_MANAGE,
            object=f"user_account:{user_id}",
            ip=ip,
            audit_allowed=False,
        )
        target_role = self._valid_role(new_role)
        if user_id == actor.user_id:
            raise Conflict("You cannot change your own role.")
        with self._connect() as conn:
            role, store_id, active = self._load_target(conn, actor, user_id, ip)
            if role is target_role:
                return
            if (
                role is Role.ADMIN
                and active
                and self._other_active_admins(conn, store_id, user_id) == 0
            ):
                raise Conflict("A store must keep at least one active admin.")
            conn.execute(
                "UPDATE user_account SET role = %s WHERE user_id = %s",
                (target_role.value, user_id),
            )
            audit.record(
                conn,
                action="user.role_change",
                object=f"user_account:{user_id}",
                user_id=actor.user_id,
                reason=f"{role.value}->{target_role.value}",
                ip=ip,
            )

    def change_password(
        self, actor: Actor, old_password: str, new_password: str, *, ip: str | None = None
    ) -> None:
        """Change your own password. All your sessions end, so you must log in again."""
        now = self._clock()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT password_hash, failed_attempts, locked_until FROM user_account "
                "WHERE user_id = %s FOR UPDATE",
                (actor.user_id,),
            ).fetchone()
            if row is None:
                raise NotFound("User not found.")
            pw_hash, attempts, locked_until = row
            who = f"user_account:{actor.user_id}"
            if locked_until is not None and locked_until > now:
                self._audit_and_commit(
                    conn,
                    action="password.change_blocked",
                    object=who,
                    user_id=actor.user_id,
                    reason="account_locked",
                    ip=ip,
                )
                raise AuthenticationFailed
            # A stolen session must not be able to guess the old password without limit,
            # so a wrong old password counts toward the same lockout as a wrong login.
            if not verify_password(pw_hash, old_password):
                self._register_failure(conn, actor.user_id, attempts, now, ip)
                self._audit_and_commit(
                    conn,
                    action="password.change_failed",
                    object=who,
                    user_id=actor.user_id,
                    reason="bad_old_password",
                    ip=ip,
                )
                raise AuthenticationFailed
            validate_password(new_password, actor.username)
            conn.execute(
                "UPDATE user_account SET password_hash = %s, failed_attempts = 0, "
                "locked_until = NULL WHERE user_id = %s",
                (hash_password(new_password), actor.user_id),
            )
            self._revoke_sessions(conn, actor.user_id, now)
            audit.record(conn, action="password.change", object=who, user_id=actor.user_id, ip=ip)

    # ------------------------------------------------------------------ devices

    def list_users(self, actor: Actor, *, ip: str | None = None) -> list[UserView]:
        """The users of the admin's own store, newest first. No password data is ever read."""
        self.authorize(
            actor,
            Permission.USER_MANAGE,
            object=f"store:{actor.store_id}",
            store_id=actor.store_id,
            reason="list users",
            ip=ip,
            audit_allowed=False,
        )
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT user_id, username, role, active, created_at FROM user_account "
                "WHERE store_id = %s ORDER BY created_at DESC, username",
                (actor.store_id,),
            ).fetchall()
        return [UserView(r[0], r[1], Role(r[2]), r[3], r[4]) for r in rows]

    def list_devices(self, actor: Actor, *, ip: str | None = None) -> list[DeviceView]:
        """The devices of the admin's own store, newest first. The public key is not returned."""
        self.authorize(
            actor,
            Permission.DEVICE_MANAGE,
            object=f"store:{actor.store_id}",
            store_id=actor.store_id,
            reason="list devices",
            ip=ip,
            audit_allowed=False,
        )
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT device_id, name, device_type, status, certificate_expiry, created_at "
                "FROM device_registry WHERE store_id = %s ORDER BY created_at DESC, name",
                (actor.store_id,),
            ).fetchall()
        return [DeviceView(*r) for r in rows]

    def register_device(
        self,
        actor: Actor,
        *,
        name: str,
        device_type: str,
        public_key: bytes,
        certificate_expiry: datetime | None = None,
        store_id: str | None = None,
        ip: str | None = None,
    ) -> UUID:
        """Add a device. Give its `store_id` so its events are accepted for that store only; a
        device with no store is refused by the API. An admin registers devices for their own
        store."""
        self.authorize(
            actor,
            Permission.DEVICE_MANAGE,
            object="device:new",
            ip=ip,
            audit_allowed=False,
        )
        if store_id is not None:
            self._valid_store(store_id)
            self.authorize(
                actor,
                Permission.DEVICE_MANAGE,
                object="device:new",
                store_id=store_id,
                ip=ip,
                audit_allowed=False,
            )
        if not isinstance(public_key, bytes) or len(public_key) != 32:
            raise InvalidInput("Device public key must be 32 bytes (Ed25519).")
        try:
            Ed25519PublicKey.from_public_bytes(public_key)
        except ValueError:
            raise InvalidInput("Device public key is not a valid Ed25519 key.") from None
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 64:
            raise InvalidInput("Device name must be 1-64 characters.")
        with self._connect() as conn:
            try:
                device_id = conn.execute(
                    "INSERT INTO device_registry (device_type, name, public_key, "
                    "certificate_expiry, store_id) VALUES (%s, %s, %s, %s, %s) "
                    "RETURNING device_id",
                    (device_type, name.strip(), public_key, certificate_expiry, store_id),
                ).fetchone()[0]
            except psycopg.errors.UniqueViolation:
                raise Conflict("A device with that name already exists.") from None
            except psycopg.errors.CheckViolation:
                raise InvalidInput("Unknown device type.") from None
            audit.record(
                conn,
                action="device.register",
                object=f"device:{device_id}",
                user_id=actor.user_id,
                reason=f"type={device_type} store={store_id}",
                ip=ip,
            )
            return device_id

    def revoke_device(self, actor: Actor, device_id: UUID, *, ip: str | None = None) -> None:
        self.authorize(
            actor,
            Permission.DEVICE_MANAGE,
            object=f"device:{device_id}",
            ip=ip,
            audit_allowed=False,
        )
        with self._connect() as conn:
            found = conn.execute(
                "SELECT store_id FROM device_registry WHERE device_id = %s FOR UPDATE",
                (device_id,),
            ).fetchone()
            if found is None:
                raise NotFound("Device not found.")
            if found[0] is not None:  # an admin only revokes devices of their own store
                self.authorize(
                    actor,
                    Permission.DEVICE_MANAGE,
                    object=f"device:{device_id}",
                    store_id=found[0],
                    ip=ip,
                    audit_allowed=False,
                )
            conn.execute(
                "UPDATE device_registry SET status = 'revoked' WHERE device_id = %s", (device_id,)
            )
            audit.record(
                conn,
                action="device.revoke",
                object=f"device:{device_id}",
                user_id=actor.user_id,
                ip=ip,
            )

    def verify_event(self, event: SignedEvent) -> VerifiedEvent:
        """Accept a device event only if it is genuine, fresh and not seen before.

        Raises EventRejected otherwise; the reason code is written to the audit log.
        """
        now = self._clock()
        skew_ms = self._s.event_clock_skew_seconds * 1000
        now_ms = int(now.timestamp() * 1000)
        target = f"device:{event.device_id}"
        with self._connect() as conn:

            def reject(reason: str) -> None:
                self._audit_and_commit(conn, action="event.rejected", object=target, reason=reason)
                raise EventRejected(reason)

            well_formed = (
                isinstance(event.nonce, str)
                and NONCE_RE.match(event.nonce) is not None
                and isinstance(event.payload, bytes)
                and len(event.payload) <= MAX_PAYLOAD_BYTES
                and isinstance(event.signature, bytes)
                and isinstance(event.ts_ms, int)
                and 0 <= event.ts_ms < 2**62
            )
            if not well_formed:
                reject("bad_format")

            row = conn.execute(
                "SELECT status, public_key, certificate_expiry, store_id, device_type "
                "FROM device_registry WHERE device_id = %s",
                (event.device_id,),
            ).fetchone()
            if row is None or row[1] is None:
                reject("unknown_device")
            status, public_key, cert_expiry, device_store, device_type = row
            if status == "revoked":
                reject("device_revoked")
            if cert_expiry is not None and cert_expiry <= now:
                reject("certificate_expired")
            if abs(now_ms - event.ts_ms) > skew_ms:
                reject("stale_timestamp")

            try:
                Ed25519PublicKey.from_public_bytes(bytes(public_key)).verify(
                    event.signature,
                    signing_input(event.device_id, event.ts_ms, event.nonce, event.payload),
                )
            except (InvalidSignature, ValueError):
                reject("bad_signature")

            # Checked only after the signature, so strangers cannot fill the nonce table.
            fresh = conn.execute(
                "INSERT INTO event_nonce (device_id, nonce, seen_at) VALUES (%s, %s, %s) "
                "ON CONFLICT DO NOTHING RETURNING nonce",
                (event.device_id, event.nonce, now),
            ).fetchone()
            if fresh is None:
                reject("replay")

            return VerifiedEvent(
                device_id=event.device_id,
                ts=datetime.fromtimestamp(event.ts_ms / 1000, UTC),
                nonce=event.nonce,
                payload=event.payload,
                store_id=device_store,
                device_type=device_type,
            )

    # -------------------------------------------------------------- housekeeping

    def purge_expired(self) -> tuple[int, int]:
        """Delete old nonces and long-finished sessions. Returns (nonces, sessions) removed.

        Run this on a schedule. A nonce only matters while its event could still pass the
        time check, which is at most twice the allowed clock difference, so keeping nonces
        for three times that is safe.
        """
        now = self._clock()
        nonce_cutoff = now - timedelta(seconds=3 * self._s.event_clock_skew_seconds)
        session_cutoff = now - _KEEP_ENDED_SESSIONS
        with self._connect() as conn:
            nonces = conn.execute(
                "DELETE FROM event_nonce WHERE seen_at < %s", (nonce_cutoff,)
            ).rowcount
            sessions = conn.execute(
                "DELETE FROM user_session WHERE LEAST(expires_at, COALESCE(revoked_at, expires_at))"
                " < %s",
                (session_cutoff,),
            ).rowcount
        return nonces, sessions
