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

from shelfledger.identity import audit, mfa
from shelfledger.identity.db import ConnectionFactory
from shelfledger.identity.errors import (
    AuthenticationFailed,
    Conflict,
    EventRejected,
    InvalidInput,
    MfaRequired,
    NotFound,
    PasswordPolicyError,
    PermissionDenied,
    SessionInvalid,
    SetupRequired,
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
    MfaSetup,
    MfaStatus,
    TemporaryPassword,
    UserView,
)
from shelfledger.identity.passwords import (
    burn_time,
    generate_temporary_password,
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
        mfa_key: bytes | None = None,
    ) -> None:
        self._connect = connect
        self._s = settings or IdentitySettings()
        self._clock = clock
        # 32 bytes that seal the authenticator secrets in the database. Without it two-step
        # sign-in cannot be set up, and accounts that already use it cannot sign in (fail closed).
        if mfa_key is not None and len(mfa_key) != 32:
            raise ValueError("mfa_key must be exactly 32 bytes.")
        self._mfa_key = mfa_key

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

    def _pending(self, role: Role, must_change: bool, mfa_enabled: bool) -> tuple[str, ...]:
        pending = []
        if must_change:
            pending.append("password_change")
        if role in self._s.mfa_required_roles and not mfa_enabled:
            pending.append("mfa_setup")
        return tuple(pending)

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

    def login(
        self, username: str, password: str, *, code: str | None = None, ip: str | None = None
    ) -> LoginResult:
        """Sign in. If the account uses two-step sign-in, `code` is a 6-digit code from the
        authenticator app or one of the recovery codes; without it MfaRequired is raised (only
        after the password was right, so a wrong password never reveals whether it is on)."""
        now = self._clock()
        name = self._clean_username(username)[:64]
        with self._connect() as conn:
            # The row lock makes concurrent guesses for one account take turns, so the
            # failed-attempt counter is exact and parallel guessing cannot beat the lockout.
            row = conn.execute(
                "SELECT user_id, username, role, store_id, password_hash, active, "
                "failed_attempts, locked_until, must_change_password, password_expires_at, "
                "mfa_enabled FROM user_account WHERE username = %s FOR UPDATE",
                (name,),
            ).fetchone()

            if row is None:
                burn_time(password)
                # The typed name is not logged: people sometimes type a password into this box.
                self._audit_and_commit(
                    conn, action="login.failed", object="login", reason="unknown_user", ip=ip
                )
                raise AuthenticationFailed

            (
                user_id,
                db_username,
                role,
                store_id,
                pw_hash,
                active,
                attempts,
                locked_until,
                must_change,
                password_expires_at,
                mfa_on,
            ) = row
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

            if password_expires_at is not None and password_expires_at <= now:
                # an admin's temporary password that nobody used in time: ask the admin again
                self._audit_and_commit(
                    conn,
                    action="login.failed",
                    object=who,
                    user_id=user_id,
                    reason="temporary_password_expired",
                    ip=ip,
                )
                raise AuthenticationFailed

            if mfa_on:
                if code is None or not str(code).strip():
                    self._audit_and_commit(
                        conn,
                        action="login.mfa_required",
                        object=who,
                        user_id=user_id,
                        ip=ip,
                    )
                    raise MfaRequired
                if not self._check_second_step(conn, user_id, code, now, ip):
                    self._register_failure(conn, user_id, attempts, now, ip)
                    self._audit_and_commit(
                        conn,
                        action="login.failed",
                        object=who,
                        user_id=user_id,
                        reason="bad_mfa_code",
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
            actor = Actor(
                user_id,
                db_username,
                Role(role),
                store_id,
                self._pending(Role(role), must_change, mfa_on),
            )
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
                "u.user_id, u.username, u.role, u.store_id, u.active, "
                "u.must_change_password, u.mfa_enabled "
                "FROM user_session s JOIN user_account u ON u.user_id = s.user_id "
                "WHERE s.token_hash = %s FOR UPDATE OF s",
                (_token_digest(token),),
            ).fetchone()
            if row is None:
                # Not logged: anyone can send random tokens, and that must not flood the audit log.
                raise SessionInvalid
            (
                session_id,
                last_seen,
                expires_at,
                revoked_at,
                user_id,
                name,
                role,
                store,
                active,
                must_change,
                mfa_on,
            ) = row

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
            return Actor(
                user_id, name, Role(role), store, self._pending(Role(role), must_change, mfa_on)
            )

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
        setup_pending = bool(actor.pending)
        if setup_pending:
            why = f"{permission.value}: setup pending ({','.join(actor.pending)})"
        elif not is_allowed(actor.role, permission):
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
        raise SetupRequired if setup_pending else PermissionDenied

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
        temporary: bool = False,
        ip: str | None = None,
    ) -> UUID:
        """Add a user. With `temporary=True` the password is one the admin chose or read out, so
        the person must pick their own at first sign-in (within `temp_password_hours`)."""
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
                    "INSERT INTO user_account (username, role, store_id, password_hash, "
                    "must_change_password, password_expires_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s) RETURNING user_id",
                    (
                        name,
                        new_role.value,
                        store,
                        pw_hash,
                        temporary,
                        self._clock() + timedelta(hours=self._s.temp_password_hours)
                        if temporary
                        else None,
                    ),
                ).fetchone()[0]
            except psycopg.errors.UniqueViolation:
                raise Conflict("That username is already taken.") from None
            audit.record(
                conn,
                action="user.create",
                object=f"user_account:{user_id}",
                user_id=actor.user_id,
                reason=f"role={new_role.value} store={store}"
                + (" temporary password" if temporary else ""),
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

    def _reauthenticate(
        self,
        conn: psycopg.Connection,
        actor: Actor,
        password: str,
        now: datetime,
        ip: str | None,
        *,
        what: str,
        code: str | None = None,
        need_code: bool = False,
    ) -> tuple[str, bool]:
        """Check the password (and, when asked, a code) of someone who is already signed in,
        before a sensitive change. Returns (password_hash, mfa_enabled) of the locked row.

        A stolen session must not be able to guess the password or a code without limit, so a
        wrong value counts toward the same lockout as a wrong login. Failures are committed
        before the error is raised so they survive the rollback.
        """
        row = conn.execute(
            "SELECT password_hash, failed_attempts, locked_until, mfa_enabled FROM user_account "
            "WHERE user_id = %s FOR UPDATE",
            (actor.user_id,),
        ).fetchone()
        if row is None:
            raise NotFound("User not found.")
        pw_hash, attempts, locked_until, mfa_on = row
        who = f"user_account:{actor.user_id}"
        if locked_until is not None and locked_until > now:
            self._audit_and_commit(
                conn,
                action=f"{what}_blocked",
                object=who,
                user_id=actor.user_id,
                reason="account_locked",
                ip=ip,
            )
            raise AuthenticationFailed
        if not verify_password(pw_hash, password):
            self._register_failure(conn, actor.user_id, attempts, now, ip)
            self._audit_and_commit(
                conn,
                action=f"{what}_failed",
                object=who,
                user_id=actor.user_id,
                reason="bad_old_password" if what == "password.change" else "bad_password",
                ip=ip,
            )
            raise AuthenticationFailed
        if (
            need_code
            and mfa_on
            and not self._check_second_step(conn, actor.user_id, code or "", now, ip)
        ):
            self._register_failure(conn, actor.user_id, attempts, now, ip)
            self._audit_and_commit(
                conn,
                action=f"{what}_failed",
                object=who,
                user_id=actor.user_id,
                reason="bad_mfa_code",
                ip=ip,
            )
            raise AuthenticationFailed
        return pw_hash, mfa_on

    def change_password(
        self, actor: Actor, old_password: str, new_password: str, *, ip: str | None = None
    ) -> None:
        """Change your own password. All your sessions end, so you must log in again."""
        now = self._clock()
        with self._connect() as conn:
            pw_hash, _ = self._reauthenticate(
                conn, actor, old_password, now, ip, what="password.change"
            )
            validate_password(new_password, actor.username)
            if verify_password(pw_hash, new_password):
                raise PasswordPolicyError("Choose a password different from your current one.")
            conn.execute(
                "UPDATE user_account SET password_hash = %s, failed_attempts = 0, "
                "locked_until = NULL, must_change_password = false, password_expires_at = NULL "
                "WHERE user_id = %s",
                (hash_password(new_password), actor.user_id),
            )
            self._revoke_sessions(conn, actor.user_id, now)
            audit.record(
                conn,
                action="password.change",
                object=f"user_account:{actor.user_id}",
                user_id=actor.user_id,
                ip=ip,
            )

    def reset_password(
        self, actor: Actor, user_id: UUID, *, ip: str | None = None
    ) -> TemporaryPassword:
        """An admin gives someone a temporary password, for when they forgot theirs.

        The person must choose their own at first sign-in, before the temporary one expires.
        Their sessions end and a lockout is lifted. The admin sees the temporary password once
        and never learns the one the person picks.
        """
        self.authorize(
            actor,
            Permission.USER_MANAGE,
            object=f"user_account:{user_id}",
            ip=ip,
            audit_allowed=False,
        )
        if user_id == actor.user_id:
            raise Conflict("Use 'Change password' for your own account.")
        now = self._clock()
        with self._connect() as conn:
            _, store_id, active = self._load_target(conn, actor, user_id, ip)
            if not active:
                raise Conflict("That account is stopped. Nobody can sign in with it.")
            username = conn.execute(
                "SELECT username FROM user_account WHERE user_id = %s", (user_id,)
            ).fetchone()[0]
            temp = generate_temporary_password(username)
            expires = now + timedelta(hours=self._s.temp_password_hours)
            conn.execute(
                "UPDATE user_account SET password_hash = %s, must_change_password = true, "
                "password_expires_at = %s, failed_attempts = 0, locked_until = NULL "
                "WHERE user_id = %s",
                (hash_password(temp), expires, user_id),
            )
            self._revoke_sessions(conn, user_id, now)
            audit.record(
                conn,
                action="password.reset",
                object=f"user_account:{user_id}",
                user_id=actor.user_id,
                reason=f"temporary password until {expires.isoformat()}",
                ip=ip,
            )
        return TemporaryPassword(temp, expires)

    # --------------------------------------------------------- two-step sign-in

    def _check_second_step(
        self, conn: psycopg.Connection, user_id: UUID, code: str, now: datetime, ip: str | None
    ) -> bool:
        """True if `code` is a fresh authenticator code or an unused recovery code of this user.

        An authenticator code works once: its time step must be newer than the last one
        accepted, so a code seen over a shoulder cannot be replayed. A recovery code is used up.
        Fails closed when the secret cannot be opened.
        """
        typed_code = mfa.clean_code(code)
        if typed_code is not None:
            row = conn.execute(
                "SELECT secret_sealed, last_step FROM user_mfa "
                "WHERE user_id = %s AND confirmed_at IS NOT NULL FOR UPDATE",
                (user_id,),
            ).fetchone()
            if row is None or self._mfa_key is None:
                return False
            try:
                secret = mfa.unseal(self._mfa_key, bytes(row[0]), user_id.bytes)
            except mfa.SecretUnreadable:
                audit.record(
                    conn,
                    action="mfa.secret_unreadable",
                    object=f"user_account:{user_id}",
                    user_id=user_id,
                    ip=ip,
                )
                return False
            step = mfa.matching_step(secret, typed_code, now.timestamp())
            if step is None or step <= row[1]:
                return False
            conn.execute("UPDATE user_mfa SET last_step = %s WHERE user_id = %s", (step, user_id))
            return True
        recovery = mfa.clean_recovery_code(code)
        if recovery is None:
            return False
        used = conn.execute(
            "UPDATE mfa_recovery_code SET used_at = %s "
            "WHERE user_id = %s AND code_hash = %s AND used_at IS NULL RETURNING 1",
            (now, user_id, mfa.recovery_digest(recovery)),
        ).fetchone()
        if used is None:
            return False
        left = conn.execute(
            "SELECT count(*) FROM mfa_recovery_code WHERE user_id = %s AND used_at IS NULL",
            (user_id,),
        ).fetchone()[0]
        audit.record(
            conn,
            action="mfa.recovery_used",
            object=f"user_account:{user_id}",
            user_id=user_id,
            reason=f"{left} recovery codes left",
            ip=ip,
        )
        return True

    def _store_recovery_codes(
        self, conn: psycopg.Connection, user_id: UUID, now: datetime
    ) -> list[str]:
        conn.execute("DELETE FROM mfa_recovery_code WHERE user_id = %s", (user_id,))
        codes = mfa.new_recovery_codes()
        for item in codes:
            conn.execute(
                "INSERT INTO mfa_recovery_code (user_id, code_hash, created_at) "
                "VALUES (%s, %s, %s)",
                (user_id, mfa.recovery_digest(item), now),
            )
        return codes

    def mfa_status(self, actor: Actor) -> MfaStatus:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT mfa_enabled FROM user_account WHERE user_id = %s", (actor.user_id,)
            ).fetchone()
            if row is None:
                raise NotFound("User not found.")
            left = conn.execute(
                "SELECT count(*) FROM mfa_recovery_code WHERE user_id = %s AND used_at IS NULL",
                (actor.user_id,),
            ).fetchone()[0]
        return MfaStatus(
            enabled=row[0],
            required=actor.role in self._s.mfa_required_roles,
            recovery_codes_left=left,
        )

    def mfa_begin(self, actor: Actor, password: str, *, ip: str | None = None) -> MfaSetup:
        """Start setting up two-step sign-in: needs your password, returns the secret to type or
        scan into an authenticator app. Nothing changes at sign-in until `mfa_confirm`."""
        if self._mfa_key is None:
            raise InvalidInput("Two-step sign-in is not switched on for this system.")
        now = self._clock()
        with self._connect() as conn:
            _, already = self._reauthenticate(conn, actor, password, now, ip, what="mfa.setup")
            if already:
                raise Conflict("Two-step sign-in is already on.")
            secret = mfa.new_secret()
            sealed = mfa.seal(self._mfa_key, secret, actor.user_id.bytes)
            conn.execute(
                "INSERT INTO user_mfa (user_id, secret_sealed, created_at) VALUES (%s, %s, %s) "
                "ON CONFLICT (user_id) DO UPDATE SET secret_sealed = EXCLUDED.secret_sealed, "
                "confirmed_at = NULL, last_step = 0, created_at = EXCLUDED.created_at",
                (actor.user_id, sealed, now),
            )
            audit.record(
                conn,
                action="mfa.setup_started",
                object=f"user_account:{actor.user_id}",
                user_id=actor.user_id,
                ip=ip,
            )
        return MfaSetup(
            mfa.group_text(mfa.secret_text(secret)), mfa.otpauth_uri(secret, actor.username)
        )

    def mfa_confirm(self, actor: Actor, code: str, *, ip: str | None = None) -> list[str]:
        """Finish setup with a code from the app. Turns two-step sign-in on and returns the
        recovery codes, shown once. A wrong code counts toward the lockout."""
        if self._mfa_key is None:
            raise InvalidInput("Two-step sign-in is not switched on for this system.")
        now = self._clock()
        who = f"user_account:{actor.user_id}"
        with self._connect() as conn:
            account = conn.execute(
                "SELECT failed_attempts, locked_until, mfa_enabled FROM user_account "
                "WHERE user_id = %s FOR UPDATE",
                (actor.user_id,),
            ).fetchone()
            if account is None:
                raise NotFound("User not found.")
            attempts, locked_until, already = account
            if locked_until is not None and locked_until > now:
                self._audit_and_commit(
                    conn,
                    action="mfa.confirm_blocked",
                    object=who,
                    user_id=actor.user_id,
                    reason="account_locked",
                    ip=ip,
                )
                raise AuthenticationFailed
            if already:
                raise Conflict("Two-step sign-in is already on.")
            row = conn.execute(
                "SELECT secret_sealed FROM user_mfa WHERE user_id = %s "
                "AND confirmed_at IS NULL FOR UPDATE",
                (actor.user_id,),
            ).fetchone()
            if row is None:
                raise Conflict("Start the setup first.")
            try:
                secret = mfa.unseal(self._mfa_key, bytes(row[0]), actor.user_id.bytes)
            except mfa.SecretUnreadable:
                raise Conflict("Start the setup again.") from None
            step = mfa.matching_step(secret, code, now.timestamp())
            if step is None:
                self._register_failure(conn, actor.user_id, attempts, now, ip)
                self._audit_and_commit(
                    conn,
                    action="mfa.confirm_failed",
                    object=who,
                    user_id=actor.user_id,
                    reason="bad_mfa_code",
                    ip=ip,
                )
                raise AuthenticationFailed
            conn.execute(
                "UPDATE user_mfa SET confirmed_at = %s, last_step = %s WHERE user_id = %s",
                (now, step, actor.user_id),
            )
            conn.execute(
                "UPDATE user_account SET mfa_enabled = true, failed_attempts = 0, "
                "locked_until = NULL WHERE user_id = %s",
                (actor.user_id,),
            )
            codes = self._store_recovery_codes(conn, actor.user_id, now)
            audit.record(conn, action="mfa.enabled", object=who, user_id=actor.user_id, ip=ip)
        return codes

    def mfa_disable(self, actor: Actor, password: str, code: str, *, ip: str | None = None) -> None:
        """Turn your own two-step sign-in off (password and a current code needed). Refused for
        roles that must keep it on."""
        if actor.role in self._s.mfa_required_roles:
            raise Conflict("Your role must keep two-step sign-in on.")
        now = self._clock()
        with self._connect() as conn:
            _, enabled = self._reauthenticate(
                conn, actor, password, now, ip, what="mfa.disable", code=code, need_code=True
            )
            if not enabled:
                raise Conflict("Two-step sign-in is not on.")
            self._drop_mfa(conn, actor.user_id)
            audit.record(
                conn,
                action="mfa.disabled",
                object=f"user_account:{actor.user_id}",
                user_id=actor.user_id,
                ip=ip,
            )

    def mfa_new_recovery_codes(
        self, actor: Actor, password: str, code: str, *, ip: str | None = None
    ) -> list[str]:
        """Replace your recovery codes (password and a current code needed). The old ones stop
        working."""
        now = self._clock()
        with self._connect() as conn:
            _, enabled = self._reauthenticate(
                conn, actor, password, now, ip, what="mfa.recovery", code=code, need_code=True
            )
            if not enabled:
                raise Conflict("Two-step sign-in is not on.")
            codes = self._store_recovery_codes(conn, actor.user_id, now)
            audit.record(
                conn,
                action="mfa.recovery_renewed",
                object=f"user_account:{actor.user_id}",
                user_id=actor.user_id,
                ip=ip,
            )
        return codes

    @staticmethod
    def _drop_mfa(conn: psycopg.Connection, user_id: UUID) -> None:
        conn.execute("DELETE FROM mfa_recovery_code WHERE user_id = %s", (user_id,))
        conn.execute("DELETE FROM user_mfa WHERE user_id = %s", (user_id,))
        conn.execute("UPDATE user_account SET mfa_enabled = false WHERE user_id = %s", (user_id,))

    def reset_mfa(self, actor: Actor, user_id: UUID, *, ip: str | None = None) -> None:
        """An admin switches off someone else's two-step sign-in (lost phone and no recovery
        codes). Their sessions end. If their role needs it they must set it up again at next
        sign-in, before they can do anything else."""
        self.authorize(
            actor,
            Permission.USER_MANAGE,
            object=f"user_account:{user_id}",
            ip=ip,
            audit_allowed=False,
        )
        if user_id == actor.user_id:
            raise Conflict("Ask another admin to reset your two-step sign-in.")
        now = self._clock()
        with self._connect() as conn:
            self._load_target(conn, actor, user_id, ip)
            self._drop_mfa(conn, user_id)
            self._revoke_sessions(conn, user_id, now)
            audit.record(
                conn,
                action="mfa.reset",
                object=f"user_account:{user_id}",
                user_id=actor.user_id,
                ip=ip,
            )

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
                "SELECT user_id, username, role, active, created_at, mfa_enabled FROM user_account "
                "WHERE store_id = %s ORDER BY created_at DESC, username",
                (actor.store_id,),
            ).fetchall()
        return [UserView(r[0], r[1], Role(r[2]), r[3], r[4], r[5]) for r in rows]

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
