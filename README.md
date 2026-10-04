# ShelfLedger

Retail system with three modules: trolley auto-billing (M1), wrong-item shelf alerts (M2) and a
stock ledger that links unbilled shelf removals to a checkout (M3). Requirements live in the SRS
(`docs/`). Alerts always say "review needed"; nothing ever charges or accuses a customer
automatically.

**Status: Task 2 (identity service) done.** On top of the Task 1 foundation (schema, roles,
append-only audit log, CI) there is now login, sessions, roles and permissions, user management,
signed device events and a command to create the first admin. No cart, shelf or ledger logic and
no AI yet.

## Layout

```
docs/       SRS, threat model, runbooks
src/shelfledger/identity/   identity service (Python package)
services/   reserved for the runnable service entry points (cart, shelf, ledger) in later tasks
simulator/  fake events with ground truth
edge/       camera models (later)
web/        dashboards
infra/      db init script, Alembic migrations
tests/
```

## Run locally

Requires Docker, Python 3.11 or newer.

```bash
cp .env.example .env            # then replace every "replace-me" value
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

docker compose up -d --wait     # Postgres 16; creates migration_owner and app_user
set -a; source .env; set +a     # load credentials into this shell

alembic upgrade head            # apply the schema as migration_owner
pytest                          # tests re-create the schema from scratch
ruff check . && ruff format --check .
pip-audit
```

Roll back: `alembic downgrade base`. Stop and wipe the database: `docker compose down -v`.

## Without Docker

Point `PGHOST`/`PGPASSWORD` at any Postgres 16 superuser, export the variables in `.env`, and run
`bash infra/db/init/01-roles.sh` once instead of `docker compose up`. Create the database with
UTF8 encoding (the default in the `postgres:16` image); with `SQL_ASCII` the Python driver returns
bytes instead of text and Alembic fails at connect time.

## Database roles

| Role | Used by | Rights |
| --- | --- | --- |
| `migration_owner` | `alembic` only | Owns the database and every object |
| `app_user` | services | Read and write data; no schema changes; `audit_log` is INSERT and SELECT only |

`audit_log` is append-only twice over: `app_user` has no UPDATE, DELETE or TRUNCATE right, and a
trigger rejects those operations for every role. Never give services the `migration_owner`
credentials.

## Identity service

Python package `shelfledger.identity` (in `src/`). Services use it like this:

```python
from shelfledger.identity import IdentityService, Permission, connect_with

identity = IdentityService(connect_with(APP_DATABASE_URL))
result = identity.login("alice", password, ip=request_ip)  # returns a token and the Actor
actor = identity.authenticate_session(result.token)  # on every later request
identity.authorize(actor, Permission.CASE_DECIDE, object="case:42", store_id="s1")
```

Create the first admin of a store once, from the command line (the password is typed at a hidden
prompt):

```bash
set -a; source .env; set +a
shelfledger-bootstrap-admin --username owner1 --store s1
```

What is enforced:

| Area | Rule |
| --- | --- |
| Passwords | Argon2id, 12 to 128 characters, common and username-based passwords refused |
| Lockout | 5 wrong passwords lock the account for 15 minutes; parallel guessing cannot beat it |
| Login errors | Same message for wrong password, unknown user, locked and inactive accounts |
| Sessions | Random 256-bit token, only its hash is stored; 8 hours maximum, 30 minutes idle |
| Permissions | Deny by default; exact role table in `roles.py`; staff act only in their own store |
| Separation of duties | Admin cannot see evidence or decide cases; ML engineer sees no customer data |
| Audit | Logins, failures, refusals, user changes and device events all go to `audit_log` |
| Device events | Ed25519 signature over device, time, one-time nonce and payload; replays refused |

Not included yet (planned): two-factor login (MFA), admin password reset with forced change at
next login, and a separate database role for the identity service so other services cannot read
password hashes.

## Rules

- No secrets in code. `.env` is git-ignored; CI scans every push with gitleaks.
- No card numbers and no biometric data in any table; tests assert it.
- `person_track` is anonymous: a random ID per visit, nothing that identifies a person.
- Small commits, one task at a time, tests green before the next task.
