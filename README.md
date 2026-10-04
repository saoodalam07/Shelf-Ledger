# ShelfLedger

Retail system with three modules: trolley auto-billing (M1), wrong-item shelf alerts (M2) and a
stock ledger that links unbilled shelf removals to a checkout (M3). Requirements live in the SRS
(`docs/`). Alerts always say "review needed"; nothing ever charges or accuses a customer
automatically.

**Status: Task 3 (ledger core) done.** On top of the foundation (Task 1) and the identity service
(Task 2) there is now the stock arithmetic (godown and rack), the life of every missing unit, the
exit-line review case and the daily audit. No camera, tracker or cart logic and no AI yet; those
come next and are tested first against a simulator.

## Layout

```
docs/       SRS, threat model, runbooks
src/shelfledger/identity/   identity service (Python package)
src/shelfledger/ledger/     ledger service: stock, entries, cases, daily audit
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

## Ledger service

Python package `shelfledger.ledger`. Two places hold stock, and the audit checks them against
each other.

```
godown          = received - restocked + pulled back - written off
shelf expected  = opening + restocked - pulled back - written off - sold
gap             = shelf expected - shelf counted by the camera
unexplained     = gap - units still open in the ledger        (should be 0)
```

Example: 1000 in the godown, 100 moved to the rack, 30 sold gives godown 900, rack 70, total 970.

Every unit that leaves a rack becomes one ledger entry with a short list of the people who might
have taken it (anonymous tracks, ranked):

| State | Meaning | Becomes this when |
| --- | --- | --- |
| Pending | picked, not billed yet | the camera sees the count drop |
| Cleared | billed | a bill is recorded for one of its candidates |
| Returned | back on its own rack | a person puts it back, or staff move a misplaced one back |
| Misplaced | left on the wrong rack, still in the store | it is found on another product's lane |
| OpenCase | not billed when the person left | the most likely candidate crosses the exit line, or the daily audit finds it unresolved for 4 hours |

Nothing is charged or flagged while a person is shopping. A review case is always worded
"review needed, this is a check, not a finding". The database refuses impossible state changes
(for example Cleared back to Pending), and stock movements and audit results can only be added,
never edited or deleted. Movement time is the server's clock, so history cannot be back-dated.
Stock is received and written off only by a manager; floor staff and managers restock racks.

Assumptions of this version: counts start from the opening stock of each lane and POS sales are
recorded from go-live; a bill clears units only when the paying customer's tracks are given
(otherwise a stranger's bill could clear someone else's unit, and the audit reports a mismatch).

## Rules

- No secrets in code. `.env` is git-ignored; CI scans every push with gitleaks.
- No card numbers and no biometric data in any table; tests assert it.
- `person_track` is anonymous: a random ID per visit, nothing that identifies a person.
- Small commits, one task at a time, tests green before the next task.
