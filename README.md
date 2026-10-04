# ShelfLedger

Retail system with three modules: trolley auto-billing (M1), wrong-item shelf alerts (M2) and a
stock ledger that links unbilled shelf removals to a checkout (M3). Requirements live in the SRS
(`docs/`). Alerts always say "review needed"; nothing ever charges or accuses a customer
automatically.

**Status: Task 1 (foundation).** Repo scaffold, Postgres schema, least-privilege roles,
append-only audit log, tests and CI. No business logic and no AI yet.

## Layout

```
docs/       SRS, threat model, runbooks
services/   identity, cart (M1), shelf (M2), ledger (M3)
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

## Rules

- No secrets in code. `.env` is git-ignored; CI scans every push with gitleaks.
- No card numbers and no biometric data in any table; tests assert it.
- `person_track` is anonymous: a random ID per visit, nothing that identifies a person.
- Small commits, one task at a time, tests green before the next task.
