# Deploying ShelfLedger (Task 14)

One machine, Docker, and (optionally) a camera computer. This page says what each step does and,
at the end, what has **not** been tested.

## What runs where

| Piece | Where | Reachable from |
| --- | --- | --- |
| `postgres` (database) | Docker | this machine only (`127.0.0.1:5432`) |
| `migrate` (applies the schema, then exits) | Docker | nobody; the only container that knows the owner password |
| `api` (API and web app) | Docker | this machine only (`127.0.0.1:8000`); put an HTTPS proxy in front for anything else |
| `jobs` (clean-up, stale sweep, daily audit) | Docker | nobody |
| camera program | the camera computer | talks to the API over https |

`api` and `jobs` connect to the database as `app_user` and `identity_user`, never as the owner.
Every secret comes from `.env`, which is git-ignored and never copied into an image.

## 1. Try the demo (five minutes)

A demo store with fake users and a short camera story, on your own machine. **Never on a store you
really run.**

```bash
python -m shelfledger.ops.setup make-env          # writes .env with random secrets (not shown)
docker compose -f docker-compose.yml -f docker-compose.demo.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.demo.yml exec api shelfledger-demo
```

The last command prints a store name and one password per role, once. Open
<http://127.0.0.1:8000/> and sign in as each role:

| Role | What you will see |
| --- | --- |
| cashier | trolley 1: 2 Lays counted by themselves, 1 Dairy Milk line waiting for you to confirm or fix |
| floor staff | one "wrong rack" alert: a Dairy Milk on the Surf rack |
| reviewer / manager | one "review needed" case: a biscuit pack left the shop without a bill |
| admin | the demo camera |

Everything on the screen was created by a camera program signing events with its own key and
calling the real API, exactly like a real camera. Nothing is charged and nobody is accused. The demo
only runs when `SHELFLEDGER_DEMO=1` (the demo compose file sets it; the normal one never does).
Running it again makes a second, separate store. The demo files turn two-step sign-in off, which is
the only reason the admin can sign in without an authenticator app.

If you leave the demo untouched for four hours, the housekeeping job turns the Lays pick into a
"review needed" case too. That is the normal safety net doing its job.

Stop and wipe everything: `docker compose down -v`.

## 2. A real setup

```bash
python -m shelfledger.ops.setup make-env          # once. Refuses to overwrite an existing .env
python -m shelfledger.ops.setup check-env         # finds mistakes without printing any secret
docker compose up -d --build
docker compose ps                                  # postgres, api, jobs "healthy"; migrate "exited (0)"
curl http://127.0.0.1:8000/readyz                  # {"status":"ok"}
```

Back up **`MFA_ENCRYPTION_KEY`** (in `.env`) somewhere safe. Without it every stored authenticator
secret is unreadable and every manager and admin has to be reset.

Do not change the passwords in `.env` after the first start: the database keeps the ones it was
created with. To change one, `ALTER ROLE` in the database and edit `.env` to match.

### First admin

```bash
docker compose run --rm api shelfledger-bootstrap-admin --username owner --store my-shop
```

It asks for a password twice (hidden). Sign in at <http://127.0.0.1:8000/>; the first sign-in of an
admin asks to set up two-step sign-in with an authenticator app. Then add the other people under
"People".

### Products and racks

Write a CSV (UTF-8; Excel's "CSV UTF-8" is fine):

```csv
barcode,name,price,rack,opening_stock
8961001234567,Lays Masala 30g,50,R1,24
8961007654321,Dairy Milk 40g,120,R2,12
```

```bash
docker compose run --rm -T api shelfledger-catalog import - --store my-shop --dry-run < products.csv
docker compose run --rm -T api shelfledger-catalog import - --store my-shop < products.csv
docker compose run --rm api shelfledger-catalog list --store my-shop --json
```

- It checks the whole file first and saves everything or nothing. Running it twice changes nothing.
- A changed name or price is updated and audited. The **opening stock of an existing rack is never
  rewritten** (the ledger arithmetic starts from it); the tool says so and leaves it.
- One rack holds one product. The same product may stand on several racks.
- `list` prints the `sku_id` and `lane_id` of every product and rack: the camera settings and the
  photo folders for `shelfledger-vision enroll` are named with them.

The tools also work from the host (`pip install -e .`, then `set -a; source .env; set +a`), because
the database is published on `127.0.0.1:5432`.

### Cameras

On the camera computer (Linux, with the camera or a stream):

1. `shelfledger-vision keygen --out camera.key`, which prints a public key.
2. In the web app, an admin adds a device ("Devices") with that public key. The camera belongs to
   the admin's store.
3. Settings, detector model and gallery: see "Camera side (Task 13)" in the README.
4. As a service: copy `edge/shelfledger-camera.service` and `edge/camera.env.example` as described
   at the top of the unit file. It restarts when the picture source is lost (exit code 3) or the
   detector keeps failing (4), and never when the setup is wrong (2) or it was stopped on request (0).

Events waiting to be sent are kept in memory only. If the camera computer loses power or the
program is killed, events the server had not yet received are lost; a normal stop sends what it can
first and says how many were not delivered.

### HTTPS

Do not open port 8000 to a network. Put a TLS proxy in front, for example Caddy on the same machine:

```
shop.example.com {
    reverse_proxy 127.0.0.1:8000
}
```

Behind a proxy the API sees the proxy's address for every request, so the sign-in rate limit would
be shared by everyone. Set `FORWARDED_ALLOW_IPS` in `.env` to the address the proxy connects from
(never `*`: then anyone could claim any address). **This proxy setup is written from the tools'
documentation and was not run.**

### Backup and restore

```bash
docker compose exec -T postgres sh -c 'pg_dump -U "$POSTGRES_USER" -Fc "$POSTGRES_DB"' > shelfledger.dump
```

Keep the dump and `MFA_ENCRYPTION_KEY` (separately). Restore into an empty database with
`pg_restore`. **A restore has not been rehearsed here: try it once on a spare machine before you
rely on it.** The audit log lives in the same database, so it is in the dump.

### Update

```bash
git pull && docker compose up -d --build        # `migrate` runs first, then api and jobs restart
```

### Health

- `GET /healthz` the process is up; `GET /readyz` the database answers.
- `docker compose ps` shows health for postgres, api and jobs. The jobs check goes unhealthy when no
  round finished in 15 minutes.
- `docker compose logs -f jobs` shows one line per round: how many old records were removed, how
  many stale units became review cases, whether the daily audit ran, and which step failed (step
  name and error type only, never data).

## What the jobs do

Every 5 minutes: delete old one-time numbers and long-ended sessions, delete clip references past
their retention date, and turn units that nobody was seen to take away into **review cases** (never
accusations, never charges). Once a day, from `AUDIT_HOUR_UTC` (default 18) on, the stock audit
runs for every store. Without these, expired records would pile up and the daily audit would never
run.

## Troubleshooting

| Sign | Likely cause |
| --- | --- |
| `required variable ... is missing` | `.env` is missing or incomplete: run `check-env` |
| `migrate` fails with a password error | the database was first started with other passwords; see "Do not change the passwords" above |
| `api` exits: "MFA_ENCRYPTION_KEY is not set" | two-step sign-in is required and `.env` has no key |
| port 5432 or 8000 already in use | another program uses it; stop it |
| demo: "two-step sign-in first" | the API was started without `docker-compose.demo.yml` |
| a stale shell variable seems to override `.env` | `docker compose` prefers variables exported in your shell; unset them |

## Not tested here

Written and checked by tests, but **not run on a machine with a Docker daemon**:

- `docker compose build` and the running containers (the image, the read-only file system, the
  health checks). The compose files are validated by `docker compose config` and by tests of what
  they promise; the same commands run natively against a real database in the test suite.
- The HTTPS proxy example and `FORWARDED_ALLOW_IPS`.
- The systemd unit on a real camera computer (its syntax and its command line are checked).
- Backup restore.

If one of these fails for you, the message is the fastest way to a fix; none of them changes how the
ledger or the bills work.
