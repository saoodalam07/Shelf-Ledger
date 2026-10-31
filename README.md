# ShelfLedger

Retail system with three modules: trolley auto-billing (M1), wrong-item shelf alerts (M2) and a
stock ledger that links unbilled shelf removals to a checkout (M3). Requirements live in the SRS
(`docs/`). Alerts always say "review needed"; nothing ever charges or accuses a customer
automatically.

**Status: Task 14 (deploy and demo) done.** `docker compose up` starts the database, the
migrations, the API and the housekeeping jobs; `shelfledger-demo` fills a fake store you can click
through; `shelfledger-catalog` loads your products and racks from a CSV; the camera has a systemd
service. See "Deploy and demo (Task 14)" below and `docs/deploy.md`. The Docker image itself has
**not been built on a machine with Docker yet** (details in `docs/deploy.md`). Before that, Task 13
(the camera side): a program, `shelfledger-vision`, watches a camera or a
video, follows people and packets, and sends the same signed events the simulator sends. It is
built and tested on made-up scenes; **how accurate it is on your real shelves is not known until
you measure it** with the tools in this repo (see "Camera side" below). Before that, Task 12
(security hardening): managers and admins now sign in with a second step (a
6-digit code from an authenticator app, with one-use recovery codes), admins can give a forgetful
person a temporary password they must replace at first sign-in, and the identity service has its own
database role, so a flaw in carts, cases, the ledger or alerts cannot read passwords, sessions,
device keys or two-step secrets. Before that, Task 11 (web screens): The HTTP API now has a browser front end at `/app/`: cashier,
reviewer, manager, floor staff and admin screens, in English and Roman Urdu. Behind it, the API: cashier, guard, reviewer,
manager, staff and camera routes talk to the services over HTTP. Sign-in and roles are checked on every
route, errors are safe (no secrets, no echoed input), cameras send signed events, and every route
is tested for allowed roles, denied roles, bad input and wording. The camera side (Task 13) reports
through the same signed device door as the simulator.

## Layout

```
docs/       SRS, threat model, runbooks
src/shelfledger/identity/   identity service (Python package)
src/shelfledger/ledger/     ledger service: stock, entries, cases, daily audit
src/shelfledger/cases/      case service: look at a review case and close it
src/shelfledger/carts/      cart service: the live bill of a trolley, from camera to payment
src/shelfledger/alerts/     shelf alert service: a product on the wrong rack, and who moves it back
src/shelfledger/api/        HTTP API (FastAPI): thin layer over the services above
src/shelfledger/api/static/ web app (plain ES modules, no build step), served at /app/
src/shelfledger/simulator/  fake store, people and sensors, plus the referee
src/shelfledger/vision/     camera side: detect, track, recognise, sign and send; measuring tools
edge/       the camera computer: systemd unit and settings example
src/shelfledger/ops/        catalog CSV tool, scheduled jobs, demo store, .env maker and checker
src/shelfledger/testkit/    test kit: zone-drawing page, photo and truth-file helpers, detector training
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
| `app_user` | business services (carts, cases, ledger, alerts) | Read and write business data; no schema changes; `audit_log` is INSERT and SELECT only; of `user_account` only `user_id, username, role, store_id, active, created_at` can be read, nothing written; no access to sessions, device keys, nonces or two-step tables |
| `identity_user` | the identity service only | Passwords, sessions, device keys, nonces, two-step secrets and recovery codes; INSERT on `audit_log`; nothing else |

`audit_log` is append-only twice over: `app_user` has no UPDATE, DELETE or TRUNCATE right, and a
trigger rejects those operations for every role. Never give services the `migration_owner`
credentials. `infra/db/init/01-roles.sh` (needs `IDENTITY_USER_PASSWORD`) must run before migration 0009,
which refuses to run if `identity_user` does not exist.

## Identity service

Python package `shelfledger.identity` (in `src/`). Services use it like this:

```python
from shelfledger.identity import IdentityService, Permission, connect_with

identity = IdentityService(connect_with(IDENTITY_DATABASE_URL), mfa_key=MFA_KEY)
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

### Two-step sign-in, temporary passwords and the identity role (Task 12)

| Area | Rule |
| --- | --- |
| Two-step codes | RFC 6238 (SHA-1, 6 digits, 30 s), any authenticator app; a phone up to one step fast or slow still works; a code works once (its time step must be newer than the last one accepted) |
| Secret at rest | AES-256-GCM with a key from `MFA_ENCRYPTION_KEY` (never in the database), bound to the owner's user id so it cannot be copied onto another row; if the key is missing or wrong, sign-in with a code fails closed |
| Recovery codes | 8 one-use codes (50 bits each), stored only as hashes, shown once; they still work if the key is lost |
| Sign-in | Password first. If two-step is on and no code is sent the answer is `mfa_required` (only after the password was right, so a wrong password never reveals it). A wrong code counts toward the same lockout as a wrong password |
| Who must use it | `IdentitySettings.mfa_required_roles`; `shelfledger-api` makes it manager and admin unless `SHELFLEDGER_MFA_REQUIRED=0`. Until set up, the session can only finish setup: every permission check answers `setup_required` |
| Own account | `GET /v1/me/mfa`, `POST /v1/me/mfa/setup` (password), `/confirm` (code, returns recovery codes), `/disable` (password and code; refused for required roles), `/recovery-codes` (password and code) |
| Admin reset | `POST /v1/admin/users/{id}/reset-password` gives a temporary password (shown once, valid `temp_password_hours` = 24, ends the person's sessions, lifts a lockout); the person must choose their own at the next sign-in. Users added by an admin start the same way unless `temporary_password` is false. `POST .../reset-mfa` switches someone's two-step off (lost phone), ends their sessions. Never for yourself or another store |
| Passwords | A new password must differ from the current one |

Make the key once: `shelfledger-make-mfa-key`. Keep it secret, out of git, and back it up.

Limits to know: setup shows the key as text and an `otpauth://` link, not a QR code (no
third-party code is loaded by the web app); time-based codes need the server clock to be right;
an admin who loses both phone and recovery codes needs another admin to reset them.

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

### Put-backs

The camera seeing a person put an item back is the first witness (`record_return`). When it misses
that, the rack count is a second witness: if the count of a lane rises and Pending units of that
lane are waiting, `ingest_shelf_event` may mark them Returned, but only when all of this holds, so
a doubtful rise can leave a review open but can never hide a missing unit:

- no restock was recorded on the lane in the last 15 minutes (a restock explains a rise);
- exactly one person clearly stood at the rack: no tie for first place, and everyone else scored
  at most half of their score (`rise_dominance`);
- that person is the single most likely taker of the units, with no tie, and the units are still
  Pending (units already in a review case are left for a person);
- at most as many units return as the count rose, and a put-back that the camera already settled
  a moment ago (or the other way round, within 2 minutes) is one unit, not two: the second report
  only marks the first as agreed with.

Every doubtful rise is written to the audit log (`ledger.ambiguous`, with the reason), and every
settled unit records that the rack count did it. `LedgerSettings(rise_confirm=False)` turns this
off, so only the camera's own put-back counts. A unit left on the wrong rack is still handled by
the misplaced flow, and staff still return it.

### Track handoff

Trackers sometimes lose a person and start a fresh anonymous track a few seconds later. Units
taken on the lost track would never reach the exit line, and a bill or a put-back on the new track
would not find them. `hand_off(old_track, new_track, ts)` records that the new track continues the
old one. It holds two random track IDs and a time: no name, no face, no link across visits.

Once linked, the whole visit counts as one person for the exit review, for a bill, for a camera
put-back, for the rack-count put-back and for the cart's second witness. Nothing else changes: the
tie rules, "review needed" wording and the rule that units wait while another candidate is still
in the shop all work on the visit as a whole.

The database keeps the rules whoever asks: a track continues at most one other and is continued by
at most one; both tracks are in one store; the new one is not older; a person who already left
through the exit does not continue; chains never loop; handoffs are append-only (the app can add
and read them, never change or delete; only purging a track removes its handoff).

Only call `hand_off` when the tracker is sure. A wrong handoff can put a review on the wrong
person, which a security reviewer then checks; the simulator counts these (`handoffs_wrong`).

## Case service

Python package `shelfledger.cases`. When a person leaves with unbilled units the ledger opens a
**case** ("review needed"). The case now carries what a reviewer needs:

- what was taken, how many, from which rack, and at what time;
- when the person crossed the exit line;
- **which camera minutes to watch**: one clip window around every pick-up (the camera over that
  rack) and one around the exit line, each with a start and an end time. A clip is a reference and
  a time window; the video itself comes from the camera in a later task. Every clip expires
  (30 days by default, `LedgerSettings.evidence_days`) and `purge_expired_evidence` removes it;
- a note when the camera could not tell people apart, and a note that no put-back or
  wrong-rack record exists for these units. Anonymous tracks are never shown.

```
Open  -> InReview  -> Closed     paid_after_check   the customer paid
                   -> Dismissed  false_alarm        nothing was wrong
                   -> Confirmed  loss_confirmed     the units are really missing
Open  -> Closed                  a bill for the flagged person closes it by itself
```

How a case is closed:

- **The person pays at the exit.** The bill clears the flagged units and the case closes by
  itself. Only units whose most likely taker is the payer are settled, so a stranger's bill can
  never close someone else's case, and a payer's own flagged units are settled before anything
  else. A reviewer can also close a case with a named bill; the bill must pay for every open unit
  and cannot be used twice.
- **False alarm.** The units count as back on the rack. When the camera count shows them again,
  the daily audit agrees again.
- **Loss confirmed.** The units stay as explained losses until a manager writes them off. The
  case says that units are missing; it never names or accuses a person.

Rules: only `reviewer` and `manager` can see, take and decide cases, and only in their own store;
strangers cannot tell a missing case from a real one. A case must be taken (`start_review`)
before it can be decided, two people cannot take or decide it at once, and every decision needs a
written reason of 3 to 500 characters. The database refuses impossible changes (a closed case
never changes again) and the audit log records who viewed the case, who looked at the evidence,
who decided and why.

## Cart service

Python package `shelfledger.carts`. Every trolley has a number. A cart follows that trolley:

```
Open (camera builds the bill) -> Finalised (cashier generated it) -> Paid -> Closed
Open -> Manual (cashier scans everything, camera reports are ignored; cannot go back)
Finalised -> Open / Manual   the cashier reopens it, with a reason, before payment
Open / Manual / Finalised -> Closed   a cancellation, with a reason
```

```python
from shelfledger.carts import CartService

carts = CartService(connect_with(APP_DATABASE_URL), identity, ledger)
cart = carts.open_cart(cashier, "s1", trolley_no=4)
carts.link_track(cart, track_id)  # the camera ties a person to the trolley
carts.camera_add(cart, sku_id, 2, confidence=0.93)  # the trolley camera saw 2 units go in
carts.camera_remove(cart, sku_id, 1)  # and 1 come out
view = carts.get_cart(cashier, cart)  # lines, total, what waits for the cashier
bill = carts.generate_bill(cashier, cart)  # refused while a line still waits
payment = carts.record_payment(cashier, cart, "counter-1")
carts.close_cart(cashier, cart)  # the trolley is free again
```

**Nobody is charged for something a person has not looked at.** The camera names each line with
a confidence. `High` (0.85 and up, adjustable in `CartSettings`) counts by itself. `Medium` and
`Low` wait for the cashier to confirm or fix them. Below 0.30, or when the camera cannot name the
product, the line is `Unknown`: the camera's guess is shown as a hint and the cashier picks the
product. The bill cannot be generated until every such line is dealt with.

**A second witness protects the customer.** When people are tied to the trolley, the cart is
compared with what the rack cameras say those people took. If the cart holds more units of a
product than the racks saw taken, those lines also wait for the cashier ("the rack cameras saw
fewer units taken than the cart holds"). The reverse (the racks saw more than the cart holds) is
only a hint, because the exit line already covers it. When the camera could not tell two people
apart, a unit counts only as a share for each, rounded down, so a tie makes this check more
cautious, never more generous.

**The cashier can fix the bill but cannot hide a pick.** Lowering a quantity or removing a line
needs a written reason (3 to 200 characters) and is audited. The units stay in the ledger, so the
exit line still alerts if the person walks out with them. Cancelling a cart changes nothing there
either.

**Paying is one step that cannot half-happen.** The bill record, the cart turning `Paid` and the
ledger clearing the customer's units run in one transaction (`record_pos_bill_in`), and the cart
is locked while it happens, so two cashiers paying at once make exactly one bill. Prices are
frozen when the bill is generated. A generated bill is frozen by the database itself, whoever
asks: its lines cannot be added, changed or deleted until a cashier reopens it. Payment details
(card, cash) stay in the POS; nothing about them is stored here.

Smaller rules: a camera report on a manual, generated, paid or closed cart is answered with
`accepted=False` instead of an error. A change the camera sees after the bill was generated is
counted and shown to the cashier ("reopen and check the trolley"). A camera put-back of something
that was never in the cart is audited and leaves the cart as it is. A person can be tied to only
one unpaid cart at a time. Only `cashier` can edit carts, `manager` can look, other roles cannot,
and everyone only in their own store. Views show how many people are tied to a trolley, never
who. Every change is in the audit log.

## Shelf alerts (M2)

Python package `shelfledger.alerts`. When the camera sees a product on a rack that holds something
else, floor staff get a task: "1 x Dairy Milk found on rack R3. Please put it back on R2." It is
a task, never a finding about a person. The alert table has no track, no name and no clip, and a
test checks that.

```
Open -> Fixed        staff moved it back (or the camera saw it gone)
Open -> Escalated    staff could not find it, or nobody dealt with it in 30 minutes
Escalated -> Fixed   it turned up and was moved back
Open / Escalated -> Closed   a manager closed it with a written reason
```

| Who | What they can do |
| --- | --- |
| camera side (trusted gateway) | `report_sighting` (what is on that rack right now), `camera_saw_gone`, `escalate_stale` |
| floor staff | list and read alerts, `mark_moved_back` (all or some units), `cannot_find` (needs a note) |
| manager | read alerts, `close_alert` (needs a written reason; staff cannot) |
| cashier, reviewer, admin, ML engineer | nothing: every call is refused and audited |

How it keeps the ledger honest:

- Seeing the same item again updates its alert; two cameras reporting at once make one alert (the
  database allows only one live alert per product and rack).
- If the tracker also names who left the item, that person's missing units turn from "missing"
  into "misplaced", so they cause no review at the exit. If nobody is named, the ledger is not
  touched: a wrong sighting can never hide someone else's missing unit.
- Units go back to Returned only when a person moves them (`mark_moved_back`), in the same
  transaction as the alert, and only units left on that rack. If the camera merely sees the item
  gone, the alert closes but the ledger stays as it is: a customer may have picked it up, so a
  unit still unaccounted for must reach the exit line or the daily sweep.
- A manager closing an alert does not touch the ledger either.
- Every change is written to the audit log; the database refuses impossible state changes and
  never lets a finished alert change.

Delivery to staff (a screen or a push message) comes with the dashboard task; for now alerts are
read with `list_alerts`.

## Simulator

Python package `shelfledger.simulator`. It plays a shopping day against the real ledger and the
real database (through the `app_user` role only). The engine knows what people really do; the
ledger is told only what a camera and tracker would report, with adjustable mistakes. A referee
then compares the ledger with the truth.

```bash
shelfledger-simulate scenarios                          # the shopping stories
shelfledger-simulate run --noise realistic --days 5     # perfect | realistic | harsh
shelfledger-simulate sweep camera_miss 0,0.1,0.2        # vary one sensor setting
shelfledger-simulate run --desk                          # a reviewer checks every flagged person
shelfledger-simulate run --carts                         # bills come from trolley carts
shelfledger-simulate run --alerts                        # wrong-rack items open shelf alerts
```

It needs `APP_DATABASE_URL`, `IDENTITY_DATABASE_URL` and a migrated database, like the tests. Every run uses a brand-new
store ID, so runs never disturb each other. The same seed repeats a day exactly, and plans use a
separate random stream from the noise, so one plan can be replayed under different noise.

**Stories** (12): honest basket, browsing first, window shopper (puts it back), changed mind,
walk-out, one hidden unit, wrong-rack misplacement, an honest customer next to a taker, a crowd at
one rack, two people taking in the same second, a family with one trolley and one bill, and a
family bill that misses a unit.

**Sensor mistakes** you can set: tracker confusion and dropout, camera misses and miscounts,
lost tracks (a person gets a new anonymous track), put-backs and misplaced units not recognised,
staff who do not find a misplaced unit.

**Shelf alerts** (`--alerts`): a wrong-rack item the camera recognises opens an alert. Floor staff
work through the open alerts on their round (every 30 minutes) and carry the item back if they find
it; an alert nobody touched in 30 minutes goes to the manager. The camera can also report an item
that is not there (`phantom_sighting`): staff say "not there" and the manager closes it. At closing
time staff clear everything that is really there. The referee checks that no alert is left live,
that no alert uses an accusing word, that every unit the ledger calls "moved back by staff" was
really carried back, and that every alert is in the audit log.

| Noise (12 days, 881 shopper groups, carts and desk on) | Wrong-rack items alerted | Moved back by staff | Went to manager | Manager closed | Wrong reports | Average time to fix | Left live | Safety failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| realistic | 24 | 24 | 0 | 0 | 0 | 14.6 min | 0 | 0 |
| harsh | 22 | 23 | 15 | 11 | 12 | 24.2 min | 0 | 0 |

The time to fix is mostly the 30-minute round of the simulated staff; with alerts pushed to a
screen it will be shorter. In a paired check of 6 days (same seeds, with and without alerts) the
ledger numbers stayed within noise: units found late by the sweep 12 vs 11, false alarms 19 vs 15.

**The security desk** (`--desk`): every flagged person is stopped and checked at the exit. If
they really carry unpaid units they pay (70% of the time, otherwise the loss is confirmed); if
nothing is found the case is dismissed as a false alarm. When the camera saw a tie the case is
left with a person instead of being dismissed by a guess. With realistic sensors a 3-day run
(222 shopper groups) closed 23 cases as paid, 7 as false alarms and 13 as losses, left 16 tie
cases for a person to look at, and had no safety failures.

**Trolley carts** (`--carts`): the bill now comes from the cart. The trolley camera reports what
is in the trolley with mistakes (a unit missed, the wrong product named, sometimes very sure; an
item it cannot name; a count one too high), a simulated cashier deals with flagged lines (a
careful one looks at the trolley, a careless one taps through), and what is billed is whatever the
cart ended up holding. The referee compares every bill with what was really in the trolley and
checks that every paid cart equals its bill, no billed line was left unchecked, and every cart
was closed. Measured (5 days, about 250 bills each):

| Sensors | Exact bills | Units overcharged | Units left off the bill | Lines the cashier checked |
| --- | --- | --- | --- | --- |
| perfect | 100% | 0 | 0 | 1 (a tie made the rack check cautious) |
| realistic | 92% | 5 | 23 | 89 (3 blind taps) |
| realistic, careful cashier | 92% | 1 | 19 | 89 |
| harsh | 88% | 6 | 44 | 249 (22 blind taps) |
| harsh, careful cashier | 94% | 0 | 15 | 247 |

"Overcharged" means billed for more units of a product than the customer really held and had not
paid for. A careful cashier makes it nearly vanish (1 unit in the realistic run, 0 in the harsh
one); what is left comes from blind taps and, once, from two mistakes at once: the camera counted
one too many and the tracker had wrongly credited a neighbour's pick to the customer, so the rack
check agreed. In a separate 16-day run with a sound tracker, a camera that is wrong a lot (wrong
product 20%, count one too high 30%, unnamed 10%, missed 10%) and a careful cashier, 660 bills
had 0 units overcharged and no safety failure. Units left off the bill are not lost: the exit line flags
them.

**Two kinds of checks.** Safety rules must hold under any noise, so a failure is a bug: every
unit the camera saw leave has exactly one entry; nothing is cleared that was not billed; the
ledger creates no bills of its own; every case says "review needed" with no accusing words and has
an audit-log entry; `person_track` holds nothing but anonymous data. Quality scores (recall,
precision, false-alarm rate) depend on the sensors and show how the whole system degrades. With
perfect sensors the ledger must match the truth exactly, for every story and for mixed days;
that is a test.

Units of one product are interchangeable, so the referee judges per person (or per trolley group)
and per product. When two people take in the same second the camera cannot tell them apart; the
case then lists both and is counted as a tie, not as a miss and not as a false alarm.

**What the simulator found** (it led to two fixes in the ledger, both covered by tests):

- A bill used to clear the oldest unit that listed the payer, even if the camera was far more sure
  a stranger took it. Now it clears the unit the payer most likely took first.
- When the camera cannot separate two people, a unit used to be reviewed when the first of them
  left. Now it waits until all of them have left, so a person who is still in the shop and about
  to pay is not flagged.

**Measured weak spots** (4 days of 60 shopping stories, one setting changed at a time, the rest
perfect; run `sweep` to reproduce):

| Setting | Recall | Precision | Meaning |
| --- | --- | --- | --- |
| tracker confusion at its worst | 88% | 83% | wrong person sometimes flagged |
| real taker missing from the list, 15% | 97% | 96% | small effect |
| camera misses 15% of changes | 98% | 55% | a missed pick later shows up as a drop nobody explains |
| camera miscounts by one, 5% | 98% | 68% | a phantom drop opens a review |
| put-back not recognised, 50% | 100% | 69% | person is reviewed for something they put back |
| wrong-rack unit not recognised, 50% | 100% | 89% | the unit is reviewed instead of returned |
| tracks lost, 15% | 90% | 100% | the sweep finds those units hours later, about 11 per 4 days |

Under the `realistic` preset (5 days, 358 shopper groups, 72 with unpaid units) recall is about
96% and precision about 69%; under `harsh` recall is about 83% and precision 49%. There were no
safety failures in any run. Known limit that these numbers point to: a unit paid for before the
camera saw it leave can still open a late review.

**Rack count as a second witness for put-backs** (12 days, 881 shopper groups, trolley carts and
the security desk on, same seeds both times; `--camera-only` turns the rack-count help off):

| Noise | Put-backs counted | Recall | Precision | False alarm rate | Safety failures |
| --- | --- | --- | --- | --- | --- |
| realistic | camera only | 94.3% | 80.8% | 6.9% | 0 |
| realistic | camera, then rack count | 94.8% | 84.7% | 5.3% | 0 |
| harsh | camera only | 86.0% | 68.4% | 15.6% | 0 |
| harsh | camera, then rack count | 86.0% | 72.0% | 13.1% | 0 |

No real taker was lost to it (harsh recall is unchanged at 86.0%). In a check of 3 realistic days,
every put-back settled by a rack count went to the person who really put the item back. Cases where several people stood close, or a restock happened, stay open
for a person, as designed. What remains is mostly the camera missing a pick, the tracker losing a
person, or two people tied.

**Where thefts still slip through, and the track handoff** (8 days, 80 stories per day, trolley
carts, security desk and alerts on, same seeds and same noise both times; `sweep handoff ...`).
Switching one sensor's mistakes off at a time showed that the tracker losing people was the
biggest single cause of misses (realistic recall 95.4% to 97.9% with no lost tracks); camera
misses, miscounts and tracker confusion each moved it far less. So the ledger now follows a
visit across lost tracks:

| Noise | Handoff | Recall | Precision | False alarm rate | Units found only by the late sweep |
| --- | --- | --- | --- | --- | --- |
| realistic | tracker never recognises | 95.4% | 87.9% | 4.1% | 36 |
| realistic | recognises 70%, wrong 2% | 96.9% | 87.2% | 4.5% | 14 |
| harsh | tracker never recognises | 84.0% | 70.6% | 10.9% | 135 |
| harsh | recognises 40%, wrong 5% | 86.7% | 70.5% | 12.8% | 94 |

More thefts are caught at the exit (where a guard can still stop them) instead of hours later,
at the cost of slightly more reviews of honest people (they are checked and cleared at the desk).
The recognition rates are assumptions, not measurements: a real tracker's rate has to be measured
on real video. No safety failures in any run. A found bug on the way: if only the new track were
linked to the bill, the old track's units were reviewed at the exit even though the person had
paid; the bill, put-backs and rack count now follow the whole visit, and tests cover each.

## Camera side (Task 13)

`shelfledger-vision` runs on the computer next to the camera. Pictures never leave it: the server
only ever receives the small signed JSON events described under "HTTP API".

```
camera / video -> detector -> tracker -> pipeline -> signed queue -> POST /v1/device/events
                  (your ONNX   (people,   (racks, trolley,   (retry, order,
                   model)       packets)   lines, put-backs)   stale/poison drop)
                                   packet crops -> embedder -> product gallery -> vote -> calibrated confidence
```

**What it reports.** A rack's count going up or down (`shelf_count`, naming the people standing
close, never a face), a packet put back on its own rack (`put_back`), a packet on the wrong rack
(`shelf_sighting` / `shelf_gone`), a packet going into or out of a trolley (`cart_add` /
`cart_remove`), a person standing at a trolley handle (`cart_link_track`), a person crossing the
exit or billing line (`line_crossing`), and a person found again after being lost (`track_handoff`).
A person is a random ID from the server, asked for only when one is needed. There are no faces; the
only thing kept about a person is a coarse clothing-colour fingerprint in memory for a few seconds,
used for nothing but `track_handoff`.

**Rules it never breaks** (each has tests):

- Alerts say "review needed"; nothing here accuses anyone or charges anyone.
- A line is only counted without a cashier looking when the confidence is 0.85 or more. Confidence
  is *calibrated* (a 0.9 means about 9 in 10 were right on your own test photos), never above 0.99,
  and a camera that was not calibrated is capped at 0.80, so it can never auto-bill.
- If the picture and the rack disagree about a product, confidence goes down, never up.
- Counts are frozen while a person stands in front of a rack, and a picture with nothing in it at
  all is treated as a blind camera, not as "everything was taken".
- A put-back is reported only when the camera is sure of the product *and* knows who did it.
- Model and gallery files are pinned by SHA-256 and refused if they differ. The gallery has no
  pickle. The device key file must be readable by its owner only; stream passwords are never
  printed; only `https` servers are allowed (plain `http` for localhost only); redirects are
  refused; replies are size-limited.
- If the network is down, events wait in a bounded, ordered queue and are retried with a growing
  pause. Events too old for the server are dropped, and an event the server refuses for good never
  blocks the ones behind it. If the server cannot give person IDs, the camera keeps counting racks.

**Set up, step by step.**

1. Register the camera (admin screen or `POST /v1/admin/devices`) with a key made on the camera
   computer: `shelfledger-vision keygen --out cam.pem` prints the public key to register.
2. Write the settings file (zones for each rack, trolley and line, as fractions of the picture, 0 to 1).
   See `docs/camera-config.example.json`; check it with `shelfledger-vision check-config --config cfg.json`.
3. Take photos of each product, in folders named after the product's SKU ID, then
   `shelfledger-vision enroll --photos photos/ --out gallery.npz` (it prints the SHA-256 to pin).
   Two options for packets that look alike from a distance (both are untested in a real shop until
   you measure them on videos the gallery has never seen): `--augment 8` also enrols eight altered
   copies of every picture (smaller, tilted, lighter or darker), and `--pad-square` (give it to
   `enroll`, `calibrate`, `eval-recognition` and `run` alike) keeps a packet's proportions instead of
   stretching it into a square. A padded gallery has its own embedder name, so it can never be mixed
   up with an unpadded one.
4. Train/obtain a detector (ONNX) for **people and packets in your shop**. It is not shipped:
   how well packets are found depends on your shelves. Pin it by SHA-256.
5. Take *other* photos of the same products (put unknown products in a folder called `_unknown`),
   then measure and calibrate:
   `shelfledger-vision calibrate --gallery gallery.npz --photos train/ --out cal.json`,
   then `shelfledger-vision eval-recognition --gallery gallery.npz --calibrator cal.json --photos test/`.
   It exits with 1 if any product was named wrongly with 0.85+ confidence, or a stranger was named
   with 0.85+ confidence. Do not go live until this is zero on photos the calibrator never saw.
6. Rehearse on a recording without touching the server:
   `shelfledger-vision run --config cfg.json --source clip.mp4 --detector det.onnx --detector-sha256 ... --gallery gallery.npz --calibrator cal.json --dry-run --out events.jsonl`.
   Write down what really happened in the clip in the same format and run
   `shelfledger-vision eval-events --truth truth.jsonl --predicted events.jsonl`: it reports, per kind
   of event, how many were right, missed or invented, and how many lines would have been billed
   with nobody looking although they were wrong (`wrong_auto_bills`, which must stay 0).
7. Go live: `shelfledger-vision run ... --server https://your-server --key cam.pem` (the stream
   address can come from an environment variable, `--source-env`, so it is not in the command line).

**Limits you should know about.**

- No accuracy number is claimed here. The tests use made-up scenes, made-up packets and stand-in
  models, so they prove the logic (who is blamed, what is frozen, what is never auto-billed), not
  how well a model sees your shop. Measure with steps 5 and 6.
- The built-in product embedder (a colour grid) cannot tell apart two flavours of one brand, or a
  look-alike packet you did not enrol. For a real shop use an ONNX image-embedding model
  (`--onnx-model ... --onnx-sha256 ...`) and enrol every product, including look-alikes.
- A packet is voted on for its first 40 frames (4 seconds at 10 per second); an early bad look
  stays bad. Several cameras are not joined together: each camera follows its own people.
- The camera does not record video evidence. Cases show products and times, as before.
- Running a camera as a service (start-up, restarts, clean stop): see Task 14 below.

## Deploy and demo (Task 14)

Full walk-through: `docs/deploy.md`. In short:

```bash
python -m shelfledger.ops.setup make-env     # .env with random secrets (never printed)
python -m shelfledger.ops.setup check-env    # finds mistakes without showing a secret
docker compose up -d --build                 # postgres, migrate (once), api, jobs
```

| Command | What it does |
| --- | --- |
| `shelfledger-catalog import FILE --store S [--dry-run]` | products and racks from a CSV (`barcode,name,price,rack,opening_stock`); all or nothing; repeating a file changes nothing; a changed price is audited; the opening stock of an existing rack is never rewritten |
| `shelfledger-catalog list --store S [--json]` | products with their `sku_id` and `lane_id`, for camera settings and photo folders |
| `shelfledger-jobs [--every 300]` | delete old nonces, sessions and expired clip references; turn old unbilled units into review cases; daily stock audit once per UTC day. A failing step never blocks the others; SIGTERM ends it cleanly |
| `shelfledger-demo` | needs `SHELFLEDGER_DEMO=1`; makes a new fake store, five users with random one-time-shown passwords, and tells a short camera story over the real signed API (an honest-looking trolley, a wrong-rack product, a pick that leaves without a bill) |
| `shelfledger-vision run` (service) | stops cleanly on SIGTERM or Ctrl+C; exit code 0 stopped or recording ended, 2 wrong setup, 3 live source lost, 4 detector kept failing; `edge/shelfledger-camera.service` restarts on 3 and 4 only |

What the files promise, checked by tests: the database and API are published on `127.0.0.1` only;
only the one-shot `migrate` container knows the owner password; `api` and `jobs` run as an
unprivileged user on a read-only file system with all capabilities dropped; no secret is written in
a compose file or copied into the image; the demo switches (MFA off, demo on) exist only in
`docker-compose.demo.yml`.

**Honest limits.** `docker compose build` and the running containers were not run where this was
written (no Docker daemon); `docker compose config`, the static checks and the same commands run
natively against PostgreSQL were. The HTTPS proxy example, backup restore and the systemd unit on a
real camera computer are untested. Camera events wait in memory only, so a crash loses the ones not
yet delivered. Nothing here measures how well the camera recognises your products: that is still
done with the tools under "Camera side".

## Test kit (Task 15)

Tools for trying the camera side on **your own phone video and photos**, with no server. Install
the camera extras first: `pip install -e ".[vision]"`. Guides (start with the first):
`docs/testkit/phone-video-guide.md`, `docs/testkit/photo-guide.md`, `docs/testkit/detector-guide.md`.

| Command (`shelfledger-testkit ...`) | What it does |
| --- | --- |
| `products add "Dairy Milk" ...` / `products list` | the products you test with; each gets a fixed ID in `products.json` |
| `video-check VIDEO` | size, frame rate, length and plain advice (portrait, small, slow); explains a file the computer cannot open |
| `grab-frame VIDEO --at 2 --out frame.jpg` | one picture, decoded exactly as the camera side decodes it |
| `zone-tool --frame frame.jpg --products products.json` | writes one offline HTML page: draw racks, the trolley opening and billing/exit lines on the picture, download `camera-config.json` (checked live with the same rules as `check-config`) |
| `organize-photos --from DIR --out DIR` | folders named after products to folders named after product IDs; names HEIC, damaged or unmatched files instead of dropping them (exit 1) |
| `check-overlap A B` | finds photos that sit in two sets (that would flatter a result) |
| `truth-template` / `truth-build` / `truth-check` | write down what really happened in the video as a CSV; every wrong row is listed with its number; output is what `shelfledger-vision eval-events` reads |
| `make-embedder-notebook` | write the Colab notebook that exports a ResNet-50 (ImageNet) as `embedder.onnx`, a recognition model for `--onnx-model`; `--model dinov2` makes `embedder-dinov2.onnx` instead (DINOv2 small, 384 numbers; a stronger model for packets that look alike, the notebook checks its own export but it has not been run in a shop yet). The built-in one only sees colours; this one is untested on a real shop until you run it |
| `crop-video` | cut the packet out of a few frames a second of a video that shows ONE product (`--product`), into a folder named after its ID; `--start-fraction/--end-fraction` take a part of the video so one part can enrol and a later part calibrate. A gallery built this way looks like what the camera sees (hands, blur, the basket) |
| `crop-photos` | cut the packets out of whole photos with the detector (the biggest item it is fairly sure of), keeping the one-folder-per-product layout, so a gallery can be enrolled on the same kind of picture the camera side sees; lists photos where nothing was found |
| `eval-detector` | measure a trained detector on the labelled pictures (precision and recall per class, per split, IoU 0.5) with the same code `shelfledger-vision run` loads the model with; `--preview` draws what it found (red) next to the hand-drawn boxes (green). Use the `test` split first: the model never saw it |
| `extract-frames VIDEO --out DIR` | saves still pictures every `--every` seconds, skipping ones that barely differ from the last kept (`--min-change`), named by the millisecond; the pictures to label for training the detector on the shop's own camera (packets in the basket, stacked, hands in the way) |
| `look VIDEO --at 20,21.5` | runs the detector on the pictures at those seconds with a low threshold (`--score-min`) and draws every box with its score (items red, people blue): is a packet that is plainly there seen at all, and how sure is the detector? |
| `overlay-trace VIDEO` | lays the zones (green) and the tracked boxes (red, with id, zone and guess) of a `shelfledger-vision run --trace-dir` over the video's own pictures, six per contact sheet, to see why an item was added or removed |
| `preview-labels` | draw the boxes on every picture and pack them into a few contact sheets to look at (auto-labels make mistakes) |
| `add-person-class` | for an item-only export, add `person` to `data.yaml` (no label file changes); `check-dataset --people-later` then accepts having no person boxes yet |
| `check-dataset` / `split-dataset` | check labelled pictures (YOLO format) or split a flat set without sharing a picture between train and validation |
| `make-notebook` | the Colab notebook that trains the detector (copy in `docs/testkit/train-detector.ipynb`) |
| `sha256 FILE` | the fingerprint to pin a model file |

**Honest limits.** The zone page was tested in headless Chromium (its rules compared with the
Python rules on random shapes) but not on an iPhone browser. The notebook's helper code is tested;
the notebook was **not run on Colab**. The kit makes no accuracy claim: a short phone video with a
few products is a smoke test, and the built-in colour comparison cannot tell look-alike flavours
apart. `.onnx` files are git-ignored.

## HTTP API

Run: `shelfledger-api` (needs `APP_DATABASE_URL` for `app_user`, `IDENTITY_DATABASE_URL` for `identity_user`, and `MFA_ENCRYPTION_KEY` while two-step sign-in is required). Interactive docs are off
unless `ApiSettings(docs_enabled=True)`. All paths are under `/v1` except `/healthz` and
`/readyz`.

**Sign-in.** `POST /v1/auth/login` returns a bearer token (only its hash is stored; 8 h absolute,
30 min idle; 5 wrong passwords lock the account). Send `Authorization: Bearer <token>`.
`POST /v1/auth/logout`, `GET /v1/me` (includes `pending`: what must be finished first), `POST /v1/me/password` (ends every session). Login also takes an optional `code` for two-step sign-in.

**Routes by role** (anything else is `403 forbidden`, audited; no token is `401`):

| Area | Routes | Roles |
|---|---|---|
| Carts | list/get | cashier, manager |
| Carts | open, close, scan, manual, bill, reopen, pay, line confirm/fix/quantity/remove | cashier |
| Cases | list, get, review, resolve | manager, reviewer |
| Alerts | list, get | floor staff, manager |
| Alerts | moved-back, cannot-find | floor staff |
| Alerts | close | manager |
| Stock | lanes | floor staff, manager, reviewer |
| Stock | overview | manager, reviewer |
| Stock | receive, write-off | manager |
| Stock | restock, pull-back | floor staff, manager |
| Admin | users list/create/deactivate/role, devices list/register/revoke | admin |

The store always comes from the signed-in person, never from the URL. Someone of another store
sees nothing of this one. Money is returned as text. Bad input is `422 invalid_request` and names
the field, never the value.

**Cameras.** `POST /v1/device/events` with headers `X-Device-Id`, `X-Timestamp-Ms`, `X-Nonce`,
`X-Signature` (Ed25519, base64url) and a JSON body whose `type` is one of `track_open`,
`track_handoff`, `shelf_count`, `put_back`, `line_crossing`, `shelf_sighting`, `shelf_gone`,
`cart_link_track`, `cart_add`, `cart_remove`. A device belongs to one store (migration 0008); an
event naming a lane, track or trolley of another store is answered like an unknown item and
audited as `event.out_of_scope`. A device with no store, or a sensor, is refused. Replays, stale
or future timestamps, a changed body and revoked devices are refused with one safe answer.

**Safety layer.** Request ID on every answer, security headers, body size limits (64 KB; 300 KB
for devices), sign-in and per-device rate limits, CORS off by default, a safe `500` that names
nothing.

**Not yet:** a connection pool, an audit-read route, a POS route (OI-01).

## Web app

Open `/app/` (the root `/` redirects there). Plain HTML, CSS and ES modules: no build step, no
framework, nothing loaded from another site. The files are served from memory by an exact-name
allowlist (GET and HEAD only; no request path ever reaches the file system) with their own strict
Content-Security-Policy: scripts, styles, images and calls only from the same origin, no inline
code, no framing. All other security headers stay forced by the safety layer.

Screens by role (the server still checks every call; the menu only hides what a person cannot use):

| Role | Screens |
|---|---|
| cashier | trolleys: open, scan, confirm or fix camera lines, bill, record payment, close |
| floor staff | alerts (put back, cannot find), racks (add to rack, pull back) |
| manager | cases, alerts, stock, racks, trolleys (read only); write off stock after a confirmed loss |
| reviewer | cases (start checking, decide with a reason), stock, racks |
| admin | people (add, change role, stop access), devices (register, revoke) |

Rules the code keeps: the token lives in `sessionStorage` only; every piece of text from the server
goes in as text (no `innerHTML`, enforced by a test); reasons are asked in a dialog, never
`window.prompt`; wording is always "review needed", never an accusation. English and Roman Urdu are
switched with one button (stored in `localStorage` as `sl-lang`); a test keeps both dictionaries
identical in keys and placeholders.

Device keys: `from shelfledger.identity import generate_device_keypair` makes a pair; paste the
43-character public key into "Add device" and keep the private key on the camera.

Browser tests (27, real Chromium) run when Playwright is installed and skip otherwise:
`pip install playwright`, then `CHROMIUM_PATH=/path/to/chromium pytest tests/test_ui_browser.py`.

## Rules

- No secrets in code. `.env` is git-ignored; CI scans every push with gitleaks.
- No card numbers and no biometric data in any table; tests assert it.
- `person_track` is anonymous: a random ID per visit, nothing that identifies a person.
- Small commits, one task at a time, tests green before the next task.
