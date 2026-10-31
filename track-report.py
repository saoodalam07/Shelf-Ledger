"""Shows, for the last live run, where each packet's track started and ended.
Run from the shelfledger folder after a live run:  python track-report.py"""

import json
from collections import OrderedDict
from pathlib import Path

path = Path("trace-live/trace.jsonl")
if not path.exists():
    raise SystemExit("trace-live/trace.jsonl is not here: run a live-seg .bat first.")

tracks: OrderedDict[str, dict] = OrderedDict()
for line in path.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if r.get("kind") != "track":
        continue
    t = tracks.setdefault(
        r["track"],
        {"first": r["t"], "box": r["box"], "zone": r["zone"], "zones": [], "n": 0, "guess": None},
    )
    t["last"], t["n"] = r["t"], t["n"] + 1
    if r["zone"] and (not t["zones"] or t["zones"][-1] != r["zone"]):
        t["zones"].append(r["zone"])
    if r["guess"]:
        t["guess"] = r["guess"][:4]

print("track  first-seen  last-seen  frames  guess  first-box (x1 y1 x2 y2)  first-zone  zones")
for k, t in tracks.items():
    print(
        f"{k:>5}  {t['first']:>9.2f}  {t['last']:>9.2f}  {t['n']:>6}  {str(t['guess']):>5}  "
        f"{t['box']}  {t['zone']}  {t['zones']}"
    )

print()
print("what the system decided, in order:")
for line in path.read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    kind = r.get("kind")
    if kind in (
        "lost",
        "birth_inside",
        "rescue_try",
        "cart_add",
        "unexplained",
        "remove_try",
        "zone",
    ):
        body = {k: v for k, v in r.items() if k not in ("kind", "votes", "crop")}
        print(f"  {kind:<13} {body}")
