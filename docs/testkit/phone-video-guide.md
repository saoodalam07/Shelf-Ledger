# Phone video guide: a test of the whole camera side

You film a short scene with your phone, tell the kit where the racks, the trolley and the
billing/exit lines are, write down what really happened, then let the camera side watch the video
and compare. Nothing is sent to a server in this test.

## 1. Filming (iPhone)

* Settings → Camera → Formats → **Most Compatible**; Record Video → **1080p HD at 30 fps**.
* Hold the phone **sideways (landscape)**. Portrait is accepted but warned about.
* Fix the phone (tripod, a stack of books, tape). The camera must not move: the drawn zones
  are fixed on the picture. Camera moved = draw the zones again.
* Lock focus and exposure: touch and hold on the scene until "AE/AF LOCK" appears.
* Put the phone high enough to see the rack front, the trolley opening and the door line.
* Film a short script, 1 to 3 minutes:
  1. someone takes a product from a rack and puts it in the trolley
  2. someone takes one out of the trolley and puts it back on the rack
  3. someone walks across the billing line, then the exit line
* Do something only once per scene so it is easy to write down.
* Send it to the computer as a file (AirDrop, cable or a drive). If the phone converts it, the
  file may be HEVC in a `.mov`; the kit reports if it cannot open it. Most Compatible avoids this.

## 2. Check the video

```
shelfledger-testkit video-check trial.mp4
```

It prints size, frame rate and length, plus advice (portrait, small picture, low frame rate).

## 3. Draw the zones

```
shelfledger-testkit grab-frame trial.mp4 --at 2 --out frame.jpg
shelfledger-testkit zone-tool --frame frame.jpg --products products.json --out zone-tool.html --open
```

Open the page (it works offline). In it:

* **Rack**: pick the product, click the corners of the shelf lane, press Enter (or click the
  first corner again). One lane per product place. Two lanes may hold the same product.
* **Trolley opening**: the top opening of the trolley. Optionally **handle** for who pushes it.
* **Billing line / exit line**: click two points, then click on the **shop floor side**. The arrow
  shows the side people come *in* from. Margin is a dead band so someone standing on the line does
  not count twice.
* Backspace = undo a corner, Esc = cancel the shape, Delete on a shape in the list removes it.
* Problems are listed live. **Download camera-config.json** when the list is empty.

Then check it:

```
shelfledger-vision check-config --config camera-config.json
```

## 4. Write down what really happened (the "truth")

```
shelfledger-testkit truth-template --config camera-config.json --out truth.csv
```

Open `truth.csv` in Excel or a text editor. Lines starting with `#` are help and examples. One row
per real event: **time** (in seconds, e.g. `83.5`; `1:23` also works), **event**, and the cells
that event needs. Rows with a filled cell the event does not use are refused as "shifted rows".
Type times as **seconds**: Excel may turn `1:23` into a clock time.

Then:

```
shelfledger-testkit truth-build truth.csv --config camera-config.json --video trial.mp4 --out truth.jsonl
```

Every problem is listed with its row number. Fix them and run again. `truth-check truth.jsonl`
re-checks a finished file.

## 5. Let the camera side watch, then compare

You need a detector (see `detector-guide.md`), the gallery from `photo-guide.md`, and:

```
shelfledger-vision run --config camera-config.json --source trial.mp4 \
    --detector detector.onnx --detector-sha256 <sha256> --classes 0=item,1=person \
    --gallery gallery.json --calibrator calibrator.json \
    --dry-run --out predicted.jsonl

shelfledger-vision eval-events --truth truth.jsonl --predicted predicted.jsonl
```

`--classes` must match the order of classes in your dataset (see the detector guide). The notebook
prints the exact `run` options for you.

## What the result does and does not tell you

* It compares your written truth with what the camera side produced, event by event, within a
  time tolerance (default 3 seconds).
* One short video of a few products is a smoke test, not an accuracy figure. Do not quote it as
  "the system is X% accurate".
* The most important line is bills that were wrong **and automatic**. It should be 0.
