"""The Colab notebook that trains the detector.

The notebook carries a copy of `training.py` inside one of its cells, so what runs in Colab is
the exact code the tests run here. The copy in docs/testkit is checked against this builder.
"""

from __future__ import annotations

import json
from pathlib import Path

from shelfledger.testkit import training
from shelfledger.testkit.common import write_text_atomic

TITLE = "ShelfLedger: train the detector"


def _md(*lines: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(lines)}


def _code(*lines: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": _lines(lines),
    }


def _lines(parts: tuple[str, ...]) -> list[str]:
    text = "\n".join(parts)
    pieces = text.split("\n")
    return [p + "\n" for p in pieces[:-1]] + [pieces[-1]]


def build_notebook() -> dict:
    module = Path(training.__file__).read_text(encoding="utf-8")
    cells = [
        _md(
            f"# {TITLE}",
            "",
            "This makes the **detector**: the model that finds people and items in the picture. "
            "It learns from pictures you labelled with boxes. It takes about 20-40 minutes.",
            "",
            "**Before you start**",
            "1. *Runtime > Change runtime type > T4 GPU*, then *Save*.",
            "2. Put your labelled pictures in Google Drive as a zip, in the YOLO format "
            "(Roboflow: *Export > YOLOv8*): `MyDrive/shelfledger/dataset.zip`.",
            "3. Run the cells one after another with the play button. Do not skip a cell.",
            "",
            "If a cell shows a red error, copy the last lines and send them to whoever helps you. "
            "Do not change cells you do not understand.",
        ),
        _code("!pip -q install ultralytics onnx onnxruntime pyyaml"),
        _md(
            "## The checking helpers",
            "This cell is the file `src/shelfledger/testkit/training.py` from the project, "
            "copied in as it is. It only defines functions.",
        ),
        _code(module.rstrip("\n")),
        _md("## Your pictures", "Run this and allow access to Google Drive when it asks."),
        _code(
            "import json, pathlib, shutil",
            "from google.colab import drive",
            "",
            'drive.mount("/content/drive")',
            'DATASET_ZIP = "/content/drive/MyDrive/shelfledger/dataset.zip"',
            "",
            'shutil.rmtree("/content/dataset", ignore_errors=True)',
            'shutil.unpack_archive(DATASET_ZIP, "/content/dataset")',
            'found = list(pathlib.Path("/content/dataset").rglob("data.yaml"))',
            'assert len(found) == 1, f"Expected one data.yaml in the zip, found {len(found)}."',
            "DATASET = found[0].parent",
            'names = read_class_names((DATASET / "data.yaml").read_text())',
            "print(DATASET, names)",
        ),
        _md(
            "## Check them first",
            "Bad boxes or too few pictures waste the training time. Read the `problems` and "
            "`warnings`. The cell stops if there is a problem.",
        ),
        _code(
            "report = check_dataset(DATASET, names, people_later=True)",
            "print(json.dumps(report.as_dict(), indent=2))",
            'assert report.ok, "Fix the problems listed above in your labelling tool, '
            'export again, upload again."',
        ),
        _md(
            "## People (optional)",
            "Drawing a box around every person in every picture is slow. A ready-made model "
            "already knows what a person looks like, so this adds the people it finds with "
            "confidence 0.5 or more. **Your own boxes are never changed.** Set it to `False` "
            "if you labelled the people yourself.",
        ),
        _code(
            "AUTO_LABEL_PEOPLE = True",
            "",
            "if AUTO_LABEL_PEOPLE:",
            "    from ultralytics import YOLO",
            '    finder = YOLO("yolov8n.pt")  # knows people (class 0 in the COCO set)',
            '    person_id = names.index("person")',
            "    changed = 0",
            "    for picture in sorted(DATASET.rglob('*')):",
            "        if picture.suffix.lower() not in PICTURE_SUFFIXES:",
            "            continue",
            "        result = finder.predict(",
            "            str(picture), classes=[0], conf=0.5, verbose=False",
            "        )[0]",
            "        found = [tuple(float(v) for v in b) for b in result.boxes.xywhn.tolist()]",
            "        label = label_path(picture)",
            '        old = label.read_text() if label.exists() else ""',
            "        new = merge_person_boxes(old, found, person_id)",
            "        if new != old:",
            "            label.parent.mkdir(parents=True, exist_ok=True)",
            "            label.write_text(new)",
            "            changed += 1",
            '    print(f"people added in {changed} pictures")',
            "",
            "# True: train even if no person was found (your pictures show no people).",
            "# The model then learns items only and will NOT recognise people.",
            "ALLOW_NO_PEOPLE = True",
            "",
            "report = check_dataset(DATASET, names, people_later=ALLOW_NO_PEOPLE)",
            "print(json.dumps(report.as_dict(), indent=2))",
            'assert report.ok, "Fix the problems listed above."',
            "if report.boxes['person'] == 0:",
            '    print("WARNING: no person boxes. This detector will not find people.")',
        ),
        _md("## Train", "20-40 minutes on the T4. Training stops early when it stops improving."),
        _code(
            "from ultralytics import YOLO",
            "",
            "YAML = prepare_yaml(DATASET)",
            "EPOCHS = 150",
            "IMGSZ = 640",
            "",
            "# Small steps and a small batch: with ~100 pictures the default settings made the",
            "# class loss jump (3.5 -> 14) in a first trial and the model never recovered.",
            'model = YOLO("yolov8n.pt")',
            "model.train(",
            "    data=str(YAML), epochs=EPOCHS, imgsz=IMGSZ, batch=8, patience=40, seed=0,",
            '    optimizer="AdamW", lr0=0.0005, lrf=0.1, cos_lr=True, amp=False,',
            '    workers=2, project="/content/runs", name="shelf", exist_ok=True,',
            ")",
        ),
        _md(
            "## How good is it on pictures it did not learn from?",
            "These numbers are for **your validation pictures only**. They say nothing about a "
            "shop. The real test is your phone video, scored by `shelfledger-vision eval-events`.",
        ),
        _code(
            'best = YOLO("/content/runs/shelf/weights/best.pt")',
            'metrics = best.val(data=str(YAML), imgsz=IMGSZ, split="val")',
            "for k, c in enumerate(metrics.box.ap_class_index):",
            "    print(",
            "        f'{metrics.names[int(c)]:8s} precision {metrics.box.p[k]:.2f}  '",
            "        f'recall {metrics.box.r[k]:.2f}  AP50 {metrics.box.ap50[k]:.2f}'",
            "    )",
        ),
        _md("## Save the model as a `.onnx` file"),
        _code(
            'onnx_path = best.export(format="onnx", imgsz=IMGSZ, opset=12, simplify=True, '
            "dynamic=False)",
            "print(onnx_path)",
        ),
        _md("## Check the file works the way `shelfledger-vision` reads it"),
        _code(
            "import numpy as np, onnxruntime as ort",
            "",
            'session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])',
            "blank = np.zeros((1, 3, IMGSZ, IMGSZ), dtype=np.float32)",
            "out = session.run(None, {session.get_inputs()[0].name: blank})[0]",
            "print('output shape', out.shape)",
            "assert out.ndim == 3 and out.shape[0] == 1, out.shape",
            "assert 4 + len(names) in out.shape[1:], out.shape",
            "assert np.isfinite(out).all()",
            "print('ok')",
        ),
        _md(
            "## Keep it, and note the run options",
            "The last line printed is what you add to `shelfledger-vision run`. It already has "
            "the right class order and the file's fingerprint (SHA-256).",
        ),
        _code(
            'target = pathlib.Path("/content/drive/MyDrive/shelfledger/detector.onnx")',
            "shutil.copyfile(onnx_path, target)",
            "print('saved in Google Drive:', target)",
            "print()",
            "print(run_options(target, names, IMGSZ))",
            "",
            "from google.colab import files",
            "files.download(str(target))",
        ),
        _md(
            "## Next",
            "Put `detector.onnx` next to your video on your computer, then follow "
            "`docs/testkit/phone-video-guide.md` from the step *Run the camera on the video*.",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4", "name": "train-detector.ipynb"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def notebook_text() -> str:
    return json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"


def write_notebook(path: str | Path) -> Path:
    p = Path(path)
    write_text_atomic(p, notebook_text())
    return p
