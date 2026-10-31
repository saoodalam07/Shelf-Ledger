"""The Colab notebook that trains an RF-DETR detector (the `detr` layout).

Like the other notebooks it carries a copy of `training.py`, so what runs in Colab is the code the
tests run here. It trains RF-DETR Medium on a YOLO-format dataset (Roboflow: Export > YOLOv8),
saves an ONNX file, and works out which score column of the file means which class by checking the
file against your own validation boxes, so `--classes` is measured, not guessed.
"""

from __future__ import annotations

import json
from pathlib import Path

from shelfledger.testkit import training
from shelfledger.testkit.common import write_text_atomic
from shelfledger.testkit.notebook import _code, _md

TITLE = "ShelfLedger: train the RF-DETR detector"


def build_notebook() -> dict:
    module = Path(training.__file__).read_text(encoding="utf-8")
    cells = [
        _md(
            f"# {TITLE}",
            "",
            "This makes the **detector** (finds people, items and the trolley) with RF-DETR "
            "Medium. It takes about 30-60 minutes on a T4.",
            "",
            "**Before you start**",
            "1. *Runtime > Change runtime type > T4 GPU*, then *Save*.",
            "2. Put the dataset zip (YOLO format, Roboflow *Export > YOLOv8*) in Google Drive: "
            "`MyDrive/shelfledger/dataset.zip`.",
            "3. Run the cells one after another. Do not skip one.",
            "",
            "If a cell shows a red error, copy its last lines and send them to whoever helps you.",
        ),
        _code('!pip -q install "rfdetr[train,onnx]" pyyaml'),
        _md("## The checking helpers", "The project's `training.py`, copied in as it is."),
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
            "",
            "report = check_dataset(DATASET, names, people_later=True)",
            "print(json.dumps(report.as_dict(), indent=2))",
            'assert report.ok, "Fix the problems listed above, export again, upload again."',
        ),
        _md(
            "## Train",
            "RF-DETR trains straight from the YOLO folders. It keeps the best checkpoint on the "
            "validation pictures and stops early when it stops improving.",
        ),
        _code(
            "from rfdetr import RFDETRMedium",
            "",
            "model = RFDETRMedium()",
            "model.train(",
            "    dataset_dir=str(DATASET),",
            "    epochs=60,",
            "    batch_size=4,",
            "    grad_accum_steps=4,",
            "    lr=1e-4,",
            "    early_stopping=True,",
            "    early_stopping_patience=10,",
            '    output_dir="/content/rfdetr-out",',
            ")",
        ),
        _md("## Save the best model as a `.onnx` file"),
        _code(
            "from rfdetr import RFDETRMedium",
            "",
            'best_pth = "/content/rfdetr-out/checkpoint_best_total.pth"',
            "assert pathlib.Path(best_pth).is_file(), 'No best checkpoint was written.'",
            "best = RFDETRMedium(pretrain_weights=best_pth, num_classes=len(names))",
            'onnx_path = best.export(output_dir="/content/rfdetr-export", opset_version=17)',
            "onnx_path = str(onnx_path)",
            "SIZE = best.model_config.resolution",
            "print(onnx_path, SIZE)",
        ),
        _md(
            "## Find out which score column is which class",
            "The exported file has one score per class and a spare column. This runs the file "
            "on your validation pictures, matches what it draws to your own boxes, and reads "
            "the columns off. The cell stops if the file is not clear about it.",
        ),
        _code(
            "import cv2, numpy as np, onnxruntime as ort",
            "",
            'session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])',
            "out_names = [o.name for o in session.get_outputs()]",
            "print('outputs', out_names)",
            "MEAN = np.array([0.485, 0.456, 0.406], np.float32)",
            "STD = np.array([0.229, 0.224, 0.225], np.float32)",
            "",
            "def run_onnx(path):",
            "    img = cv2.imread(str(path))",
            "    x = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)",
            "    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0",
            "    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)",
            "    outs = dict(zip(out_names, session.run(None, {session.get_inputs()[0].name: x})))",
            '    return outs["dets"][0], outs["labels"][0]',
            "",
            "def iou(a, b):",
            "    ax1, ay1, ax2, ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2",
            "    bx1, by1, bx2, by2 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2",
            "    iw = min(ax2, bx2) - max(ax1, bx1)",
            "    ih = min(ay2, by2) - max(ay1, by1)",
            "    if iw <= 0 or ih <= 0:",
            "        return 0.0",
            "    return iw * ih / (a[2]*a[3] + b[2]*b[3] - iw * ih)",
            "",
            "pairs = []",
            "val_dir = [d for d in ('valid', 'val') if (DATASET / d / 'images').is_dir()][0]",
            "for pic in sorted((DATASET / val_dir / 'images').iterdir())[:200]:",
            "    label = DATASET / val_dir / 'labels' / (pic.stem + '.txt')",
            "    if not label.is_file():",
            "        continue",
            "    lines = [ln for ln in label.read_text().splitlines() if ln.strip()]",
            "    truth = [[float(v) for v in ln.split()] for ln in lines]",
            "    dets, logits = run_onnx(pic)",
            "    probs = 1 / (1 + np.exp(-logits))",
            "    for t in truth:",
            "        best = max(range(len(dets)), key=lambda i: iou(dets[i], t[1:]))",
            "        if iou(dets[best], t[1:]) >= 0.6 and probs[best].max() >= 0.5:",
            "            pairs.append((int(t[0]), int(probs[best].argmax())))",
            "print(len(pairs), 'matches')",
            "columns = column_map(pairs, names)",
            "print('columns', columns)",
        ),
        _md(
            "## Keep it, and note the run options",
            "The last line printed is what you add to `shelfledger-vision run`. It has the right "
            "columns, the layout and the file's fingerprint (SHA-256).",
        ),
        _code(
            'target = pathlib.Path("/content/drive/MyDrive/shelfledger/detector-rfdetr.onnx")',
            "shutil.copyfile(onnx_path, target)",
            "print('saved in Google Drive:', target)",
            "print()",
            "print(detr_run_options(target, columns, SIZE))",
            "",
            "from google.colab import files",
            "files.download(str(target))",
        ),
        _md(
            "## Next",
            "Put `detector-rfdetr.onnx` next to your videos and run `shelfledger-vision run` with "
            "the options printed above, then compare with `eval-events`.",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4", "name": "train-rfdetr.ipynb"},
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
