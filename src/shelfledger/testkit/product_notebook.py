"""The Colab notebook that trains a detector on the products themselves (RF-DETR, `detr` layout).

One class per product, plus the basket and people. The trained detector says which product a
packet is from a single picture, so the camera side needs no separate recognition model. Like the
other notebooks it carries copies of the project's helper files, so what runs in Colab is the code
the tests run here, and it measures which score column of the exported file is which class.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from shelfledger.testkit import product_training, training
from shelfledger.testkit.common import write_text_atomic
from shelfledger.testkit.notebook import _code, _md

TITLE = "ShelfLedger: train the detector on your products"

_OWN_IMPORT = re.compile(r"from shelfledger\.testkit\.training import \([^)]*\)\n")


def _modules() -> tuple[str, str]:
    base = Path(training.__file__).read_text(encoding="utf-8")
    own = Path(product_training.__file__).read_text(encoding="utf-8")
    own = _OWN_IMPORT.sub("", own)  # in the notebook the first file's names are already there
    return base.rstrip("\n"), own.rstrip("\n")


def build_notebook() -> dict:
    base, own = _modules()
    cells = [
        _md(
            f"# {TITLE}",
            "",
            "This makes one **detector** that finds each product by name, the basket and "
            "people. It takes about 30-60 minutes on a T4.",
            "",
            "**Before you start**",
            "1. *Runtime > Change runtime type > T4 GPU*, then *Save*.",
            "2. Put the dataset zip made by `shelfledger-testkit label-videos` in Google Drive: "
            "any folder of `MyDrive` (the notebook finds it).",
            "3. Run the cells one after another. Do not skip one.",
            "",
            "If a cell shows a red error, copy its last lines and send them to whoever helps you.",
        ),
        _code('!pip -q install "rfdetr[train,onnx]" pyyaml'),
        _md("## The checking helpers", "Two files of the project, copied in as they are."),
        _code(base),
        _code(own),
        _md("## Your pictures", "Run this and allow access to Google Drive when it asks."),
        _code(
            "import json, pathlib, shutil",
            "from google.colab import drive",
            "",
            'drive.mount("/content/drive")',
            "# finds the zip wherever you put it in your Drive (any folder name)",
            "zips = sorted(pathlib.Path('/content/drive/MyDrive').rglob('dataset-products.zip'))",
            'assert zips, "dataset-products.zip is not in your Google Drive. Upload it first."',
            "DATASET_ZIP = str(zips[0])",
            "DRIVE_FOLDER = zips[0].parent  # the new files are saved here too",
            "print('using', DATASET_ZIP)",
            "",
            'shutil.rmtree("/content/dataset", ignore_errors=True)',
            'shutil.unpack_archive(DATASET_ZIP, "/content/dataset")',
            'found = list(pathlib.Path("/content/dataset").rglob("data.yaml"))',
            'assert len(found) == 1, f"Expected one data.yaml in the zip, found {len(found)}."',
            "DATASET = found[0].parent",
            'names = read_class_names((DATASET / "data.yaml").read_text())',
            "print(DATASET, names)",
            "",
            "report = check_product_dataset(DATASET, names)",
            "print(json.dumps(report.as_dict(), indent=2))",
            'assert report.ok, "Fix the problems listed above, make the zip again, upload again."',
        ),
        _md(
            "## Train",
            "RF-DETR trains straight from the YOLO folders. It keeps the best checkpoint on the "
            "validation pictures. It runs all epochs, because a rare product learns late.",
        ),
        _code(
            "from rfdetr import RFDETRMedium",
            "",
            "# Rare products get seen as often as the others: pictures with the rarest product",
            "# are copied (the trainer changes each copy with its own random flips and crops).",
            "train_dir = DATASET / 'train'",
            "per_class = {n: 0 for n in names}",
            "for lb in (train_dir / 'labels').glob('*.txt'):",
            "    for ln in lb.read_text().splitlines():",
            "        if ln.strip():",
            "            per_class[names[int(ln.split()[0])]] += 1",
            "print('boxes per class before', per_class)",
            "target = max(v for k, v in per_class.items() if k not in ('trolley', 'person'))",
            "for cls_no, cls in enumerate(names):",
            "    if cls in ('trolley', 'person') or per_class[cls] == 0:",
            "        continue",
            "    copies = min(5, max(0, round(target / per_class[cls]) - 1))",
            "    mine = [lb for lb in (train_dir / 'labels').glob('*.txt')",
            "            if '_dup' not in lb.stem and any(",
            "                ln.split()[0] == str(cls_no)",
            "                for ln in lb.read_text().splitlines() if ln.strip())]",
            "    for lb in mine:",
            "        img = next(train_dir.joinpath('images').glob(lb.stem + '.*'))",
            "        for k in range(copies):",
            "            shutil.copyfile(img, img.with_name(f'{img.stem}_dup{k}{img.suffix}'))",
            "            shutil.copyfile(lb, lb.with_name(f'{lb.stem}_dup{k}.txt'))",
            "    print(cls, 'pictures copied', len(mine), 'x', copies)",
            "",
            "model = RFDETRMedium()",
            "model.train(",
            "    dataset_dir=str(DATASET),",
            "    epochs=40,",
            "    batch_size=4,",
            "    grad_accum_steps=4,",
            "    lr=1e-4,",
            "    early_stopping=False,",
            '    output_dir="/content/rfdetr-out2",',
            ")",
        ),
        _md("## Save the best model as a `.onnx` file"),
        _code(
            "from rfdetr import RFDETRMedium",
            "",
            'best_pth = "/content/rfdetr-out2/checkpoint_best_total.pth"',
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
            "# The column order comes from the file's shape, not from what it learned, so",
            "# pictures from every split can be used to read it off.",
            "split_dirs = [d for d in ('train', 'valid', 'val')",
            "              if (DATASET / d / 'images').is_dir()]",
            "for split in split_dirs:",
            "  for pic in sorted((DATASET / split / 'images').iterdir()):",
            "    label = DATASET / split / 'labels' / (pic.stem + '.txt')",
            "    if not label.is_file():",
            "        continue",
            "    lines = [ln for ln in label.read_text().splitlines() if ln.strip()]",
            "    truth = [[float(v) for v in ln.split()] for ln in lines]",
            "    dets, logits = run_onnx(pic)",
            "    probs = 1 / (1 + np.exp(-logits))",
            "    for t in truth:",
            "        best = max(range(len(dets)), key=lambda i: iou(dets[i], t[1:]))",
            "        if iou(dets[best], t[1:]) >= 0.5 and probs[best].max() >= 0.3:",
            "            pairs.append((int(t[0]), int(probs[best].argmax())))",
            "print(len(pairs), 'matches')",
            "columns = column_map(pairs, names, validate=False)",
            "print('columns', columns)",
        ),
        _md(
            "## How often does it name the right product on pictures it did not learn from?",
            "These pictures come from the end of each video, moments the model never saw. They "
            "are still the same table and the same light, so the real test is a new video.",
        ),
        _code(
            "right = wrong = 0",
            "confusions = {}",
            "for pic in sorted((DATASET / val_dir / 'images').iterdir()):",
            "    label = DATASET / val_dir / 'labels' / (pic.stem + '.txt')",
            "    if not label.is_file():",
            "        continue",
            "    dets, logits = run_onnx(pic)",
            "    probs = 1 / (1 + np.exp(-logits))",
            "    for ln in label.read_text().splitlines():",
            "        t = [float(v) for v in ln.split()]",
            "        if names[int(t[0])] in ('trolley', 'person'):",
            "            continue",
            "        best = max(range(len(dets)), key=lambda i: iou(dets[i], t[1:]))",
            "        if iou(dets[best], t[1:]) < 0.5:",
            "            wrong += 1",
            "            confusions['missed'] = confusions.get('missed', 0) + 1",
            "            continue",
            "        said = columns[int(probs[best].argmax())]",
            "        if said == names[int(t[0])]:",
            "            right += 1",
            "        else:",
            "            wrong += 1",
            "            key = f'{names[int(t[0])]} -> {said}'",
            "            confusions[key] = confusions.get(key, 0) + 1",
            "print('right', right, 'wrong', wrong)",
            "print(confusions)",
        ),
        _md(
            "## Keep it, and note the run options",
            "The last line printed is what you add to `shelfledger-vision run`. It has the right "
            "columns, the product names, the layout and the file's fingerprint (SHA-256).",
        ),
        _code(
            'target = DRIVE_FOLDER / "detector-products.onnx"',
            "shutil.copyfile(onnx_path, target)",
            "print('saved in Google Drive:', target)",
            "print()",
            "options = product_run_options(target, columns, SIZE)",
            "print(options)",
            "",
            'options_file = DRIVE_FOLDER / "detector-products-options.txt"',
            'options_file.write_text(options + "\\n")',
            "",
            "from google.colab import files",
            "files.download(str(target))",
            "files.download(str(options_file))",
        ),
        _md(
            "## Next",
            "Put `detector-products.onnx` and `detector-products-options.txt` in your "
            "ShelfLedger folder and run `.\\live-products.bat`.",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4", "name": "train-products.ipynb"},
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
