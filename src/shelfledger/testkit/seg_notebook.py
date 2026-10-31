"""The Colab notebook that trains YOLO26 on a Roboflow polygon export.

The pictures are labelled with an outline and a product name per packet. The notebook turns each
outline into the box that just touches it, cleans the labels, splits the videos into training and
validation, trains one detector with five classes (each product, the basket, a person), checks
the exported file on the validation pictures and writes the run options for both ways of naming.
Like the other notebooks it carries copies of the project's helper files.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from shelfledger.testkit import seg_training, training, yolo_training
from shelfledger.testkit.common import write_text_atomic
from shelfledger.testkit.notebook import _code, _md

TITLE = "ShelfLedger: train YOLO26 on outlined packets (one class per product)"

_OWN_IMPORT = re.compile(r"from shelfledger\.testkit\.training import \([^)]*\)\n")


def _modules() -> tuple[str, str, str]:
    base = Path(training.__file__).read_text(encoding="utf-8")
    yolo = _OWN_IMPORT.sub("", Path(yolo_training.__file__).read_text(encoding="utf-8"))
    seg = _OWN_IMPORT.sub("", Path(seg_training.__file__).read_text(encoding="utf-8"))
    return base.rstrip("\n"), yolo.rstrip("\n"), seg.rstrip("\n")


def build_notebook() -> dict:
    base, yolo, seg = _modules()
    cells = [
        _md(
            f"# {TITLE}",
            "",
            "One **detector** that finds each product (`sooper`, `nimcos-salty-sticks`, "
            "`chocolatto`), the basket (`trolley`) and people (`person`). The outlines you drew "
            "in Roboflow become boxes that touch each packet's edge. It takes about 30-60 "
            "minutes on a T4.",
            "",
            "**Before you start**",
            "1. *Runtime > Change runtime type > T4 GPU*, then *Save*.",
            "2. The Roboflow export (YOLOv8 format, a `.zip`) must be in Google Drive, in any "
            "folder of `MyDrive`. Its name must start with `shelfledger-seg`.",
            "3. Run the cells one after another. Do not skip one.",
            "",
            "If a cell shows a red error, copy its last lines and send them to whoever helps you.",
        ),
        _code('!pip -q install "ultralytics>=8.4.0" onnx onnxruntime pyyaml'),
        _md("## The helpers", "Three files of the project, copied in as they are."),
        _code(base),
        _code(yolo),
        _code(seg),
        _md("## Your pictures", "Run this and allow access to Google Drive when it asks."),
        _code("import json, pathlib, shutil"),
        _code(
            "from google.colab import drive",
            "",
            'drive.mount("/content/drive")',
            "zips = sorted(",
            "    pathlib.Path('/content/drive/MyDrive').rglob('shelfledger-seg*.zip'),",
            "    key=lambda p: p.stat().st_mtime,",
            ")",
            'assert zips, "No shelfledger-seg*.zip in your Google Drive. Upload the export."',
            "DATASET_ZIP = zips[-1]  # the newest one",
            "DRIVE_FOLDER = DATASET_ZIP.parent  # the new files are saved here too",
            "print('using', DATASET_ZIP)",
            "",
            'shutil.rmtree("/content/dataset", ignore_errors=True)',
            'shutil.unpack_archive(str(DATASET_ZIP), "/content/dataset")',
            'found = list(pathlib.Path("/content/dataset").rglob("data.yaml"))',
            'assert len(found) == 1, f"Expected one data.yaml in the zip, found {len(found)}."',
            "DATASET = found[0].parent",
            'names = read_class_names((DATASET / "data.yaml").read_text())',
            "CLASSES = tuple(names)  # the order the trained file will use",
            "print(DATASET, names)",
        ),
        _md(
            "## Make the training and checking pictures",
            "Boxes from outlines, only the biggest basket piece kept, and **whole videos** kept "
            "apart for checking, so the checking pictures are really new. Read the warnings.",
        ),
        _code(
            'YOLO_DATASET = "/content/yolo-dataset"',
            "report = build_detection_dataset(DATASET, YOLO_DATASET, names)",
            "YAML = write_data_yaml(YOLO_DATASET, names)",
            "print(json.dumps(report['split'], indent=2))",
            "print('training videos:', report['videos']['train'])",
            "print('checking videos:', report['videos']['valid'])",
            "print('dropped:', report['dropped'])",
            "for warning in report['warnings']:",
            "    print('WARNING:', warning)",
        ),
        _md(
            "## Train",
            "YOLO26 medium, 80 rounds, pictures of 960 pixels (packets are small in the "
            "picture). It keeps the best round on the checking pictures.",
        ),
        _code(
            "from ultralytics import YOLO",
            "",
            "IMGSZ = 960",
            'model = YOLO("yolo26m.pt")',
            "model.train(",
            "    data=str(YAML),",
            "    epochs=80,",
            "    imgsz=IMGSZ,",
            "    batch=8,",
            "    patience=100,",
            '    project="/content/yolo-out",',
            '    name="run",',
            "    exist_ok=True,",
            "    seed=0,",
            ")",
        ),
        _md("## How well does it find things on videos it did not learn from?"),
        _code(
            'best = YOLO("/content/yolo-out/run/weights/best.pt")',
            "metrics = best.val(data=str(YAML), imgsz=IMGSZ)",
            "for index, name in enumerate(CLASSES):",
            "    print(name, 'mAP50', round(float(metrics.box.ap50[index]), 3))",
        ),
        _md(
            "## Save it as a `.onnx` file and check the file",
            "The file is run here the way the camera side runs it, so the box layout and the "
            "class order are proven, not assumed.",
        ),
        _code(
            "# a fresh copy, and end2end asked for by name: the checking above can leave the model",
            "# in its other mode, and then the file comes out in the older layout",
            'fresh = YOLO("/content/yolo-out/run/weights/best.pt")',
            "onnx_path = str(",
            '    fresh.export(format="onnx", imgsz=IMGSZ, opset=17, simplify=True, end2end=True)',
            ")",
            "print(onnx_path)",
            "report_file = check_export(onnx_path, YOLO_DATASET, split='valid', size=IMGSZ)",
            "print(json.dumps(report_file, indent=2))",
            "for cls in CLASSES:",
            "    total = report_file['total'][cls]",
            "    share = report_file['found'][cls] / total if total else 0",
            "    print(cls, 'found', report_file['found'][cls], 'of', total, f'({share:.0%})')",
            "print('found but with the wrong class:', report_file['wrong_class'])",
        ),
        _md(
            "## Keep it, and note the run options",
            "Two lines are written: one when the detector says the product's name, one when the "
            "detector only says `item` and Gemini names it. Use either with "
            "`shelfledger-vision run`.",
        ),
        _code(
            'target = DRIVE_FOLDER / "detector-yolo26-seg.onnx"',
            "shutil.copyfile(onnx_path, target)",
            "print('saved in Google Drive:', target)",
            "layout = output_layout(tuple(report_file['output_shape']))",
            "by_name = name_options(target, names, IMGSZ, layout)",
            "by_gemini = item_options(target, names, IMGSZ, layout)",
            "print()",
            "print('detector says the product:', by_name)",
            "print()",
            "print('Gemini says the product:', by_gemini)",
            "",
            'names_file = DRIVE_FOLDER / "detector-yolo26-seg-names-options.txt"',
            'names_file.write_text(by_name + "\\n")',
            'gemini_file = DRIVE_FOLDER / "detector-yolo26-seg-options.txt"',
            'gemini_file.write_text(by_gemini + "\\n")',
            "",
            "from google.colab import files",
            "for f in (target, names_file, gemini_file):",
            "    files.download(str(f))",
        ),
        _md(
            "## Next",
            "Put `detector-yolo26-seg.onnx` and the two options files in your ShelfLedger folder.",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4", "name": "train-yolo26-seg.ipynb"},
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
