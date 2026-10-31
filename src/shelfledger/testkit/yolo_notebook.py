"""The Colab notebook that trains YOLO26 to find packets, the basket and people.

The detector does not name the product: that is the recognition step's job (Gemini Embedding 2).
The notebook takes the dataset made for the product detector and merges the product classes into
"item". Like the other notebooks it carries copies of the project's helper files, so what runs in
Colab is the code the tests run here, and it checks the exported file on your own pictures.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from shelfledger.testkit import training, yolo_training
from shelfledger.testkit.common import write_text_atomic
from shelfledger.testkit.notebook import _code, _md

TITLE = "ShelfLedger: train YOLO26 to find packets, the basket and people"

_OWN_IMPORT = re.compile(r"from shelfledger\.testkit\.training import \([^)]*\)\n")


def _modules() -> tuple[str, str]:
    base = Path(training.__file__).read_text(encoding="utf-8")
    own = Path(yolo_training.__file__).read_text(encoding="utf-8")
    own = _OWN_IMPORT.sub("", own)  # in the notebook the first file's names are already there
    return base.rstrip("\n"), own.rstrip("\n")


def build_notebook() -> dict:
    base, own = _modules()
    cells = [
        _md(
            f"# {TITLE}",
            "",
            "This makes one **detector** that finds three things: a packet (`item`), the basket "
            "(`trolley`) and people (`person`). It does not say which product a packet is: "
            "that is done afterwards by the recognition step. It takes about 20-40 minutes on a "
            "T4.",
            "",
            "**Before you start**",
            "1. *Runtime > Change runtime type > T4 GPU*, then *Save*.",
            "2. `dataset-products.zip` must be in Google Drive (any folder of `MyDrive`: the "
            "notebook finds it). It is the same zip the product detector used.",
            "3. Run the cells one after another. Do not skip one.",
            "",
            "If a cell shows a red error, copy its last lines and send them to whoever helps you.",
        ),
        _code('!pip -q install "ultralytics>=8.4.0" onnx onnxruntime pyyaml'),
        _md("## The checking helpers", "Two files of the project, copied in as they are."),
        _code(base),
        _code(own),
        _md("## Your pictures", "Run this and allow access to Google Drive when it asks."),
        _code("import json, pathlib, shutil"),
        _code(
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
        ),
        _md(
            "## Make the three-class dataset",
            "Every product becomes `item`. The basket and people stay as they are.",
        ),
        _code(
            'YOLO_DATASET = "/content/yolo-dataset"',
            "counts = merge_products_to_item(DATASET, YOLO_DATASET, names)",
            "",
            "# More pictures, if you made them: a Roboflow export (YOLO format) named",
            "# dataset-extra.zip, anywhere in your Drive. Its classes: item, trolley, person",
            "# (a product name counts as item).",
            "extra = sorted(pathlib.Path('/content/drive/MyDrive').rglob('dataset-extra.zip'))",
            "if extra:",
            "    shutil.rmtree('/content/extra', ignore_errors=True)",
            "    shutil.unpack_archive(str(extra[0]), '/content/extra')",
            "    yamls = list(pathlib.Path('/content/extra').rglob('data.yaml'))",
            "    assert len(yamls) == 1, f'dataset-extra.zip has {len(yamls)} data.yaml, need 1'",
            "    extra_names = read_class_names(yamls[0].read_text())",
            "    counts = add_dataset(yamls[0].parent, YOLO_DATASET, extra_names, counts)",
            "    print('added', extra[0], extra_names)",
            "else:",
            "    print('no dataset-extra.zip in Drive: training on dataset-products.zip only')",
            "YAML = write_data_yaml(YOLO_DATASET, counts)",
            "print(json.dumps(counts, indent=2))",
        ),
        _md(
            "## Train",
            "YOLO26 medium, 60 rounds. It keeps the best round on your validation pictures. "
            "Early stopping is off, so a slow start does not end the training too soon.",
        ),
        _code(
            "from ultralytics import YOLO",
            "",
            'model = YOLO("yolo26m.pt")',
            "model.train(",
            "    data=str(YAML),",
            "    epochs=60,",
            "    imgsz=640,",
            "    batch=16,",
            "    patience=100,",
            '    project="/content/yolo-out",',
            '    name="run",',
            "    exist_ok=True,",
            "    seed=0,",
            ")",
        ),
        _md("## How well does it find things on pictures it did not learn from?"),
        _code(
            'best = YOLO("/content/yolo-out/run/weights/best.pt")',
            "metrics = best.val(data=str(YAML), imgsz=640)",
            "for index, name in enumerate(CLASSES):",
            "    print(name, 'mAP50', round(float(metrics.box.ap50[index]), 3))",
        ),
        _md(
            "## Save it as a `.onnx` file and check the file",
            "The file is run here the way the camera side runs it, on your validation "
            "pictures, so the box layout and the class order are proven, not assumed.",
        ),
        _code(
            "# a fresh copy, and end2end asked for by name: the checking above can leave the model",
            "# in its other mode, and then the file comes out in the older layout",
            'fresh = YOLO("/content/yolo-out/run/weights/best.pt")',
            "onnx_path = str(",
            '    fresh.export(format="onnx", imgsz=640, opset=17, simplify=True, end2end=True)',
            ")",
            "print(onnx_path)",
            "report = check_export(onnx_path, YOLO_DATASET, split=next(",
            "    s for s in ('valid', 'val') if s in counts))",
            "print(json.dumps(report, indent=2))",
            "for cls in CLASSES:",
            "    total = report['total'][cls]",
            "    share = report['found'][cls] / total if total else 0",
            "    print(cls, 'found', report['found'][cls], 'of', total, f'({share:.0%})')",
            "print('found but with the wrong class:', report['wrong_class'])",
        ),
        _md(
            "## Keep it, and note the run options",
            "The last line printed is what you add to `shelfledger-vision run`. It has the "
            "classes, the layout and the file's fingerprint (SHA-256).",
        ),
        _code(
            'target = DRIVE_FOLDER / "detector-yolo26.onnx"',
            "shutil.copyfile(onnx_path, target)",
            "print('saved in Google Drive:', target)",
            "print()",
            "options = yolo_run_options(target, 640, output_layout(tuple(report['output_shape'])))",
            "print(options)",
            "",
            'options_file = DRIVE_FOLDER / "detector-yolo26-options.txt"',
            'options_file.write_text(options + "\\n")',
            "",
            "from google.colab import files",
            "files.download(str(target))",
            "files.download(str(options_file))",
        ),
        _md(
            "## Next",
            "Put `detector-yolo26.onnx` and `detector-yolo26-options.txt` in your ShelfLedger "
            "folder, then follow the steps for the recognition gallery and `live-yolo.bat`.",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4", "name": "train-yolo26.ipynb"},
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
