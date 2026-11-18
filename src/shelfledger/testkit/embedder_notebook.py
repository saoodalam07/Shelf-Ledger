"""The Colab notebook that makes the picture-recognition model (an ONNX "embedder").

An embedder turns a picture of a packet into a list of numbers; two pictures of the same
packet give similar lists. The built-in one only looks at colours, so a white-and-yellow packet
lying in an orange basket looks like anything red. This one is a network already trained on
millions of pictures (ResNet-50), cut off before its last layer, and saved as a file the camera
side reads with `--onnx-model`. It is not trained on your products: your gallery does that part.
"""

from __future__ import annotations

import json
from pathlib import Path

from shelfledger.testkit.common import write_text_atomic
from shelfledger.testkit.notebook import _code, _md

TITLE = "ShelfLedger: make the recognition model"


def build_notebook() -> dict:
    cells = [
        _md(
            f"# {TITLE}",
            "",
            "This makes `embedder.onnx`, the model that tells the camera side what a packet "
            "looks like. It takes about 3 minutes. You do **not** need a GPU.",
            "",
            "Run the cells one after another with the play button. If a cell shows a red error, "
            "copy the last lines and send them to whoever helps you.",
        ),
        _code("!pip -q install onnx onnxruntime onnxscript"),
        _md(
            "## The network",
            "A ResNet-50 trained on ImageNet, with its last layer (the one that names 1000 "
            "kinds of things) removed, so it answers with 2048 numbers describing the picture.",
        ),
        _code(
            "import torch, torchvision",
            "",
            "weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2",
            "net = torchvision.models.resnet50(weights=weights)",
            "net.fc = torch.nn.Identity()",
            "net.eval()",
            "print('ok')",
        ),
        _md(
            "## Save it as a file",
            "The picture size is 224. The number of pictures at once is left open, because the "
            "camera side sends several packets together.",
        ),
        _code(
            "SIZE = 224",
            "dummy = torch.zeros(1, 3, SIZE, SIZE)",
            "torch.onnx.export(",
            "    net, dummy, 'embedder.onnx',",
            "    input_names=['input'], output_names=['embedding'],",
            "    dynamic_axes={'input': {0: 'batch'}, 'embedding': {0: 'batch'}},",
            "    opset_version=17, dynamo=False,",
            ")",
            "print('saved embedder.onnx')",
        ),
        _md(
            "## Check the file gives the same answers as the network",
            "The cell stops if it does not.",
        ),
        _code(
            "import numpy as np, onnxruntime as ort",
            "",
            "session = ort.InferenceSession('embedder.onnx', providers=['CPUExecutionProvider'])",
            "for count in (1, 3, 16):",
            "    batch = torch.rand(count, 3, SIZE, SIZE)",
            "    with torch.no_grad():",
            "        expected = net(batch).numpy()",
            "    got = session.run(None, {session.get_inputs()[0].name: batch.numpy()})[0]",
            "    assert got.shape == (count, 2048), got.shape",
            "    assert np.isfinite(got).all()",
            "    worst = float(np.abs(got - expected).max())",
            "    print(count, 'pictures: biggest difference', worst)",
            "    assert worst < 1e-3, worst",
            "print('ok')",
        ),
        _md(
            "## Keep it, and note the run options",
            "Run this and allow access to Google Drive. The last line printed is what you add "
            "to `shelfledger-vision enroll`, `calibrate`, `eval-recognition` and `run`: it names "
            "the file and its fingerprint (SHA-256).",
        ),
        _code(
            "import hashlib, pathlib, shutil",
            "from google.colab import drive",
            "",
            "drive.mount('/content/drive')",
            "target_folder = pathlib.Path('/content/drive/MyDrive/shelfledger')",
            "target_folder.mkdir(parents=True, exist_ok=True)",
            "shutil.copyfile('embedder.onnx', target_folder / 'embedder.onnx')",
            "digest = hashlib.sha256(pathlib.Path('embedder.onnx').read_bytes()).hexdigest()",
            "print('saved in Google Drive:', target_folder / 'embedder.onnx')",
            "print()",
            "print(f'--onnx-model embedder.onnx --onnx-sha256 {digest} --onnx-size {SIZE}')",
        ),
        _md(
            "## Next",
            "Download `embedder.onnx` from Google Drive (the `shelfledger` folder) and put it "
            "next to your other files on your computer.",
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": TITLE},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "cells": cells,
    }


def notebook_text() -> str:
    return json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n"


def write_notebook(path: str | Path) -> Path:
    p = Path(path)
    write_text_atomic(p, notebook_text())
    return p
