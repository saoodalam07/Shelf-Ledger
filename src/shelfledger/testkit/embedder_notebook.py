"""The Colab notebook that makes the picture-recognition model (an ONNX "embedder").

An embedder turns a picture of a packet into a list of numbers; two pictures of the same
packet give similar lists. The built-in one only looks at colours, so a white-and-yellow packet
lying in an orange basket looks like anything red. The others here are networks already trained
on millions of pictures, cut off before their last layer, and saved as a file the camera side
reads with `--onnx-model`: ResNet-50 (ImageNet) or the stronger DINOv2 (small). They are not
trained on your products: your gallery does that part.
"""

from __future__ import annotations

import json
from pathlib import Path

from shelfledger.testkit.common import write_text_atomic
from shelfledger.testkit.notebook import _code, _md

TITLE = "ShelfLedger: make the recognition model"
MODELS = ("resnet50", "dinov2", "dinov2-base")
_DINO = {  # name -> (hub name, numbers per picture, file, words)
    "dinov2": ("dinov2_vits14", 384, "embedder-dinov2.onnx", "small"),
    "dinov2-base": ("dinov2_vitb14", 768, "embedder-dinov2-base.onnx", "base (bigger, slower)"),
}

_RESNET_NET = (
    "import torch, torchvision",
    "",
    "weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2",
    "net = torchvision.models.resnet50(weights=weights)",
    "net.fc = torch.nn.Identity()",
    "net.eval()",
    "print('ok')",
)


def _dino_net(hub: str) -> tuple[str, ...]:
    return (
        "import torch",
        "",
        "# DINOv2 learned from 142 million pictures without labels. It tells apart packets",
        "# that look alike much better than ResNet-50.",
        f"net = torch.hub.load('facebookresearch/dinov2', '{hub}')",
        "net.eval()",
        "print('ok')",
    )


def build_notebook(model: str = "resnet50") -> dict:
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    dino = model in _DINO
    hub, dim, file, size_word = _DINO[model] if dino else ("", 2048, "embedder.onnx", "")
    if dino:
        network_text = (
            f"DINOv2 ({size_word}), a network trained on 142 million pictures. It answers with "
            f"{dim} numbers describing the picture. This needs internet: it downloads the network."
        )
    else:
        network_text = (
            "A ResNet-50 trained on ImageNet, with its last layer (the one that names 1000 "
            "kinds of things) removed, so it answers with 2048 numbers describing the picture."
        )
    cells = [
        _md(
            f"# {TITLE}" + (f" ({model})" if dino else ""),
            "",
            f"This makes `{file}`, the model that tells the camera side what a packet "
            "looks like. It takes about 3 minutes. You do **not** need a GPU.",
            "",
            "Run the cells one after another with the play button. If a cell shows a red error, "
            "copy the last lines and send them to whoever helps you.",
        ),
        _code("!pip -q install onnx onnxruntime onnxscript"),
        _md("## The network", network_text),
        _code(*(_dino_net(hub) if dino else _RESNET_NET)),
        _md(
            "## Save it as a file",
            "The picture size is 224. The number of pictures at once is left open, because the "
            "camera side sends several packets together.",
        ),
        _code(
            "SIZE = 224",
            "dummy = torch.zeros(1, 3, SIZE, SIZE)",
            "torch.onnx.export(",
            f"    net, dummy, '{file}',",
            "    input_names=['input'], output_names=['embedding'],",
            "    dynamic_axes={'input': {0: 'batch'}, 'embedding': {0: 'batch'}},",
            "    opset_version=17, dynamo=False,",
            ")",
            f"print('saved {file}')",
        ),
        _md(
            "## Check the file gives the same answers as the network",
            "The cell stops if it does not.",
        ),
        _code(
            "import numpy as np, onnxruntime as ort",
            "",
            f"session = ort.InferenceSession('{file}', providers=['CPUExecutionProvider'])",
            "for count in (1, 3, 16):",
            "    batch = torch.rand(count, 3, SIZE, SIZE)",
            "    with torch.no_grad():",
            "        expected = net(batch).numpy()",
            "    got = session.run(None, {session.get_inputs()[0].name: batch.numpy()})[0]",
            f"    assert got.shape == (count, {dim}), got.shape",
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
            f"shutil.copyfile('{file}', target_folder / '{file}')",
            f"digest = hashlib.sha256(pathlib.Path('{file}').read_bytes()).hexdigest()",
            f"print('saved in Google Drive:', target_folder / '{file}')",
            "print()",
            f"print(f'--onnx-model {file} --onnx-sha256 {{digest}} --onnx-size {{SIZE}}')",
        ),
        _md(
            "## Next",
            f"Download `{file}` from Google Drive (the `shelfledger` folder) and put it "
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


def notebook_text(model: str = "resnet50") -> str:
    return json.dumps(build_notebook(model), indent=1, ensure_ascii=False) + "\n"


def write_notebook(path: str | Path, model: str = "resnet50") -> Path:
    p = Path(path)
    write_text_atomic(p, notebook_text(model))
    return p
