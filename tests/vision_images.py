"""Made-up packets for testing recognition: each product gets its own random colour layout, and
`shot` makes a "photo" of it with a different light, angle, blur, noise and sometimes a hand over
part of it."""

import cv2
import numpy as np


def packet(seed: int, variant: int | None = None, w: int = 120, h: int = 160) -> np.ndarray:
    r = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = r.integers(30, 230, 3)
    for _ in range(int(r.integers(3, 7))):
        x1, y1 = int(r.integers(0, w - 20)), int(r.integers(0, h - 20))
        x2, y2 = min(w, x1 + int(r.integers(15, 70))), min(h, y1 + int(r.integers(15, 90)))
        img[y1:y2, x1:x2] = r.integers(20, 240, 3)
    for _ in range(3):
        center = (int(r.integers(10, w - 10)), int(r.integers(10, h - 10)))
        color = tuple(int(v) for v in r.integers(20, 240, 3))
        cv2.circle(img, center, int(r.integers(6, 25)), color, -1)
    if variant is not None:  # same design, different flavour colour
        flavours = [(40, 40, 220), (40, 200, 40), (220, 60, 60), (30, 200, 230), (200, 40, 200)]
        img[60:100, 30:90] = flavours[variant % len(flavours)]
    return img


def shot(img: np.ndarray, rng: np.random.Generator, *, hard: bool = True) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), rng.uniform(0.85, 1.15))
    out = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = np.clip(out.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20), 0, 255)
    out = np.clip(out + rng.normal(0, rng.uniform(0, 10), out.shape), 0, 255).astype(np.uint8)
    if hard and rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (5, 5), rng.uniform(0.5, 2))
    if hard and rng.random() < 0.4:  # a hand over part of the packet
        oh, ow = int(h * rng.uniform(0.1, 0.35)), int(w * rng.uniform(0.2, 0.5))
        y, x = int(rng.integers(0, h - oh)), int(rng.integers(0, w - ow))
        out[y : y + oh, x : x + ow] = rng.integers(120, 200, 3)
    return out


def constant_onnx(path, output, input_shape=(1, 3, 640, 640)):
    """A tiny ONNX 'detector' that ignores the picture and always answers `output`."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    output = np.asarray(output, dtype=np.float32)
    const = helper.make_node(
        "Constant", [], ["out"], value=numpy_helper.from_array(output, name="c")
    )
    graph = helper.make_graph(
        [const],
        "constant",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, list(input_shape))],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, list(output.shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.write_bytes(model.SerializeToString())
    return path


def detr_onnx(path, dets, labels, input_shape=(1, 3, 576, 576), names=("dets", "labels")):
    """A tiny ONNX 'RF-DETR' that ignores the picture and always answers boxes and scores."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    arrays = [np.asarray(dets, dtype=np.float32), np.asarray(labels, dtype=np.float32)]
    nodes = [
        helper.make_node("Constant", [], [name], value=numpy_helper.from_array(a, name=f"c_{name}"))
        for name, a in zip(names, arrays, strict=True)
    ]
    graph = helper.make_graph(
        nodes,
        "constant-detr",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, list(input_shape))],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, list(a.shape))
            for name, a in zip(names, arrays, strict=True)
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.write_bytes(model.SerializeToString())
    return path
