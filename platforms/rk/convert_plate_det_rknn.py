#!/usr/bin/env python3
"""Convert Global/CN YOLOX-Tiny 640x640 plate detector ONNX to RKNN 2.3.2 (INT8 W8A8 or FP16).

Matches the exact MODEL-CARD / vb-runtime YOLOX preprocessing contract:
  - Input: ``images`` ``FLOAT32 [1, 3, 640, 640]``, BGR 0-255, top-left letterbox pad 114
  - Output: ``output`` ``FLOAT32 [1, 8400, 6]``, ``num_classes=1``, ``strides=[8, 16, 32]``
  - ``mean_values=[[0, 0, 0]]``, ``std_values=[[1, 1, 1]]``, ``quant_img_RGB2BGR=True``
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import cv2
import numpy as np


def letterbox_bgr(path: Path, size: int = 640) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read calibration image: {path}")
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--target", choices=("rk3576", "rk3588"), required=True)
    ap.add_argument("--precision", choices=("int8", "fp16"), default="int8")
    ap.add_argument("--calib-list", type=Path, default=None, help="Required when --precision int8")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

    if args.precision == "int8" and args.calib_list is None:
        raise SystemExit("--calib-list is required for --precision int8")

    import onnx
    graph = onnx.load(str(args.onnx)).graph
    in_dims = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in graph.output[0].type.tensor_type.shape.dim]
    if in_dims != [1, 3, 640, 640] or out_dims != [1, 8400, 6]:
        raise RuntimeError(f"unexpected ONNX shapes: in={in_dims} out={out_dims}")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    dataset_txt: Path | None = None
    calib_count = 0
    if args.precision == "int8":
        assert args.calib_list is not None
        sources = [Path(l.strip()) for l in args.calib_list.read_text().splitlines() if l.strip()]
        derived_dir = args.work_dir / "calib_640_png"
        derived_dir.mkdir(parents=True, exist_ok=True)
        derived_paths: list[Path] = []
        for idx, src in enumerate(sources):
            dst = derived_dir / f"{idx:04d}.png"
            if not dst.is_file():
                cv2.imwrite(str(dst), letterbox_bgr(src, 640))
            derived_paths.append(dst)
        dataset_txt = args.work_dir / "dataset_plate_global_640.txt"
        dataset_txt.write_text("".join(f"{p}\n" for p in derived_paths))
        calib_count = len(derived_paths)

    from rknn.api import RKNN
    sdk_ver = importlib.metadata.version("rknn-toolkit2")
    rk = RKNN(verbose=False)
    try:
        cfg_kwargs = {
            "mean_values": [[0, 0, 0]],
            "std_values": [[1, 1, 1]],
            "target_platform": args.target,
            "optimization_level": 3,
        }
        if args.precision == "int8":
            cfg_kwargs["quantized_dtype"] = "w8a8"
            cfg_kwargs["quant_img_RGB2BGR"] = True
        assert rk.config(**cfg_kwargs) == 0, "rknn.config failed"
        assert rk.load_onnx(model=str(args.onnx)) == 0, "rknn.load_onnx failed"
        if args.precision == "int8":
            assert rk.build(do_quantization=True, dataset=str(dataset_txt)) == 0, "rknn.build(int8) failed"
        else:
            assert rk.build(do_quantization=False) == 0, "rknn.build(fp16) failed"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        assert rk.export_rknn(str(args.out)) == 0, "rknn.export_rknn failed"
    finally:
        rk.release()

    manifest = {
        "source_onnx": args.onnx.name,
        "source_onnx_sha256": sha256_file(args.onnx),
        "rknn_file": args.out.name,
        "rknn_sha256": sha256_file(args.out),
        "rknn_bytes": args.out.stat().st_size,
        "target_platform": args.target,
        "precision": args.precision,
        "sdk_version": sdk_ver,
        "calib_count": calib_count,
        "input_contract": {"name": "images", "shape": in_dims, "color": "BGR", "range": "0-255", "letterbox_pad": 114},
        "output_contract": {"name": "output", "shape": out_dims, "num_classes": 1, "strides": [8, 16, 32]},
    }
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
