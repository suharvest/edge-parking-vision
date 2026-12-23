#!/usr/bin/env python3
"""Build-time ONNX graph normalization and RKNN 2.3.2 FP16 helper for fast-plate-ocr CCT models.

Upstream ``fast-plate-ocr`` models (``cct_s_v2_global.onnx``, ``cct_xs_v2_global.onnx``)
take ``UINT8 [batch, 64, 128, 3]`` (NHWC), immediately execute
``Cast(float32) -> Mul(1/255) -> Transpose(NHWC->NCHW)``, and output two heads
(``plate: FLOAT[batch, 10, 37]`` and ``region: FLOAT[batch, 66]``).

This script produces a unified ``FLOAT32 [1, 3, 64, 128] -> FLOAT32 [1, 10, 37]``
single-output ONNX model that matches ``vb-runtime``'s existing Stage-2 TensorRT,
RKNN, and CPU preprocessing/tensor-binding contracts with zero runtime backend changes.

Optional RKNN 2.3.2 FP16 conversion uses the empirically verified settings:
- ``disable_rules=['fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa']``
- ``do_quantization=False`` (W8A8 INT8 collapses CCT padding slots and is disallowed)
- ``mean_values=[[0, 0, 0]]``, ``std_values=[[255, 255, 255]]`` (matches ``rknn_stage2.cpp`` UINT8 input)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

RKNN_DISABLE_RULES = ["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"]
SUPPORTED_RKNN_TARGETS = ("rk3576", "rk3588")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_scalar_constant(graph, name: str) -> float | None:
    import numpy as np
    from onnx import numpy_helper

    for init in graph.initializer:
        if init.name == name:
            arr = numpy_helper.to_array(init)
            if arr.size == 1:
                return float(np.reshape(arr, (1,))[0])
            return None
    for node in graph.node:
        if node.op_type == "Constant" and node.output and node.output[0] == name:
            for attr in node.attribute:
                if attr.name == "value":
                    arr = numpy_helper.to_array(attr.t)
                    if arr.size == 1:
                        return float(np.reshape(arr, (1,))[0])
                elif attr.name == "value_float":
                    return float(attr.f)
    return None


def _get_int_attr(node, attr_name: str) -> int | None:
    for attr in node.attribute:
        if attr.name == attr_name:
            return int(attr.i)
    return None


def _get_ints_attr(node, attr_name: str) -> list[int] | None:
    for attr in node.attribute:
        if attr.name == attr_name:
            return [int(v) for v in attr.ints]
    return None


def _consumers_by_tensor(nodes) -> dict[str, list]:
    consumers: dict[str, list] = {}
    for node in nodes:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)
    return consumers


def _select_plate_output(graph, preferred_name: str = "plate"):
    if len(graph.output) == 1:
        return graph.output[0]
    for out in graph.output:
        if out.name == preferred_name:
            return out
    for out in graph.output:
        dims = out.type.tensor_type.shape.dim
        if len(dims) == 3:
            return out
    names = [o.name for o in graph.output]
    raise ValueError(f"cannot identify plate output among {names}")


def _freeze_batch_dim(value_info, batch: int = 1) -> None:
    tt = value_info.type.tensor_type
    if not tt.HasField("shape") or len(tt.shape.dim) == 0:
        return
    d0 = tt.shape.dim[0]
    if d0.dim_param or d0.dim_value == 0:
        d0.ClearField("dim_param")
        d0.dim_value = batch


def _prune_dead_graph_elements(graph, keep_outputs: list[str]) -> None:
    producer: dict[str, Any] = {}
    for node in graph.node:
        for out in node.output:
            if out:
                producer[out] = node

    live_nodes: set[int] = set()
    live_tensors: set[str] = set(keep_outputs)
    stack = list(keep_outputs)
    while stack:
        tensor_name = stack.pop()
        node = producer.get(tensor_name)
        if node is None:
            continue
        nid = id(node)
        if nid in live_nodes:
            continue
        live_nodes.add(nid)
        for inp in node.input:
            if inp:
                live_tensors.add(inp)
                stack.append(inp)

    kept_nodes = [n for n in graph.node if id(n) in live_nodes]
    del graph.node[:]
    graph.node.extend(kept_nodes)

    kept_inits = [i for i in graph.initializer if i.name in live_tensors]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)

    kept_vis = [v for v in graph.value_info if v.name in live_tensors]
    del graph.value_info[:]
    graph.value_info.extend(kept_vis)


def prepare_cct_onnx(
    input_path: Path,
    output_path: Path,
    *,
    plate_output_name: str = "plate",
    batch_size: int = 1,
) -> dict[str, Any]:
    """Strip ``Cast+Mul(1/255)+Transpose`` prefix, freeze batch=1, prune ``region`` head."""
    import onnx
    from onnx import TensorProto, helper, shape_inference

    if batch_size != 1:
        raise ValueError(f"vb-runtime Stage-2 requires batch_size=1, got {batch_size}")

    model = onnx.load(str(input_path))
    graph = model.graph
    nodes_before = len(graph.node)

    if len(graph.input) != 1:
        raise ValueError(f"expected single graph input, got {len(graph.input)}")
    orig_input = graph.input[0]
    tt = orig_input.type.tensor_type
    if tt.elem_type != TensorProto.UINT8:
        raise ValueError(
            f"expected raw UINT8 NHWC input, got elem_type={tt.elem_type} on {orig_input.name!r}"
        )
    dims = [d.dim_value for d in tt.shape.dim]
    if len(dims) != 4 or dims[3] != 3 or dims[1] <= 0 or dims[2] <= 0:
        raise ValueError(f"expected NHWC [B, H, W, 3] input, got dims={dims}")
    height, width = int(dims[1]), int(dims[2])

    consumers = _consumers_by_tensor(graph.node)

    # 1. Trace Cast(UINT8->FLOAT)
    input_consumers = consumers.get(orig_input.name, [])
    cast_nodes = [
        n for n in input_consumers
        if n.op_type == "Cast" and _get_int_attr(n, "to") == TensorProto.FLOAT
    ]
    if len(cast_nodes) != 1 or len(input_consumers) != 1:
        raise ValueError(
            f"expected single Cast(FLOAT) consumer of {orig_input.name!r}, "
            f"got {[n.op_type for n in input_consumers]}"
        )
    cast_node = cast_nodes[0]
    cast_out = cast_node.output[0]

    # 2. Trace Mul(1/255)
    cast_consumers = consumers.get(cast_out, [])
    if len(cast_consumers) != 1 or cast_consumers[0].op_type != "Mul":
        raise ValueError(
            f"expected single Mul(1/255) consumer of Cast, got {[n.op_type for n in cast_consumers]}"
        )
    mul_node = cast_consumers[0]
    other_inputs = [inp for inp in mul_node.input if inp != cast_out]
    if len(other_inputs) != 1:
        raise ValueError(f"unexpected Mul inputs: {list(mul_node.input)}")
    scale = _extract_scalar_constant(graph, other_inputs[0])
    if scale is None or not math.isclose(scale, 1.0 / 255.0, rel_tol=1e-4, abs_tol=1e-6):
        raise ValueError(f"expected Mul by 1/255 (~0.00392157), got scale={scale!r}")
    mul_out = mul_node.output[0]

    # 3. Trace Transpose(perm=[0, 3, 1, 2])
    mul_consumers = consumers.get(mul_out, [])
    if len(mul_consumers) != 1 or mul_consumers[0].op_type != "Transpose":
        raise ValueError(
            f"expected single Transpose(0,3,1,2) consumer of Mul, "
            f"got {[n.op_type for n in mul_consumers]}"
        )
    transpose_node = mul_consumers[0]
    perm = _get_ints_attr(transpose_node, "perm")
    if perm != [0, 3, 1, 2]:
        raise ValueError(f"expected Transpose perm=[0, 3, 1, 2], got {perm}")
    transpose_out = transpose_node.output[0]

    # 4. Replace graph input with FLOAT32 [1, 3, H, W] and rewire consumers of transpose_out.
    new_input_name = orig_input.name
    new_input = helper.make_tensor_value_info(
        new_input_name, TensorProto.FLOAT, [batch_size, 3, height, width]
    )
    del graph.input[:]
    graph.input.append(new_input)

    prefix_ids = {id(cast_node), id(mul_node), id(transpose_node)}
    kept_after_strip = []
    for node in graph.node:
        if id(node) in prefix_ids:
            continue
        for idx, inp in enumerate(node.input):
            if inp == transpose_out:
                node.input[idx] = new_input_name
        kept_after_strip.append(node)
    del graph.node[:]
    graph.node.extend(kept_after_strip)

    # 5. Keep only plate output and freeze batch=1.
    plate_out = _select_plate_output(graph, preferred_name=plate_output_name)
    _freeze_batch_dim(plate_out, batch=batch_size)
    del graph.output[:]
    graph.output.append(plate_out)

    # Clear stale value_info shapes before pruning & re-running shape inference.
    del graph.value_info[:]
    _prune_dead_graph_elements(graph, [plate_out.name])

    model = shape_inference.infer_shapes(model)
    for out in model.graph.output:
        _freeze_batch_dim(out, batch=batch_size)
    for vi in model.graph.value_info:
        _freeze_batch_dim(vi, batch=batch_size)
    onnx.checker.check_model(model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))

    out_dims = [int(d.dim_value) for d in model.graph.output[0].type.tensor_type.shape.dim]
    return {
        "input_name": model.graph.input[0].name,
        "input_shape": [batch_size, 3, height, width],
        "input_dtype": "float32",
        "output_name": model.graph.output[0].name,
        "output_shape": out_dims,
        "output_dtype": "float32",
        "nodes_before": nodes_before,
        "nodes_after": len(model.graph.node),
        "sha256": sha256_file(output_path),
    }


def verify_onnx_parity(
    raw_onnx: Path,
    prepared_onnx: Path,
    *,
    num_samples: int = 4,
    tol: float = 1e-5,
    seed: int = 2026,
) -> float:
    """Compare raw UINT8 NHWC ONNX vs normalized FLOAT32 NCHW ONNX via ONNX Runtime."""
    import numpy as np
    import onnxruntime as ort

    raw_sess = ort.InferenceSession(str(raw_onnx), providers=["CPUExecutionProvider"])
    prep_sess = ort.InferenceSession(str(prepared_onnx), providers=["CPUExecutionProvider"])

    raw_in = raw_sess.get_inputs()[0]
    prep_in = prep_sess.get_inputs()[0]
    prep_out_name = prep_sess.get_outputs()[0].name

    # Match raw output by name if present, else first 3D output.
    raw_out_names = [o.name for o in raw_sess.get_outputs()]
    raw_target = prep_out_name if prep_out_name in raw_out_names else raw_out_names[0]

    _, c, h, w = prep_in.shape
    if c != 3:
        raise ValueError(f"expected prepared NCHW 3-channel input, got {prep_in.shape}")

    rng = np.random.default_rng(seed)
    max_diff = 0.0
    for _ in range(num_samples):
        img_u8 = rng.integers(0, 256, size=(1, h, w, 3), dtype=np.uint8)
        img_f32 = np.transpose(img_u8.astype(np.float32) * np.float32(1.0 / 255.0), (0, 3, 1, 2))
        ref = raw_sess.run([raw_target], {raw_in.name: img_u8})[0]
        got = prep_sess.run([prep_out_name], {prep_in.name: img_f32})[0]
        diff = float(np.max(np.abs(ref - got)))
        max_diff = max(max_diff, diff)

    if max_diff > tol:
        raise AssertionError(
            f"ONNX parity diff {max_diff:.3e} exceeds tolerance {tol:.3e}"
        )
    return max_diff


def build_rknn_fp16(
    prepared_onnx: Path,
    rknn_out: Path,
    *,
    target: str,
    rknn_cls: Any = None,
) -> dict[str, Any]:
    """Export RKNN 2.3.2 FP16 artifact (never W8A8 INT8) with SDPA fusion disabled."""
    if target not in SUPPORTED_RKNN_TARGETS:
        raise ValueError(
            f"unsupported RKNN target {target!r}; expected one of {SUPPORTED_RKNN_TARGETS}"
        )
    if rknn_cls is None:
        from rknn.api import RKNN as rknn_cls  # type: ignore[no-redef]

    rk = rknn_cls(verbose=False)
    try:
        rc = rk.config(
            target_platform=target,
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            disable_rules=list(RKNN_DISABLE_RULES),
        )
        if rc != 0:
            raise RuntimeError(f"rknn.config failed with rc={rc}")
        rc = rk.load_onnx(model=str(prepared_onnx))
        if rc != 0:
            raise RuntimeError(f"rknn.load_onnx failed with rc={rc}")
        # Never enable do_quantization=True for CCT OCR (W8A8 collapses pad slots).
        rc = rk.build(do_quantization=False)
        if rc != 0:
            raise RuntimeError(f"rknn.build(FP16) failed with rc={rc}")
        rknn_out.parent.mkdir(parents=True, exist_ok=True)
        rc = rk.export_rknn(str(rknn_out))
        if rc != 0:
            raise RuntimeError(f"rknn.export_rknn failed with rc={rc}")
    finally:
        release = getattr(rk, "release", None)
        if callable(release):
            release()

    manifest = {
        "source_onnx": prepared_onnx.name,
        "source_onnx_sha256": sha256_file(prepared_onnx),
        "rknn_file": rknn_out.name,
        "rknn_sha256": sha256_file(rknn_out) if rknn_out.is_file() else "",
        "target_platform": target,
        "precision": "fp16",
        "do_quantization": False,
        "mean_values": [[0, 0, 0]],
        "std_values": [[255, 255, 255]],
        "disable_rules": list(RKNN_DISABLE_RULES),
    }
    manifest_path = rknn_out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Normalize fast-plate-ocr CCT ONNX to FLOAT32 [1,3,64,128] -> [1,10,37] "
        "and optionally build RKNN 2.3.2 FP16."
    )
    parser.add_argument("--input", type=Path, required=True, help="Raw upstream cct_*_global.onnx")
    parser.add_argument("--output", type=Path, required=True, help="Normalized FLOAT32 NCHW ONNX output")
    parser.add_argument("--plate-output", default="plate", help="Output tensor name to keep (default: plate)")
    parser.add_argument("--verify", action="store_true", help="Run ORT parity check against raw ONNX")
    parser.add_argument("--tol", type=float, default=1e-5, help="Max abs diff tolerance for --verify")
    parser.add_argument("--build-rknn", action="store_true", help="Also build RKNN 2.3.2 FP16 artifact")
    parser.add_argument("--target", choices=SUPPORTED_RKNN_TARGETS, default="rk3588")
    parser.add_argument("--rknn-out", type=Path, default=None, help="Output .rknn path")
    args = parser.parse_args(argv)

    info = prepare_cct_onnx(args.input, args.output, plate_output_name=args.plate_output)
    if args.verify:
        info["parity_max_abs_diff"] = verify_onnx_parity(args.input, args.output, tol=args.tol)
    if args.build_rknn:
        rknn_out = args.rknn_out or args.output.with_suffix(f".{args.target}.fp16.rknn")
        info["rknn"] = build_rknn_fp16(args.output, rknn_out, target=args.target)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
