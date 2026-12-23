"""Global ANPR contracts + ONNX graph surgery / RKNN FP16 helper tests."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import jsonschema
import pytest
import referencing

import validate_payload

REPO = Path(__file__).resolve().parent.parent
CONTRACTS = REPO / "contracts"


def _load_prepare_module():
    path = REPO / "tools" / "prepare_cct_global_onnx.py"
    spec = importlib.util.spec_from_file_location("prepare_cct_global_onnx", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonschema_valid(kind: str, payload: dict) -> bool:
    resources = []
    for schema_file in CONTRACTS.glob("*.schema.json"):
        schema = json.loads(schema_file.read_text(encoding="utf-8"))
        resource = referencing.Resource.from_contents(
            schema, default_specification=referencing.jsonschema.DRAFT202012
        )
        resources.append((schema["$id"], resource))
    reg = referencing.Registry().with_resources(resources)
    schema = json.loads((CONTRACTS / validate_payload.KINDS[kind]).read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(
        schema, registry=reg, format_checker=jsonschema.FormatChecker()
    )
    return validator.is_valid(payload)


def test_global_contracts_validate_in_both_stdlib_and_jsonschema():
    app_opts = json.loads((CONTRACTS / "fixtures" / "app-options.plate.valid.json").read_text())
    app_opts["plate"]["region"] = "global"
    app_opts["plate"]["stage2"].update({
        "input_hw": [64, 128],
        "decoder": "slot_argmax",
        "ctc_layout": "tc",
        "pad_char": "_",
        "prob_output": True,
    })
    assert validate_payload.validate("app-options", app_opts) == []
    assert _jsonschema_valid("app-options", app_opts)

    # Invalid pad_char length > 1 must fail BOTH validators
    bad_pad = json.loads(json.dumps(app_opts))
    bad_pad["plate"]["stage2"]["pad_char"] = "__"
    assert validate_payload.validate("app-options", bad_pad)
    assert not _jsonschema_valid("app-options", bad_pad)

    # Invalid decoder must fail BOTH validators
    bad_dec = json.loads(json.dumps(app_opts))
    bad_dec["plate"]["stage2"]["decoder"] = "beam"
    assert validate_payload.validate("app-options", bad_dec)
    assert not _jsonschema_valid("app-options", bad_dec)

    # Global plate-event valid
    ev = json.loads((CONTRACTS / "fixtures" / "plate-event.valid.json").read_text())
    ev.update({
        "plate": "7AA8822",
        "plate_normalized": "7AA8822",
        "region": "global",
        "plate_type": "global_latin",
    })
    assert validate_payload.validate("plate-event", ev) == []
    assert _jsonschema_valid("plate-event", ev)

    # Global gate-config valid
    gate_cfg = json.loads((CONTRACTS / "fixtures" / "gate-config.valid.json").read_text())
    gate_cfg["region"] = "global"
    assert validate_payload.validate("gate-config", gate_cfg) == []
    assert _jsonschema_valid("gate-config", gate_cfg)


def _build_synthetic_cct_onnx(path: Path) -> None:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(7)
    # Upstream cct_*_v2_global structure:
    # UINT8 [batch, 64, 128, 3] -> Cast(F32) -> Mul(1/255) -> Transpose(0,3,1,2)
    # -> Conv(3->37, k=1) -> GlobalAveragePool -> Flatten -> Gemm -> Reshape -> Softmax -> plate[B,10,37]
    # + auxiliary region head: Flatten -> Gemm -> Softmax -> region[B,66]
    scale_init = numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), "scale_1_255")
    conv_w = numpy_helper.from_array(rng.normal(0, 0.05, size=(16, 3, 3, 3)).astype(np.float32), "conv_w")
    conv_b = numpy_helper.from_array(np.zeros((16,), dtype=np.float32), "conv_b")
    plate_w = numpy_helper.from_array(rng.normal(0, 0.1, size=(16, 10 * 37)).astype(np.float32), "plate_w")
    plate_b = numpy_helper.from_array(np.zeros((10 * 37,), dtype=np.float32), "plate_b")
    plate_shape = numpy_helper.from_array(np.array([-1, 10, 37], dtype=np.int64), "plate_shape")
    region_w = numpy_helper.from_array(rng.normal(0, 0.1, size=(16, 66)).astype(np.float32), "region_w")
    region_b = numpy_helper.from_array(np.zeros((66,), dtype=np.float32), "region_b")

    nodes = [
        helper.make_node("Cast", ["input"], ["x_f32"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["x_f32", "scale_1_255"], ["x_scaled"]),
        helper.make_node("Transpose", ["x_scaled"], ["x_nchw"], perm=[0, 3, 1, 2]),
        helper.make_node("Conv", ["x_nchw", "conv_w", "conv_b"], ["feat"], pads=[1, 1, 1, 1]),
        helper.make_node("GlobalAveragePool", ["feat"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "plate_w", "plate_b"], ["plate_flat"]),
        helper.make_node("Reshape", ["plate_flat", "plate_shape"], ["plate_logits"]),
        helper.make_node("Softmax", ["plate_logits"], ["plate"], axis=-1),
        # Auxiliary region head (must be pruned!)
        helper.make_node("Gemm", ["flat", "region_w", "region_b"], ["region_logits"]),
        helper.make_node("Softmax", ["region_logits"], ["region"], axis=-1),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_cct_v2_global",
        [helper.make_tensor_value_info("input", TensorProto.UINT8, ["batch", 64, 128, 3])],
        [
            helper.make_tensor_value_info("plate", TensorProto.FLOAT, ["batch", 10, 37]),
            helper.make_tensor_value_info("region", TensorProto.FLOAT, ["batch", 66]),
        ],
        initializer=[scale_init, conv_w, conv_b, plate_w, plate_b, plate_shape, region_w, region_b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def test_prepare_cct_global_onnx_surgery_and_parity(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    mod = _load_prepare_module()

    raw_path = tmp_path / "raw_cct_v2.onnx"
    prep_path = tmp_path / "prep_cct_v2.onnx"
    _build_synthetic_cct_onnx(raw_path)

    info = mod.prepare_cct_onnx(raw_path, prep_path)
    assert info["input_shape"] == [1, 3, 64, 128]
    assert info["input_dtype"] == "float32"
    assert info["output_name"] == "plate"
    assert info["output_shape"] == [1, 10, 37]
    # 3 prefix nodes (Cast, Mul, Transpose) + 2 region head nodes (Gemm, Softmax) removed
    assert info["nodes_before"] == 11
    assert info["nodes_after"] == 6

    max_diff = mod.verify_onnx_parity(raw_path, prep_path, num_samples=4, tol=1e-5)
    assert max_diff < 1e-5

    # Optional real upstream ONNX parity test if cached locally
    cached = os.environ.get("CCT_GLOBAL_ONNX")
    if cached and Path(cached).is_file():
        real_out = tmp_path / "real_prep.onnx"
        real_info = mod.prepare_cct_onnx(Path(cached), real_out)
        assert real_info["input_shape"] == [1, 3, 64, 128]
        assert real_info["output_shape"] == [1, 10, 37]
        assert mod.verify_onnx_parity(Path(cached), real_out, num_samples=2, tol=1e-5) < 1e-5


def test_build_rknn_fp16_enforces_disable_rules_and_no_quantization(tmp_path):
    mod = _load_prepare_module()
    fake_onnx = tmp_path / "cct.onnx"
    fake_onnx.write_bytes(b"fake-onnx")
    rknn_out = tmp_path / "cct.rk3588.fp16.rknn"
    calls = []

    class FakeRKNN:
        def __init__(self, verbose=False):
            calls.append(("init", verbose))

        def config(self, **kwargs):
            calls.append(("config", kwargs))
            return 0

        def load_onnx(self, **kwargs):
            calls.append(("load_onnx", kwargs))
            return 0

        def build(self, **kwargs):
            calls.append(("build", kwargs))
            return 0

        def export_rknn(self, out_path):
            calls.append(("export_rknn", out_path))
            Path(out_path).write_bytes(b"fake-rknn")
            return 0

        def release(self):
            calls.append(("release", True))

    manifest = mod.build_rknn_fp16(fake_onnx, rknn_out, target="rk3588", rknn_cls=FakeRKNN)
    cfg = dict(calls)["config"]
    assert cfg["target_platform"] == "rk3588"
    assert cfg["mean_values"] == [[0, 0, 0]]
    assert cfg["std_values"] == [[255, 255, 255]]
    assert cfg["disable_rules"] == ["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"]
    assert dict(calls)["build"] == {"do_quantization": False}
    assert manifest["precision"] == "fp16"
    assert manifest["do_quantization"] is False
    assert (tmp_path / "cct.rk3588.fp16.manifest.json").is_file()

    with pytest.raises(ValueError, match="unsupported RKNN target"):
        mod.build_rknn_fp16(fake_onnx, rknn_out, target="rk3566", rknn_cls=FakeRKNN)
