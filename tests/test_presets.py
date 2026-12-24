"""Every shipped detector preset must declare its decoder and input contract.

The repo's YOLOX exports use decode_in_inference=false (MODEL-CARD.json), so
the head emits raw grid offsets. Without ``backend.decoder`` vb-runtime's
backends fall back to treating the output as already-decoded pixel boxes and
every detection collapses into the top-left corner of the frame.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Explicit inventory so dropping ``backend`` from a detector preset cannot
# silently remove it from validation.
YOLOX_PRESETS: dict[str, int] = {
    "platforms/cpu/presets/counting.json": 80,
    "platforms/cpu/presets/plate.json": 1,
    "platforms/jetson/presets/counting.json": 80,
    "platforms/jetson/presets/slots.json": 80,
    "platforms/recamera-2002/presets/plate.json": 1,
}
NON_DETECTOR_PRESETS: frozenset[str] = frozenset({
    "platforms/r1124/presets/gate.json",
})


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _all_preset_paths() -> list[Path]:
    return sorted((ROOT / "platforms").glob("*/presets/*.json"))


def test_preset_inventory_matches_shipped_files():
    discovered = {str(p.relative_to(ROOT)) for p in _all_preset_paths()}
    expected = set(YOLOX_PRESETS) | set(NON_DETECTOR_PRESETS)
    assert discovered == expected, (
        f"unclassified or missing presets: extra={sorted(discovered - expected)} "
        f"missing={sorted(expected - discovered)}"
    )


@pytest.mark.parametrize("rel_path", sorted(YOLOX_PRESETS))
def test_yolox_preset_declares_decoder_and_input(rel_path: str):
    data = json.loads((ROOT / rel_path).read_text(encoding="utf-8"))
    assert data.get("schema") == "vb.config/1"
    backend = data.get("backend")
    assert isinstance(backend, dict), f"{rel_path}: backend missing"

    dec = backend.get("decoder")
    assert isinstance(dec, dict), "backend.decoder missing: boxes would collapse to top-left"
    assert dec.get("type") == "yolox"
    strides = dec.get("strides")
    assert isinstance(strides, list) and all(_is_strict_int(s) for s in strides)
    assert strides == [8, 16, 32]
    assert dec.get("grid_center_activation") == "none"

    num_classes = dec.get("num_classes")
    assert _is_strict_int(num_classes) and num_classes == YOLOX_PRESETS[rel_path]

    inp = backend.get("input")
    assert isinstance(inp, dict)
    assert inp.get("color_order") == "bgr"
    divide = inp.get("divide")
    assert _is_strict_number(divide) and divide == 1.0
    assert set(inp) == {"color_order", "divide"}


@pytest.mark.parametrize("platform", ["jetson", "cpu"])
def test_counting_preset_groups_vehicle_classes(platform):
    """One vehicle seen as car and truck must count once; motorcycles stay separate."""
    from vision_base.config import load, runtime_config

    cfg = load(str(ROOT / f"platforms/{platform}/presets/counting.json"))
    decoder = runtime_config(cfg, 0)["backend"]["decoder"]
    assert decoder["class_groups"] == [[2, 5, 7]]
    assert 3 in cfg.app["options"]["classes"]
