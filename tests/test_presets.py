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
PRESETS = sorted(p for p in (ROOT / "platforms").glob("*/presets/*.json")
                 if "backend" in json.loads(p.read_text(encoding="utf-8")))


def test_presets_found():
    assert any("cpu/presets/counting.json" in str(p) for p in PRESETS)


@pytest.mark.parametrize("path", PRESETS, ids=lambda p: str(p.relative_to(ROOT)))
def test_yolox_preset_declares_decoder_and_input(path):
    backend = json.loads(path.read_text(encoding="utf-8"))["backend"]
    dec = backend.get("decoder")
    assert isinstance(dec, dict), "backend.decoder missing: boxes would collapse to top-left"
    assert dec.get("type") == "yolox"
    assert dec.get("strides") == [8, 16, 32]
    assert dec.get("grid_center_activation") == "none"
    assert isinstance(dec.get("num_classes"), int) and dec["num_classes"] >= 1
    assert backend.get("input") == {"color_order": "bgr", "divide": 1.0}
