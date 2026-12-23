"""i18n and DOM/API behavior tests for /counting/editor."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

import pytest

from core_parking.config import ParkingApp
from fakes import FakeStreamContext, RecordingPublisher

_HTML_PATH = (
    Path(__file__).resolve().parents[1]
    / "core-py"
    / "core_parking"
    / "static"
    / "counting_editor.html"
)


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _options(tmp_path: Path) -> dict:
    return {
        "site_id": "demo-lot",
        "mqtt": {"host": "localhost", "port": 1883, "username": "u",
                 "password": "", "keepalive_s": 30},
        "http": {"port": _free_port()},
        "classes": [2, 3, 5, 7],
        "spool": {"max_events": 1000},
        "preview_frame_stride": 2,
        "state_dir": str(tmp_path),
        "counting": {
            "line": {"a": [0.10, 0.60], "b": [0.90, 0.60]},
            "in_side": "positive",
            "count_directions": ["in", "out"],
            "band": 0.03, "segment_margin": 0.05, "min_track_frames": 3,
            "min_travel": 0.06, "reborn_window_s": 2.0, "reborn_dist": 0.08,
            "capacity": 10, "initial_occupancy": 0, "publish_interval_ms": 1000,
        },
    }


def test_counting_editor_html_defaults_to_english_and_serves_over_http(tmp_path):
    app = ParkingApp()
    app.tx = RecordingPublisher()
    app.configure(_options(tmp_path), "dev-1")
    ctx = FakeStreamContext(stream_id="gate-a")
    ctx.request_snapshot = lambda **kw: ({"seq": 0}, b"\xff\xd8fakejpeg")
    app.on_stream_added(ctx)
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{app.http.port}/counting/editor", timeout=5
        ) as resp:
            html = resp.read().decode("utf-8")
        assert resp.status == 200
        assert '<html lang="en">' in html
        assert "<title>edge-parking Counting Line</title>" in html
        assert 'id="langToggle"' in html
        assert "navigator.language" in html
    finally:
        app.close()


def _run_editor_js(search: str, nav_lang: str, stored_lang: str | None = None,
                   actions: str = "") -> dict:
    """Execute counting_editor.html inline script inside Node with a minimal DOM + mock fetch."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")

    html = _HTML_PATH.read_text(encoding="utf-8")
    m = re.search(r"<script>([\s\S]*?)</script>", html)
    assert m, "missing inline <script>"
    script = m.group(1)

    i18n_attrs = re.findall(r'<([a-z0-9]+)[^>]*data-i18n="([^"]+)"[^>]*>([^<]*)<', html)
    ids = sorted(set(re.findall(r'id="([^"]+)"', html)))

    harness = f"""
const vm = require("vm");
const i18nInit = {json.dumps(i18n_attrs)};
const ids = {json.dumps(ids)};
const elements = {{}};
const i18nNodes = [];

function makeEl(id, dataI18n, text) {{
  return {{
    id: id || "",
    textContent: text || "",
    value: "",
    disabled: false,
    className: "",
    naturalWidth: 1280,
    naturalHeight: 720,
    width: 1280,
    height: 720,
    src: "",
    _attrs: dataI18n ? {{ "data-i18n": dataI18n }} : {{}},
    getAttribute(k) {{ return this._attrs[k] || null; }},
    addEventListener() {{}},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 1280, height: 720 }}; }},
    setPointerCapture() {{}},
    getContext() {{ return ctx2d; }},
  }};
}}

const canvasTexts = [];
const ctx2d = {{
  font: "", fillStyle: "", strokeStyle: "", lineWidth: 1, textBaseline: "", textAlign: "",
  clearRect() {{ canvasTexts.length = 0; }},
  strokeRect() {{}}, beginPath() {{}}, moveTo() {{}}, lineTo() {{}}, stroke() {{}},
  arc() {{}}, fill() {{}}, closePath() {{}}, fillRect() {{}},
  measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
  fillText(s) {{ canvasTexts.push(String(s)); }},
}};

for (const id of ids) elements[id] = makeEl(id, null, "");
for (const [, key, text] of i18nInit) {{
  const match = htmlHasIdForKey(key);
  let node;
  if (match && elements[match]) {{
    node = elements[match];
    node._attrs["data-i18n"] = key;
    node.textContent = text;
  }} else {{
    node = makeEl("", key, text);
  }}
  i18nNodes.push(node);
}}
function htmlHasIdForKey(k) {{
  return ({{ swap: "swap", revert: "reset", save: "save", setBtn: "occSet" }})[k] || null;
}}

const store = new Map();
{f'store.set("edge_parking_lang", {json.dumps(stored_lang)});' if stored_lang else ''}
const requests = [];
const state = {{
  counting: {{
    line: {{ a: [0.1, 0.6], b: [0.9, 0.6] }},
    in_side: "positive",
    count_directions: ["in", "out"],
    capacity: 10,
  }},
  occ: {{ in_today: 4, out_today: 1, occupancy: 3, capacity: 10, free: 7 }},
}};

const sandbox = {{
  console,
  Math, Number, String, Error, Date, JSON, URLSearchParams,
  URL: {{ createObjectURL: () => "blob:1", revokeObjectURL() {{}} }},
  setInterval: () => 1,
  clearInterval() {{}},
  location: {{ search: {json.dumps(search)} }},
  navigator: {{ language: {json.dumps(nav_lang)}, languages: [{json.dumps(nav_lang)}] }},
  localStorage: {{
    getItem: (k) => store.has(k) ? store.get(k) : null,
    setItem: (k, v) => store.set(k, String(v)),
  }},
  document: {{
    documentElement: {{ lang: "en" }},
    title: "edge-parking Counting Line",
    getElementById: (id) => elements[id],
    querySelectorAll: (sel) => sel === "[data-i18n]" ? i18nNodes : [],
  }},
  window: {{ addEventListener() {{}} }},
  fetch: async (url, opts) => {{
    requests.push({{ url: String(url), method: (opts && opts.method) || "GET", body: opts && opts.body ? JSON.parse(opts.body) : null }});
    if (String(url).startsWith("/config/counting")) {{
      if (opts && opts.method === "PUT") state.counting = JSON.parse(opts.body);
      return {{ ok: true, status: 200, json: async () => state.counting }};
    }}
    if (String(url).startsWith("/occupancy")) {{
      if (opts && opts.method === "POST") {{
        const b = JSON.parse(opts.body);
        state.occ.occupancy = b.occupancy;
        state.occ.free = state.occ.capacity - b.occupancy;
      }}
      return {{ ok: true, status: 200, json: async () => state.occ }};
    }}
    if (String(url).startsWith("/preview.jpg")) {{
      return {{ ok: true, status: 200, blob: async () => ({{}}), headers: {{ get: () => "1" }} }};
    }}
    if (String(url).startsWith("/preview.json")) {{
      return {{ ok: true, status: 200, json: async () => ({{ detections: [] }}) }};
    }}
    return {{ ok: false, status: 404, json: async () => ({{ error: "not found" }}) }};
  }},
}};

async function main() {{
  vm.runInNewContext({json.dumps(script)}, sandbox);
  await new Promise((r) => setTimeout(r, 30));
  {actions}
  await new Promise((r) => setTimeout(r, 30));
  const out = {{
    htmlLang: sandbox.document.documentElement.lang,
    title: sandbox.document.title,
    langToggle: elements.langToggle.textContent,
    swap: elements.swap.textContent,
    save: elements.save.textContent,
    msg: elements.msg.textContent,
    occMsg: elements.occMsg.textContent,
    inVal: elements.in.textContent,
    occVal: elements.occ.textContent,
    canvasTexts,
    storedLang: store.get("edge_parking_lang") || null,
    requests,
  }};
  process.stdout.write(JSON.stringify(out));
}}
main().catch((e) => {{ console.error(e); process.exit(1); }});
"""
    proc = subprocess.run([node, "-e", harness], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def test_i18n_auto_detect_english_and_chinese_and_query_override():
    en = _run_editor_js(search="", nav_lang="en-US")
    assert en["htmlLang"] == "en"
    assert en["title"] == "edge-parking Counting Line"
    assert en["swap"] == "Swap in/out"
    assert en["save"] == "Save"
    assert en["langToggle"] == "中文"
    assert "IN" in en["canvasTexts"] and "OUT" in en["canvasTexts"]
    assert "进 IN" not in en["canvasTexts"]

    zh = _run_editor_js(search="", nav_lang="zh-CN")
    assert zh["htmlLang"] == "zh"
    assert zh["title"] == "edge-parking 计数线"
    assert zh["swap"] == "交换进出"
    assert zh["langToggle"] == "English"
    assert "进 IN" in zh["canvasTexts"] and "出 OUT" in zh["canvasTexts"]

    # Query param overrides browser locale & localStorage
    override_en = _run_editor_js(search="?lang=en&stream=gate-a", nav_lang="zh-CN", stored_lang="zh")
    assert override_en["htmlLang"] == "en"
    assert any(r["url"] == "/occupancy?stream=gate-a" for r in override_en["requests"])

    override_zh = _run_editor_js(search="?lang=zh", nav_lang="en-US", stored_lang="en")
    assert override_zh["htmlLang"] == "zh"


def test_toggle_button_and_exact_api_payloads():
    res = _run_editor_js(
        search="?stream=gate-a",
        nav_lang="en-US",
        actions="""
        elements.langToggle.onclick();
        elements.swap.onclick();
        await elements.save.onclick();
        elements.occInput.value = "5";
        await elements.occSet.onclick();
        elements.langToggle.onclick();
        """,
    )
    # Toggled EN -> ZH -> EN
    assert res["htmlLang"] == "en"
    assert res["storedLang"] == "en"
    assert res["msg"] == "Saved, applied, and kept across restarts"
    assert res["occMsg"] == "Set to 5"
    assert res["occVal"] == "5/10"

    put_reqs = [r for r in res["requests"] if r["method"] == "PUT" and r["url"] == "/config/counting"]
    assert len(put_reqs) == 1
    assert put_reqs[0]["body"]["in_side"] == "negative"
    assert put_reqs[0]["body"]["line"] == {"a": [0.1, 0.6], "b": [0.9, 0.6]}

    post_reqs = [r for r in res["requests"] if r["method"] == "POST" and r["url"] == "/occupancy?stream=gate-a"]
    assert len(post_reqs) == 1
    assert post_reqs[0]["body"] == {"occupancy": 5}
