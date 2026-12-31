"""ParkingHttp bind-failure propagation and partial-init cleanup tests.

Covers:
1. External/independent socket and separate child-process listener occupying a
   port causes ParkingHttp.start() (and ParkingApp/SlotsApp.configure()) to raise
   OSError(EADDRINUSE) with no leaked server entry, socket, or thread.
2. Same-process restart cleanly takes over an active port (both crash-restart
   without prior stop and clean stop-then-restart) and serves the new app.
3. Ephemeral port=0 instances do not hijack each other and clean up _SERVERS.
4. SlotsApp full-table atomic write semantics remain preserved.
5. Partial-init cleanup and double-fault error preservation across real
   SlotsApp/ParkingApp and SpoolPublisher startup failures.
"""

from __future__ import annotations

import errno
import json
import socket
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import core_parking.transport as transport_mod
from core_parking.config import ParkingApp
from core_parking.http_app import ParkingHttp, _SERVERS
from core_parking.slots.app import SlotsApp

from fakes import FakeStreamContext, RecordingPublisher


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _counting_options(tmp_path: Path, port: int) -> dict:
    return {
        "site_id": "demo-lot",
        "mqtt": {
            "host": "localhost",
            "port": 1883,
            "username": "u",
            "password": "",
            "keepalive_s": 30,
        },
        "http": {"port": port},
        "classes": [2, 3, 5, 7],
        "spool": {"max_events": 1000},
        "preview_frame_stride": 2,
        "state_dir": str(tmp_path),
        "counting": {
            "line": {"a": [0.10, 0.60], "b": [0.90, 0.60]},
            "in_side": "positive",
            "count_directions": ["in", "out"],
            "band": 0.03,
            "segment_margin": 0.05,
            "min_track_frames": 3,
            "min_travel": 0.06,
            "reborn_window_s": 2.0,
            "reborn_dist": 0.08,
            "capacity": 10,
            "initial_occupancy": 0,
            "publish_interval_ms": 1000,
        },
    }


def _slots_options(tmp_path: Path, port: int) -> dict:
    return {
        "site_id": "demo-lot",
        "mqtt": {
            "host": "localhost",
            "port": 1883,
            "username": "u",
            "password": "",
            "keepalive_s": 30,
        },
        "http": {"port": port},
        "state_dir": str(tmp_path),
        "unknown_after_s": 10,
        "slots": {
            "cam-b1-01": [
                {
                    "id": "B1-001",
                    "polygon": [[0.05, 0.55], [0.20, 0.55], [0.20, 0.80], [0.05, 0.80]],
                }
            ]
        },
    }


class _DummyApp:
    recent_limit = 10

    def __init__(self, tag: str) -> None:
        self.options: dict = {}
        self._streams: dict = {}
        self.recent_events = [{"tag": tag}]


def _get_json(port: int, path: str):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


# --------------------------------------------------- 1. external EADDRINUSE

@pytest.mark.parametrize("http_host", ["127.0.0.1", "0.0.0.0"])
def test_parking_http_raises_eaddrinuse_when_external_socket_holds_port(http_host: str) -> None:
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    port = int(blocker.getsockname()[1])
    threads_before = {t.ident for t in threading.enumerate()}
    http = ParkingHttp(_DummyApp("blocked"), host=http_host, port=port)
    try:
        with pytest.raises(OSError) as exc_info:
            http.start()
        assert exc_info.value.errno == errno.EADDRINUSE
        assert http._ref is None
        assert (http_host, port) not in _SERVERS
        # No residual parking-http thread was created/leaked.
        new_http_threads = [
            t for t in threading.enumerate()
            if t.ident not in threads_before and t.name == "parking-http"
        ]
        assert new_http_threads == []
    finally:
        blocker.close()

    # After external blocker releases the port, a fresh bind succeeds cleanly.
    recovered = ParkingHttp(_DummyApp("recovered"), host=http_host, port=port)
    recovered.start()
    try:
        assert _get_json(port, "/events") == (200, [{"tag": "recovered"}])
    finally:
        recovered.stop()
        assert (http_host, port) not in _SERVERS


def test_parking_http_raises_eaddrinuse_against_separate_process() -> None:
    child_code = (
        "import socket, sys; "
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); "
        "s.bind(('127.0.0.1', 0)); "
        "s.listen(1); "
        "print(s.getsockname()[1], flush=True); "
        "sys.stdin.read(); "
        "s.close()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        port = int(proc.stdout.readline().strip())
        http = ParkingHttp(_DummyApp("cross-proc"), host="127.0.0.1", port=port)
        with pytest.raises(OSError) as exc_info:
            http.start()
        assert exc_info.value.errno == errno.EADDRINUSE
        assert http._ref is None
        assert ("127.0.0.1", port) not in _SERVERS
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait(timeout=5)


def test_parking_app_and_slots_app_propagate_bind_error_without_leak(tmp_path: Path) -> None:
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    port = int(blocker.getsockname()[1])
    try:
        p_app = ParkingApp()
        p_app.tx = RecordingPublisher()
        with pytest.raises(OSError) as exc_p:
            p_app.configure(_counting_options(tmp_path / "p", port), "dev-1")
        assert exc_p.value.errno == errno.EADDRINUSE
        assert p_app.http is None
        assert ("0.0.0.0", port) not in _SERVERS

        s_app = SlotsApp()
        s_app.tx = RecordingPublisher()
        with pytest.raises(OSError) as exc_s:
            s_app.configure(_slots_options(tmp_path / "s", port), "dev-1")
        assert exc_s.value.errno == errno.EADDRINUSE
        assert s_app.http is None
        assert s_app._timer is None
        assert ("0.0.0.0", port) not in _SERVERS
    finally:
        blocker.close()


# -------------------------------------------- 2. same-process restart takeover

def test_same_process_restart_takeover_and_clean_restart() -> None:
    port = _free_port()
    first = ParkingHttp(_DummyApp("v1"), host="127.0.0.1", port=port)
    first.start()
    second = ParkingHttp(_DummyApp("v2"), host="127.0.0.1", port=port)
    try:
        assert _get_json(port, "/events") == (200, [{"tag": "v1"}])

        # Unclosed same-process shard restart takes over the live listener.
        second.start()
        assert second._ref is first._ref
        assert _get_json(port, "/events") == (200, [{"tag": "v2"}])

        # Stopping the superseded instance must NOT tear down the taken-over listener.
        first.stop()
        assert first._ref is None
        assert _get_json(port, "/events") == (200, [{"tag": "v2"}])
    finally:
        second.stop()
        assert ("127.0.0.1", port) not in _SERVERS

    # Clean restart on the same port after stop() succeeds.
    third = ParkingHttp(_DummyApp("v3"), host="127.0.0.1", port=port)
    third.start()
    try:
        assert _get_json(port, "/events") == (200, [{"tag": "v3"}])
    finally:
        third.stop()
        assert ("127.0.0.1", port) not in _SERVERS


def test_ephemeral_port_zero_allocates_distinct_servers_and_cleans_registry() -> None:
    a = ParkingHttp(_DummyApp("a"), host="127.0.0.1", port=0)
    b = ParkingHttp(_DummyApp("b"), host="127.0.0.1", port=0)
    a.start()
    try:
        b.start()
        try:
            assert a.port != 0 and b.port != 0 and a.port != b.port
            assert ("127.0.0.1", 0) not in _SERVERS
            assert _get_json(a.port, "/events") == (200, [{"tag": "a"}])
            assert _get_json(b.port, "/events") == (200, [{"tag": "b"}])
        finally:
            port_b = b.port
            b.stop()
            assert ("127.0.0.1", port_b) not in _SERVERS
    finally:
        port_a = a.port
        a.stop()
        assert ("127.0.0.1", port_a) not in _SERVERS
        assert ("127.0.0.1", 0) not in _SERVERS


def test_slots_app_full_table_write_semantics_preserved(tmp_path: Path) -> None:
    """Sanity check: SlotsApp full-table atomic write behavior remains intact."""
    app = SlotsApp()
    app.tx = RecordingPublisher()
    opts = _slots_options(tmp_path, _free_port())
    opts["slots"]["cam-b1-02"] = [
        {"id": "B1-002", "polygon": [[0.3, 0.3], [0.5, 0.3], [0.5, 0.5], [0.3, 0.5]]}
    ]
    app.configure(opts, "dev-1")
    app.on_stream_added(FakeStreamContext(stream_id="cam-b1-01"))
    app.on_stream_added(FakeStreamContext(stream_id="cam-b1-02"))
    try:
        updated = app.set_slots(
            {
                "cam-b1-01": [
                    {"id": "B1-010", "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]}
                ]
            }
        )
        assert set(updated) == {"cam-b1-01", "cam-b1-02"}
        assert [s["id"] for s in updated["cam-b1-01"]] == ["B1-010"]
        assert [s["id"] for s in updated["cam-b1-02"]] == ["B1-002"]
        persisted = json.loads((tmp_path / "slots.override.json").read_text(encoding="utf-8"))
        assert persisted == updated
    finally:
        app.close()


# --------------------------- 3. partial-init cleanup & error preservation

_MANAGED_THREAD_NAMES = frozenset({
    "parking-slots-tick",
    "parking-occupancy-tick",
    "spool-publisher",
    "parking-http",
})


def _new_managed_threads(before_idents: set[int | None]) -> list[threading.Thread]:
    return [
        t for t in threading.enumerate()
        if t.ident not in before_idents and t.name in _MANAGED_THREAD_NAMES and t.is_alive()
    ]


def _make_mock_client_factory():
    created: list[MagicMock] = []

    def factory(mqtt_opts, client_id, on_connect):
        client = MagicMock(name=f"mqtt-client-{client_id}")
        client.connected = False
        created.append(client)
        return client

    return factory, created


@pytest.mark.parametrize(
    "failing_thread",
    ["parking-slots-tick", "spool-publisher", "parking-http"],
)
def test_slots_app_real_spool_thread_start_failure_preserves_error_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_thread: str,
) -> None:
    factory, clients = _make_mock_client_factory()
    monkeypatch.setattr(transport_mod, "default_client_factory", factory)

    original_start = threading.Thread.start
    sentinel = RuntimeError(f"injected {failing_thread} start failure")

    def faulty_start(self: threading.Thread) -> None:
        if self.name == failing_thread:
            raise sentinel
        original_start(self)

    monkeypatch.setattr(threading.Thread, "start", faulty_start)

    threads_before = {t.ident for t in threading.enumerate()}
    app = SlotsApp()
    opts = _slots_options(tmp_path / failing_thread, port=0)

    with pytest.raises(RuntimeError) as exc_info:
        app.configure(opts, "dev-1")

    assert exc_info.value is sentinel
    assert len(clients) == 1
    assert clients[0].close.call_count == 1
    assert app._owns_tx is False
    assert app.tx is None
    assert app.http is None
    assert app._timer is None
    assert _new_managed_threads(threads_before) == []
    assert dict(_SERVERS) == {}

    # Calling close() again must be idempotent and never close the client twice.
    app.close()
    assert clients[0].close.call_count == 1


def test_slots_app_real_spool_eaddrinuse_preserves_error_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory, clients = _make_mock_client_factory()
    monkeypatch.setattr(transport_mod, "default_client_factory", factory)

    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    port = int(blocker.getsockname()[1])
    threads_before = {t.ident for t in threading.enumerate()}
    app = SlotsApp()
    try:
        with pytest.raises(OSError) as exc_info:
            app.configure(_slots_options(tmp_path / "eaddrinuse", port=port), "dev-1")

        assert exc_info.value.errno == errno.EADDRINUSE
        assert len(clients) == 1
        assert clients[0].close.call_count == 1
        assert app._owns_tx is False
        assert app.tx is None
        assert app.http is None
        assert app._timer is None
        assert _new_managed_threads(threads_before) == []
        assert dict(_SERVERS) == {}

        # Repeat close() is idempotent.
        app.close()
        assert clients[0].close.call_count == 1
    finally:
        blocker.close()


def test_slots_app_cleanup_error_never_masks_original_startup_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory, clients = _make_mock_client_factory()

    def failing_close_factory(mqtt_opts, client_id, on_connect):
        client = factory(mqtt_opts, client_id, on_connect)
        client.close.side_effect = RuntimeError("cleanup boom")
        return client

    monkeypatch.setattr(transport_mod, "default_client_factory", failing_close_factory)

    original_start = threading.Thread.start
    sentinel = RuntimeError("original tick failure")

    def faulty_start(self: threading.Thread) -> None:
        if self.name == "parking-slots-tick":
            raise sentinel
        original_start(self)

    monkeypatch.setattr(threading.Thread, "start", faulty_start)

    threads_before = {t.ident for t in threading.enumerate()}
    app = SlotsApp()
    with pytest.raises(RuntimeError) as exc_info:
        app.configure(_slots_options(tmp_path / "cleanup-err", port=0), "dev-1")

    assert exc_info.value is sentinel
    assert len(clients) == 1
    assert clients[0].close.call_count == 1
    assert app._owns_tx is False
    assert app.tx is None
    assert app._timer is None
    assert _new_managed_threads(threads_before) == []
    assert dict(_SERVERS) == {}
    app.close()
    assert clients[0].close.call_count == 1


def test_parking_app_real_spool_thread_start_failure_preserves_error_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory, clients = _make_mock_client_factory()
    monkeypatch.setattr(transport_mod, "default_client_factory", factory)

    original_start = threading.Thread.start
    sentinel = RuntimeError("injected parking-occupancy-tick start failure")

    def faulty_start(self: threading.Thread) -> None:
        if self.name == "parking-occupancy-tick":
            raise sentinel
        original_start(self)

    monkeypatch.setattr(threading.Thread, "start", faulty_start)

    threads_before = {t.ident for t in threading.enumerate()}
    app = ParkingApp()
    with pytest.raises(RuntimeError) as exc_info:
        app.configure(_counting_options(tmp_path / "counting-tick", port=_free_port()), "dev-1")

    assert exc_info.value is sentinel
    assert len(clients) == 1
    assert clients[0].close.call_count == 1
    assert app.http is None
    assert app._timer is None
    assert _new_managed_threads(threads_before) == []
    assert dict(_SERVERS) == {}
    app.close()
    assert clients[0].close.call_count == 1


@pytest.mark.parametrize(
    "app_kind,failing_thread,cleanup_fault",
    [
        ("parking", "spool-publisher", "mqtt"),
        ("parking", "parking-occupancy-tick", "mqtt"),
        ("slots", "parking-http", "http"),
        ("parking", "parking-http", "http"),
    ],
)
def test_double_fault_startup_and_inner_cleanup_preserves_original_sentinel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    app_kind: str,
    failing_thread: str,
    cleanup_fault: str,
) -> None:
    factory, clients = _make_mock_client_factory()

    def client_factory(mqtt_opts, client_id, on_connect):
        client = factory(mqtt_opts, client_id, on_connect)
        if cleanup_fault == "mqtt":
            client.close.side_effect = RuntimeError("mqtt cleanup")
        return client

    monkeypatch.setattr(transport_mod, "default_client_factory", client_factory)

    if cleanup_fault == "http":
        from http.server import ThreadingHTTPServer

        real_server_close = ThreadingHTTPServer.server_close

        def faulty_server_close(self) -> None:
            real_server_close(self)
            raise OSError("server cleanup")

        monkeypatch.setattr(ThreadingHTTPServer, "server_close", faulty_server_close)

    original_start = threading.Thread.start
    sentinel = RuntimeError(f"injected {failing_thread} start failure")

    def faulty_start(self: threading.Thread) -> None:
        if self.name == failing_thread:
            raise sentinel
        original_start(self)

    monkeypatch.setattr(threading.Thread, "start", faulty_start)

    threads_before = {t.ident for t in threading.enumerate()}
    if app_kind == "slots":
        app = SlotsApp()
        opts = _slots_options(tmp_path / f"{app_kind}-{failing_thread}", port=0)
    else:
        app = ParkingApp()
        opts = _counting_options(tmp_path / f"{app_kind}-{failing_thread}", port=_free_port())

    with pytest.raises(RuntimeError) as exc_info:
        app.configure(opts, "dev-1")

    assert exc_info.value is sentinel
    assert len(clients) == 1
    assert clients[0].close.call_count == 1
    assert app.http is None
    assert app._timer is None
    if app_kind == "slots":
        assert app._owns_tx is False
        assert app.tx is None
    assert _new_managed_threads(threads_before) == []
    assert dict(_SERVERS) == {}

    # Repeat close() stays idempotent and keeps total client.close count at 1.
    app.close()
    assert clients[0].close.call_count == 1
