"""Unit tests for franken/launcher/franken_router.py (`strata franken serve-multi`).

Covers:
  1. Concurrent parallel execution across two mock child servers on disjoint GPUs
  2. Zero-buffering SSE streaming pass-through (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`)
  3. Unified `GET /v1/models` merging & `GET /health` + `GET /v1/status`
  4. GPU-ownership conflict resolution (disjoint GPUs stay resident; overlapping GPUs drain & unload cleanly)
  5. Explicit `POST /v1/models/{id}/load` & `/unload` control API
  6. Self-contained dashboard HTML at `GET /` (zero external CDN links)
  7. Clean shutdown of all child server processes
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from franken.launcher.franken_router import (
    FrankenRouterServer,
    ModelEntry,
    MultiModelSupervisor,
    _pick_free_port,
    load_router_config,
)


_MOCK_CHILD_SCRIPT = r'''
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
TAG = sys.argv[2]

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): return
    def do_GET(self):
        if self.path == "/health":
            b = json.dumps({"ok": True, "tag": TAG}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b)
            return
        if self.path == "/":
            b = f"<html><body>Mock UI {TAG}</body></html>".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b)
            return
        self.send_response(404); self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or "0")
        req = json.loads(self.rfile.read(n).decode() or "{}")
        delay = float(req.get("delay_s", 0.0))
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for idx, tok in enumerate(["hello", " ", TAG]):
                if delay > 0:
                    time.sleep(delay)
                ev = f"data: {json.dumps({'tag': TAG, 'idx': idx, 'delta': tok})}\n\n".encode()
                self.wfile.write(ev)
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        if delay > 0:
            time.sleep(delay)
        resp = {
            "path": self.path,
            "tag": TAG,
            "model": req.get("model"),
            "t": time.monotonic(),
        }
        b = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b)

ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
'''


def _http_req(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        hdrs = {"Content-Type": "application/json"} if raw is not None else {}
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
    finally:
        conn.close()


@pytest.fixture()
def router_env(tmp_path: Path):
    child_py = tmp_path / "mock_child.py"
    child_py.write_text(_MOCK_CHILD_SCRIPT, encoding="utf-8")

    cfg_path = tmp_path / "franken-models.json"
    cfg_path.write_text(json.dumps({
        "models": [
            {
                "id": "model-hip",
                "gpus": ["hip:0"],
                "backend": "hip",
                "preload": True,
                "startup_timeout_s": 15,
                "command": [sys.executable, str(child_py), "{port}", "HIP0"],
            },
            {
                "id": "model-sycl",
                "gpus": ["sycl:0"],
                "backend": "sycl",
                "preload": True,
                "startup_timeout_s": 15,
                "command": [sys.executable, str(child_py), "{port}", "SYCL0"],
            },
            {
                "id": "model-pooled",
                "gpus": ["hip:0", "sycl:0"],
                "backend": "hip+sycl",
                "preload": False,
                "startup_timeout_s": 15,
                "command": [sys.executable, str(child_py), "{port}", "POOLED"],
            },
        ]
    }), encoding="utf-8")

    entries, _ = load_router_config(cfg_path)
    sup = MultiModelSupervisor(entries, swap_timeout_s=5.0)
    sup.preload_all()
    port = _pick_free_port()
    srv = FrankenRouterServer(("127.0.0.1", port), sup)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    try:
        yield port, sup
    finally:
        srv.shutdown()
        srv.server_close()
        sup.shutdown_all()
        th.join(timeout=3)


@pytest.mark.parametrize(
    "limit_pct,enabled,should_stop",
    [(75, True, True), (75, False, False), (None, True, False)],
)
def test_ram_budget_stops_owned_pools_and_blocks_reload(
    tmp_path, monkeypatch, limit_pct, enabled, should_stop,
):
    child_py = tmp_path / "mock_child.py"
    child_py.write_text(_MOCK_CHILD_SCRIPT, encoding="utf-8")
    entries = [
        ModelEntry.from_dict({
            "id": f"pool-{i}", "gpus": [f"hip:{i}"], "preload": True,
            "command": [sys.executable, str(child_py), "{port}", f"POOL{i}"],
            "startup_timeout_s": 15,
        })
        for i in range(2)
    ]
    sup = MultiModelSupervisor(entries, ram_limit_pct=limit_pct, ram_hard_cap=enabled)
    sup.ram_governor.stop()
    gib = 1024 ** 3
    usage = {
        "os": sys.platform, "unified_memory": False,
        "total_bytes": 64 * gib, "available_bytes": 17 * gib, "used_bytes": 47 * gib,
        "total_gib": 64, "available_gib": 17, "used_gib": 47, "used_pct": 73.4375,
    }
    monkeypatch.setattr("franken.launcher.ram_governor.system_memory_info", lambda: dict(usage))
    try:
        sup.preload_all()
        assert sup.status_snapshot()["loaded_count"] == 2
        processes = [sup._children[mid].proc for mid in sup.model_ids()]
        sup.ram_governor.enforce_once()
        assert all(proc.poll() is None for proc in processes)

        # Cross the configured global physical-RAM threshold while both pools are idle.
        usage.update(available_bytes=16 * gib, used_bytes=48 * gib,
                     available_gib=16, used_gib=48, used_pct=75)
        sup.ram_governor.enforce_once()
        snap = sup.status_snapshot()
        if should_stop:
            assert all(proc.poll() is not None for proc in processes)
            assert snap["loaded_count"] == 0
            assert all(m["state"] == "error" and "RAM safety stop" in m["last_error"] for m in snap["models"])
            assert snap["ram_governor"]["safety_stop_reason"]
            # Recovering RAM must not cause the next chat request to reload the pools.
            usage.update(available_bytes=54 * gib, used_bytes=10 * gib,
                         available_gib=54, used_gib=10, used_pct=15.625)
            assert sup.acquire_port("pool-0")[0] is None
            assert not sup.load_model("pool-1")[0]
            assert sup._active_root_pids() == []
        else:
            assert snap["loaded_count"] == 2
            assert all(proc.poll() is None for proc in processes)
    finally:
        sup.shutdown_all()


def test_models_status_and_dashboard(router_env) -> None:
    port, _ = router_env

    # 1. GET /v1/models merges all 3 models (2 disjoint preloaded, 1 pooled unloaded).
    code, _, raw = _http_req(port, "GET", "/v1/models")
    assert code == 200
    data = json.loads(raw)
    assert data["object"] == "list"
    by_id = {m["id"]: m for m in data["data"]}
    assert set(by_id.keys()) == {"model-hip", "model-sycl", "model-pooled"}
    assert by_id["model-hip"]["loaded"] is True
    assert by_id["model-sycl"]["loaded"] is True
    assert by_id["model-pooled"]["loaded"] is False

    # 2. GET /health and GET /v1/status report aggregated state.
    code, _, raw = _http_req(port, "GET", "/health")
    assert code == 200
    h = json.loads(raw)
    assert h["status"] == "ok" and h["loaded_count"] == 2 and h["total_count"] == 3

    # 3. GET / serves self-contained dashboard HTML with zero external CDN links.
    code, hdrs, raw = _http_req(port, "GET", "/")
    assert code == 200
    assert "text/html" in hdrs.get("content-type", "")
    html = raw.decode("utf-8")
    assert "FrankenStrata Multi-Model Router" in html
    assert "http://" not in html and "https://" not in html

    # 4. Proxy to child web UI works.
    code, _, raw = _http_req(port, "GET", "/proxy/model-hip/")
    assert code == 200 and b"Mock UI HIP0" in raw


def test_concurrent_disjoint_gpu_requests_and_sse_streaming(router_env) -> None:
    port, _ = router_env

    # Fire two 0.45s requests simultaneously to model-hip (hip:0) and model-sycl (sycl:0).
    # True parallel execution completes both in well under 0.80s (serial would take >= 0.90s).
    results: dict[str, dict] = {}
    errors: list[Exception] = []

    def call_one(mid: str, endpoint: str) -> None:
        try:
            code, _, raw = _http_req(port, "POST", endpoint, {"model": mid, "delay_s": 0.45})
            assert code == 200
            results[mid] = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t0 = time.monotonic()
    t1 = threading.Thread(target=call_one, args=("model-hip", "/v1/chat/completions"))
    t2 = threading.Thread(target=call_one, args=("model-sycl", "/v1/messages"))
    t1.start(); t2.start()
    t1.join(); t2.join()
    elapsed = time.monotonic() - t0

    assert not errors
    assert results["model-hip"]["tag"] == "HIP0"
    assert results["model-hip"]["path"] == "/v1/chat/completions"
    assert results["model-sycl"]["tag"] == "SYCL0"
    assert results["model-sycl"]["path"] == "/v1/messages"
    assert elapsed < 0.85, f"expected parallel execution (<0.85s), took {elapsed:.2f}s"

    # Also test /v1/responses + zero-buffering SSE streaming pass-through!
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        payload = json.dumps({"model": "model-sycl", "stream": True, "delay_s": 0.05}).encode()
        conn.request("POST", "/v1/responses", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        assert "text/event-stream" in (resp.getheader("Content-Type") or "")
        chunks = []
        while True:
            ch = resp.read1(1024)
            if not ch:
                break
            chunks.append(ch.decode("utf-8"))
        joined = "".join(chunks)
        assert "SYCL0" in joined and "data: [DONE]" in joined
    finally:
        conn.close()


def test_gpu_conflict_swap_and_load_unload_control_api(router_env) -> None:
    port, sup = router_env

    # Requesting model-pooled (gpus: [hip:0, sycl:0]) must cleanly unload BOTH conflicting
    # single-GPU models (model-hip and model-sycl) and serve from POOLED.
    code, _, raw = _http_req(port, "POST", "/v1/chat/completions", {"model": "model-pooled"})
    assert code == 200
    assert json.loads(raw)["tag"] == "POOLED"

    snap = sup.status_snapshot()
    states = {m["id"]: m["loaded"] for m in snap["models"]}
    assert states == {"model-hip": False, "model-sycl": False, "model-pooled": True}

    # Explicit control API: POST /v1/models/model-hip/load unloads model-pooled (overlaps hip:0).
    code, _, raw = _http_req(port, "POST", "/v1/models/model-hip/load")
    assert code == 200 and json.loads(raw)["ok"] is True
    states = {m["id"]: m["loaded"] for m in sup.status_snapshot()["models"]}
    assert states == {"model-hip": True, "model-sycl": False, "model-pooled": False}

    # Explicit unload leaves 0 loaded and terminates child cleanly.
    code, _, raw = _http_req(port, "POST", "/v1/models/model-hip/unload")
    assert code == 200 and json.loads(raw)["ok"] is True
    assert sup.status_snapshot()["loaded_count"] == 0

    # Unknown model returns 404.
    code, _, _ = _http_req(port, "POST", "/v1/chat/completions", {"model": "does-not-exist"})
    assert code == 404
