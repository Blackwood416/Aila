"""CPU HTTP end-to-end tests for DP multi-worker pool, prefix-aware routing,
least-loaded scheduling, global session lock IDs, and single-worker failover.

Uses AilaFakeInferenceWorker (zero GPU dependency).
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from socket_tests import (
    check,
    write_fake_tokenizer,
)


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url, method="GET", body=None, timeout=15.0):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def wait_ready(base_url, timeout_s=20.0):
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        try:
            code, data = http_json(f"{base_url}/health", timeout=2.0)
            last = (code, data)
            if code == 200 and data.get("status") == "ok" and not data.get("initializing", False):
                return data
        except Exception as e:
            last = str(e)
        time.sleep(0.1)
    raise RuntimeError(f"Server did not become ready: {last}")


def chat_req(base_url, prompt, max_tokens=6, stream=False, messages=None):
    payload = {
        "model": "qwen3",
        "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }
    return http_json(f"{base_url}/v1/chat/completions", method="POST", body=payload, timeout=20.0)


def find_child_worker_pids(parent_pid):
    if os.name == "nt":
        ps = (
            f"Get-CimInstance Win32_Process | Where-Object {{ $_.ParentProcessId -eq {parent_pid} "
            f"-and $_.Name -like '*FakeInferenceWorker*' }} | Select-Object -ExpandProperty ProcessId"
        )
        out = subprocess.check_output(["pwsh", "-NoProfile", "-Command", ps], text=True, stderr=subprocess.DEVNULL)
        return [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
    out = subprocess.check_output(["pgrep", "-P", str(parent_pid)], text=True)
    return [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]


def kill_pid(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        os.kill(pid, 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.server = args.server.resolve()
    args.worker = args.worker.resolve()
    args.output = args.output.resolve()
    check(args.worker.name.lower() in ("ailafakeinferenceworker.exe", "ailafakeinferenceworker"),
          "Must run against AilaFakeInferenceWorker")

    args.output.mkdir(parents=True, exist_ok=True)
    model_dir = args.output / "fake-pipe-model"
    write_fake_tokenizer(model_dir, "qwen3_nf4")
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    shutdown_file = args.output / "shutdown.flag"
    report_file = args.output / "report.json"
    config_file = args.output / "dp-config.json"

    cmd = [
        str(args.server),
        "--worker", str(args.worker),
        "--model", str(model_dir),
        "--backend", "qwen3_nf4",
        "--model-id", "qwen3",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--context", "2048",
        "--sessions", "2",
        "--decode-batch-size", "1",
        "--dp-devices", "0,0",
        "--reuse-sessions", "1",
        "--config", str(config_file),
        "--shutdown-file", str(shutdown_file),
        "--no-warmup",
    ]
    log_path = args.output / "server.log"
    with open(log_path, "wb") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        health = wait_ready(base_url, timeout_s=20.0)
        check(health.get("dp_size") == 2, f"Expected dp_size=2, got {health.get('dp_size')}")
        check(health.get("per_worker_sessions") == 2, f"Expected per_worker_sessions=2, got {health.get('per_worker_sessions')}")
        check(health.get("max_sessions") == 4, f"Expected total max_sessions=4, got {health.get('max_sessions')}")
        check(health.get("healthy_workers") == 2, f"Expected healthy_workers=2, got {health.get('healthy_workers')}")
        dp_workers = health.get("dp_workers", [])
        check(len(dp_workers) == 2, f"Expected 2 dp_workers entries, got {len(dp_workers)}")
        check(health.get("prefix_cache", {}).get("capacity") == 4,
              f"Expected total prefix_cache.capacity=4, got {health.get('prefix_cache')}")

        # 1. Two cold distinct prefixes -> Least-Loaded + Round-Robin spreads across Worker 0 and Worker 1
        prefix_a = "alpha " * 45 + "topic one question"
        prefix_b = "beta " * 45 + "topic two question"
        c1, r1 = chat_req(base_url, prefix_a, max_tokens=4)
        check(c1 == 200, f"Req A failed: {c1} {r1}")
        c2, r2 = chat_req(base_url, prefix_b, max_tokens=4)
        check(c2 == 200, f"Req B failed: {c2} {r2}")

        _, h_after_ab = http_json(f"{base_url}/health")
        w0, w1 = h_after_ab["dp_workers"][0], h_after_ab["dp_workers"][1]
        check(w0["total_served"] == 1 and w1["total_served"] == 1,
              f"Expected balanced 1+1 across workers, got w0={w0}, w1={w1}")
        check(w0["cached_sessions"] == 1 and w1["cached_sessions"] == 1,
              f"Expected 1 cached session per worker, got w0={w0}, w1={w1}")

        # 2. Verify /api/telemetry slots and globally unique session IDs + /api/cache/lock
        code_t, tel = http_json(f"{base_url}/api/telemetry")
        check(code_t == 200, f"Telemetry failed: {code_t}")
        check(tel["model"]["dp_size"] == 2 and tel["model"]["max_sessions"] == 4,
              f"Unexpected telemetry model block: {tel['model']}")
        check(len(tel.get("workers", [])) == 2, f"Expected 2 telemetry workers, got {tel.get('workers')}")
        cached_slots = [s for s in tel.get("slots", []) if s.get("mode") == "cached"]
        check(len(cached_slots) == 2, f"Expected 2 cached slots, got {cached_slots}")
        sids = [s["session_id"] for s in cached_slots]
        check(len(set(sids)) == 2 and all(sid > 0 for sid in sids),
              f"Cached session IDs across DP workers must be globally unique: {sids}")

        # Lock and unlock both sessions cleanly
        for sid in sids:
            lc, ld = http_json(f"{base_url}/api/cache/lock", method="POST", body={"session_id": sid, "locked": True})
            check(lc == 200 and ld.get("locked") is True, f"Lock failed for sid={sid}: {lc} {ld}")
            uc, ud = http_json(f"{base_url}/api/cache/lock", method="POST", body={"session_id": sid, "locked": False})
            check(uc == 200 and ud.get("locked") is False, f"Unlock failed for sid={sid}: {uc} {ud}")

        # 3. Prefix-Aware routing: follow-ups to A and B must hit their owning workers!
        # Send follow-up to A first (even though RR cursor points to W0, let's test B first so RR would pick W0,
        # proving Prefix-Aware overrides Round-Robin and routes B back to W1!)
        c3, r3 = chat_req(base_url, prefix_b + " followup detail on beta", max_tokens=4)
        check(c3 == 200, f"Followup B failed: {c3} {r3}")
        _, h_after_b2 = http_json(f"{base_url}/health")
        check(h_after_b2["dp_workers"][1]["total_served"] == 2 and h_after_b2["dp_workers"][1]["prefix_hits"] >= 1,
              f"Prefix-Aware routing failed to route B back to W1: {h_after_b2['dp_workers']}")

        c4, r4 = chat_req(base_url, prefix_a + " followup detail on alpha", max_tokens=4)
        check(c4 == 200, f"Followup A failed: {c4} {r4}")
        _, h_after_a2 = http_json(f"{base_url}/health")
        check(h_after_a2["dp_workers"][0]["total_served"] == 2 and h_after_a2["dp_workers"][0]["prefix_hits"] >= 1,
              f"Prefix-Aware routing failed to route A back to W0: {h_after_a2['dp_workers']}")

        # 4. Concurrent 4-way burst (2 workers x 2 sessions = 4 slots)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(chat_req, base_url, f"gamma burst {i} " + ("word " * 12), 8) for i in range(4)]
            results = [f.result() for f in futs]
        for idx, (code, data) in enumerate(results):
            check(code == 200, f"Concurrent req {idx} failed: {code} {data}")
        _, h_after_burst = http_json(f"{base_url}/health")
        w0_s = h_after_burst["dp_workers"][0]["total_served"]
        w1_s = h_after_burst["dp_workers"][1]["total_served"]
        check(w0_s + w1_s == 8 and w0_s >= 3 and w1_s >= 3,
              f"Expected balanced burst across workers, got w0={w0_s}, w1={w1_s}")

        # 5. Single-worker fault isolation & failover (kill one worker process)
        child_pids = find_child_worker_pids(proc.pid)
        check(len(child_pids) == 2, f"Expected 2 child fake workers, found {child_pids}")
        kill_pid(child_pids[0])
        deadline = time.monotonic() + 5.0
        degraded_ok = False
        while time.monotonic() < deadline:
            hc, hd = http_json(f"{base_url}/health")
            if hc == 200 and hd.get("status") == "degraded" and hd.get("healthy_workers") == 1:
                degraded_ok = True
                break
            time.sleep(0.1)
        check(degraded_ok, f"Server did not report degraded with 1 healthy worker after killing {child_pids[0]}")

        # Subsequent requests must still succeed seamlessly on the surviving worker!
        for i in range(3):
            cf, rf = chat_req(base_url, f"failover test request {i}", max_tokens=4)
            check(cf == 200, f"Failover request {i} failed: {cf} {rf}")

        print("DP_SOCKET_TESTS_PASS: all 5 DP test groups passed!")
    finally:
        shutdown_file.write_text("stop", encoding="utf-8")
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


if __name__ == "__main__":
    main()
