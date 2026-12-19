"""CPU HTTP end-to-end tests for PD Disaggregation (Prefill-Decode separation):
- 1P1D startup, /health & /api/telemetry role reporting
- Smart Hybrid Routing: short prompt bypasses P-worker directly on D-worker
- Cold long prompt offloads [0..L-2] prefill to P-worker -> named SHM export/import -> D-worker decode
- Exact output parity between PD path and single-worker baseline
- Multi-turn followup hitting D-worker prefix cache bypasses P-worker with zero state migration
- Concurrent mixed (long + short) burst
- Prefill worker crash -> HTTP 200 degraded + seamless fallback to Decode worker
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from socket_tests import check, write_fake_tokenizer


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


def chat_req(base_url, prompt=None, max_tokens=6, stream=False, messages=None):
    payload = {
        "model": "qwen3",
        "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }
    return http_json(f"{base_url}/v1/chat/completions", method="POST", body=payload, timeout=20.0)


def find_child_worker_pids_ordered(parent_pid):
    """Return child FakeInferenceWorker PIDs sorted by creation time (P-worker first, D-worker second)."""
    if os.name == "nt":
        ps = (
            f"Get-CimInstance Win32_Process | Where-Object {{ $_.ParentProcessId -eq {parent_pid} "
            f"-and $_.Name -like '*FakeInferenceWorker*' }} | Sort-Object CreationDate | "
            f"Select-Object -ExpandProperty ProcessId"
        )
        out = subprocess.check_output(["pwsh", "-NoProfile", "-Command", ps], text=True, stderr=subprocess.DEVNULL)
        return [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
    out = subprocess.check_output(["pgrep", "-P", str(parent_pid)], text=True)
    return sorted(int(x.strip()) for x in out.splitlines() if x.strip().isdigit())


def kill_pid(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        os.kill(pid, 9)


def run_baseline_single(server_exe, worker_exe, model_dir, out_dir, prompt, max_tokens=8):
    port = free_port()
    cfg = out_dir / "baseline_cfg.json"
    cmd = [
        str(server_exe),
        "--worker", str(worker_exe),
        "--model", str(model_dir),
        "--backend", "qwen3_nf4",
        "--model-id", "qwen3",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--sessions", "1",
        "--decode-batch-size", "1",
        "--context", "2048",
        "--reuse-sessions", "1",
        "--config", str(cfg),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{port}"
        wait_ready(base, timeout_s=20.0)
        code, body = chat_req(base, prompt=prompt, max_tokens=max_tokens)
        check(code == 200, f"Baseline single-worker failed: {code} {body}")
        return body["choices"][0]["message"]["content"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "fake-pipe-model"
    shutil.rmtree(model_dir, ignore_errors=True)
    write_fake_tokenizer(model_dir, "qwen3_nf4")

    long_prompt = " ".join(["alpha"] * 45) + " question_one"
    baseline_text = run_baseline_single(args.server, args.worker, model_dir, out_dir, long_prompt, max_tokens=8)
    print(f"Baseline output ({len(baseline_text)} chars, prefix={baseline_text[:24]!r}...)")

    port = free_port()
    cfg_path = out_dir / "pd_cfg.json"
    log_path = out_dir / "pd_server.log"
    cmd = [
        str(args.server),
        "--worker", str(args.worker),
        "--model", str(model_dir),
        "--backend", "qwen3_nf4",
        "--model-id", "qwen3",
        "--pd-prefill-devices", "0",
        "--pd-decode-devices", "0",
        "--pd-min-prefill-tokens", "32",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--sessions", "2",
        "--decode-batch-size", "2",
        "--context", "2048",
        "--reuse-sessions", "1",
        "--config", str(cfg_path),
        "--log-file", str(log_path),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{port}"
        health = wait_ready(base, timeout_s=25.0)

        # Test 1: /health and /api/telemetry role reporting
        check(health.get("pd_mode") is True, f"Expected pd_mode=true, got {health}")
        check(health.get("prefill_workers") == 1, f"Expected prefill_workers=1, got {health}")
        check(health.get("decode_workers") == 1, f"Expected decode_workers=1, got {health}")
        check(health.get("max_sessions") == 2, f"Expected max_sessions=2 (decode pool), got {health}")
        workers = health.get("dp_workers", [])
        check(len(workers) == 2, f"Expected 2 workers in dp_workers, got {workers}")
        check(workers[0].get("role") == "prefill", f"Worker 0 must be prefill, got {workers[0]}")
        check(workers[1].get("role") == "decode", f"Worker 1 must be decode, got {workers[1]}")
        print("PASS 1: PD health and worker roles")

        # Test 2: Short prompt bypasses P-worker directly on D-worker
        code, body = chat_req(base, prompt="hi", max_tokens=4)
        check(code == 200, f"Short prompt failed: {code} {body}")
        _, h2 = http_json(f"{base}/health")
        check(h2.get("pd_bypassed_requests") == 1, f"Expected pd_bypassed_requests=1, got {h2}")
        check(h2.get("pd_routed_requests") == 0, f"Expected pd_routed_requests=0, got {h2}")
        print("PASS 2: Smart Hybrid Routing short-prompt bypass")

        # Test 3: Cold long prompt -> P-worker prefill -> SHM transfer -> D-worker decode + exact parity
        code, body = chat_req(base, prompt=long_prompt, max_tokens=8)
        check(code == 200, f"Long prompt PD failed: {code} {body}")
        pd_text = body["choices"][0]["message"]["content"]
        check(pd_text == baseline_text, f"PD output mismatch! pd={pd_text!r} vs baseline={baseline_text!r}")
        _, h3 = http_json(f"{base}/health")
        check(h3.get("pd_routed_requests") == 1, f"Expected pd_routed_requests=1, got {h3}")
        check(h3.get("pd_last_transfer_bytes", 0) > 16, f"Expected positive transfer bytes, got {h3}")
        print(f"PASS 3: Cold long prompt PD handoff & exact parity (transfer_bytes={h3.get('pd_last_transfer_bytes')})")

        # Test 4: Multi-turn followup hitting D-worker prefix cache bypasses P-worker!
        code, body = chat_req(base, prompt=long_prompt + " ok", max_tokens=4)
        check(code == 200, f"Followup failed: {code} {body}")
        _, h4 = http_json(f"{base}/health")
        check(h4.get("pd_routed_requests") == 1, f"Followup should bypass P-worker, got {h4}")
        check(h4.get("pd_bypassed_requests") == 2, f"Expected pd_bypassed_requests=2, got {h4}")
        d_worker_stats = h4["dp_workers"][1]
        check(d_worker_stats.get("prefix_hits", 0) >= 1, f"D-worker should record prefix hit, got {d_worker_stats}")
        print(f"PASS 4: Multi-turn D-worker prefix cache hit bypassed P-worker (reused={d_worker_stats.get('reused_tokens')})")

        # Test 5: Concurrent mixed burst (2 cold long prompts + 2 short prompts)
        prompts = [
            " ".join(["beta"] * 45) + " burst_a",
            "short_a",
            " ".join(["gamma"] * 45) + " burst_b",
            "short_b",
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(chat_req, base, p, 6) for p in prompts]
            results = [f.result() for f in futs]
        for idx, (rc, rb) in enumerate(results):
            check(rc == 200, f"Burst request {idx} failed: {rc} {rb}")
        _, h5 = http_json(f"{base}/health")
        check(h5.get("pd_routed_requests", 0) >= 3, f"Expected >=3 PD routed requests after burst, got {h5}")
        t_code, tel = http_json(f"{base}/api/telemetry")
        check(t_code == 200 and tel["model"].get("pd_mode") is True, f"Telemetry pd_mode missing: {tel}")
        check(len(tel.get("workers", [])) == 2 and tel["workers"][0].get("role") == "prefill",
              f"Telemetry workers role mismatch: {tel.get('workers')}")
        print(f"PASS 5: Concurrent mixed burst & telemetry (routed={h5['pd_routed_requests']}, bypassed={h5['pd_bypassed_requests']})")

        # Test 6: Kill P-worker -> HTTP 200 degraded + seamless fallback to D-worker
        child_pids = find_child_worker_pids_ordered(proc.pid)
        check(len(child_pids) == 2, f"Expected 2 child worker PIDs, got {child_pids}")
        prefill_pid = child_pids[0]
        kill_pid(prefill_pid)
        degraded = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            hc, hd = http_json(f"{base}/health")
            if hc == 200 and hd.get("status") == "degraded":
                degraded = hd
                break
            time.sleep(0.1)
        check(degraded is not None, "Server did not transition to HTTP 200 degraded after P-worker kill")
        check(degraded.get("healthy_prefill_workers") == 0 and degraded.get("healthy_decode_workers") == 1,
              f"Unexpected healthy worker counts after P-worker kill: {degraded}")
        cold_after_kill = " ".join(["delta"] * 45) + " after_p_kill"
        code, body = chat_req(base, prompt=cold_after_kill, max_tokens=6)
        check(code == 200, f"Cold long prompt after P-worker kill failed: {code} {body}")
        print("PASS 6: P-worker fault isolation (HTTP 200 degraded) + seamless D-worker fallback")

        print("ALL PD SOCKET TESTS PASSED (6/6)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
