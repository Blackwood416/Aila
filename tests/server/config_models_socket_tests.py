"""CPU HTTP & CLI checks for --help/parser alignment, --backend auto, directory model_id derivation, and /api/config parity."""

import argparse
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import traceback
import uuid

from socket_tests import check, utc_now, write_fake_tokenizer, write_json


def http_json(port, method, path, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        headers = {"Connection": "close"}
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode("utf-8"))
        return resp.status, data
    finally:
        conn.close()


def reserve_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_cli_help_and_unknown_flag(server_path):
    help_res = subprocess.run([str(server_path), "--help"], capture_output=True, text=True, timeout=15)
    check(help_res.returncode == 0, f"--help exited {help_res.returncode}: {help_res.stderr}")
    check("--max-new-tokens" in help_res.stdout, "--help missing --max-new-tokens")
    check("--backend" in help_res.stdout and "auto" in help_res.stdout, "--help missing --backend auto")
    check("--help, -h" in help_res.stdout and "--model PATH" in help_res.stdout, "--help missing --help/-h or --model")

    bad_end = subprocess.run([str(server_path), "--bogus-flag"], capture_output=True, text=True, timeout=15)
    check(bad_end.returncode == 1 and "Unknown option --bogus-flag" in bad_end.stderr,
          f"Unexpected error for trailing unknown flag: rc={bad_end.returncode} stderr={bad_end.stderr!r}")

    eq_missing = subprocess.run([str(server_path), "--max-new-tokens=192"], capture_output=True, text=True, timeout=15)
    check(eq_missing.returncode == 1 and "Unknown option" not in eq_missing.stderr and "--model is required" in eq_missing.stderr,
          f"--max-new-tokens=192 failed unexpectedly: rc={eq_missing.returncode} stderr={eq_missing.stderr!r}")

    sp_missing = subprocess.run([str(server_path), "--max-new-tokens", "192"], capture_output=True, text=True, timeout=15)
    check(sp_missing.returncode == 1 and "Unknown option" not in sp_missing.stderr and "--model is required" in sp_missing.stderr,
          f"--max-new-tokens 192 failed unexpectedly: rc={sp_missing.returncode} stderr={sp_missing.stderr!r}")
    return {"passed": True, "documented_flags_checked": True}


class AutoServerHandle:
    def __init__(self, command, directory, port, shutdown_file, report_file):
        self.directory = directory
        self.port = port
        self.shutdown_file = shutdown_file
        self.report_file = report_file
        self.stdout_path = directory / "stdout.log"
        self.stderr_path = directory / "stderr.log"
        self.stdout_f = self.stdout_path.open("wb")
        self.stderr_f = self.stderr_path.open("wb")
        self.proc = subprocess.Popen(
            command, cwd=directory, stdin=subprocess.DEVNULL,
            stdout=self.stdout_f, stderr=self.stderr_f, close_fds=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

    def wait_ready(self, timeout=20.0):
        deadline = time.perf_counter() + timeout
        last_err = None
        while time.perf_counter() < deadline:
            check(self.proc.poll() is None, f"Server exited prematurely (rc={self.proc.returncode})")
            try:
                status, data = http_json(self.port, "GET", "/health")
                if status == 200 and data.get("status") == "ok":
                    return data
                last_err = f"status={status} body={data}"
            except OSError as exc:
                last_err = str(exc)
            time.sleep(0.1)
        raise AssertionError(f"Server did not become ready in time: {last_err}")

    def read_ready_event(self):
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline:
            text = self.stdout_path.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("{") and '"event":"ready"' in line:
                    return json.loads(line)
            time.sleep(0.05)
        raise AssertionError("Ready JSON event not found in stdout.log")

    def stop(self):
        try:
            self.shutdown_file.write_text("stop\n", encoding="utf-8")
            rc = self.proc.wait(timeout=15)
            check(rc == 0, f"Expected graceful shutdown exit 0, got {rc}")
        finally:
            self.stdout_f.close()
            self.stderr_f.close()
        return json.loads(self.report_file.read_text(encoding="utf-8"))


def run_auto_and_config_case(args):
    directory = args.output / "auto_q35_nf4"
    directory.mkdir()
    model_dir = directory / "fake-pipe-hybrid-model"
    write_fake_tokenizer(model_dir, "qwen35_nf4")
    # Ensure config.json contains BNB NF4 metadata so --backend auto resolves qwen35_nf4.
    write_json(model_dir / "config.json", {
        "model_type": "qwen3_5",
        "quantization_config": {
            "quant_method": "bitsandbytes",
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "float16",
        },
        "text_config": {"hidden_size": 1024, "num_hidden_layers": 24, "vocab_size": 2048},
    })

    cfg_path = directory / "aila-server.json"
    port = reserve_port()
    shutdown_file = directory / f"shutdown-{uuid.uuid4().hex}.flag"
    report_file = directory / "report.json"

    cmd = [
        str(args.server),
        "--worker", str(args.worker),
        "--model", str(model_dir),
        "--config", str(cfg_path),
        "--backend=auto",
        "--max-new-tokens=192",
        "--max-output-bytes=2097152",
        "--context", "512",
        "--sessions", "2",
        "--port", str(port),
        "--shutdown-file", str(shutdown_file),
        "--report", str(report_file),
    ]
    handle = AutoServerHandle(cmd, directory, port, shutdown_file, report_file)
    try:
        health = handle.wait_ready()
        ready = handle.read_ready_event()
        expected_id = "fake-pipe-hybrid-model"

        check(ready.get("model") == expected_id, f"ready.model mismatch: {ready}")
        check(ready.get("backend") == "qwen35_nf4", f"ready.backend mismatch: {ready}")
        check(ready.get("kv_type") == "bf16", f"ready.kv_type mismatch: {ready}")
        check(ready.get("context_tokens") == 512, f"ready.context_tokens mismatch: {ready}")
        check(ready.get("max_new_tokens") == 192, f"ready.max_new_tokens mismatch: {ready}")
        check("vision" in (ready.get("modalities") or {}), f"ready.modalities missing vision: {ready}")
        check(ready.get("modalities") == health.get("modalities"),
              f"ready.modalities != health.modalities: {ready.get('modalities')} vs {health.get('modalities')}")
        check("reasoning_effort_supported" in ready and isinstance(ready.get("reasoning_effort_levels"), list),
              f"ready missing reasoning_effort metadata: {ready}")

        check(health.get("model") == expected_id and health.get("backend") == "qwen35_nf4",
              f"/health model/backend mismatch: {health}")
        check(health.get("max_new_tokens") == 192, f"/health max_new_tokens mismatch: {health}")

        status, models = http_json(port, "GET", "/v1/models")
        check(status == 200 and models.get("object") == "list" and len(models.get("data", [])) == 1,
              f"/v1/models invalid: {status} {models}")
        item = models["data"][0]
        check(item.get("id") == expected_id, f"/v1/models id mismatch: {item}")
        check(item.get("backend") == "qwen35_nf4", f"/v1/models backend mismatch: {item}")
        check(item.get("modality") == "llm", f"/v1/models modality mismatch: {item}")
        check(isinstance(item.get("vision"), bool), f"/v1/models vision missing: {item}")
        check(item.get("context_length") == 512, f"/v1/models context_length mismatch: {item}")
        check(item.get("max_completion_tokens") == 192, f"/v1/models max_completion_tokens mismatch: {item}")
        check(isinstance(item.get("reasoning_effort_supported"), bool) and
              isinstance(item.get("reasoning_effort_levels"), list) and
              "default_reasoning_effort" in item, f"/v1/models reasoning metadata missing: {item}")

        status, cfg = http_json(port, "GET", "/api/config")
        check(status == 200, f"GET /api/config failed: {status}")
        check(cfg["active"]["immediate"]["model_id"] == expected_id, f"config model_id mismatch: {cfg}")
        check(cfg["active"]["immediate"]["max_new_tokens"] == 192, f"config max_new_tokens mismatch: {cfg}")
        check(cfg["active"]["restart_required"]["backend"] == "auto", f"config backend should preserve auto: {cfg}")
        check(cfg["limits"]["max_new_tokens_ceiling"] == 511, f"config ceiling mismatch: {cfg}")
        check(cfg["restart_pending"] is False, f"unexpected restart_pending: {cfg}")
        backend_catalog = cfg.get("backend_catalog")
        check(isinstance(backend_catalog, list) and len(backend_catalog) >= 13,
              f"GET /api/config missing backend_catalog array: {backend_catalog}")
        catalog_by_id = {entry.get("id"): entry for entry in backend_catalog if isinstance(entry, dict)}
        for expected_backend in ("qwen3_nf4", "qwen35_nf4", "qwen4exp_nf4", "muse_glimmer_mlx4",
                                 "mistral_large5_mxfp4", "dory2_bf16", "dory2_mlx",
                                 "diffusion_gemma_nf4", "voxcpm2", "yolo26"):
            check(expected_backend in catalog_by_id,
                  f"backend_catalog missing {expected_backend}: {sorted(catalog_by_id)}")
        check(catalog_by_id["voxcpm2"].get("modality") == "tts",
              f"voxcpm2 backend_catalog entry invalid: {catalog_by_id['voxcpm2']}")
        check(catalog_by_id["qwen4exp_nf4"].get("supports_int8_kv") is True and
              catalog_by_id["qwen4exp_nf4"].get("supports_continuous_batching") is True,
              f"qwen4exp_nf4 backend_catalog capabilities invalid: {catalog_by_id['qwen4exp_nf4']}")
        check(catalog_by_id["muse_glimmer_mlx4"].get("supports_continuous_batching") is True,
              f"muse_glimmer_mlx4 backend_catalog capabilities invalid: {catalog_by_id['muse_glimmer_mlx4']}")
        check(catalog_by_id["mistral_large5_mxfp4"].get("supports_continuous_batching") is False,
              f"mistral_large5_mxfp4 backend_catalog capabilities invalid: {catalog_by_id['mistral_large5_mxfp4']}")
        check(catalog_by_id["dory2_bf16"].get("supports_continuous_batching") is False,
              f"dory2_bf16 backend_catalog capabilities invalid: {catalog_by_id['dory2_bf16']}")
        check(catalog_by_id["dory2_mlx"].get("supports_continuous_batching") is False,
              f"dory2_mlx backend_catalog capabilities invalid: {catalog_by_id['dory2_mlx']}")
        check(catalog_by_id["qwen3_nf4"].get("supports_continuous_batching") is True,
              f"qwen3_nf4 backend_catalog capabilities invalid: {catalog_by_id['qwen3_nf4']}")

        # Verify --max-new-tokens=192 is enforced on /v1/chat/completions.
        st_ok, chat_ok = http_json(port, "POST", "/v1/chat/completions", {
            "model": expected_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 192,
            "temperature": 0,
        })
        check(st_ok == 200, f"chat with max_tokens=192 failed: {st_ok} {chat_ok}")
        st_bad, _ = http_json(port, "POST", "/v1/chat/completions", {
            "model": expected_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 193,
            "temperature": 0,
        })
        check(st_bad == 400, f"chat with max_tokens=193 should fail 400, got {st_bad}")

        # Save persisted config via POST /api/config updating max_new_tokens immediately.
        st_post, updated = http_json(port, "POST", "/api/config", {
            "immediate": {"max_new_tokens": 128}
        })
        check(st_post == 200 and updated["active"]["immediate"]["max_new_tokens"] == 128 and updated["restart_pending"] is False,
              f"POST /api/config failed: {st_post} {updated}")
        st_m2, models2 = http_json(port, "GET", "/v1/models")
        check(st_m2 == 200 and models2["data"][0]["max_completion_tokens"] == 128,
              f"/v1/models did not reflect immediate update: {models2}")
        st_bad2, _ = http_json(port, "POST", "/v1/chat/completions", {
            "model": expected_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 129,
            "temperature": 0,
        })
        check(st_bad2 == 400, f"chat with max_tokens=129 after update should fail 400, got {st_bad2}")

        report = handle.stop()
        check(report.get("model") == expected_id and report.get("backend") == "qwen35_nf4",
              f"shutdown report mismatch: {report}")
    except BaseException:
        try:
            handle.stop()
        except BaseException:
            pass
        raise

    # Phase 2: Relaunch from saved aila-server.json using relative model path & no CLI --backend/--model-id/--max-new-tokens.
    dir2 = args.output / "reload_from_saved"
    dir2.mkdir()
    port2 = reserve_port()
    shutdown2 = dir2 / f"shutdown-{uuid.uuid4().hex}.flag"
    report2_file = dir2 / "report.json"
    rel_model = os.path.relpath(model_dir, dir2)
    # Rewrite saved file to store relative path and verify zero false restart_pending.
    saved_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    saved_json["restart_required"]["model"] = rel_model
    saved_json["restart_required"]["port"] = port2
    cfg_path.write_text(json.dumps(saved_json, indent=2), encoding="utf-8")

    cmd2 = [
        str(args.server),
        "--worker", str(args.worker),
        "--config", str(cfg_path),
        "--shutdown-file", str(shutdown2),
        "--report", str(report2_file),
    ]
    handle2 = AutoServerHandle(cmd2, dir2, port2, shutdown2, report2_file)
    try:
        health2 = handle2.wait_ready()
        check(health2.get("model") == "fake-pipe-hybrid-model", f"reloaded model mismatch: {health2}")
        check(health2.get("backend") == "qwen35_nf4", f"reloaded backend mismatch: {health2}")
        check(health2.get("max_new_tokens") == 128, f"reloaded max_new_tokens mismatch: {health2}")
        check(health2.get("restart_pending") is False, f"relative path caused false restart_pending: {health2}")
        handle2.stop()
    except BaseException:
        try:
            handle2.stop()
        except BaseException:
            pass
        raise

    return {"passed": True, "derived_model_id": "fake-pipe-hybrid-model", "resolved_backend": "qwen35_nf4"}


def http_sse(port, path, payload, timeout=15):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Connection": "close", "Content-Type": "application/json", "Accept": "text/event-stream"}
        body = json.dumps(payload).encode("utf-8")
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        events = []
        done = False
        for block in raw.split("\n\n"):
            line = block.strip()
            if not line:
                continue
            check(line.startswith("data: "), f"Unexpected SSE block: {line!r}")
            data_str = line[6:]
            if data_str == "[DONE]":
                done = True
            else:
                events.append(json.loads(data_str))
        return resp.status, events, done
    finally:
        conn.close()


def run_timeout_semantics_case(args):
    directory = args.output / "timeout_semantics"
    directory.mkdir()
    model_dir = directory / "fake-pipe-model"
    write_fake_tokenizer(model_dir, "qwen3_nf4")
    write_json(model_dir / "config.json", {
        "model_type": "qwen3",
        "quantization_config": {
            "quant_method": "bitsandbytes",
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": "float16",
        },
        "hidden_size": 1024, "num_hidden_layers": 16, "vocab_size": 2048,
    })

    cfg_path = directory / "aila-server.json"
    port = reserve_port()
    shutdown_file = directory / f"shutdown-{uuid.uuid4().hex}.flag"
    report_file = directory / "report.json"

    cmd = [
        str(args.server),
        "--worker", str(args.worker),
        "--model", str(model_dir),
        "--config", str(cfg_path),
        "--backend=auto",
        "--context", "1024",
        "--prefill-chunk-size", "1",
        "--max-new-tokens", "512",
        "--max-output-bytes", "2097152",
        "--sessions", "2",
        "--port", str(port),
        "--shutdown-file", str(shutdown_file),
        "--report", str(report_file),
    ]
    handle = AutoServerHandle(cmd, directory, port, shutdown_file, report_file)
    try:
        health = handle.wait_ready()
        check(health.get("request_timeout_ms") == 0,
              f"Expected default request_timeout_ms == 0, got {health.get('request_timeout_ms')}")

        # Set a tight 1000 ms inactivity timeout via immediate config.
        st_cfg, updated = http_json(port, "POST", "/api/config", {
            "immediate": {"request_timeout_ms": 1000}
        })
        check(st_cfg == 200 and updated["active"]["immediate"]["request_timeout_ms"] == 1000,
              f"Failed to set request_timeout_ms=1000: {st_cfg} {updated}")

        # 1) Active streaming generation lasting > 1.0s (~450 tokens * 3ms = ~1.4s)
        # must NOT time out because every token refreshes the inactivity deadline.
        t0 = time.perf_counter()
        st_stream, events, done = http_sse(port, "/v1/chat/completions", {
            "model": "fake-pipe-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 450,
            "temperature": 0,
            "stream": True,
        }, timeout=15)
        stream_elapsed = time.perf_counter() - t0
        check(st_stream == 200 and done is True, f"Sliding idle timeout aborted active stream: status={st_stream} done={done}")
        check(stream_elapsed > 1.05, f"Expected active stream to exceed 1.0s to exercise sliding deadline, got {stream_elapsed:.3f}s")
        finish_reasons = [
            ev["choices"][0]["finish_reason"]
            for ev in events
            if isinstance(ev, dict) and "choices" in ev and ev["choices"] and ev["choices"][0].get("finish_reason")
        ]
        check(finish_reasons == ["length"], f"Expected clean finish_reason=['length'], got {finish_reasons}")

        # 2) Stalled streaming prefill (4 * ReadWaitPromptToken(0x16) @ chunk=1 -> 2.0s > 1.0s)
        # must deliver a graceful SSE error frame + [DONE] instead of bare EOF.
        st_sse_to, err_events, err_done = http_sse(port, "/v1/chat/completions", {
            "model": "fake-pipe-model",
            "messages": [{"role": "user", "content": "\u0016\u0016\u0016\u0016"}],
            "max_tokens": 8,
            "temperature": 0,
            "stream": True,
        }, timeout=10)
        check(st_sse_to == 200 and err_done is True,
              f"Expected graceful SSE [DONE] on idle timeout: status={st_sse_to} done={err_done} events={err_events}")
        err_objs = [ev["error"] for ev in err_events if isinstance(ev, dict) and "error" in ev]
        check(len(err_objs) == 1 and err_objs[0].get("code") == "request_timeout",
              f"Expected SSE error code='request_timeout', got {err_events}")

        # 3) Stalled non-streaming prefill must return HTTP 504 JSON error.
        st_json_to, json_err = http_json(port, "POST", "/v1/chat/completions", {
            "model": "fake-pipe-model",
            "messages": [{"role": "user", "content": "\u0016\u0016\u0016\u0016"}],
            "max_tokens": 8,
            "temperature": 0,
            "stream": False,
        })
        check(st_json_to == 504 and json_err.get("error", {}).get("code") == "request_timeout",
              f"Expected HTTP 504 request_timeout JSON, got {st_json_to} {json_err}")

        # 4) Switching back to 0 (unlimited) allows the same 2.0s prefill to complete cleanly.
        st_cfg0, updated0 = http_json(port, "POST", "/api/config", {
            "immediate": {"request_timeout_ms": 0}
        })
        check(st_cfg0 == 200 and updated0["active"]["immediate"]["request_timeout_ms"] == 0,
              f"Failed to restore request_timeout_ms=0: {st_cfg0} {updated0}")
        st_unlim, unlim_body = http_json(port, "POST", "/v1/chat/completions", {
            "model": "fake-pipe-model",
            "messages": [{"role": "user", "content": "\u0016\u0016\u0016\u0016"}],
            "max_tokens": 4,
            "temperature": 0,
            "stream": False,
        })
        check(st_unlim == 200 and unlim_body["choices"][0]["finish_reason"] == "length",
              f"Expected unlimited timeout (0) to finish 2s prefill: {st_unlim} {unlim_body}")

        handle.stop()
        return {"passed": True, "active_stream_elapsed_s": round(stream_elapsed, 3)}
    except BaseException:
        try:
            handle.stop()
        except BaseException:
            pass
        raise


def main():
    parser = argparse.ArgumentParser(description="Verify CLI alignment, --backend auto, model_id derivation, and /api/config parity.")
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.server = args.server.resolve()
    args.worker = args.worker.resolve()
    args.output = args.output.resolve()

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    summary = {"started_at": utc_now(), "passed": False}
    try:
        summary["cli_checks"] = test_cli_help_and_unknown_flag(args.server)
        summary["auto_and_config"] = run_auto_and_config_case(args)
        summary["timeout_semantics"] = run_timeout_semantics_case(args)
        summary["passed"] = True
    except BaseException as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
    summary["finished_at"] = utc_now()
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
