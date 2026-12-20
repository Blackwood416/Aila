#!/usr/bin/env python3
"""Multi-GPU PP/DP/PD stress benchmark for AilaServer.

Validates resource stability, long-context prefill/decode ladder, idle prefix
cache retention across multi-turn conversations, and 4-way concurrent mixed load
without OOM, worker crashes, or silent cache loss.

Pure Python stdlib (Windows & Linux compatible).
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

VOCAB = [
    "architecture", "pipeline", "scheduler", "memory", "kernel", "cache",
    "dispatch", "buffer", "channel", "register", "vector", "matrix",
    "stream", "segment", "protocol", "barrier", "payload", "worker",
    "cluster", "compute", "thermal", "latency", "bandwidth", "quantum",
]


def http_json(url, body=None, timeout=420.0):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body else "GET")
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def kill_aila_processes():
    if os.name == "nt":
        subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "Get-Process | Where-Object { $_.ProcessName -match '^Aila(Server|Worker)$' } "
                "| Stop-Process -Force -ErrorAction SilentlyContinue",
            ],
            capture_output=True,
        )
    else:
        subprocess.run(["pkill", "-9", "-f", "Aila(Server|Worker)"], capture_output=True)
    time.sleep(1.5)


def make_filler_prompt(topic, approx_tokens, question, secret_fact=None):
    # Each line produces roughly ~28-32 tokens under Qwen4 tokenizer.
    target_lines = max(4, int(approx_tokens / 31))
    lines = [f"Context ID: {topic}. Read the following log notes carefully."]
    if secret_fact:
        lines.append(f"IMPORTANT FACT ({topic}): {secret_fact}")
    for idx in range(target_lines):
        toks = [f"{topic}_{idx}"] + [
            VOCAB[(idx * 7 + j * 13 + len(topic)) % len(VOCAB)] for j in range(18)
        ]
        lines.append(f"[{idx:04d}] " + " ".join(toks))
    lines.append("")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


def build_server_cmd(args, port, log_file):
    cmd = [
        os.path.abspath(args.server),
        "--worker", os.path.abspath(args.worker),
        "--model", os.path.abspath(args.model),
        "--backend", args.backend,
        "--context", str(args.context),
        "--kv-type", args.kv_type,
        "--sessions", str(args.concurrency),
        "--decode-batch-size", str(min(4, args.concurrency)),
        "--reuse-sessions", "1",
        "--mtp", args.mtp,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--log-level", "info",
        "--log-file", str(log_file),
    ]
    if args.ple_host_ram:
        cmd.append("--ple-host-ram")
    else:
        cmd.append("--no-ple-host-ram")
    if args.dflash2_model:
        cmd += ["--dflash2-model", os.path.abspath(args.dflash2_model)]
    if args.no_warmup:
        cmd.append("--no-warmup")

    if args.mode == "pp":
        cmd += ["--pp-devices", args.devices]
    elif args.mode == "dp":
        cmd += ["--dp-devices", args.devices]
    elif args.mode == "pd":
        p_dev, d_dev = [x.strip() for x in args.devices.split(",", 1)]
        cmd += [
            "--pd-prefill-devices", p_dev,
            "--pd-decode-devices", d_dev,
            "--pd-min-prefill-tokens", str(args.pd_min_prefill_tokens),
        ]
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")
    # Normalize --mtp=VALUE so CLI parser never misinterprets off/on as positional.
    norm = []
    i = 0
    while i < len(cmd):
        if cmd[i] == "--mtp" and i + 1 < len(cmd):
            norm.append(f"--mtp={cmd[i + 1]}")
            i += 2
        else:
            norm.append(cmd[i])
            i += 1
    return norm


def wait_ready(port, proc, timeout=420):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"AilaServer exited early with rc={proc.returncode}")
        try:
            st, data = http_json(f"http://127.0.0.1:{port}/health", timeout=3.0)
            if st == 200 and data.get("status") in ("ok", "ready", "healthy"):
                return data
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"AilaServer did not become ready within {timeout}s")


def sample_telemetry(port):
    try:
        st, tel = http_json(f"http://127.0.0.1:{port}/api/telemetry", timeout=5.0)
        if st != 200:
            return None
        hw = tel.get("hardware") or {}
        gpus = hw.get("gpus") or []
        to_mb = lambda b: round(float(b) / (1024.0 * 1024.0), 1) if b is not None else None
        return {
            "ram_used_mb": to_mb(hw.get("ram_used_bytes")),
            "ram_total_mb": to_mb(hw.get("ram_total_bytes")),
            "vram_used_mb": to_mb(hw.get("vram_used_bytes")),
            "gpu_count": hw.get("gpu_count"),
            "gpus": [
                {
                    "name": g.get("name"),
                    "load_pct": g.get("load_pct"),
                    "vram_used_mb": to_mb(g.get("vram_used_bytes")),
                }
                for g in gpus
            ],
            "engine": {
                k: (tel.get("engine") or {}).get(k)
                for k in (
                    "pd_routed_requests", "pd_bypassed_requests", "pd_fallback_requests",
                    "pd_last_transfer_bytes", "pd_last_transfer_us",
                    "prefix_cache_idle_sessions", "mtp_enabled", "mtp_accept_rate",
                    "dflash2_enabled", "ple_host_ram", "vram_hit_rate",
                )
            },
            "max_history_disk_read_mbs": max(
                (float(x) for x in ((tel.get("history") or {}).get("disk_read_mbs") or []) if x is not None),
                default=0.0,
            ),
        }
    except Exception:
        return None


class TelemetrySampler:
    def __init__(self, port, interval=1.5):
        self.port = port
        self.interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.samples = []
        self.peak_ram_mb = 0.0
        self.peak_vram_mb = 0.0
        self.peak_disk_read_mbs = 0.0
        self.peak_gpu_vram_mb = {}

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _run(self):
        while not self._stop.is_set():
            s = sample_telemetry(self.port)
            if s:
                self.samples.append(s)
                if s.get("ram_used_mb") is not None:
                    self.peak_ram_mb = max(self.peak_ram_mb, float(s["ram_used_mb"]))
                if s.get("vram_used_mb") is not None:
                    self.peak_vram_mb = max(self.peak_vram_mb, float(s["vram_used_mb"]))
                if s.get("max_history_disk_read_mbs") is not None:
                    self.peak_disk_read_mbs = max(self.peak_disk_read_mbs, float(s["max_history_disk_read_mbs"]))
                for idx, g in enumerate(s.get("gpus") or []):
                    v = g.get("vram_used_mb")
                    if v is not None:
                        self.peak_gpu_vram_mb[str(idx)] = max(
                            self.peak_gpu_vram_mb.get(str(idx), 0.0), float(v)
                        )
            self._stop.wait(self.interval)


def fetch_recent_request_metrics(port, req_id):
    if not req_id:
        return {}
    try:
        st, tel = http_json(f"http://127.0.0.1:{port}/api/telemetry", timeout=5.0)
        if st != 200:
            return {}
        for rec in tel.get("recent_requests") or []:
            if rec.get("id") == req_id:
                ttft_ms = rec.get("ttft_ms")
                dur_ms = rec.get("duration_ms")
                gen = rec.get("generated_tokens")
                prefill_tps = rec.get("prefill_tok_per_s")
                srv_decode_tps = rec.get("decode_tok_per_s")
                decode_ms = None
                net_decode_tps = None
                if ttft_ms is not None and dur_ms is not None and float(dur_ms) > float(ttft_ms):
                    decode_ms = float(dur_ms) - float(ttft_ms)
                    if gen is not None and int(gen) >= 2 and decode_ms > 0.5:
                        net_decode_tps = (int(gen) - 1) / (decode_ms / 1000.0)
                return {
                    "ttft_ms": round(float(ttft_ms), 1) if ttft_ms is not None else None,
                    "duration_ms": int(dur_ms) if dur_ms is not None else None,
                    "decode_ms": round(decode_ms, 1) if decode_ms is not None else None,
                    "prefill_tok_per_s": round(float(prefill_tps), 1) if prefill_tps is not None else None,
                    "decode_tok_per_s": round(float(srv_decode_tps), 2) if srv_decode_tps is not None else None,
                    "decode_tok_per_s_net": round(float(net_decode_tps), 2) if net_decode_tps is not None else None,
                    "vram_hit_rate": round(float(rec["vram_hit_rate"]), 4) if rec.get("vram_hit_rate") is not None else None,
                    "worker_index": rec.get("worker_index"),
                    "cached_prompt_tokens": rec.get("cached_prompt_tokens"),
                }
    except Exception:
        pass
    return {}


def chat_call(port, model_id, messages, max_tokens=128, timeout=480.0):
    t0 = time.time()
    body = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    st, resp = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", body=body, timeout=timeout)
    dt = time.time() - t0
    req_id = resp.get("id")
    usage = resp.get("usage") or {}
    msg = ((resp.get("choices") or [{}])[0].get("message") or {})
    content = (msg.get("content") or msg.get("reasoning_content") or "")
    rm = fetch_recent_request_metrics(port, req_id)
    return {
        "id": req_id,
        "status": st,
        "wall_s": round(dt, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "end_to_end_tps": round((usage.get("completion_tokens") or 0) / max(dt, 1e-6), 2),
        "ttft_ms": rm.get("ttft_ms"),
        "decode_ms": rm.get("decode_ms"),
        "prefill_tok_per_s": rm.get("prefill_tok_per_s"),
        "decode_tok_per_s": rm.get("decode_tok_per_s"),
        "decode_tok_per_s_net": rm.get("decode_tok_per_s_net"),
        "vram_hit_rate": rm.get("vram_hit_rate"),
        "worker_index": rm.get("worker_index"),
        "reply_preview": content.replace("\n", " ")[:180],
        "full_reply": content,
    }


def extract_log_stats(srv_log):
    stats = {
        "pd_lines": [],
        "pd_transfer_lines": [],
        "prewarm_lines": [],
        "finished_lines": [],
        "warn_or_error_lines": [],
        "memory_lines": [],
        "ple_lines": [],
    }
    if not Path(srv_log).exists():
        return stats
    for line in Path(srv_log).read_text(encoding="utf-8", errors="replace").splitlines():
        if "[PD] Pre-created" in line or "[PD] Pre-create" in line:
            stats["prewarm_lines"].append(line)
        elif "[PD]" in line:
            stats["pd_lines"].append(line)
        elif "PDTransfer" in line:
            stats["pd_transfer_lines"].append(line)
        elif "finished id=" in line:
            stats["finished_lines"].append(line)
        elif "Memory Admission" in line or "DXGI VRAM" in line:
            stats["memory_lines"].append(line)
        elif "Qwen4ExpPle" in line or "Offloaded 128 N-gram" in line:
            stats["ple_lines"].append(line)
        if (any(k in line for k in ("[ERROR]", "[WARNING]", "OutOfMemory", "OOM", "Falling back", "mismatch", "rejected"))
                or ("fallback" in line and "expert_mmap_fallback=0" not in line)):
            stats["warn_or_error_lines"].append(line)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Multi-GPU PP/DP/PD stress benchmark")
    parser.add_argument("--mode", choices=["pp", "dp", "pd"], required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", default="qwen4exp_nf4")
    parser.add_argument("--kv-type", default="int8")
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--pd-min-prefill-tokens", type=int, default=512)
    parser.add_argument("--mtp", choices=["off", "on", "auto"], default="off")
    parser.add_argument("--dflash2-model", default="")
    parser.add_argument("--ple-host-ram", action="store_true", default=True)
    parser.add_argument("--no-ple-host-ram", dest="ple_host_ram", action="store_false")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--levels", default="2048,8192,16384,32768,65536")
    parser.add_argument("--ladder-max-tokens", type=int, default=128)
    parser.add_argument("--idle-sec", type=int, default=65)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--port", type=int, default=18190)
    parser.add_argument("--startup-timeout", type=int, default=420)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    tag = f"{args.mode}_{int(time.time())}"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"aila_stress_{args.mode}_"))
    srv_log = tmp_dir / "server.log"
    stdout_log = tmp_dir / "stdout.log"

    report = {
        "mode": args.mode,
        "devices": args.devices,
        "levels": levels,
        "idle_sec": args.idle_sec,
        "concurrency": args.concurrency,
        "mtp": args.mtp,
        "dflash2_model": args.dflash2_model or None,
        "ple_host_ram": args.ple_host_ram,
        "ladder_max_tokens": args.ladder_max_tokens,
        "ladder": [],
        "idle_cache_test": {},
        "concurrent_burst": [],
        "post_health": {},
        "peak_resources": {},
        "passed": False,
    }

    kill_aila_processes()
    proc = None
    sampler = TelemetrySampler(args.port, interval=1.5)
    try:
        cmd = build_server_cmd(args, args.port, srv_log)
        print(f"[{args.mode.upper()}] Launching: {' '.join(cmd)}", flush=True)
        t_start = time.time()
        with open(stdout_log, "wb") as f_out:
            proc = subprocess.Popen(cmd, stdout=f_out, stderr=subprocess.STDOUT)
        health = wait_ready(args.port, proc, timeout=args.startup_timeout)
        model_id = health.get("model") or "qwen4"
        report["startup_s"] = round(time.time() - t_start, 2)
        report["model_id"] = model_id
        tel_ready = sample_telemetry(args.port)
        report["engine_ple_host_ram"] = ((tel_ready or {}).get("engine") or {}).get("ple_host_ram")
        print(f"[{args.mode.upper()}] READY in {report['startup_s']}s | model={model_id} | status={health.get('status')} | ple_host_ram={report['engine_ple_host_ram']}", flush=True)
        sampler.start()

        # Phase 1: Long-context cold prefill/decode ladder
        print(f"[{args.mode.upper()}] === Phase 1: Ladder {levels} ===", flush=True)
        for lvl in levels:
            prompt = make_filler_prompt(
                f"{tag}_LAD_{lvl}",
                lvl,
                f"In one short sentence, name the context length target ({lvl}) and explain what a cache hit is.",
            )
            res = chat_call(args.port, model_id, [{"role": "user", "content": prompt}], max_tokens=args.ladder_max_tokens)
            tel_now = sample_telemetry(args.port)
            entry = {
                "id": res["id"],
                "target_tokens": lvl,
                "status": res["status"],
                "wall_s": res["wall_s"],
                "ttft_ms": res["ttft_ms"],
                "decode_ms": res["decode_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "cached_tokens": res["cached_tokens"],
                "prefill_tok_per_s": res["prefill_tok_per_s"],
                "decode_tok_per_s": res["decode_tok_per_s"],
                "decode_tok_per_s_net": res["decode_tok_per_s_net"],
                "end_to_end_tps": res["end_to_end_tps"],
                "vram_hit_rate": res["vram_hit_rate"],
                "worker_index": res["worker_index"],
                "reply_preview": res["reply_preview"],
                "ram_used_mb": (tel_now or {}).get("ram_used_mb"),
                "vram_used_mb": (tel_now or {}).get("vram_used_mb"),
                "gpus": (tel_now or {}).get("gpus"),
            }
            report["ladder"].append(entry)
            print(
                f"  LADDER {lvl:6d}: HTTP {res['status']} wall={res['wall_s']:6.2f}s "
                f"ttft={res['ttft_ms']}ms pt={res['prompt_tokens']} ct={res['completion_tokens']} "
                f"pp={res['prefill_tok_per_s']}t/s tg={res['decode_tok_per_s']}t/s(net={res['decode_tok_per_s_net']}) "
                f"hit={res['vram_hit_rate']} vram={entry['vram_used_mb']}MB ram={entry['ram_used_mb']}MB",
                flush=True,
            )

        # Phase 2: Multi-turn conversation + idle cache retention
        print(f"[{args.mode.upper()}] === Phase 2: Multi-turn + Idle {args.idle_sec}s ===", flush=True)
        secret_code = f"REL-{int(time.time()) % 10000:04d}"
        mt_p1 = make_filler_prompt(
            f"{tag}_MT",
            8192,
            "Acknowledge reading the notes and state the project release tag verbatim in one sentence.",
            secret_fact=f"The project release tag for {tag}_MT is {secret_code}.",
        )
        messages = [{"role": "user", "content": mt_p1}]
        r1 = chat_call(args.port, model_id, messages, max_tokens=96)
        messages.append({"role": "assistant", "content": r1["full_reply"]})
        print(f"  MT Turn1: HTTP {r1['status']} wall={r1['wall_s']:.2f}s pt={r1['prompt_tokens']} cached={r1['cached_tokens']} code_ok={secret_code in r1['full_reply']}", flush=True)

        if args.idle_sec > 0:
            print(f"  MT Sleeping {args.idle_sec}s to verify idle cache retention...", flush=True)
            time.sleep(args.idle_sec)

        messages.append({"role": "user", "content": "Short follow-up: repeat ONLY the project release tag from the first message above."})
        r2 = chat_call(args.port, model_id, messages, max_tokens=64)
        messages.append({"role": "assistant", "content": r2["full_reply"]})
        print(f"  MT Turn2 (short after idle): HTTP {r2['status']} wall={r2['wall_s']:.2f}s pt={r2['prompt_tokens']} cached={r2['cached_tokens']} code_ok={secret_code in r2['full_reply']} reply={r2['reply_preview']}", flush=True)

        med_followup = make_filler_prompt(
            f"{tag}_MT_T3",
            450,
            "Repeat the project release tag from the very first message above verbatim FIRST, then briefly summarize this follow-up note.",
        )
        messages.append({"role": "user", "content": med_followup})
        r3 = chat_call(args.port, model_id, messages, max_tokens=192)
        print(f"  MT Turn3 (medium ~450t): HTTP {r3['status']} wall={r3['wall_s']:.2f}s pt={r3['prompt_tokens']} cached={r3['cached_tokens']} code_ok={secret_code in r3['full_reply']} reply={r3['reply_preview']}", flush=True)

        report["idle_cache_test"] = {
            "secret_code": secret_code,
            "turn1": {k: v for k, v in r1.items() if k != "full_reply"},
            "turn2_after_idle": {k: v for k, v in r2.items() if k != "full_reply"},
            "turn3_medium_followup": {k: v for k, v in r3.items() if k != "full_reply"},
            "turn1_code_ok": secret_code in r1["full_reply"],
            "turn2_code_ok": secret_code in r2["full_reply"],
            "turn3_code_ok": secret_code in r3["full_reply"],
        }

        # Phase 3: 4-way concurrent mixed long-context burst
        print(f"[{args.mode.upper()}] === Phase 3: {args.concurrency}-way Concurrent Burst ===", flush=True)
        # Seed 2 warm 4K conversations so burst exercises mixed cold + multi-turn reuse.
        warm_histories = []
        for wi in range(2):
            w_code = f"WARM-{wi}-{int(time.time()) % 1000:03d}"
            wp = make_filler_prompt(
                f"{tag}_WARM_{wi}", 4096,
                "Acknowledge briefly.",
                secret_fact=f"Tag is {w_code}.",
            )
            wr = chat_call(args.port, model_id, [{"role": "user", "content": wp}], max_tokens=48)
            warm_histories.append((wi, w_code, [
                {"role": "user", "content": wp},
                {"role": "assistant", "content": wr["full_reply"]},
                {"role": "user", "content": "State the tag verbatim and list 3 properties of a stack."},
            ]))

        burst_jobs = [
            ("cold_8k", [{"role": "user", "content": make_filler_prompt(f"{tag}_BC8", 8192, "Explain mutex vs semaphore briefly.")}], 96, None),
            ("cold_12k", [{"role": "user", "content": make_filler_prompt(f"{tag}_BC12", 12288, "List 4 steps of TCP 3-way handshake and teardown.")}], 96, None),
            ("warm_4k_0", warm_histories[0][2], 96, warm_histories[0][1]),
            ("warm_4k_1", warm_histories[1][2], 96, warm_histories[1][1]),
        ][:args.concurrency]

        def run_job(job):
            jname, msgs, mt, expected_tag = job
            res = chat_call(args.port, model_id, msgs, max_tokens=mt, timeout=480.0)
            return {
                "id": res["id"],
                "job": jname,
                "status": res["status"],
                "wall_s": res["wall_s"],
                "ttft_ms": res["ttft_ms"],
                "decode_ms": res["decode_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "cached_tokens": res["cached_tokens"],
                "prefill_tok_per_s": res["prefill_tok_per_s"],
                "decode_tok_per_s": res["decode_tok_per_s"],
                "decode_tok_per_s_net": res["decode_tok_per_s_net"],
                "vram_hit_rate": res["vram_hit_rate"],
                "worker_index": res["worker_index"],
                "tag_ok": (expected_tag in res["full_reply"]) if expected_tag else True,
                "reply_preview": res["reply_preview"],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(burst_jobs)) as ex:
            futs = [ex.submit(run_job, j) for j in burst_jobs]
            for fut in concurrent.futures.as_completed(futs):
                jr = fut.result()
                report["concurrent_burst"].append(jr)
                print(
                    f"  BURST {jr['job']:10s}: HTTP {jr['status']} wall={jr['wall_s']:6.2f}s "
                    f"ttft={jr['ttft_ms']}ms pp={jr['prefill_tok_per_s']}t/s tg={jr['decode_tok_per_s']}t/s(net={jr['decode_tok_per_s_net']}) "
                    f"pt={jr['prompt_tokens']} ct={jr['completion_tokens']} cached={jr['cached_tokens']} w={jr['worker_index']} tag_ok={jr['tag_ok']}",
                    flush=True,
                )

        # Phase 4: Post-stress health & lightweight regression request
        print(f"[{args.mode.upper()}] === Phase 4: Post-stress Health ===", flush=True)
        reg = chat_call(args.port, model_id, [{"role": "user", "content": "Reply with OK."}], max_tokens=16)
        _, health_after = http_json(f"http://127.0.0.1:{args.port}/health", timeout=10.0)
        tel_after = sample_telemetry(args.port)
        report["post_health"] = {
            "health_status": health_after.get("status"),
            "regression_http": reg["status"],
            "regression_wall_s": reg["wall_s"],
            "regression_reply": reg["reply_preview"],
            "telemetry_after": tel_after,
        }
        print(
            f"  POST: health={health_after.get('status')} reg=HTTP {reg['status']} ({reg['wall_s']:.2f}s) "
            f"reply={reg['reply_preview']}",
            flush=True,
        )
    finally:
        sampler.stop()
        report["peak_resources"] = {
            "peak_ram_mb": round(sampler.peak_ram_mb, 1),
            "peak_vram_mb": round(sampler.peak_vram_mb, 1),
            "peak_gpu_vram_mb": {k: round(v, 1) for k, v in sampler.peak_gpu_vram_mb.items()},
            "peak_disk_read_mbs": round(sampler.peak_disk_read_mbs, 1),
            "samples": len(sampler.samples),
        }
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        kill_aila_processes()
        time.sleep(1.0)
        log_stats = extract_log_stats(srv_log)
        report["log_summary"] = {
            "prewarm": log_stats["prewarm_lines"],
            "pd_count": len(log_stats["pd_lines"]),
            "pd_sample": log_stats["pd_lines"][-10:],
            "pd_transfer_sample": log_stats["pd_transfer_lines"][-12:],
            "memory_lines": log_stats["memory_lines"],
            "ple_lines": log_stats["ple_lines"],
            "warn_or_error_count": len(log_stats["warn_or_error_lines"]),
            "warn_or_error_sample": log_stats["warn_or_error_lines"][-20:],
            "finished_tail": log_stats["finished_lines"][-15:],
        }
        shutil.rmtree(tmp_dir, ignore_errors=True)

    all_ladder_ok = all(x["status"] == 200 and (x["completion_tokens"] or 0) > 0 for x in report["ladder"]) and len(report["ladder"]) == len(levels)
    mt_ok = (
        report["idle_cache_test"].get("turn1_code_ok") is True and
        report["idle_cache_test"].get("turn2_code_ok") is True and
        report["idle_cache_test"].get("turn3_code_ok") is True
    )
    burst_ok = all(x["status"] == 200 and x["tag_ok"] for x in report["concurrent_burst"]) and len(report["concurrent_burst"]) == min(4, args.concurrency)
    post_ok = report["post_health"].get("health_status") == "ok" and report["post_health"].get("regression_http") == 200
    report["passed"] = bool(all_ladder_ok and mt_ok and burst_ok and post_ok)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[{args.mode.upper()}] SUMMARY: passed={report['passed']} ladder_ok={all_ladder_ok} mt_ok={mt_ok} burst_ok={burst_ok} post_ok={post_ok}")
    print(f"  PEAK: ram={report['peak_resources']['peak_ram_mb']}MB vram={report['peak_resources']['peak_vram_mb']}MB disk_r={report['peak_resources']['peak_disk_read_mbs']}MB/s gpus={report['peak_resources']['peak_gpu_vram_mb']}")
    print(f"  WARNINGS/ERRORS: {report['log_summary']['warn_or_error_count']}")
    for line in report["log_summary"]["pd_sample"][-6:]:
        print("   ", line)
    for line in report["log_summary"]["pd_transfer_sample"][-6:]:
        print("   ", line)
    if report["log_summary"]["warn_or_error_sample"]:
        print("  --- WARN/ERR TAIL ---")
        for line in report["log_summary"]["warn_or_error_sample"][-10:]:
            print("   ", line)
    print(f"  Report written to: {out_path}", flush=True)
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
