#!/usr/bin/env python3
"""Run HumanEval against a local Aila OpenAI-compatible server.

Each generated program runs in a separate user and network namespace with CPU,
address-space, file and process limits. Download the dataset first:

    curl -LO https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz

Example:

    tools/bench/humaneval.py --dataset HumanEval.jsonl.gz --out results.jsonl
"""

import argparse
import gzip
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def limits():
    for resource_id, value in (
        (resource.RLIMIT_CPU, 8),
        (resource.RLIMIT_AS, 2 << 30),
        (resource.RLIMIT_NOFILE, 64),
        (resource.RLIMIT_NPROC, 64),
        (resource.RLIMIT_FSIZE, 8 << 20),
        (resource.RLIMIT_CORE, 0),
    ):
        resource.setrlimit(resource_id, (value, value))


def execute(code, test_code, entry_point, timeout):
    script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\nprint('PASSED')\n"
    with tempfile.TemporaryDirectory(prefix="humaneval-") as work:
        path = Path(work, "candidate.py")
        path.write_text(script)
        env = {"PATH": "/usr/bin:/bin", "HOME": work, "PYTHONHASHSEED": "0",
               "PYTHONDONTWRITEBYTECODE": "1"}
        process = subprocess.Popen(
            ["unshare", "-rn", "--", sys.executable, "-I", str(path)],
            cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, preexec_fn=limits, start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            return "timeout", f"exceeded {timeout} s"
        output = (stdout + stderr).strip().replace(work, "<tmp>")
        if process.returncode == 0 and "PASSED" in stdout:
            return "passed", ""
        if "SyntaxError" in output or "IndentationError" in output:
            kind = "syntax"
        elif "AssertionError" in output:
            kind = "assert"
        else:
            kind = "exception"
        last_line = next((line for line in reversed(output.splitlines()) if line.strip()), "")
        return kind, last_line[-400:]


def extract(text, task):
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = fences[0] if fences else text
    lines = code.splitlines()
    start = next((i for i, line in enumerate(lines)
                  if re.match(r"^(def |@|from |import |class )", line)), None)
    if start is not None:
        code = "\n".join(lines[start:])
    code = code.strip("\n") + "\n"
    if re.search(rf"^def\s+{re.escape(task['entry_point'])}\s*\(", code, re.M):
        # Keep the prompt's imports and helpers. Redefining the entry point is valid.
        return task["prompt"] + code
    body = code
    if body and not body.startswith((" ", "\t")):
        body = "\n".join(("    " + line) if line.strip() else line
                         for line in body.splitlines()) + "\n"
    return task["prompt"] + body


def ask(prompt, args):
    request = {
        "model": args.model,
        "messages": [{"role": "user", "content":
            "You are an expert Python programmer. Complete the function below. "
            "Return only the complete code in one ```python block, including any imports "
            "and the whole function.\n\n" + prompt}],
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "thinking_budget": args.thinking_budget,
        "chat_template_kwargs": {"enable_thinking": args.thinking_budget != 0},
    }
    data = json.dumps(request).encode()
    started = time.perf_counter()
    for attempt in range(4):
        try:
            req = urllib.request.Request(args.endpoint, data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=args.request_timeout) as response:
                result = json.loads(response.read())
            break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    elapsed = time.perf_counter() - started
    choice = result["choices"][0]
    return choice["message"].get("content") or "", elapsed, choice["finish_reason"]


def wilson_interval(passed, total, z=1.96):
    if total == 0:
        return 0.0, 0.0, 0.0
    p = passed / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return p, max(0.0, center - half), min(1.0, center + half)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("HumanEval.jsonl.gz"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:8081/v1/chat/completions")
    parser.add_argument("--model", default="aila-qwen4")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--thinking-budget", type=int, default=0)
    parser.add_argument("--request-timeout", type=int, default=900)
    parser.add_argument("--test-timeout", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--only", help="comma-separated HumanEval numbers")
    parser.add_argument("--out", type=Path, default=Path("humaneval-results.jsonl"))
    parser.add_argument("--canonical", action="store_true", help="test reference solutions")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if shutil.which("unshare") is None:
        parser.error("unshare is required to execute generated code safely")
    tasks = [json.loads(line) for line in gzip.open(args.dataset)]
    if args.only:
        wanted = {f"HumanEval/{int(number)}" for number in args.only.split(",")}
        tasks = [task for task in tasks if task["task_id"] in wanted]
    else:
        tasks = tasks[args.offset:]
        if args.limit:
            tasks = tasks[:args.limit]

    done = set()
    if args.resume and args.out.exists():
        done = {json.loads(line)["task_id"] for line in args.out.read_text().splitlines() if line}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    passed = 0
    started = time.perf_counter()
    with args.out.open("a" if args.resume else "w") as out:
        for index, task in enumerate(tasks, 1):
            if task["task_id"] in done:
                continue
            if args.canonical:
                answer, elapsed, finish = (
                    task["prompt"] + task["canonical_solution"], 0.0, "canonical")
            else:
                answer, elapsed, finish = ask(task["prompt"], args)
            status, detail = execute(extract(answer, task), task["test"],
                                     task["entry_point"], args.test_timeout)
            passed += status == "passed"
            result = {"task_id": task["task_id"], "status": status, "detail": detail,
                      "finish_reason": finish, "elapsed_s": round(elapsed, 2)}
            if not args.canonical:
                result["answer"] = answer
            out.write(json.dumps(result) + "\n")
            out.flush()
            print(f"[{index}/{len(tasks)}] {task['task_id']} {status} "
                  f"{elapsed:.1f}s ({finish}) {detail}", flush=True)

    rows = [json.loads(line) for line in args.out.read_text().splitlines() if line]
    solved = sum(row["status"] == "passed" for row in rows)
    rate, low, high = wilson_interval(solved, len(rows))
    print(f"RESULT solved={solved} total={len(rows)} pass@1={rate:.3f} "
          f"ci95={low:.3f}-{high:.3f} wall_s={time.perf_counter() - started:.1f}")


if __name__ == "__main__":
    main()
