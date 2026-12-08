# HumanEval on Linux

`tools/bench/humaneval.py` runs the official 164 HumanEval problems against a
local Aila chat server and executes every generated program in a sandbox. It
reports pass@1 with a 95% Wilson interval.

Download the dataset and start the server first:

```bash
curl -LO https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz
systemctl --user start aila.service
```

Run all problems with greedy decoding and thinking disabled:

```bash
tools/bench/humaneval.py --dataset HumanEval.jsonl.gz --out results.jsonl
```

Useful options:

- `--endpoint` and `--model` select another OpenAI-compatible server.
- `--limit`, `--offset` and `--only 12,34,56` run a subset.
- `--max-tokens` sets the answer limit (default 768).
- `--thinking-budget N` enables reasoning with an N-token budget.
- `--resume` continues an interrupted run that uses the same output file.
- `--canonical` runs the reference solutions instead of the model. All 164 must
  pass; use this to check the test harness after changing it.

Every answer is stored in the output file for inspection. Each test runs in a
separate user and network namespace with limits on CPU, memory, files and
processes. The script requires Linux user namespaces (`unshare -rn`). This
sandbox is intended for locally generated code; it is not a general-purpose
security boundary for untrusted input.

The benchmark uses the same chat server as normal inference, so a full run
occupies the GPU. Model loading, prefill and decode times depend on the card,
the context size and whether experts are cached in VRAM.
