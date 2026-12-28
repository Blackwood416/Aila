# Chat Formatting

Aila's chat formatting layer converts OpenAI-style chat requests into model
prompt text, then parses raw assistant text back into a structured assistant
result. Tool execution is intentionally outside the inference engine.

> [!NOTE]
> **Scope**: This document describes the local CLI / C++ `InferenceEngine` / legacy C ABI (`AilaShared.dll`) chat formatting layer. The HTTP/SSE server (`AilaServer.exe`) enforces its own strict JSON whitelist (for example, `tool_policy`, `chat_template_kwargs`, and `reasoning_budget` are rejected on HTTP; HTTP uses `max_thinking_tokens` / `thinking_budget` / `thinking_budget_tokens` and independent template selection). See [inference-server.md](inference-server.md) for HTTP request and SSE schemas.

## Components

| Component | Responsibility |
|-----------|----------------|
| `src/chat/ChatTypes.hpp` | Canonical chat request, message, content part, tool, and assistant result types. |
| `src/chat/ChatJson.*` | Parse OpenAI-style JSON requests and serialize assistant results. |
| `src/chat/ChatTemplateEngine.*` | Render llama.cpp-style Jinja templates from structured chat values. |
| `src/chat/ChatFormatter.*` | Select the template and render text for Engine prompt construction. |
| `src/chat/ChatSessionState.*` | Manage multi-turn conversation history, turn pruning, and reasoning-preserved vs. reasoning-stripped request construction. |
| `src/chat/ChatStreamJson.*` | Serialize structured stream events and final assistant results into JSONL/JSON payloads. |
| `src/chat/AssistantOutputParser.*` | Parse `<think>`, `[THINK]`, Muse-Glimmer recipient channels (`to=self`/`to=user`), Qwen `<tool_call>`, and `<atem:function_calls>` blocks. |
| `src/chat/StructuredStreamParser.*` | Split raw streaming text into reasoning, content, and tool-call deltas across Qwen, Mistral Tekken v15, and Muse-Glimmer formats. |
| `src/chat/ThinkingBudgetController.hpp` | Track `<think>` token usage during autoregressive decoding and trigger forced `</think>` closure when a positive budget is exhausted. |
| `src/chat/ToolPolicy.*` | Validate parsed tool calls against `tool_choice` and emit warn/strict policy diagnostics. |
| `src/chat/BuiltinTemplates.*` | Built-in fixed templates: `qwen35-fixed-v20` (`ModelFamily::Qwen35Hybrid`), `diffusion-gemma-text` (`ModelFamily::DiffusionGemma`), and `mistral-tekken-v15` (`ModelFamily::MistralLarge5`). |

## Template Selection

`ChatFormatter` chooses a template in this order:

1. Request `chat_template_kwargs.chat_template`.
2. Request `chat_template_kwargs.chat_template_path`.
3. Environment variable `AILA_CHAT_TEMPLATE`.
4. Environment variable `AILA_CHAT_TEMPLATE_PATH`.
5. Built-in fixed templates: `qwen35-fixed-v20` (`ModelFamily::Qwen35Hybrid`), `diffusion-gemma-text` (`ModelFamily::DiffusionGemma`), and `mistral-tekken-v15` (`ModelFamily::MistralLarge5`, used when no external template is embedded in `tokenizer_config.json`).
6. Tokenizer-provided `chat_template` (including Muse-Glimmer's native `<|start|>`/`<|message|>`/`<|eom|>`/`<|eot|>` template with dictionary-based `reasoning_effort_map` detection).
7. Minimal ChatML fallback.

### Model-Specific Framing & Reasoning Effort

- **Qwen3 / Qwen3.5 / Qwen4Exp**: `<think>...</think>` reasoning blocks and `<tool_call>` XML blocks. For Qwen3.5 Hybrid, `enable_thinking` defaults to `false` for the exact 0.8B spec and `true` for larger specs unless overridden.
- **MistralLarge5 / NemoChonk (`builtin:mistral-tekken-v15`)**: Renders `[MODEL_SETTINGS]`, `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, `[TOOL_RESULTS]`, and `[THINK]`/`[/THINK]`. Exposes `reasoning_effort_levels = ["low", "high", "max"]` (default controlled by `AILA_MISTRAL_REASONING_EFFORT=low`).
- **Muse-Glimmer-1.5**: Keeps `<|start|>`, `<|message|>`, and `<|eom|>` visible in `Tokenizer::decode()` so `AssistantOutputParser` and `StructuredStreamParser` separate `to=self` (reasoning) from `to=user` (visible content) and parse `<atem:function_calls>` blocks. Exposes `reasoning_effort_levels = ["low", "medium", "high", "xhigh"]`.

Set `AILA_DEBUG_CHAT_TEMPLATE=1` to log the selected template source, or
`AILA_DEBUG_PROMPT_TEXT=1` to log both the source and rendered prompt text.

The structured stream parser emits content and reasoning deltas as soon as
marker boundaries are safe. Tool-call blocks are emitted as deltas once their
closing tags arrive. Raw token streaming remains available for callers that need
every token immediately.

## Request JSON

The chat JSON parser accepts either a raw messages array or an object with
`messages`. The object form also supports tools, tool choice, template kwargs,
and generation parameters:

```json
{
  "messages": [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "Search for cats"}
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "search",
        "description": "Search the web",
        "parameters": {
          "type": "object",
          "properties": {
            "query": {"type": "string"}
          },
          "required": ["query"]
        }
      }
    }
  ],
  "tool_choice": "auto",
  "tool_policy": "warn",
  "chat_template_kwargs": {
    "enable_thinking": false,
    "preserve_thinking": true,
    "auto_disable_thinking_with_tools": false,
    "max_tool_arg_chars": 0,
    "max_tool_response_chars": 0
  },
  "temperature": 0.7,
  "max_tokens": 128,
  "reasoning_budget": -1
}
```

`tool_choice` may be `"auto"`, `"none"`, `"required"`, or an OpenAI-style
named function object. Aila treats `tool_choice` as prompt guidance plus
warning-only validation: it still never executes tools, but structured results
warn when the assistant returns a tool call despite `"none"`, fails to return a
tool call for `"required"`, or calls a different function than requested.

`tool_policy` may be `"warn"` or `"strict"`. `"warn"` is the default and records
policy violations in `warnings`. `"strict"` still does not execute tools, but it
marks policy violations with `finish_reason: "tool_policy"` so callers can treat
them as hard failures.

Thinking budget aliases `reasoning_budget`, `thinking_budget`, and
`thinking_budget_tokens` are accepted in request JSON. `-1` disables budget
control; `0` passes `enable_thinking=false` to the template (actual effect
depends on the selected template); positive values cap generated tokens inside
`<think>` on autoregressive decoding paths (`DiffusionGemma` runs its separate
canvas denoising loop and returns before creating an autoregressive budget
controller, though metadata still echoes the requested budget value).

## Structured Output

Use `InferenceEngine::generate_chat_json` or the C API
`aila_generate_chat_json` / `aila_generate_chat_json_ex` when callers need
parsed reasoning or tool calls.
The legacy `generate_messages_json` and `aila_generate_messages` APIs still
return raw assistant text.

Assistant result JSON contains:

```json
{
  "role": "assistant",
  "content": "visible text",
  "reasoning_content": "text from <think>...</think>, [THINK]...[/THINK], or to=self",
  "tool_calls": [],
  "raw_text": "raw decoded assistant text",
  "finish_reason": "stop",
  "warnings": [],
  "metadata": {
    "template_name": "qwen35-fixed-v20",
    "model_family": "qwen3_5_hybrid",
    "reasoning_budget_tokens": -1,
    "reasoning_budget_forced_close": false,
    "reasoning_budget_truncated": false,
    "tool_policy": "warn",
    "tool_choice": "auto"
  }
}
```

Tool calls are parsed from Qwen-style XML blocks (`<tool_call>...</tool_call>`) as well as Muse-Glimmer `<atem:function_calls>` blocks:

```text
<tool_call>
<function=search>
<parameter=query>cats</parameter>
</function>
</tool_call>
```

Callers execute returned tool calls externally and append their results as
`tool` messages with `tool_call_id`.

`tests/chat_tool_workflow_smoke.ps1` exercises the caller-executed tool loop:
assistant tool call, external tool result, and final answer. It checks
structure rather than exact wording.

`finish_reason` is determined in precedence order: `"loop_guard"` (repetitive
decode stopped) > `"length"` (`max_new_tokens` exhausted) > `"tool_calls"`
(parsed tool calls present) > `"stop"` (EOS). Under `tool_policy: "strict"`, a
policy violation overrides `finish_reason` to `"tool_policy"` even if parsed
`tool_calls` remain present in the payload. Callers should therefore check
`finish_reason == "tool_calls"` (together with `warnings` and canonical
`tool_calls`) before executing tools, rather than triggering execution solely
because `tool_calls` is non-empty.

`metadata` reports the selected template name, model family, effective
reasoning budget, whether budget enforcement forced or attempted a `</think>`
close, and the effective `tool_policy` / `tool_choice`.

## CLI

`--messages-json <path>` keeps returning raw assistant text by default. Add
`--chat-output-json` to print the structured assistant result JSON:

```bash
Aila.exe --model <model-dir> --messages-json request.json --chat-output-json
```

Use `--chat-stream-jsonl` to print structured stream events as
newline-delimited JSON:

```bash
Aila.exe --model <model-dir> --messages-json request.json --chat-stream-jsonl
```

Structured stream event types are:

| Event type | Fields | Meaning |
|------------|--------|---------|
| `reasoning_delta` | `text` | Text from `<think>...</think>`, `[THINK]...[/THINK]`, or `to=self`. |
| `content_delta` | `text` | Visible assistant content. |
| `tool_call_delta` | `text`, `tool_call_id`, `tool_name`, `arguments_delta` | Completed tool-call block (`<tool_call>` or `<atem:function_calls>`) plus parsed call fields. |
| `warning` | `text` or `warnings` | Policy/parser warning event when emitted. |
| `final` | `finish_reason`, `warnings`, `tool_calls` | End-of-stream status, accumulated warnings, and canonical tool calls. |

For caller-executed tools, treat the `final` event as the handoff point. When
`finish_reason` is `"tool_calls"`, execute the returned `tool_calls`, append the
assistant call plus `tool` results to `messages`, and start a second request.
Aila does not execute tools internally and does not keep a stream open while
waiting for tool results.
