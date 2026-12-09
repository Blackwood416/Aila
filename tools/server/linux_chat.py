"""Local, single-engine OpenAI chat endpoint backed by libAilaShared.so."""

import argparse
import codecs
import ctypes as C
import json
import os
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class Event(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("type", C.c_int)] + [
        (name, C.c_char_p) for name in (
            "text", "tool_call_id", "tool_name", "arguments_delta",
            "finish_reason", "warnings_json", "tool_calls_json",
        )
    ]


Callback = C.CFUNCTYPE(C.c_int, C.POINTER(Event), C.c_void_p)


def load_api(path):
    lib = C.CDLL(str(path.resolve()))
    ptr, text = C.c_void_p, C.c_char_p
    for name, result, args in (
        ("engine_create", ptr, []),
        ("engine_init", C.c_int, [ptr, text, C.c_int]),
        ("engine_destroy", None, [ptr]),
        ("generate_chat_json_ex", ptr, [ptr, text, ptr]),
        ("free_string", None, [ptr]),
        ("generate_chat_json_stream_ex", C.c_int, [ptr, text, ptr, Callback, ptr]),
        ("last_error_code", C.c_int, [ptr]),
        ("last_error_message", text, [ptr]),
    ):
        fn = getattr(lib, "aila_" + name)
        fn.restype, fn.argtypes = result, args
    return lib


def finish_reason(reason):
    return {"loop_guard": "length", "tool_policy": "content_filter"}.get(reason, reason)


def check_calls(calls, req):
    names = {tool["function"]["name"] for tool in req.get("tools", [])}
    choice = req.get("tool_choice", "auto")
    if choice == "none":
        names.clear()
    elif isinstance(choice, dict):
        names.intersection_update([choice.get("function", {}).get("name")])
    if not req.get("parallel_tool_calls", True) and len(calls) > 1:
        raise ValueError("Model returned more than one tool call")
    if any(call["function"]["name"] not in names for call in calls):
        raise ValueError("Model returned an unrequested tool call")


class ChatHandler(BaseHTTPRequestHandler):
    timeout = 30

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True

    def send_json(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message):
        kind = "invalid_request_error" if status < 500 else "server_error"
        self.send_json(status, {"error": {"message": message, "type": kind}})

    def do_GET(self):
        if self.path != "/v1/models":
            return self.error(404, "Unknown endpoint")
        self.send_json(200, {"object": "list", "data": [{
            "id": self.server.model, "object": "model", "created": 0, "owned_by": "local",
        }]})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error(404, "Unknown endpoint")
        if self.headers.get_content_type() != "application/json":
            return self.error(415, "Expected application/json")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8 << 20:
                return self.error(413, "Expected a request body of up to 8 MiB")
            req = json.loads(self.rfile.read(length))
            if not isinstance(req, dict) or not isinstance(req.get("messages"), list) or not req["messages"]:
                return self.error(400, "Expected a nonempty messages array")
            if req.get("model") != self.server.model:
                return self.error(404, "Unknown model")
            if not isinstance(req.get("stream", False), bool) or req.get("n", 1) != 1:
                return self.error(400, "Expected a boolean stream flag and one completion")
            for key in ("max_tokens", "max_completion_tokens", "max_new_tokens"):
                if key in req and (type(req[key]) is not int or not 0 < req[key] <= self.server.max_seq):
                    return self.error(400, f"{key} must be a positive integer within the context window")
            if req.get("stop") or req.get("response_format") not in (None, {"type": "text"}):
                return self.error(400, "Custom stop sequences and structured output are unsupported")
            if req.get("logprobs"):
                return self.error(400, "Log probabilities are unsupported")
            tools = req.get("tools", [])
            if not isinstance(tools, list) or any(
                not isinstance(t, dict) or t.get("type") != "function"
                or not isinstance(t.get("function"), dict)
                or not isinstance(t["function"].get("name"), str) for t in tools
            ):
                return self.error(400, "Expected an array of function tools")
        except (ValueError, RecursionError) as exc:
            return self.error(400, str(exc))

        wire = json.dumps(req).encode()
        meta = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()),
                "model": self.server.model}
        lib, engine = self.server.api, self.server.engine
        if req.get("stream"):
            return self.stream(wire, meta, req)
        ptr = lib.aila_generate_chat_json_ex(engine, wire, None)
        if not ptr:
            return self.native_error()
        try:
            result = json.loads(C.string_at(ptr).decode(errors="replace"))
            check_calls(result.get("tool_calls", []), req)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            return self.error(502, str(exc))
        finally:
            lib.aila_free_string(ptr)
        message = {"role": "assistant", "content": result["content"]}
        for name in ("reasoning_content", "tool_calls"):
            if result.get(name):
                message[name] = result[name]
        self.send_json(200, dict(meta, object="chat.completion", choices=[{
            "index": 0, "message": message, "finish_reason": finish_reason(result["finish_reason"]),
        }]))

    def native_error(self):
        lib, engine = self.server.api, self.server.engine
        msg = lib.aila_last_error_message(engine) or b"Generation failed"
        status = 400 if lib.aila_last_error_code(engine) in (1, 2, 3, 4, 5, 7) else 500
        self.error(status, msg.decode(errors="replace"))

    def stream(self, wire, meta, req):
        started = False
        callback_errors = []
        decoders = {key: codecs.getincrementaldecoder("utf-8")("replace")
                    for key in ("content", "reasoning_content")}

        def data(payload):
            self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")

        def chunk(delta, reason=None):
            data(dict(meta, object="chat.completion.chunk", choices=[
                {"index": 0, "delta": delta, "finish_reason": reason},
            ]))

        @Callback
        def receive(pointer, _):
            nonlocal started
            try:
                event = pointer.contents
                if not started:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    started = True
                    chunk({"role": "assistant"})
                if event.type in (0, 1) or (event.type == 2 and not event.tool_name):
                    key = "reasoning_content" if event.type == 0 else "content"
                    text = decoders[key].decode(event.text or b"")
                    if text:
                        chunk({key: text})
                elif event.type == 4:
                    for key, decoder in decoders.items():
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            chunk({key: tail})
                    calls = json.loads(event.tool_calls_json or b"[]")
                    check_calls(calls, req)
                    for i, call in enumerate(calls):
                        chunk({"tool_calls": [dict(call, index=i)]})
                    chunk({}, finish_reason(event.finish_reason.decode()))
            except Exception as exc:
                callback_errors.append(exc)
                return 1
            return 0

        rc = self.server.api.aila_generate_chat_json_stream_ex(
            self.server.engine, wire, None, receive, None)
        if callback_errors and isinstance(callback_errors[0], OSError):
            return  # Client disconnected.
        if not started:
            return self.native_error()
        if rc or callback_errors:
            data({"error": {"message": "Generation interrupted", "type": "server_error"}})
        self.wfile.write(b"data: [DONE]\n\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", default="aila-qwen4")
    parser.add_argument("--max-seq", type=int, default=131072)
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    lib = load_api(args.library)
    with HTTPServer(("127.0.0.1", args.port), ChatHandler) as server:
        engine = lib.aila_engine_create()
        if not engine:
            raise SystemExit("Could not create Aila engine")
        try:
            if lib.aila_engine_init(engine, os.fsencode(args.model), args.max_seq):
                raise SystemExit("Could not initialize Aila engine")
            server.api, server.engine, server.model = lib, engine, args.model_id
            server.max_seq = args.max_seq
            print(f"Serving {server.model} at http://127.0.0.1:{args.port}/v1", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            lib.aila_engine_destroy(engine)


if __name__ == "__main__":
    main()
