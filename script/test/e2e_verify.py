#!/usr/bin/env python3
"""End-to-end verification battery for val-gateway-rs against a live upstream.

Runs against a gateway instance started with the release binary and a seeded
configuration created through the admin REST API. Only the Python standard
library is used. Credentials are read from the repository root .env file and
are never printed; client keys are masked in output.

Usage:
    python3 script/test/e2e_verify.py [--base http://127.0.0.1:8010]

Exits 0 when every check passes, 1 otherwise.
"""

import argparse
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

OPENAI_BASE = "https://integrate.api.nvidia.com/v1"
MODEL_CHAT = "nvidia/nemotron-3.5-lightning-30b-a3b"
MODEL_REASON = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
MODEL_FALLBACK = "nvidia/nemotron-3-ultra-550b-a55b"
MODEL_VISION = "nvidia/nemotron-3.5-super-vl-120b-a12b"
CONTEXT_1M = 1048576

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

results = []
collected_text = []


def load_env(path):
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
    return env


def mask(key):
    return key[:10] + "..." + key[-4:] if key and len(key) > 16 else "<key>"


def http(method, url, headers=None, payload=None, timeout=240):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    for name, value in (headers or {}).items():
        request.add_header(name, value)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers or {}), error.read()


def http_stream(method, url, headers, payload, timeout=240):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    for name, value in headers.items():
        request.add_header(name, value)
    return urllib.request.urlopen(request, timeout=timeout)


def sse_events(response):
    for raw in response:
        line = raw.decode("utf-8", "replace").strip()
        if line.startswith("data:"):
            data = line[5:].strip()
            if data and data != "[DONE]":
                try:
                    yield json.loads(data)
                except json.JSONDecodeError:
                    pass


def text_of_openai_response(body):
    message = body.get("choices", [{}])[0].get("message", {})
    return message.get("content") or ""


def text_of_anthropic_response(body):
    return "".join(
        block.get("text", "")
        for block in body.get("content", [])
        if block.get("type") == "text"
    )


def make_png(color=(255, 0, 0), size=8):
    row = b"\x00" + bytes(color) * size
    raw = row * size

    def chunk(tag, data):
        block = tag + data
        return struct.pack(">I", len(data)) + block + struct.pack(">I", zlib.crc32(block))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def check(name, passed, detail=""):
    results.append((name, bool(passed), detail))
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))


class Battery:
    def __init__(self, base, env):
        self.base = base.rstrip("/")
        self.admin = {"Authorization": "Bearer " + env["ADMIN_TOKEN"]}
        self.nvapi = env["NVAPI_KEY"]
        self.client_key = None
        self.rpm_key = None

    def admin_post(self, path, payload):
        return http("POST", self.base + path, self.admin, payload)

    def admin_get(self, path):
        return http("GET", self.base + path, self.admin)

    def seed(self):
        status, _, body = self.admin_post(
            "/admin/providers",
            {"name": "nvidia-e2e", "adapter_type": "openai_compat", "base_url": OPENAI_BASE},
        )
        provider_id = json.loads(body).get("id")
        check("seed provider", status == 200 and provider_id is not None, f"HTTP {status}")

        status, _, body = self.admin_post(
            f"/admin/providers/{provider_id}/keys", {"api_key": self.nvapi}
        )
        check("seed upstream key", status == 200, f"HTTP {status}")

        status, _, body = self.admin_post(
            f"/admin/providers/{provider_id}/keys", {"api_key": self.nvapi}
        )
        check("seed second upstream key (rotation pool)", status == 200, f"HTTP {status}")

        status, _, body = self.admin_get(f"/admin/providers/{provider_id}/keys")
        key_count = len(json.loads(body).get("keys", [])) if status == 200 else 0
        check("key pool has two keys", key_count == 2, f"keys: {key_count}")

        dead_status, _, dead_body = self.admin_post(
            "/admin/providers",
            {"name": "dead-e2e", "adapter_type": "openai_compat", "base_url": "http://127.0.0.1:9/v1"},
        )
        dead_provider_id = json.loads(dead_body).get("id")
        if dead_provider_id:
            self.admin_post(f"/admin/providers/{dead_provider_id}/keys", {"api_key": "sk-dead"})

        for route, ctx in (("e2e-chat", CONTEXT_1M), ("e2e-reason", CONTEXT_1M),
                           ("e2e-vision", CONTEXT_1M), ("e2e-failover", CONTEXT_1M)):
            status, _, body = self.admin_post(
                "/admin/routes", {"name": route, "context_length": ctx}
            )
            route_id = json.loads(body).get("id")
            check(f"seed route {route}", status == 200 and route_id is not None, f"HTTP {status}")
            targets = {
                "e2e-chat": [(provider_id, MODEL_CHAT, 1, False)],
                "e2e-reason": [(provider_id, MODEL_REASON, 1, False)],
                "e2e-vision": [(provider_id, MODEL_VISION, 1, True),
                               (provider_id, MODEL_FALLBACK, 2, False)],
                "e2e-failover": [(dead_provider_id, MODEL_CHAT, 1, False),
                                 (provider_id, MODEL_FALLBACK, 2, False)],
            }[route]
            for pid, model, priority, vision in targets:
                status, _, _ = self.admin_post(
                    f"/admin/routes/{route_id}/targets",
                    {"provider_id": pid, "upstream_model": model, "priority": priority,
                     "supports_vision": vision, "context_length": CONTEXT_1M},
                )
                ok = status == 200
                check(f"seed target {model} p{priority}" + (" (vision)" if vision else ""),
                      ok, f"HTTP {status}")

        status, _, body = self.admin_post("/admin/client-keys", {"name": "e2e-main"})
        self.client_key = json.loads(body).get("key")
        check("seed client key", status == 200 and self.client_key, f"HTTP {status}")
        print(f"    client key (masked): {mask(self.client_key)}")

        status, _, body = self.admin_post(
            "/admin/client-keys", {"name": "e2e-rpm", "rpm": 2}
        )
        self.rpm_key = json.loads(body).get("key")
        check("seed rpm-limited client key", status == 200 and self.rpm_key, f"HTTP {status}")

    def chat(self, key, model, payload_overrides=None, endpoint="/v1/chat/completions", messages=None):
        body = {
            "model": model,
            "messages": messages if messages is not None
            else [{"role": "user", "content": "Reply with exactly: ALIVE"}],
            "max_tokens": 1024,
            "stream": False,
        }
        body.update(payload_overrides or {})
        headers = {"Authorization": "Bearer " + key}
        status, _, raw = http("POST", self.base + endpoint, headers, body)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"_raw": raw.decode("utf-8", "replace")[:200]}
        return status, parsed

    def run(self):
        key = self.client_key

        status, _, _ = http("GET", self.base + "/healthz")
        check("healthz", status == 200, f"HTTP {status}")

        status, _, raw = http(
            "GET", self.base + "/v1/models", {"Authorization": "Bearer " + key}
        )
        models = json.loads(raw) if status == 200 else {}
        names = [m.get("id") for m in models.get("data", [])]
        check("list models via client key", status == 200 and "e2e-chat" in names,
              f"HTTP {status}, routes: {names}")

        status, body = self.chat(key, "e2e-chat")
        text = text_of_openai_response(body) if status == 200 else ""
        collected_text.append(text)
        check("openai non-stream chat", status == 200 and "ALIVE" in text,
              f"HTTP {status}, content: {text[:60]!r}")

        status, body = self.chat(key, "e2e-chat", endpoint="/v1/messages")
        text = text_of_anthropic_response(body) if status == 200 else ""
        collected_text.append(text)
        check("anthropic non-stream chat", status == 200 and "ALIVE" in text,
              f"HTTP {status}, content: {text[:60]!r}")

        status, body = self.chat(key, "e2e-chat", {
            "chat_template_kwargs": {"enable_thinking": True}, "top_p": 0.9,
        })
        ok = status == 200 and "ALIVE" in text_of_openai_response(body)
        check("extra fields passthrough (non-stream)", ok, f"HTTP {status}")

        try:
            response = http_stream(
                "POST", self.base + "/v1/chat/completions",
                {"Authorization": "Bearer " + key},
                {"model": "e2e-chat",
                 "messages": [{"role": "user", "content": "Reply with exactly: STREAM-OK"}],
                 "max_tokens": 512, "stream": True},
            )
            chunks = list(sse_events(response))
            text = "".join(
                c["choices"][0]["delta"].get("content") or ""
                for c in chunks if c.get("choices")
            )
            collected_text.append(text)
            check("openai SSE stream", "STREAM-OK" in text and len(chunks) > 1,
                  f"chunks={len(chunks)}, content: {text[:60]!r}")
        except Exception as error:
            check("openai SSE stream", False, f"{type(error).__name__}: {error}")

        try:
            response = http_stream(
                "POST", self.base + "/v1/messages",
                {"Authorization": "Bearer " + key},
                {"model": "e2e-chat", "max_tokens": 512, "stream": True,
                 "messages": [{"role": "user", "content": "Reply with exactly: AEVENT-OK"}]},
            )
            events = list(sse_events(response))
            types = [e.get("type") for e in events]
            text = "".join(
                e.get("delta", {}).get("text", "")
                for e in events if e.get("type") == "content_block_delta"
            )
            collected_text.append(text)
            ok = ("message_start" in types and "content_block_stop" in types
                  and "message_stop" in types and "AEVENT-OK" in text)
            check("anthropic SSE stream events", ok,
                  f"events={len(events)}, content: {text[:60]!r}")
        except Exception as error:
            check("anthropic SSE stream events", False, f"{type(error).__name__}: {error}")

        try:
            response = http_stream(
                "POST", self.base + "/v1/chat/completions",
                {"Authorization": "Bearer " + key},
                {"model": "e2e-reason", "max_tokens": 1024, "stream": True,
                 "chat_template_kwargs": {"enable_thinking": True},
                 "messages": [{"role": "user", "content": "What is 2+2? Answer briefly."}]},
            )
            events = list(sse_events(response))
            reasoning = "".join(
                c["choices"][0]["delta"].get("reasoning_content") or ""
                for c in events if c.get("choices")
            )
            text = "".join(
                c["choices"][0]["delta"].get("content") or ""
                for c in events if c.get("choices")
            )
            collected_text.append(reasoning + text)
            check("reasoning passthrough (reasoning_content in stream)",
                  bool(reasoning) and "4" in text,
                  f"reasoning={len(reasoning)} chars, content: {text[:60]!r}")
        except Exception as error:
            check("reasoning passthrough (reasoning_content in stream)", False,
                  f"{type(error).__name__}: {error}")

        status, body = self.chat(key, "e2e-chat", {
            "tools": [WEATHER_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "messages": [{"role": "user", "content": "What is the weather in Jakarta?"}],
        })
        calls = body.get("choices", [{}])[0].get("message", {}).get("tool_calls") if status == 200 else None
        ok = bool(calls) and calls[0].get("function", {}).get("name") == "get_weather"
        check("tool calling (openai tool_calls)", ok,
              f"HTTP {status}, calls: {json.dumps(calls)[:120] if calls else None}")

        status, body = self.chat(key, "e2e-chat", {
            "tools": [{"name": "get_weather", "description": "Get weather",
                       "input_schema": {"type": "object",
                                        "properties": {"city": {"type": "string"}}}}],
            "tool_choice": {"type": "tool", "name": "get_weather"},
        }, endpoint="/v1/messages")
        blocks = body.get("content", []) if status == 200 else []
        tool_use = [b for b in blocks if b.get("type") == "tool_use"]
        check("tool calling (anthropic tool_use)", bool(tool_use),
              f"HTTP {status}, blocks: {[b.get('type') for b in blocks]}")

        status, body = self.chat(key, "e2e-chat", {
            "max_tokens": 1024,
            "messages": [
                {"role": "user", "content": "What is the weather in Jakarta? Use the tool."},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "call_e2e_1", "name": "get_weather",
                     "input": {"city": "Jakarta"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_e2e_1",
                     "content": "28 celsius, sunny"}]},
            ],
        }, endpoint="/v1/messages")
        text = text_of_anthropic_response(body) if status == 200 else ""
        collected_text.append(text)
        check("anthropic tool_result roundtrip accepted",
              status == 200 and bool(text), f"HTTP {status}, content: {text[:60]!r}")

        png_b64 = base64.b64encode(make_png()).decode()
        image_content = [
            {"type": "text", "text": "What solid color is this image? One word."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
        ]
        status, text = 0, ""
        for attempt in range(3):
            status, body = self.chat(key, "e2e-vision",
                                     {"messages": [{"role": "user", "content": image_content}]})
            text = text_of_openai_response(body) if status == 200 else ""
            if status == 200:
                break
            time.sleep(2)
        collected_text.append(text)
        check("image input to vision target", status == 200 and bool(text),
              f"HTTP {status} (attempt {attempt + 1}), content: {text[:60]!r}")

        status, body = self.chat(key, "e2e-chat",
                                 {"messages": [{"role": "user", "content": image_content}]})
        detail = json.dumps(body)[:160] if status != 200 else ""
        check("image to non-vision target rejected", status == 400,
              f"HTTP {status}, {detail}")

        status, body = self.chat(key, "e2e-failover")
        text = text_of_openai_response(body) if status == 200 else ""
        collected_text.append(text)
        check("failover from dead target to priority 2", status == 200 and bool(text),
              f"HTTP {status}, content: {text[:60]!r}")

        for _ in range(3):
            status, headers, raw = http(
                "POST", self.base + "/v1/chat/completions",
                {"Authorization": "Bearer " + self.rpm_key},
                {"model": "e2e-chat",
                 "messages": [{"role": "user", "content": "Reply: OK"}],
                 "max_tokens": 8},
            )
            time.sleep(0.2)
        limited = status == 429
        headers_lc = {k.lower(): v for k, v in headers.items()}
        retry_after = headers_lc.get("retry-after")
        remaining = headers_lc.get("x-ratelimit-remaining-rpm")
        check("client key rpm limit returns 429", limited,
              f"HTTP {status}, Retry-After: {retry_after}, Remaining: {remaining}")
        check("429 carries x-ratelimit-remaining-rpm header",
              limited and remaining is not None, f"header: {remaining}")

        status, _, raw = self.admin_get("/admin/usage/summary?group_by=model")
        summary = json.loads(raw) if status == 200 else {}
        rows = summary.get("rows") or summary.get("summary") or []
        check("usage summary logged", status == 200 and len(rows) > 0,
              f"HTTP {status}, rows: {len(rows)}")

        status, _, raw = self.admin_get("/admin/usage/logs?limit=5")
        logs = json.loads(raw) if status == 200 else {}
        log_rows = logs.get("logs") or logs.get("rows") or []
        check("usage logs recorded", status == 200 and len(log_rows) > 0,
              f"HTTP {status}, rows: {len(log_rows)}")

        long_dash = ["\u2014", "\u2e3a", "\u2e3b"]
        contaminated = {ch: sum(t.count(ch) for t in collected_text) for ch in long_dash}
        check("em dash sanitization (U+2014/U+2E3A/U+2E3B absent)",
              sum(contaminated.values()) == 0, f"counts: {contaminated}")


def main():
    parser = argparse.ArgumentParser(description="val-gateway-rs E2E verification")
    parser.add_argument("--base", default=None, help="gateway base URL")
    args = parser.parse_args()

    env = load_env(REPO_ROOT / ".env")
    for required in ("ADMIN_TOKEN", "NVAPI_KEY"):
        if not env.get(required):
            print(f"missing {required} in .env", file=sys.stderr)
            return 1
    base = args.base or f"http://127.0.0.1:{env.get('GATEWAY_PORT', '8000')}"

    print(f"E2E battery against {base}")
    battery = Battery(base, env)
    battery.seed()
    print()
    battery.run()

    print()
    failed = [name for name, passed, _ in results if not passed]
    print(f"TOTAL: {len(results)} checks, {len(results) - len(failed)} passed, {len(failed)} failed")
    for name in failed:
        print(f"  FAILED: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
