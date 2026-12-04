#!/usr/bin/env python3
"""End-to-end smoke test through the real binary.

Handshake, tool list, health. No model files, no network.

    python3 scripts/smoke.py
"""

import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target", "release", "surgery-mcp")

EXPECTED_TOOLS = {
    "surgery_abliterate",
    "surgery_residuals",
    "surgery_eval",
    "surgery_inspect",
    "surgery_health",
    "surgery_gguf_inspect",
    "surgery_gguf_to_f16",
    "surgery_gguf_edit",
    "surgery_moe_build",
}


def send(proc, payload):
    proc.stdin.write((json.dumps(payload) + "\n").encode())
    proc.stdin.flush()


def read(proc):
    line = proc.stdout.readline()
    if not line:
        raise SystemExit("FAIL: server closed the stream")
    return json.loads(line)


def main():
    if not os.path.isfile(BIN):
        raise SystemExit(f"FAIL: {BIN} is missing; run `make release` first")

    env = {
        "SURGERY_ROOT": os.environ.get("SURGERY_ROOT", os.path.join(ROOT, "target", "smoke")),
        "SURGERY_LOG": "warn",
        "PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/bin:/bin"),
    }
    os.makedirs(env["SURGERY_ROOT"], exist_ok=True)

    proc = subprocess.Popen(
        [BIN],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )

    try:
        send(proc, {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "smoke", "version": "1.0"},
            },
        })
        init = read(proc)
        server = init.get("result", {}).get("serverInfo", {})
        print(f"  handshake: {server.get('name')} {server.get('version')}")

        send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})

        send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        listed = read(proc)
        names = {t["name"] for t in listed.get("result", {}).get("tools", [])}
        missing = EXPECTED_TOOLS - names
        if missing:
            raise SystemExit(f"FAIL: missing tools: {sorted(missing)}")
        print(f"  tools: {len(names)}")

        send(proc, {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "surgery_health", "arguments": {}},
        })
        called = read(proc)
        result = called.get("result", {})
        if result.get("isError"):
            raise SystemExit(f"FAIL: surgery_health errored: {result}")
        body = json.loads(result["content"][0]["text"])
        if not body.get("ok"):
            raise SystemExit(f"FAIL: surgery_health not ok: {body}")
        print(f"  health: root {body['root']}, writable {body['root_writable']}")
        for check in body["checks"]:
            if check["status"] == "FAIL":
                raise SystemExit(f"FAIL: {check['name']}: {check['detail']}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    print("PASS")


if __name__ == "__main__":
    main()
