#!/usr/bin/env python3
"""
Local Vision Server — OpenAI-compatible /chat/completions backed by local Qwen3-VL MLX.

Enables the agent-vision-toolkit CLIs (glance/ground/detect/trace) to work WITHOUT
any cloud API: point VISION_BASE_URL at this server and it serves vision requests
using the local mlx-vlm model.

Protocol: POST /chat/completions
  { "messages": [{ "content": [ {type:text}, {type:image_url, image_url:{url: data:...}} ] }], ... }
Returns standard OpenAI chat completion JSON.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse

# 后端 worker 与 python 可通过环境变量覆盖（GGUF 平台由 install.sh 指定）
WORKER = Path(os.environ.get("VISION_WORKER", str(Path(__file__).resolve().parent / "mlx_vlm_worker.py")))
PYTHON = Path(os.environ.get("VISION_PYTHON", str(Path(__file__).resolve().parent / "qwen_venv" / "bin" / "python")))


def _decode_image_url(url: str) -> bytes:
    """Extract raw image bytes from a data: URL (or reject non-data URLs)."""
    if url.startswith("data:"):
        header, _, b64 = url.partition(",")
        if ";base64" in header:
            return base64.b64decode(b64)
        raise ValueError("Only base64 data URLs are supported")
    raise ValueError("Only data: URLs are supported (local mode has no network fetch)")


def _call_mlx(image_path: str, prompt: str) -> str:
    """Run the local MLX worker and return its text answer."""
    if not PYTHON.exists():
        raise RuntimeError(f"MLX venv python not found: {PYTHON}")
    cmd = [str(PYTHON), str(WORKER), image_path, "--prompt", prompt, "--max-new-tokens", "1024"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"MLX worker failed: {proc.stderr.strip()[:400]}")
    result = json.loads(proc.stdout)
    if not result.get("success"):
        raise RuntimeError(f"MLX worker error: {result.get('error')}")
    return result["answer"]


def _extract_prompt(messages: list) -> str:
    """Join all text parts from the messages."""
    parts = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
    return "\n".join(p for p in parts if p).strip() or "Please describe this image in detail."


def _extract_image_urls(messages: list) -> list[str]:
    urls = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "image_url":
                    url = item.get("image_url", {})
                    if isinstance(url, dict):
                        urls.append(url.get("url", ""))
                    else:
                        urls.append(str(url))
    return urls


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[vision-server] {self.client_address[0]} {fmt % args}", file=sys.stderr, flush=True)

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/chat/completions":
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Bad JSON: {exc}"}})
            return

        messages = payload.get("messages", [])
        try:
            image_urls = _extract_image_urls(messages)
            if not image_urls:
                raise ValueError("No image_url found in messages")
            prompt = _extract_prompt(messages)
            raw = _decode_image_url(image_urls[0])
        except Exception as exc:
            self._send_json(400, {"error": {"message": str(exc)}})
            return

        # Write image to a temp file and run local MLX
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(raw)
            tmp_path = f.name
        try:
            answer = _call_mlx(tmp_path, prompt)
        except Exception as exc:
            self._send_json(500, {"error": {"message": str(exc)}})
            return
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        result = {
            "id": f"chatcmpl-local-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "local-qwen3-vl-2b",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
        self._send_json(200, result)

    def do_GET(self):
        self._send_json(200, {"ok": True, "service": "agent-vision-toolkit local vision server"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=19101)
    args = parser.parse_args()
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[vision-server] local Qwen3-VL MLX server on http://127.0.0.1:{args.port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
