#!/usr/bin/env python3
"""
Vision MCP Server — 本地多模态图片理解服务 (OpenCode edition).

协议: MCP (Model Context Protocol) stdio — JSON-RPC 2.0
引擎: 本地 Qwen3-VL-2B MLX 视觉模型（苹果 MLX 框架，完全离线）
用途: 让 DeepSeek 等纯文本 LLM 通过 describe_image 工具获得本地图片理解能力。

启动: <moondream_venv>/bin/python mcp_server.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# ── JSON-RPC 基础设施 ──────────────────────────────────────────────

def _send(message: dict[str, Any]) -> None:
    """发送 JSON-RPC 消息到 stdout（MCP 协议走 stdio）。"""
    line = json.dumps(message, ensure_ascii=False)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _log(message: str) -> None:
    """写日志到 stderr（stdout 被 MCP 占用）。"""
    print(f"[vision-mcp] {message}", file=sys.stderr, flush=True)


# ── 配置 ───────────────────────────────────────────────────────────

SERVER_INFO = {
    "name": "opencode-vision",
    "version": "1.3.0",
}

BASE_DIR = Path(__file__).resolve().parent
WORKER = BASE_DIR / "mlx_vlm_worker.py"
# Qwen3-VL MLX 运行环境（mlx-vlm）
PYTHON = BASE_DIR / "qwen_venv" / "bin" / "python"

DESCRIBE_TOOL = {
    "name": "describe_image",
    "description": (
        "【图片理解工具】当用户发送图片、截图、照片或要求描述图片内容时，必须优先调用。"
        "基于本地 Qwen3-VL-2B MLX 视觉模型（离线），可理解照片、人物、场景、图表、截图、"
        "表格、文档等图片。输出画面内容、人物外观、表情气质、穿搭背景、可见文字等"
        "结构化描述，供 DeepSeek 等纯文本 LLM 推理。"
        "调用时把图片文件的绝对路径传给 image_path。"
        "回答时须区分 observed/inferred/unknown；不能识别身份，"
        "年龄、表情、气质、审美判断属于低置信推断。"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": "图片文件的绝对路径",
            },
            "prompt": {
                "type": "string",
                "description": "可选：自定义分析问题（默认中文图片描述）",
            },
        },
        "required": ["image_path"],
    },
}


# ── 本地 Qwen3-VL MLX 调用 ─────────────────────────────────────────────

def _run_qwen_vl(image_path: str, prompt: str = "") -> tuple[str, bool]:
    if not PYTHON.exists():
        return (
            "❌ Qwen3-VL 运行环境不存在。\n"
            f"预期 Python: {PYTHON}\n"
            "请先安装 torch/transformers/pillow。",
            True,
        )

    cmd = [str(PYTHON), str(WORKER), image_path]
    if prompt:
        cmd.extend(["--prompt", prompt])

    try:
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return "❌ Qwen3-VL 调用超时（600s）。首次加载模型可能较慢，请稍后重试。", True
    except Exception as exc:
        return f"❌ Qwen3-VL 调用异常：{exc}", True

    if completed.returncode != 0:
        return (
            "❌ Qwen3-VL 调用失败：\n"
            f"{completed.stderr.strip() or completed.stdout.strip()}",
            True,
        )

    try:
        vlm = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return f"❌ Qwen3-VL 返回了非 JSON 输出：\n{completed.stdout}", True

    if not vlm.get("success"):
        return f"❌ Qwen3-VL 分析失败：{vlm.get('error', '未知错误')}", True

    text = (
        f"📄 本地视觉模型（Qwen3-VL-2B MLX）{vlm['elapsed_ms']}ms：\n\n"
        f"[模型]\n- {vlm['model']['id']} (device={vlm['model']['device']})\n\n"
        f"[描述结果]\n{vlm['answer']}\n\n"
        f"[边界]\n- " + "\n- ".join(vlm.get("limits", []))
    )
    return text, False


# ── MCP 消息处理 ───────────────────────────────────────────────────

def handle_initialize(msg_id: int | str, params: dict[str, Any]) -> None:
    _log(f"initialize (client: {params.get('clientInfo', {}).get('name', 'unknown')})")
    _send({
        "jsonrpc": "2.0",
        "id": msg_id,
        "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {},
            },
            "serverInfo": SERVER_INFO,
        },
    })


def handle_tools_list(msg_id: int | str) -> None:
    _send({
        "jsonrpc": "2.0",
        "id": msg_id,
        "result": {
            "tools": [DESCRIBE_TOOL],
        },
    })


def handle_tools_call(msg_id: int | str, params: dict[str, Any]) -> None:
    name = params.get("name", "")
    arguments = params.get("arguments", {})

    image_path = arguments.get("image_path", "")
    prompt = arguments.get("prompt", "")

    if name != "describe_image":
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"未知工具: {name}"},
        })
        return

    if not image_path:
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32602, "message": "缺少必填参数 image_path"},
        })
        return

    _log(f"describe_image: {image_path}")
    response_text, is_error = _run_qwen_vl(image_path, prompt)

    _send({
        "jsonrpc": "2.0",
        "id": msg_id,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": response_text,
                }
            ],
            "isError": is_error,
        },
    })


# ── 主循环 ─────────────────────────────────────────────────────────

METHOD_HANDLERS = {
    "initialize":    handle_initialize,
    "tools/list":    lambda msg_id, params=None: handle_tools_list(msg_id),
    "tools/call":    handle_tools_call,
}


def main() -> None:
    _log("启动 Local Vision MCP Server v1.3 (Qwen3-VL-2B MLX, 本地离线)")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            msg: dict[str, Any] = json.loads(line)
        except json.JSONDecodeError as exc:
            _log(f"JSON 解析错误: {exc}")
            continue

        msg_id = msg.get("id", 0)
        method = msg.get("method", "")
        params = msg.get("params", {})

        is_notification = "id" not in msg

        if method == "notifications/initialized":
            _log("客户端初始化完成")
            continue

        if method == "notifications/cancelled":
            _log(f"请求 {params.get('requestId', '?')} 被取消")
            continue

        handler = METHOD_HANDLERS.get(method)
        if handler is None:
            _log(f"未知方法: {method}")
            if not is_notification:
                _send({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"未知方法: {method}"},
                })
            continue

        try:
            if method == "tools/list":
                handler(msg_id)
            else:
                handler(msg_id, params)
        except Exception as exc:
            _log(f"处理 {method} 时异常: {exc}")
            if not is_notification:
                _send({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32603, "message": f"服务器内部错误: {exc}"},
                })


if __name__ == "__main__":
    main()
