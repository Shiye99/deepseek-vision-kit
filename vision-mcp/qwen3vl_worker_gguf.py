#!/usr/bin/env python3
"""Qwen3-VL GGUF worker for multimodal image understanding.

Runs unsloth/Qwen3-VL-2B-Instruct-GGUF (Q4_K_M + mmproj) via llama-cpp-python.
Works on ANY platform (Windows/Linux/macOS x86, NVIDIA GPU or CPU).

Output: JSON on stdout with {success, model, prompt, answer, elapsed_ms, limits}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL_DIR = Path(os.environ.get(
    "QWEN_VL_MODEL_DIR",
    "__USER_HOME__/.config/opencode/vision-mcp/qwen3vl_gguf",
))
MODEL_FILE = os.environ.get("QWEN_VL_MODEL_FILE", "Qwen3-VL-2B-Instruct-Q4_K_M.gguf")
MMPROJ_FILE = os.environ.get("QWEN_VL_MMPROJ_FILE", "mmproj-F16.gguf")
N_CTX = int(os.environ.get("QWEN_VL_N_CTX", "4096"))
N_GPU_LAYERS = int(os.environ.get("QWEN_VL_N_GPU_LAYERS", "-1"))  # -1 = 全部放 GPU

_CACHE: dict[str, Any] = {}


def _load_model() -> Any:
    if "llm" in _CACHE:
        return _CACHE["llm"]

    from llama_cpp import Llama

    model_path = str(DEFAULT_MODEL_DIR / MODEL_FILE)
    mmproj_path = str(DEFAULT_MODEL_DIR / MMPROJ_FILE)
    if not Path(model_path).exists():
        raise RuntimeError(f"GGUF 模型不存在: {model_path}\n请先运行 install.sh 下载模型")
    if not Path(mmproj_path).exists():
        raise RuntimeError(f"视觉投影不存在: {mmproj_path}\n请先运行 install.sh 下载 mmproj")

    llm = Llama(
        model_path=model_path,
        mmproj=mmproj_path,
        n_ctx=N_CTX,
        n_gpu_layers=N_GPU_LAYERS,
        verbose=False,
    )
    _CACHE["llm"] = llm
    return llm


def analyze(image_path: str, prompt: str | None = None, max_new_tokens: int = 512) -> dict[str, Any]:
    path = Path(image_path)
    if not path.exists():
        return {"success": False, "error": f"文件不存在: {image_path}"}

    t_start = time.perf_counter()
    llm = _load_model()

    question = prompt or (
        "请用中文详细描述这张图片。包括：1) 整体场景/内容；2) 如果是人物，描述可见外观、"
        "表情、气质、穿搭、背景；3) 图中所有可见文字（OCR，原文照抄）；4) 风格（照片/漫画/图表/截图等）；"
        "5) 无法可靠判断的部分。不要识别具体身份；年龄、表情、气质、审美判断标注为主观推断。"
    )

    try:
        out = llm.create_chat_completion(
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": str(path)}},
                    {"type": "text", "text": question},
                ],
            }],
            max_tokens=max_new_tokens,
            temperature=0.1,
            repeat_penalty=1.15,
        )
        answer = out["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        return {"success": False, "error": f"GGUF 生成失败: {exc}"}

    elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)

    return {
        "success": True,
        "model": {
            "id": str(DEFAULT_MODEL_DIR),
            "device": "gguf/llama.cpp",
            "framework": "llama-cpp-python",
        },
        "prompt": question,
        "answer": _dedup(answer),
        "elapsed_ms": elapsed_ms,
        "limits": [
            "不能识别具体身份。",
            "年龄、表情、气质、审美判断属于主观或低置信视觉推断。",
        ],
    }


def _dedup(text: str) -> str:
    """去掉模型生成中出现的整段重复（保留首次出现的部分）。"""
    if len(text) < 100:
        return text
    half = len(text) // 2
    if text[:half].strip() in text[half:]:
        return text[:half].strip()
    import re
    sentences = re.split(r'(?<=[。！？!?；;])', text)
    seen = set()
    out = []
    for s in sentences:
        key = s.strip()[:50]
        if key and key not in seen:
            seen.add(key)
            out.append(s)
    result = "".join(out)
    return result if len(result) < len(text) * 0.9 else text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    try:
        result = analyze(args.image_path, args.prompt, args.max_new_tokens)
    except Exception as exc:
        result = {"success": False, "error": str(exc)}

    json.dump(result, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
