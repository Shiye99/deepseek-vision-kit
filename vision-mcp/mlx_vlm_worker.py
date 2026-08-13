#!/usr/bin/env python3
"""Qwen3-VL MLX worker for multimodal image understanding (OpenCode edition).

Runs mlx-community/Qwen3-VL-2B-Instruct-4bit via mlx-vlm on Apple Silicon.

Note: mlx-vlm's `generate()` helper does not insert image tokens for Qwen3-VL
from a plain string prompt. We must apply the chat template with num_images=1
first, then stream generation with the pre-templated prompt.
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
    "__USER_HOME__/.config/opencode/vision-mcp/qwen3vl_mlx",
))
MODEL_ID = os.environ.get("QWEN_VL_MODEL_ID", str(DEFAULT_MODEL_DIR))

# 进程内缓存，避免重复加载
_CACHE: dict[str, Any] = {}


def _load_model() -> tuple[Any, Any]:
    if "model" in _CACHE:
        return _CACHE["model"], _CACHE["processor"]

    from mlx_vlm import load

    model, processor = load(str(MODEL_ID))
    _CACHE["model"] = model
    _CACHE["processor"] = processor
    return model, processor


def _dedup(text: str) -> str:
    """去掉模型生成中出现的整段重复（保留首次出现的部分）。"""
    if len(text) < 100:
        return text
    half = len(text) // 2
    if text[:half].strip() in text[half:]:
        return text[:half].strip()
    # 若包含 JSON 数组，做对象级去重（相同 box+label 只保留第一个）
    import re
    json_objs = re.findall(r'\{[^{}]*"box_2d"[^{}]*\}', text, re.DOTALL)
    if len(json_objs) >= 3:
        seen = set()
        kept = []
        for obj in json_objs:
            key = re.sub(r'\s+', '', obj)
            if key not in seen:
                seen.add(key)
                kept.append(obj)
        if len(kept) < len(json_objs):
            # 在原文本中替换为去重后的对象序列
            new_objs = ",\n    ".join(kept)
            cleaned = re.sub(r'\[[\s\S]*\]', f'[\n    {new_objs}\n]', text, count=1)
            return cleaned
    # 基于句子的去重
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


def analyze(image_path: str, prompt: str | None = None, max_new_tokens: int = 512) -> dict[str, Any]:
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.generate.dispatch import stream_generate

    path = Path(image_path)
    if not path.exists():
        return {"success": False, "error": f"文件不存在: {image_path}"}

    t_start = time.perf_counter()
    model, processor = _load_model()

    question = prompt or (
        "请用中文详细描述这张图片。包括：1) 整体场景/内容；2) 如果是人物，描述可见外观、"
        "表情、气质、穿搭、背景；3) 图中所有可见文字（OCR，原文照抄）；4) 风格（照片/漫画/图表/截图等）；"
        "5) 无法可靠判断的部分。不要识别具体身份；年龄、表情、气质、审美判断标注为主观推断。"
    )

    try:
        # mlx-vlm 的 generate() 对 Qwen3-VL 不会自动插入 image token，
        # 必须手动 apply_chat_template(num_images=1) 再 stream_generate
        full_prompt = apply_chat_template(
            processor,
            model.config,
            question,
            add_generation_prompt=True,
            num_images=1,
        )
        text = ""
        for resp in stream_generate(
            model,
            processor,
            full_prompt,
            image=str(path),
            max_tokens=max_new_tokens,
            repetition_penalty=1.15,
            verbose=False,
        ):
            text += resp.text
    except Exception as exc:
        return {"success": False, "error": f"MLX 生成失败: {exc}"}

    elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)

    return {
        "success": True,
        "model": {
            "id": str(MODEL_ID),
            "device": "mlx-gpu",
            "framework": "mlx-vlm",
        },
        "prompt": question,
        "answer": _dedup(text).strip(),
        "elapsed_ms": elapsed_ms,
        "limits": [
            "不能识别具体身份。",
            "年龄、表情、气质、审美判断属于主观或低置信视觉推断。",
        ],
    }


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
