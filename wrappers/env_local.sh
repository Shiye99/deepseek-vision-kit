#!/usr/bin/env bash
# 让 agent-vision-toolkit 的 CLI 使用本地视觉服务器（无云端 API）
export VISION_BASE_URL="http://127.0.0.1:19101"
export VISION_API_KEY="local"
export VISION_MODEL="local-qwen3-vl-2b"
export LANG="zh"

AVT_ROOT="__USER_HOME__/.local/share/agent-vision-toolkit"
AVT_PY="$AVT_ROOT/qwen_venv/bin/python"

function glance() { "$AVT_PY" "$AVT_ROOT/bin/glance" "$@"; }
function ground() { "$AVT_PY" "$AVT_ROOT/bin/ground" "$@"; }
function detect() { "$AVT_PY" "$AVT_ROOT/bin/detect" "$@"; }
function trace() { "$AVT_PY" "$AVT_ROOT/bin/trace" "$@"; }
function crop() { "$AVT_PY" "$AVT_ROOT/bin/crop" "$@"; }
export -f glance ground detect trace crop
