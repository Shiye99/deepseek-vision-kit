#!/usr/bin/env bash
# ============================================================
# DeepSeek Vision Kit - 一键安装脚本
# 给纯文本模型（DeepSeek）装上本地眼睛，全程无云端 API
# ============================================================
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOME_DIR="${HOME:-$HOME}"

VISION_MCP_DIR="$HOME_DIR/.config/opencode/vision-mcp"
SKILLS_DIR="$HOME_DIR/.agents/skills"
BIN_DIR="$HOME_DIR/.local/bin"
AVT_DIR="$HOME_DIR/.local/share/agent-vision-toolkit"
LAUNCH_DIR="$HOME_DIR/Library/LaunchAgents"

MODEL_REPO="mlx-community/Qwen3-VL-2B-Instruct-4bit"
VISION_PORT="19101"

echo "==> DeepSeek Vision Kit 安装程序"
echo "    目标环境: $HOME_DIR"
echo "    模型: $MODEL_REPO (本地 MLX, ~1.7GB)"

# ---------- 0. 依赖检查 ----------
echo ""
echo "==> [0/6] 检查依赖..."
for cmd in python3 uv git curl; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "!! 缺少 $cmd，请先安装 (brew install $cmd 或 uv 官方脚本)"
    exit 1
  fi
done
echo "    依赖 OK"

# ---------- 1. 下载模型 ----------
echo ""
echo "==> [1/6] 下载本地视觉模型 Qwen3-VL-2B (4bit, ~1.7GB)..."
mkdir -p "$VISION_MCP_DIR"
if [ ! -f "$VISION_MCP_DIR/qwen3vl_mlx/model.safetensors" ]; then
  export HF_XET_HIGH_PERFORMANCE=1
  python3 - "$MODEL_REPO" "$VISION_MCP_DIR/qwen3vl_mlx" << 'PYEOF'
import os, sys
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
from huggingface_hub import snapshot_download
repo, target = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo, local_dir=target)
print("模型下载完成:", target)
PYEOF
else
  echo "    模型已存在，跳过"
fi

# ---------- 2. 创建 venv 并装依赖 ----------
echo ""
echo "==> [2/6] 创建 Python 环境并安装依赖..."
if [ ! -x "$VISION_MCP_DIR/qwen_venv/bin/python" ]; then
  uv venv "$VISION_MCP_DIR/qwen_venv" --python 3.12
fi
uv pip install --python "$VISION_MCP_DIR/qwen_venv/bin/python" \
  mlx-vlm pillow numpy huggingface_hub vtracer
echo "    环境 OK"

# ---------- 3. 复制核心文件 ----------
echo ""
echo "==> [3/6] 部署核心文件..."
mkdir -p "$VISION_MCP_DIR" "$AVT_DIR" "$SKILLS_DIR" "$BIN_DIR"

# 3a. vision-mcp 核心
for f in mlx_vlm_worker.py mcp_server.py vision_server.py; do
  cp "$KIT_DIR/vision-mcp/$f" "$VISION_MCP_DIR/"
  sed -i '' "s|__USER_HOME__|$HOME_DIR|g" "$VISION_MCP_DIR/$f"
done

# 3b. agent-vision-toolkit 仓库（第三方，CLI 工具来源）
if [ ! -d "$AVT_DIR/bin" ]; then
  git clone --depth 1 https://github.com/Anionex/agent-vision-toolkit.git "$AVT_DIR"
fi
# 链接 venv 和 worker 到 AVT 目录
ln -sfn "$VISION_MCP_DIR/qwen_venv" "$AVT_DIR/qwen_venv"
ln -sfn "$VISION_MCP_DIR/mlx_vlm_worker.py" "$AVT_DIR/mlx_vlm_worker.py"
cp "$KIT_DIR/vision-mcp/vision_server.py" "$AVT_DIR/vision_server.py"
sed -i '' "s|__USER_HOME__|$HOME_DIR|g" "$AVT_DIR/vision_server.py"

# 3c. skill
cp -R "$KIT_DIR/skills/vision-tools" "$SKILLS_DIR/vision-tools"

# 3d. CLI wrappers
for t in glance ground detect trace crop; do
  cp "$KIT_DIR/wrappers/$t" "$BIN_DIR/$t"
  chmod +x "$BIN_DIR/$t"
  sed -i '' "s|__USER_HOME__|$HOME_DIR|g" "$BIN_DIR/$t"
done
echo "    文件部署 OK"

# ---------- 4. 安装第三方 qwen-mm-plugins-core skill ----------
echo ""
echo "==> [4/6] 安装 qwen-mm-plugins-core (读 PDF/视频/Office 文件)..."
if [ ! -d "$SKILLS_DIR/qwen-mm-plugins-core" ]; then
  git clone --depth 1 --branch qwen-mm-plugins-core-v1.0.1 \
    https://github.com/QwenLM/Qwen-MM-Plugins.git /tmp/qwen-mm-plugins-$$ 2>/dev/null || true
  cp -R /tmp/qwen-mm-plugins-$$/src/capabilities/core/skill "$SKILLS_DIR/qwen-mm-plugins-core" 2>/dev/null || \
    echo "  (qwen-mm-plugins 下载失败，可手动安装，不影响核心功能)"
  rm -rf /tmp/qwen-mm-plugins-$$
fi

# ---------- 5. 配置 opencode.jsonc ----------
echo ""
echo "==> [5/6] 配置 OpenCode MCP..."
OPCODE_CONFIG="$HOME_DIR/.config/opencode/opencode.jsonc"
mkdir -p "$(dirname "$OPCODE_CONFIG")"
if [ -f "$OPCODE_CONFIG" ]; then
  # 备份并在现有配置中注入 vision MCP
  cp "$OPCODE_CONFIG" "$OPCODE_CONFIG.bak.$(date +%Y%m%d%H%M%S)"
  echo "    已备份现有配置: $OPCODE_CONFIG"
fi
python3 - "$OPCODE_CONFIG" "$HOME_DIR" << 'PYEOF'
import json, sys, os
path, home = sys.argv[1], sys.argv[2]
data = {}
if os.path.exists(path):
    try:
        data = json.load(open(path))
    except Exception:
        data = {}
mcp = data.setdefault("mcp", {})
mcp.setdefault("vision", {
    "type": "local",
    "command": [
        f"{home}/.config/opencode/vision-mcp/qwen_venv/bin/python",
        f"{home}/.config/opencode/vision-mcp/mcp_server.py",
    ],
    "enabled": True,
    "timeout": 300000,
})
mcp.setdefault("qwen-mm-plugins-core", {
    "type": "local",
    "command": [
        "uvx", "--from",
        "qwen-mm-plugins[core] @ git+https://github.com/QwenLM/Qwen-MM-Plugins.git@qwen-mm-plugins-core-v1.0.1",
        "qwen-mm-plugins-core",
    ],
    "enabled": True,
    "timeout": 30000,
})
json.dump(data, open(path, "w"), indent=2, ensure_ascii=False)
print("    MCP 配置写入:", path)
PYEOF

# ---------- 6. 配置 LaunchAgent 开机自启 ----------
echo ""
echo "==> [6/6] 配置视觉服务器开机自启..."
mkdir -p "$LAUNCH_DIR"
cp "$KIT_DIR/launchagent/com.local.vision-server.plist" "$LAUNCH_DIR/"
sed -i '' "s|__USER_HOME__|$HOME_DIR|g" "$LAUNCH_DIR/com.local.vision-server.plist"
launchctl unload "$LAUNCH_DIR/com.local.vision-server.plist" 2>/dev/null || true
launchctl load "$LAUNCH_DIR/com.local.vision-server.plist"
sleep 2
echo "    视觉服务器启动: http://127.0.0.1:$VISION_PORT"
curl -s "http://127.0.0.1:$VISION_PORT/" || echo "    (服务器启动中，稍后可再验证)"

echo ""
echo "============================================"
echo "安装完成！"
echo "  - 视觉 MCP: ~/.config/opencode/vision-mcp"
echo "  - CLI 工具: glance / ground / detect / trace / crop"
echo "  - Skill: vision-tools, qwen-mm-plugins-core"
echo ""
echo "下一步：重启 OpenCode，然后直接发图片问它即可。"
echo "============================================"
