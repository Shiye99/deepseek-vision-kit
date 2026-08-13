#!/usr/bin/env bash
# ============================================================
# DeepSeek Vision Kit - 一键安装脚本
# 给纯文本模型（DeepSeek）装上本地眼睛，全程无云端 API
# 支持两种后端：
#   - Apple Silicon (M 系列): MLX + Qwen3-VL-2B-4bit (~1.7GB)
#   - 传统 PC (Linux/Windows/macOS x86, NVIDIA/CPU): GGUF + llama.cpp
# ============================================================
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOME_DIR="${HOME:-$HOME}"

VISION_MCP_DIR="$HOME_DIR/.config/opencode/vision-mcp"
SKILLS_DIR="$HOME_DIR/.agents/skills"
BIN_DIR="$HOME_DIR/.local/bin"
AVT_DIR="$HOME_DIR/.local/share/agent-vision-toolkit"
LAUNCH_DIR="$HOME_DIR/Library/LaunchAgents"
VISION_PORT="19101"

# ---------- 平台检测 ----------
detect_arch() {
  case "$(uname -s)" in
    Darwin)
      if [ "$(uname -m)" = "arm64" ]; then
        echo "mlx"
      else
        echo "gguf"
      fi
      ;;
    Linux|MINGW*|MSYS*|CYGWIN*)
      echo "gguf"
      ;;
    *)
      echo "gguf"
      ;;
  esac
}
BACKEND="$(detect_arch)"

echo "==> DeepSeek Vision Kit 安装程序"
echo "    目标环境: $HOME_DIR"
echo "    检测到后端: $BACKEND ($([ "$BACKEND" = "mlx" ] && echo "Apple Silicon / MLX" || echo "传统 PC / GGUF+llama.cpp"))"

# ---------- 0. 依赖检查 ----------
echo ""
echo "==> [0/7] 检查依赖..."
for cmd in python3 uv git curl; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "!! 缺少 $cmd，请先安装 (brew install $cmd 或 uv 官方脚本)"
    exit 1
  fi
done
echo "    依赖 OK"

# ---------- 1. 下载模型 ----------
echo ""
if [ "$BACKEND" = "mlx" ]; then
  echo "==> [1/7] 下载 MLX 视觉模型 Qwen3-VL-2B (4bit, ~1.7GB)..."
  MODEL_DIR="$VISION_MCP_DIR/qwen3vl_mlx"
  mkdir -p "$VISION_MCP_DIR"
  if [ ! -f "$MODEL_DIR/model.safetensors" ]; then
    export HF_XET_HIGH_PERFORMANCE=1
    python3 - "mlx-community/Qwen3-VL-2B-Instruct-4bit" "$MODEL_DIR" << 'PYEOF'
import os, sys
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])
print("模型下载完成:", sys.argv[2])
PYEOF
  else
    echo "    模型已存在，跳过"
  fi
else
  echo "==> [1/7] 下载 GGUF 视觉模型 Qwen3-VL-2B (Q4_K_M ~1.1GB + mmproj)..."
  MODEL_DIR="$VISION_MCP_DIR/qwen3vl_gguf"
  mkdir -p "$MODEL_DIR"
  GGUF_BASE="https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct-GGUF/resolve/main"
  for f in Qwen3-VL-2B-Instruct-Q4_K_M.gguf mmproj-F16.gguf; do
    if [ ! -f "$MODEL_DIR/$f" ]; then
      echo "    下载 $f ..."
      curl -sL --retry 5 -C - -o "$MODEL_DIR/$f" "$GGUF_BASE/$f"
    fi
  done
  echo "    GGUF 模型就绪"
fi

# ---------- 2. 创建 venv 并装依赖 ----------
echo ""
echo "==> [2/7] 创建 Python 环境并安装依赖..."
if [ ! -x "$VISION_MCP_DIR/qwen_venv/bin/python" ]; then
  uv venv "$VISION_MCP_DIR/qwen_venv" --python 3.12
fi
if [ "$BACKEND" = "mlx" ]; then
  uv pip install --python "$VISION_MCP_DIR/qwen_venv/bin/python" \
    mlx-vlm pillow numpy huggingface_hub vtracer
else
  # GGUF 平台：llama-cpp-python 支持 CUDA/CPU
  uv pip install --python "$VISION_MCP_DIR/qwen_venv/bin/python" \
    llama-cpp-python pillow numpy huggingface_hub vtracer
fi
echo "    环境 OK"

# ---------- 3. 复制核心文件 ----------
echo ""
echo "==> [3/7] 部署核心文件..."
mkdir -p "$VISION_MCP_DIR" "$AVT_DIR" "$SKILLS_DIR" "$BIN_DIR"

# 3a. vision-mcp 核心
for f in mlx_vlm_worker.py mcp_server.py vision_server.py qwen3vl_worker_gguf.py; do
  if [ -f "$KIT_DIR/vision-mcp/$f" ]; then
    cp "$KIT_DIR/vision-mcp/$f" "$VISION_MCP_DIR/"
    sed -i '' "s|__USER_HOME__|$HOME_DIR|g" "$VISION_MCP_DIR/$f" 2>/dev/null || \
      sed -i "s|__USER_HOME__|$HOME_DIR|g" "$VISION_MCP_DIR/$f"
  fi
done
# 根据后端决定默认 worker 名（vision_server/mcp_server 都引用 mlx_vlm_worker.py）
if [ "$BACKEND" = "gguf" ]; then
  # GGUF 平台：用 GGUF worker 作为默认 worker
  mv "$VISION_MCP_DIR/qwen3vl_worker_gguf.py" "$VISION_MCP_DIR/mlx_vlm_worker.py"
fi

# 3b. agent-vision-toolkit 仓库（第三方，CLI 工具来源）
if [ ! -d "$AVT_DIR/bin" ]; then
  git clone --depth 1 https://github.com/Anionex/agent-vision-toolkit.git "$AVT_DIR"
fi
# 链接 venv 和 worker 到 AVT 目录
ln -sfn "$VISION_MCP_DIR/qwen_venv" "$AVT_DIR/qwen_venv"
ln -sfn "$VISION_MCP_DIR/mlx_vlm_worker.py" "$AVT_DIR/mlx_vlm_worker.py"
cp "$KIT_DIR/vision-mcp/vision_server.py" "$AVT_DIR/vision_server.py"
sed -i '' "s|__USER_HOME__|$HOME_DIR|g" "$AVT_DIR/vision_server.py" 2>/dev/null || \
  sed -i "s|__USER_HOME__|$HOME_DIR|g" "$AVT_DIR/vision_server.py"

# 3c. skill
cp -R "$KIT_DIR/skills/vision-tools" "$SKILLS_DIR/vision-tools"

# 3d. CLI wrappers
for t in glance ground detect trace crop; do
  cp "$KIT_DIR/wrappers/$t" "$BIN_DIR/$t"
  chmod +x "$BIN_DIR/$t"
  sed -i '' "s|__USER_HOME__|$HOME_DIR|g" "$BIN_DIR/$t" 2>/dev/null || \
    sed -i "s|__USER_HOME__|$HOME_DIR|g" "$BIN_DIR/$t"
done
echo "    文件部署 OK"

# ---------- 4. 安装第三方 qwen-mm-plugins-core skill ----------
echo ""
echo "==> [4/7] 安装 qwen-mm-plugins-core (读 PDF/视频/Office 文件)..."
if [ ! -d "$SKILLS_DIR/qwen-mm-plugins-core" ]; then
  git clone --depth 1 --branch qwen-mm-plugins-core-v1.0.1 \
    https://github.com/QwenLM/Qwen-MM-Plugins.git /tmp/qwen-mm-plugins-$$ 2>/dev/null || true
  cp -R /tmp/qwen-mm-plugins-$$/src/capabilities/core/skill "$SKILLS_DIR/qwen-mm-plugins-core" 2>/dev/null || \
    echo "  (qwen-mm-plugins 下载失败，可手动安装，不影响核心功能)"
  rm -rf /tmp/qwen-mm-plugins-$$
fi

# ---------- 5. 配置 opencode.jsonc ----------
echo ""
echo "==> [5/7] 配置 OpenCode MCP..."
OPCODE_CONFIG="$HOME_DIR/.config/opencode/opencode.jsonc"
mkdir -p "$(dirname "$OPCODE_CONFIG")"
if [ -f "$OPCODE_CONFIG" ]; then
  cp "$OPCODE_CONFIG" "$OPCODE_CONFIG.bak.$(date +%Y%m%d%H%M%S)"
  echo "    已备份现有配置: $OPCODE_CONFIG"
fi
python3 - "$OPCODE_CONFIG" "$HOME_DIR" "$BACKEND" << 'PYEOF'
import json, sys, os
path, home, backend = sys.argv[1], sys.argv[2], sys.argv[3]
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

# ---------- 6. 配置服务自启 ----------
echo ""
echo "==> [6/7] 配置视觉服务器自启..."
if [ "$(uname -s)" = "Darwin" ]; then
  # macOS: LaunchAgent
  mkdir -p "$LAUNCH_DIR"
  cp "$KIT_DIR/launchagent/com.local.vision-server.plist" "$LAUNCH_DIR/"
  sed -i '' "s|__USER_HOME__|$HOME_DIR|g" "$LAUNCH_DIR/com.local.vision-server.plist" 2>/dev/null || \
    sed -i "s|__USER_HOME__|$HOME_DIR|g" "$LAUNCH_DIR/com.local.vision-server.plist"
  launchctl unload "$LAUNCH_DIR/com.local.vision-server.plist" 2>/dev/null || true
  launchctl load "$LAUNCH_DIR/com.local.vision-server.plist"
else
  # Linux/Windows: systemd 或后台进程
  if command -v systemctl >/dev/null 2>&1; then
    cat > /tmp/vision-server.service << SERVEOF
[Unit]
Description=DeepSeek Vision Server
After=network.target
[Service]
ExecStart=$VISION_MCP_DIR/qwen_venv/bin/python $AVT_DIR/vision_server.py --port $VISION_PORT
Restart=always
[Install]
WantedBy=multi-user.target
SERVEOF
    sudo cp /tmp/vision-server.service /etc/systemd/system/vision-server.service 2>/dev/null && \
      sudo systemctl enable --now vision-server 2>/dev/null && echo "    systemd 服务已启动" || \
      echo "    (systemd 需要 sudo，请手动配置)"
  else
    nohup "$VISION_MCP_DIR/qwen_venv/bin/python" "$AVT_DIR/vision_server.py" --port "$VISION_PORT" \
      >> /tmp/vision_server.log 2>&1 &
    echo "    视觉服务器后台启动 PID=$!"
  fi
fi
sleep 2
echo "    视觉服务器: http://127.0.0.1:$VISION_PORT"
curl -s "http://127.0.0.1:$VISION_PORT/" || echo "    (服务器启动中，稍后可再验证)"

# ---------- 7. 自检 ----------
echo ""
echo "==> [7/7] 视觉能力自检..."
if command -v curl >/dev/null 2>&1; then
  cat > /tmp/vision_selftest.py << 'PYEOF'
import base64, json, sys, urllib.request
try:
    from PIL import Image
    import io
    img = Image.new("RGB", (64, 64), (120, 30, 200))
    buf = io.BytesIO(); img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
except Exception:
    b64 = ""
if not b64:
    print("跳过自检（无 PIL）"); sys.exit(0)
payload = {"model": "local", "messages": [{"role": "user", "content": [
    {"type": "text", "text": "这张图主色是什么？一句话。"},
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}
try:
    req = urllib.request.Request("http://127.0.0.1:19101/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req, timeout=120).read())
    print("自检通过:", resp["choices"][0]["message"]["content"][:80])
except Exception as e:
    print("自检失败:", e)
PYEOF
  "$VISION_MCP_DIR/qwen_venv/bin/python" /tmp/vision_selftest.py 2>/dev/null || true
fi

echo ""
echo "============================================"
echo "安装完成！"
echo "  后端: $BACKEND"
echo "  视觉 MCP: ~/.config/opencode/vision-mcp"
echo "  CLI 工具: glance / ground / detect / trace / crop"
echo "  Skill: vision-tools, qwen-mm-plugins-core"
echo ""
echo "下一步：重启 OpenCode，然后直接发图片问它即可。"
echo "============================================"
