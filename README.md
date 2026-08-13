# DeepSeek Vision Kit

给纯文本模型（如 DeepSeek）装上**本地眼睛**的完整方案。全程离线，无云端 API。

**所想即所见**：图片问答、长图 OCR、单目标定位、元素盘点、图形转 SVG、读任意文件（PDF/视频/Office/3D）。

## 双平台支持

安装脚本自动检测你的设备并选择对应后端，**安装逻辑完全一致，一条命令搞定**：

| 平台 | 后端 | 视觉引擎 | 加速 |
|---|---|---|---|
| **Apple Silicon** (M1/M2/M3/M4) | **MLX** | `mlx-community/Qwen3-VL-2B-Instruct-4bit` (~1.7GB) | 苹果 M 芯片统一内存原生 |
| **传统 PC** (Windows/Linux/macOS x86) | **GGUF + llama.cpp** | `unsloth/Qwen3-VL-2B-Instruct-GGUF` Q4_K_M (~1.1GB) + mmproj | NVIDIA GPU (CUDA) 或 CPU |

## 这是什么

DeepSeek 这类纯文本模型本身没有多模态能力。这个仓库提供一套工具，让它在工具加持下拥有视觉：

| 层 | 内容 | 作用 |
|---|---|---|
| **视觉引擎** | 本地 Qwen3-VL-2B (MLX 4bit, ~1.7GB) | 真正的看图理解，苹果 M 芯片原生加速 |
| **MCP 服务器** | `describe_image` | OpenCode 里直接发图，模型自动调用 |
| **本地视觉服务器** | OpenAI 兼容 `/chat/completions` | 让第三方 CLI 也能走本地模型（不用云端） |
| **CLI 工具** | `glance` / `ground` / `detect` / `trace` / `crop` | 看图问答/OCR、定位、盘点、转 SVG、裁剪 |
| **Skills** | `vision-tools` + `qwen-mm-plugins-core` | 教 agent 什么时候用什么工具；读 PDF/视频/Office |

## 前置条件

- **Apple Silicon**：macOS (M 系列芯片)
- **传统 PC**：Windows 10+ / Linux / macOS Intel，可选 NVIDIA GPU（CUDA）
- 已安装 OpenCode（或 Claude Code / Codex 等支持 skill + MCP 的 agent）
- `uv`（[安装](https://docs.astral.sh/uv/)）、`git`、`curl`、Python 3.11+
- 磁盘约 3GB（模型 + 依赖）

> Windows 用户建议使用 WSL2 或 Git Bash 运行安装脚本；纯 CPU 也能跑（单图数秒到数十秒，GPU 更快）。

## 一键安装

```bash
git clone https://github.com/<你的用户名>/deepseek-vision-kit.git
cd deepseek-vision-kit
./install.sh
```

安装脚本会自动完成：
1. **检测平台**并下载对应视觉模型（MLX 版 ~1.7GB 或 GGUF 版 ~1.9GB，断点续传）
2. 创建 Python 环境，安装 mlx-vlm / llama-cpp-python / pillow / numpy / vtracer
3. 部署 MCP 服务器、本地视觉服务器、CLI 工具、skill
4. 下载 agent-vision-toolkit 官方仓库（CLI 来源，MIT）
5. 安装 qwen-mm-plugins-core（Qwen 官方，读 PDF/视频/Office）
6. 写入 OpenCode MCP 配置（自动备份原配置）
7. 配置服务自启（macOS 用 LaunchAgent，Linux 用 systemd/后台进程）
8. 视觉能力自检

## 使用

重启 OpenCode 后：

```
# 直接发图片路径，问"这是什么"
describe_image 图片路径

# 或使用 CLI 工具
glance photo.png -q "这张图主色调是什么？"
glance long-chat.png --ocr              # OCR
ground screenshot.png "发送按钮"         # 定位像素坐标
detect page.png                          # 盘点元素
trace icon.png -o icon.svg               # 转 SVG
```

skill 会自动告诉 agent 面对不同视觉任务该用哪个工具。

## 目录结构

```
vision-mcp/
  mlx_vlm_worker.py     # 视觉推理 worker（MLX 或 GGUF，install.sh 按平台部署）
  qwen3vl_worker_gguf.py  # GGUF 后端 worker（llama.cpp，传统 PC）
  mcp_server.py         # OpenCode MCP 服务器 (describe_image)
  vision_server.py      # 本地 OpenAI 兼容视觉服务器 (端口 19101)
wrappers/               # CLI 命令封装 (PATH 可调用)
skills/vision-tools/    # 视觉任务方法论 skill
launchagent/            # macOS 开机自启
config/opencode.jsonc   # MCP 配置模板
install.sh              # 一键安装（自动检测平台）
```

## 第三方归因

- **Qwen3-VL-2B**: [QwenLM/Qwen-VL](https://github.com/QwenLM/Qwen-VL) 模型 + [mlx-community 量化版](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit)（MLX） / [unsloth GGUF 版](https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct-GGUF)（llama.cpp），Apache-2.0
- **agent-vision-toolkit**: [Anionex/agent-vision-toolkit](https://github.com/Anionex/agent-vision-toolkit)（CLI 与 vision-tools skill 来源），MIT。本仓库在其基础上，用本地模型（MLX 或 GGUF）替换了它的云端视觉 API
- **Qwen-MM-Plugins**: [QwenLM/Qwen-MM-Plugins](https://github.com/QwenLM/Qwen-MM-Plugins)，Apache-2.0
- **llama-cpp-python**: [abetlen/llama-cpp-python](https://github.com/abetlen/llama-cpp-python)，MIT

## 致谢

本方案的核心工具与 skill 来自 [agent-vision-toolkit](https://github.com/Anionex/agent-vision-toolkit)，感谢作者 anionex 的出色工作。
