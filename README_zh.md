<div align="center">

# **ComfyUI-GNM**

<p>
  <a href="https://github.com/1038lab/ComfyUI-GNM/stargazers"><img src="https://img.shields.io/github/stars/1038lab/ComfyUI-GNM?style=flat&logo=github&color=181717" alt="GitHub Stars" /></a>
  <a href="https://huggingface.co/1038lab/GNM"><img src="https://img.shields.io/badge/Hugging%20Face-1038lab%2FGNM-FFD21E?style=flat&logo=huggingface&logoColor=FFD21E" alt="Hugging Face" /></a>
  <a href="https://www.youtube.com/@Ai-Lab-1038"><img src="https://img.shields.io/badge/YouTube-%40Ai--Lab--1038-FF0000?style=flat&logo=youtube&logoColor=white" alt="YouTube" /></a>
  <a href="https://x.com/1038lab"><img src="https://img.shields.io/badge/-%401038lab-181717?style=flat&logo=x&logoColor=white" alt="X" /></a>
  <a href="https://registry.comfy.org/nodes/ComfyUI-GNM"><img src="https://img.shields.io/badge/Comfy%20Registry-ComfyUI--GNM-0066FF?style=flat&logo=comfyui&logoColor=white" alt="Comfy Registry" /></a>
  <a href="https://github.com/1038lab/ComfyUI-GNM/blob/main/LICENSE"><img src="https://img.shields.io/github/license/1038lab/ComfyUI-GNM?style=flat&color=blue" alt="License" /></a>
</p>

[English](README.md) | **中文**

</div>

> **开发状态**：V1.0.0 完整 6 节点套件正在进行最终端到端实测（MiniMax H3 与全身场景验证），验证完成后立即发布。全部 Apache-2.0 模型权重已上线至 [`1038lab/GNM`](https://huggingface.co/1038lab/GNM)。

**ComfyUI-GNM** 将 **Google GNM v4**（Generative Anthropometric Model）原生集成到 ComfyUI 中，提供高精度 **3D 头部、383 维面部表情及统一 37,105 顶点全身 + 面部** 追踪、动作重定向、身份替换、全 GPU UV 贴图烘焙以及多通道网格渲染。

专为现代视频动作控制与人像驱动打造（全面适配 **MiniMax H3 FaceMotion**、Wan、HunyuanVideo、CogVideoX、FLUX、ControlNet），100% 运行在 ComfyUI 原生 PyTorch GPU 环境中——内置**零额外依赖的纯 PyTorch GPU `.tflite` 执行器**（ViT-Large 关键点推理较 CPU LiteRT 最高提速 **65 倍**），**无需独立虚拟环境、无需 JAX / TensorFlow、无需 `onnxruntime-gpu` 冲突折腾、无需编译 `nvdiffrast` 或 Mitsuba**。

## 核心亮点

- **全链路纯 PyTorch GPU 加速**：直接把 Google 官方 `glr_head_small`、`glr_head_large`（ViT-Large）与 `gmr_head` `.tflite` 模型跑在 ComfyUI GPU（`CUDA` / `MPS` / `ROCm`）上，与官方 CPU 输出误差 < 0.001 px，零新增依赖，并支持 `unload_model` 即时释放显存。
- **6 个精炼节点 + 可折叠 `Advanced` 面板**：每个节点默认只展示 3–5 个核心选项，新手 1 个节点即可出片；专业参数收纳在可折叠的 `Advanced` 面板中。
- **统一全身 + 面部（37,105 顶点，零颈部接缝）**：`GNM Body + Face` 同时支持接入 SAM 3D Body（`MHR_POSE_DATA`）全身骨骼拟合与无 `body_pose` 时的先验全身对齐，无缝注入全部 383 维面部表情与眼神。
- **改风格/换头零重拟合**：节点间传递轻量内存参数对象 `GNM_DATA`（配合内存 LRU 与懒加载 `.gnm.npz` 缓存），切换渲染风格、擦除头部、换头或缩放表情均在 1 秒内完成。
- **原生联动 1038lab 生态**：直接配合 [`ComfyUI-RMBG`](https://github.com/1038lab/ComfyUI-RMBG)（如 **SAM 3.1** 文本选人 `MASK` 接入 `masks` / `cutout_mask`），在复杂多人场景下精准锁人、干净擦除头发与帽子，不让 GNM 插件臃肿。
- **统一单仓模型托管 + 7 种官方语言**：全部 Apache-2.0 权重托管在 [`1038lab/GNM`](https://huggingface.co/1038lab/GNM)，首次运行按需下载至 `ComfyUI/models/gnm/`；内置 7 语种官方 ComfyUI 界面翻译（`en`、`zh`、`zh-TW`、`ja`、`ko`、`fr`、`ru`）。

## 节点总览（`🧪AILab/GNM`）

1. **`GNM Head`（`AILab_GNM_Head`）**：单人/多人 3D 头部追踪、拟合与即时渲染（支持 `fast` / `balanced` / `best` 三档预设与可选 `masks`；`balanced` 默认全帧 GPU ViT-Large + GMR）。
2. **`GNM Body + Face`（`AILab_GNM_Body`）**：统一 37,105 顶点全身 + 面部 3D 网格（88 骨骼 swing-twist 蒙皮，零颈部接缝）。前端极简 1 节点，后台内置完整 2 阶段拟合：
   - 未连 `body_pose` 时**自动调用 ComfyUI 内置 SAM 3D Body**（首次自动下载 `sam_3d_body_dinov3_bf16.safetensors` 至 `ComfyUI/models/detection/`，算完即卸显存），真实还原盘腿、举手、握持道具等全身与手部动作；
   - 完整内置手掌相对向量 + 15 节指骨方向对齐 + 10 根手指/手腕/手肘解剖学防反折约束 + 脚尖对齐 + GNM Head 3D 头部锚点（鼻尖/下巴/双耳/眼球中心）+ 383 维面部表情 + 切镜断开防拖影。
3. **`GNM Render`（`AILab_GNM_Render`）**：免重拟合多通道渲染器（同时兼容头部与全身 `GNM_DATA`），输出 `IMAGE`、`MASK`、`DEPTH`、`LANDMARKS_JSON`，支持 9 种风格与 `head_cutout` 擦除合成。
4. **`GNM Remix & Retarget`（`AILab_GNM_Remix`）**：纯参数空间秒级换头（`original` / `from_target` / `clean_prior`）与视频/单图动作迁移（内置 3D 头部中心刚体支点锁定，大幅转头零漂移）。
5. **`GNM Texture Bake`（`AILab_GNM_TextureBake`）**：全 GPU 将单图或多视角视频烘焙至 GNM v4 UDIM 1001 UV 贴图，含对称镜像补全与边缘无缝扩张。
6. **`GNM Data Cache`（`AILab_GNM_DataCache`）**：懒加载 `.gnm.npz` 缓存与 `.landmarks.json` 导出，命中缓存自动跳过上游追踪。

## 模型列表与手动下载（支持国内镜像 / 离线部署）

所有模型首次运行时均会自动下载。**中国大陆用户**如无法直连 Hugging Face，可任选以下两种方式：
- **方式 A（推荐，开启镜像自动下载）**：启动 ComfyUI 前设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`，所有模型将自动通过国内镜像下载。
- **方式 B（手动下载放置）**：下载下方文件并严格按目录结构放入 `ComfyUI/models/`：

### 1. Google GNM v4 模型（放入 `ComfyUI/models/gnm/`）
托管仓库：[`1038lab/GNM`](https://huggingface.co/1038lab/GNM)（Apache-2.0）

| 模型文件 | 大小 | 用途 | 手动直链 |
|---|---|---|---|
| `gnm_head_v4.npz` | 51.3 MB | GNM v4 3D 头部模型（383 表情 / 253 身份） | [下载](https://huggingface.co/1038lab/GNM/resolve/main/gnm_head_v4.npz) |
| `gnm_body_v4.npz` | 75.1 MB | GNM v4 统一全身 + 面部模型（37,105 顶点 / 88 骨骼） | [下载](https://huggingface.co/1038lab/GNM/resolve/main/gnm_body_v4.npz) |
| `glr_head_small/` | 31.8 MB | 轻量 729 点面部追踪模型（`fast` 档） | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_small/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_small/metadata.json) |
| `glr_head_large/` | 1.48 GB | 高精度 ViT-Large 729 点模型（`balanced` / `best` 档） | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_large/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_large/metadata.json) |
| `gmr_head/` | 1.74 GB | ViT-Large 身份与 383 维表情初始化（`balanced` / `best` 档） | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/gmr_head/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/gmr_head/metadata.json) |

### 2. SAM 3D Body 模型（放入 `ComfyUI/models/detection/`，供 `GNM Body + Face` 使用）
托管仓库：[`Comfy-Org/sam-3d-body`](https://huggingface.co/Comfy-Org/sam-3d-body)（与 ComfyUI 原生 SAM 3D Body 节点共用）

| 模型文件 | 大小 | 用途 | 手动直链 |
|---|---|---|---|
| `sam_3d_body_dinov3_bf16.safetensors` | 2.83 GB | 未连 `body_pose` 时自动识别全身与手部 3D 动作 | [下载](https://huggingface.co/Comfy-Org/sam-3d-body/resolve/main/detection/sam_3d_body_dinov3_bf16.safetensors) |

**手动放置目录结构**：
```text
ComfyUI/models/
├── gnm/
│   ├── gnm_head_v4.npz
│   ├── gnm_body_v4.npz
│   ├── glr_head_small/
│   │   ├── model.tflite
│   │   └── metadata.json
│   ├── glr_head_large/
│   │   ├── model.tflite
│   │   └── metadata.json
│   └── gmr_head/
│       ├── model.tflite
│       └── metadata.json
└── detection/
    └── sam_3d_body_dinov3_bf16.safetensors
```

## 规划示例工作流（V1.0.0）

- `01_gnm_head_basic.json`：1 节点 `GNM Head` + `GNM Render`（棚拍叠加、法线、深度图）。
- `02_gnm_retarget_and_swap.json`：驱动视频 → 目标人像身份与姿态重定向，输出 `gnm_studio` 动作引导视频。
- `03_gnm_h3_face_motion_guide.json`：极简一步驱动视频 → `gnm_studio` 黑底 3D 蓝头引导视频（直供 MiniMax H3）。
- `04_gnm_with_rmbg_ecosystem.json`：1038lab 生态联动工作流（搭配 `ComfyUI-RMBG`）。
- `05_gnm_body_and_face.json`：统一 37,105 顶点 `GNM Body + Face` 全身+面部引导工作流。
- `06_gnm_sam3_rmbg_tracking.json`：`ComfyUI-RMBG` SAM 3.1 文本选人 `MASK` → `GNM Head` 目标锁定追踪与 `head_cutout`。
- `07_gnm_to_minimax_h3.json`：完整端到端 `GNM Head` → ComfyUI 原生 `MiniMaxH3ReferenceToVideo` 音视频生成工作流。

## 安装方式

### 方式一：ComfyUI Manager / Comfy Registry
在 ComfyUI Manager 中直接搜索 **`ComfyUI-GNM`** 安装即可。

### 方式二：手动安装
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/1038lab/ComfyUI-GNM.git
cd ComfyUI-GNM
pip install -r requirements.txt
```

安装后重启 ComfyUI。

## 许可证与致谢

- 基于 [Google GNM](https://github.com/google/GNM)（Apache-2.0 权重托管于 [1038lab/GNM](https://huggingface.co/1038lab/GNM)）。
- 本项目代码遵循 [GNU General Public License v3.0](LICENSE) 开源协议。
