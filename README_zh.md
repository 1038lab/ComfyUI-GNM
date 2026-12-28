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

**ComfyUI-GNM** 将 **Google GNM v4**（Generative Anthropometric Model）原生集成到 ComfyUI 中，提供高精度 **3D 人脸、383 维面部表情及全身 + 面部** 动作捕捉、身份替换、人像动作迁移、全 GPU UV 贴图烘焙以及棚拍级多通道渲染。

https://github.com/user-attachments/assets/26fefead-d65a-4ea5-884e-1da697809642

专为现代 AI 视频动作控制与人像驱动打造（全面适配 **MiniMax H3 FaceMotion**、Wan、Kling、HunyuanVideo、CogVideoX、FLUX、ControlNet），100% 运行在 ComfyUI 原生 PyTorch GPU 环境中——内置**零额外依赖的纯 PyTorch GPU `.tflite` 执行器**（ViT-Large 关键点推理较纯 CPU LiteRT 最高提速 **65 倍**），**无需独立虚拟环境、无需 JAX / TensorFlow、无需 `onnxruntime-gpu` 冲突折腾、无需编译 `nvdiffrast` 或 Mitsuba**。

  <img src="https://github.com/user-attachments/assets/d6f129d0-6ae6-40be-9e50-9027489f4089" alt="ComfyUI-GNM 效果总览：九宫格多表情捕捉、叠加渲染、法线与深度图" />

---

## 能帮你完成哪些任务

| 使用场景 / 目标 | ComfyUI-GNM 如何完成 | 对应示例工作流 |
|---|---|---|
| **AI 视频面部表情动作引导** | 从驱动视频中高精度提取 729 点面部特征、383 维表情（含 32 维舌头动作）与眼神，一键生成干净的 3D 引导视频，直供 **MiniMax H3**、Wan、Kling、ControlNet。 | `03_gnm_h3_face_motion_guide.json`<br>`07_gnm_to_minimax_h3.json` |
| **全身姿态 + 精细微表情一体引导** | 将 `GNM` 切到 `mode = body+face`，默认通过 **`mhr_merge`** 保留 SAM 3D Body 原生真实身材比例、手势指法与脚踝姿态，并按鼻尖+双眼深度精准拼接 GNM Head 383 维微表情。 | `05_gnm_body_and_face.json` |
| **棚拍灰模 / 法线 / 深度多通道输出** | 同一份 `GNM_DATA` 免重算秒切 `studio_clay`（三点暖白陶土立体光影）、`clay_gray`、`mint_clay`、`gnm_studio`、标准 `#8080FF` 法线 `normals` 及 `depth` 深度图。 | `01_gnm_head_basic.json` |
| **人像动作迁移与换头（Identity Swap）** | 把视频 A 的表情、转头与眼神无缝迁移到照片 B 的脸型上（`from_target`），或换成匿名合成身份（`clean_prior`），内置 3D 头部中心刚体支点锁定，大幅转头零漂移。 | `02_gnm_retarget_and_swap.json` |
| **全 GPU 人脸 UV 贴图烘焙与二次绘制** | 约 1 秒把单张人像照或多视角视频投影烘焙为 1024×1024 展平 UV 皮肤贴图（UDIM 1001），可直接预览、进 PS 画妆容/图案，再通过 `style = textured_uv` 贴回 3D 网格渲染。 | `08_gnm_texture_bake_and_cache.json` |
| **多人场景精准锁人 & 头发/帽子擦除** | 原生联动 [`ComfyUI-RMBG`](https://github.com/1038lab/ComfyUI-RMBG)（如 SAM 3.1 文本选人遮罩），接入 `mask` / `cutout_mask` 锁定指定目标并在 `head_cutout` 模式下干净擦除原头发与帽子。 | `04_gnm_with_rmbg_ecosystem.json`<br>`06_gnm_sam3_rmbg_tracking.json` |
| **长视频捕捉数据存档与复用** | 用 `GNM Data Cache`（`mode = save`）将长视频拟合结果存成轻量 `.gnm.npz` 文件，后续切换 `mode = load` 直接读盘复用，反复改风格或重定向无需重跑上游追踪。 | `08_gnm_texture_bake_and_cache.json` |

---

## 与常规同类插件的方案及效率对比

| 对比维度 | 常规 / 传统 GNM 插件方案 | **ComfyUI-GNM（1038lab）** |
|---|---|---|
| **运行环境与依赖** | 需独立安装 JAX / TensorFlow 虚拟环境、后台 CLI 子进程，或编译 Mitsuba / CUDA 扩展 | **100% 原生 ComfyUI PyTorch**：零独立 venv、零子进程、零 CUDA/ORT 动态库冲突 |
| **`.tflite` 模型推理速度** | 仅靠 CPU LiteRT 执行（ViT-Large 单帧约 12–25 秒） | **纯 PyTorch GPU `.tflite` 执行器（约 0.18 秒/帧，最高提速 65×）**，与官方 CPU 输出误差 `< 0.001 px` |
| **节点数量与连线体验** | 15–20+ 个零散节点，上下游端口命名不统一、连线繁琐 | **精炼 5 节点** + 全链路 1:1 对应命名（`GNM_DATA` → `gnm_data`，`UV_TEXTURE` → `uv_texture`）+ 动态显隐端口 |
| **全身 + 面部融合效果** | 纯 IK 硬掰中性桶状模板（易出现手臂穿模、脚踝扭曲），或按全头均值对齐深度导致颈部/双下巴错位 | **默认 `mhr_merge`** 保留 SAM 3D Body 原生身材曲线与手脚精度 + **鼻尖/双眼特征点 Z 对齐**与圆柱形颈部裁切（同时保留 `gnm_body` 可选） |
| **UV 贴图烘焙效率** | CPU 逐三角形 OpenCV 循环（通常 10–30 秒以上） | **全 GPU 矢量化光栅烘焙（1024×1024 约 1.0 秒）**，含对称镜像补全与边缘无缝扩张 |
| **视觉渲染预设** | 单一平光或塑料感高光蓝模、黑底法线 | **12 种可选风格**：含 `studio_clay`（三点暖白棚拍光影）、`clay_gray`、`mint_clay` 及 ControlNet 标准 `#8080FF` 法线底色 |
| **缓存与数据流** | 磁盘散落临时 `.npz`/`.npy`，或仅按静态文件名懒跳过导致换图读到旧缓存 | `GNM` 内置**按画面内容哈希自动防错的内存/磁盘缓存** + `GNM Data Cache` 显式 `save` / `load` 存档 |
| **选人抠图与体积控制** | 捆绑数 GB 重复的 SAM 权重导致插件臃肿 | 极简 `mask` / `cutout_mask` 接口，原生配合 `ComfyUI-RMBG`（SAM 3.1） |

---

## 普通模式（Normal）与高级模式（`Advanced`）的区别

所有核心节点默认收起专业参数，底部提供 **`Advanced`** 折叠开关，并配合前端 JS 实现**按模式动态显示参数与输入端口**——新手开箱即用，进阶用户展开即得全部精细控制：

<img alt="GNM (Face) Advanced 高级模式展开界面" src="https://github.com/user-attachments/assets/36d0d77a-694b-40a5-bf91-5013ce98fd2b" />

| 对比项 | **普通模式（默认，开箱即用）** | **`Advanced` 高级模式（点击底部 `Advanced` 展开）** |
|---|---|---|
| **界面复杂度** | 每个节点仅保留 3–5 个核心选项，界面清爽不压迫 | 展开完整追踪、拟合、光影、重定向底层参数（节点标题自动追加 `· Advanced` 提示） |
| **`GNM`** | 仅展示 `mode`（`face` / `body+face`）、`quality`、`arms_hands` *（仅全身模式）*、`style`（默认 `studio_clay`）、`output_mode`、`unload_model` —— **节点标题随模式自动切换为 `GNM (Face)` 或 `GNM (Body + Face)`** | **按当前模式智能过滤**：`face` 模式展开 `max_people`、`landmark_model`、`gmr_warmstart`、`expression_freedom`、`temporal_smoothing`、`shot_detection`、`lost_frames`；`body+face` 模式展开 `body_engine`、`neck_cut`、`fit_steps`、`expression_scale`、`identity_mode`、`prior_seed`（及公共的 `background_color`、`max_width`、`cache_mode`） |
| **`GNM Render`** | 仅展示 `style`、`output_mode`、`background_color` —— **输入端口按需动态出现**（选 `overlay`/`head_cutout` 才显示 `background_image`，选 `textured_uv` 才显示 `uv_texture`，选 `head_cutout` 才显示 `cutout_mask`） | 展开多人筛选 `persons`、`head_cut`、`supersample`（1–4× 抗锯齿）、眼球/口腔/耳朵开关、`shadows` 以及 `head_cutout` 扩张/羽化参数 |
| **`GNM Remix & Retarget`** | 仅展示 `identity_mode`、`expression_scale`、`pose_mode`（`clean_prior` 模式下自动隐藏 `target_image` 口） | 展开 `expression_mode`、`gaze_mode`、`blend_frames`、`translation_scale`、`tongue_scale`、`prior_std`、`seed`、`reference_frame`、`motion_person` |
| **`GNM Texture Bake`** | 仅展示 `resolution`、`frame_mode`、`unload_model` | 展开 `person_index`、`num_blend_views`、`mirror_fill`、`edge_dilation_px` |
| **`GNM Data Cache`** | 显式 `cache_name` + `mode`（`save` / `load`），切 `load` 时自动隐藏 `gnm_data` 入口 | 无隐藏冗余项，所见即所得 |

---

## 节点总览（`🧪AILab/👤GNM`）

1. **`GNM`（`AILab_GNM_Capture`）**：统一主捕捉入口节点，首项选择 `mode = face` 或 `body+face`，输出 `IMAGE`、`MASK`、`GNM_DATA`：
   - **`face` 模式**：轻量级单人/多人 3D 头部与 383 维表情追踪（`fast` / `balanced` / `best`），无需 SAM 3D Body。
   - **`body+face` 模式**：全身 + 高精度面部捕捉，自动调用 ComfyUI 内置 SAM 3D Body（首次自动下载 `sam_3d_body_dinov3_bf16.safetensors` 至 `ComfyUI/models/detection/`，算完即卸显存）。默认 **`mhr_merge`** 保留原生真实身材与手脚姿态，并支持可选 `gnm_body` 与 `neck_cut` 微调；默认渲染风格为 **`studio_clay`**。
2. **`GNM Render`（`AILab_GNM_Render`）**：免重拟合多通道渲染器（兼容 `gnm_head_v4`、`mhr_merge_v4`、`gnm_body_v4`），输出 `IMAGE`、`MASK`、`DEPTH`，支持 12 种视觉风格（含 `studio_clay` / `clay_gray` / `mint_clay` / `#8080FF` 法线）、`background_color` 及动态 `background_image` / `uv_texture` / `cutout_mask` 端口。
3. **`GNM Remix & Retarget`（`AILab_GNM_Remix`）**：纯参数空间秒级换头（`original` / `from_target` / `clean_prior`）与视频/单图动作迁移（输入 `gnm_data` + 可选 `target_image` → 输出 `GNM_DATA`）。
4. **`GNM Texture Bake`（`AILab_GNM_TextureBake`）**：全 GPU 将单图或多视角视频烘焙至 GNM v4 UDIM 1001 UV 贴图（输出 `UV_TEXTURE`、`COVERAGE_MASK`、`GNM_DATA`）。
5. **`GNM Data Cache`（`AILab_GNM_DataCache`）**：显式 `.gnm.npz` 存档读写节点（`ComfyUI/output/gnm_cache/`，单出口 `GNM_DATA`）：`save` 每次保存最新捕捉数据并透传（绝不误读旧图缓存），`load` 直接读盘免重跑上游捕捉。

| `studio_clay` | `gnm_studio` | `textured_uv` | `flat_gray` |
| :---: | :---: | :---: | :---: |
| <img src="https://github.com/user-attachments/assets/d730f67b-023f-40ae-a462-068f3e9654a4" alt="studio_clay" width="100%" /> | <img src="https://github.com/user-attachments/assets/77692d46-92e7-4df4-8427-6ea4325a1d65" alt="gnm_studio" width="100%" /> | <img src="https://github.com/user-attachments/assets/675247c8-6916-402f-a116-aa5ee507d626" alt="textured_uv" width="100%" /> | <img src="https://github.com/user-attachments/assets/7a5a26aa-087c-41be-87c4-d689302f1e5c" alt="flat_gray" width="100%" /> |

---

## 模型列表与手动下载（支持国内镜像 / 离线部署）

所有模型首次运行时均会自动下载。**中国大陆用户**如无法直连 Hugging Face，可任选以下两种方式：
- **方式 A（推荐，开启镜像自动下载）**：启动 ComfyUI 前设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`，所有模型将自动通过国内镜像下载。
- **方式 B（手动下载放置）**：下载下方文件并严格按目录结构放入 `ComfyUI/models/`：

### 1. Google GNM v4 模型（放入 `ComfyUI/models/gnm/`）
托管仓库：[`1038lab/GNM`](https://huggingface.co/1038lab/GNM)（Apache-2.0）

| 模型文件 | 大小 | 用途 | 手动直链 |
|---|---|---|---|
| `gnm_head_v4.npz` | 51.3 MB | GNM v4 3D 头部模型（383 表情 / 253 身份） | [下载](https://huggingface.co/1038lab/GNM/resolve/main/gnm_head_v4.npz) |
| `gnm_body_v4.npz` | 75.1 MB | GNM v4 身体模板（可选 `gnm_body` 引擎） | [下载](https://huggingface.co/1038lab/GNM/resolve/main/gnm_body_v4.npz) |
| `glr_head_small/` | 31.8 MB | 轻量 729 点面部追踪模型（`fast` 档） | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_small/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_small/metadata.json) |
| `glr_head_large/` | 1.48 GB | 高精度 ViT-Large 729 点模型（`balanced` / `best` 档） | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_large/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_large/metadata.json) |
| `gmr_head/` | 1.74 GB | ViT-Large 身份与 383 维表情初始化（`best` 档或手动开启 `gmr_warmstart`） | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/gmr_head/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/gmr_head/metadata.json) |

### 2. SAM 3D Body 模型（放入 `ComfyUI/models/detection/`，供 `mode = body+face` 使用）
托管仓库：[`Comfy-Org/sam-3d-body`](https://huggingface.co/Comfy-Org/sam-3d-body)

| 模型文件 | 大小 | 用途 | 手动直链 |
|---|---|---|---|
| `sam_3d_body_dinov3_bf16.safetensors` | 2.83 GB | `body+face` 模式全身与手部 3D 网格/姿态估计 | [下载](https://huggingface.co/Comfy-Org/sam-3d-body/resolve/main/detection/sam_3d_body_dinov3_bf16.safetensors) |

**手动放置目录结构**：
```text
ComfyUI/models/
├── gnm/
│   ├── gnm_head_v4.npz
│   ├── gnm_body_v4.npz
│   ├── glr_head_small/{model.tflite, metadata.json}
│   ├── glr_head_large/{model.tflite, metadata.json}
│   └── gmr_head/{model.tflite, metadata.json}
└── detection/
    └── sam_3d_body_dinov3_bf16.safetensors
```

---

## 示例工作流
<img src="https://github.com/user-attachments/assets/b79bd5d3-f7fa-4e92-9573-ed84f04f87be" alt="ComfyUI-GNM 视频 3D 表情引导工作流预览" width="95%" />

- `01_gnm_head_basic.json`：1 节点 `GNM (Face)` + `GNM Render`（棚拍叠加、法线、深度图）。
- `02_gnm_retarget_and_swap.json`：驱动视频 → 目标人像身份与姿态重定向，输出 `gnm_studio` 动作引导视频。
- `03_gnm_h3_face_motion_guide.json`：极简一步驱动视频 → `gnm_studio` 黑底 3D 蓝头引导视频（直供 MiniMax H3）。
- `04_gnm_with_rmbg_ecosystem.json`：1038lab 生态联动工作流（搭配 `ComfyUI-RMBG`）。
- `05_gnm_body_and_face.json`：`GNM (Body + Face)` 全身 + 面部 `studio_clay` 棚拍引导工作流。
- `06_gnm_sam3_rmbg_tracking.json`：`ComfyUI-RMBG` SAM 3.1 文本选人 `MASK` → `GNM` 目标锁定追踪与 `head_cutout`。
- `07_gnm_to_minimax_h3.json`：完整端到端 `GNM` → ComfyUI 原生 `MiniMaxH3ReferenceToVideo` 音视频生成工作流。
- `08_gnm_texture_bake_and_cache.json`：`GNM` → `GNM Data Cache`（`.gnm.npz` 存档）→ `GNM Texture Bake`（1024×1024 UV 贴图预览）→ `GNM Render`（`textured_uv` + `overlay`）。

---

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
