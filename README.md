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

**English** | [中文](README_zh.md)

</div>

> **Status**: V1.0.0 full 6-node suite is currently in final end-to-end validation (MiniMax H3 & full-body testing) and will be published shortly. All Apache-2.0 model weights are already live at [`1038lab/GNM`](https://huggingface.co/1038lab/GNM).

**ComfyUI-GNM** brings **Google GNM v4** (Generative Anthropometric Model) natively into ComfyUI for high-precision **3D head, 383-dim facial expression, and unified 37,105-vertex full-body + face** tracking, motion retargeting, identity swapping, GPU UV texture baking, and multi-pass mesh rendering.

Built for modern video motion control and portrait animation workflows (**MiniMax H3 FaceMotion**, Wan, HunyuanVideo, CogVideoX, FLUX, ControlNet), **ComfyUI-GNM** runs **100% natively on GPU inside ComfyUI's own PyTorch environment** — including a zero-dependency pure-PyTorch GPU executor for Google's `.tflite` predictors (up to **65× faster** than CPU LiteRT on ViT-Large landmarks). No separate virtual environments, no JAX, no TensorFlow, no `onnxruntime-gpu` conflicts, and no `nvdiffrast` or Mitsuba compilation required.

## Highlights

- **Pure-PyTorch GPU Inference End-to-End**: Executes Google's `glr_head_small`, `glr_head_large` (ViT-Large), and `gmr_head` `.tflite` models directly on your ComfyUI GPU (`CUDA` / `MPS` / `ROCm`) with sub-0.001 px parity against official CPU LiteRT, zero extra dependencies, and automatic VRAM cleanup (`unload_model`).
- **6 Cohesive Nodes with Collapsible `Advanced` UI**: Clean 3–5 primary widgets on every node for 1-node beginners, with full expert controls tucked inside collapsible `Advanced` panels.
- **Unified Head + Full Body (`37,105` Vertices, Zero Neck Seam)**: `GNM Body + Face` supports both SAM 3D Body (`MHR_POSE_DATA`) full-body fitting and graceful prior-driven fallback when no body pose is connected, injecting all 383 facial expressions and eye gaze seamlessly.
- **Zero Re-Fitting on Iteration**: Lightweight parametric `GNM_DATA` flows in memory between nodes with LRU and lazy `.gnm.npz` disk caching — change render styles, head cutouts, identity swaps, or expression scaling in under a second without re-running detection or fitting.
- **1038lab Ecosystem Native**: Pairs directly with [`ComfyUI-RMBG`](https://github.com/1038lab/ComfyUI-RMBG) (e.g. **SAM 3.1** person masks plugged into `masks` / `cutout_mask`) for multi-person target locking and clean hair/hat erasure without bloating the GNM package.
- **Unified Single-Repo Model Hub & 7 Official Locales**: All Apache-2.0 GNM v4 weights auto-download on demand from [`1038lab/GNM`](https://huggingface.co/1038lab/GNM) into `ComfyUI/models/gnm/`. Ships with 7 ComfyUI UI translations (`en`, `zh`, `zh-TW`, `ja`, `ko`, `fr`, `ru`).

## Comparison

| Feature | Legacy / Fragmented GNM Packs | **ComfyUI-GNM (1038lab)** |
|---|---|---|
| Node Count & Ergonomics | 20+ fragmented nodes, heavy wiring | **6 cohesive nodes** + collapsible `Advanced` panels |
| Predictor Inference | CPU-only LiteRT (`glr_head_large` ~12–25s/frame) | **Pure-PyTorch GPU `.tflite` executor (~0.18s/frame, 65× faster)** |
| Environment Setup | Separate JAX venv / Mitsuba / CLI subprocesses | **100% Native ComfyUI PyTorch** (zero CUDA/ORT DLL conflicts) |
| Inter-Node Data Flow | Temp `.npz` / `.npy` files on disk | **In-memory `GNM_DATA`** + optional lazy `GNM Data Cache` |
| 1024×1024 UV Texture Bake | Slow CPU per-triangle OpenCV loop | **Pure-PyTorch GPU rasterization (~1.0s)** |
| Multi-Person / Hair Masking | Bundled 1.7–7.5 GB SAM checkpoints | **Clean `masks` / `cutout_mask` sockets** (pairs with `ComfyUI-RMBG` SAM 3.1) |
| Localization | English only | **7 Official ComfyUI Locales** (`en`, `zh`, `zh-TW`, `ja`, `ko`, `fr`, `ru`) |

## Model Zoo & Manual Download

All models download automatically on first use. For offline environments or regions with restricted Hugging Face access (e.g., Mainland China, where you can also set `HF_ENDPOINT=https://hf-mirror.com`), download the files manually and place them in the exact folders below:

### 1. Google GNM v4 Weights (`ComfyUI/models/gnm/`)
Hosted at [`1038lab/GNM`](https://huggingface.co/1038lab/GNM) (Apache-2.0):

| Model File | Size | Role | Direct Download |
|---|---|---|---|
| `gnm_head_v4.npz` | 51.3 MB | GNM v4 3D Head model (383 expr, 253 id) | [Download](https://huggingface.co/1038lab/GNM/resolve/main/gnm_head_v4.npz) |
| `gnm_body_v4.npz` | 75.1 MB | GNM v4 Unified Body + Face (37,105 verts, 88 LBS joints) | [Download](https://huggingface.co/1038lab/GNM/resolve/main/gnm_body_v4.npz) |
| `glr_head_small/` | 31.8 MB | Fast 729-point facial landmark tracker (`quality = fast`) | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_small/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_small/metadata.json) |
| `glr_head_large/` | 1.48 GB | High-precision ViT-Large 729-pt landmarks (`balanced` / `best`) | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_large/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_large/metadata.json) |
| `gmr_head/` | 1.74 GB | ViT-Large identity & 383-expr warm start (`balanced` / `best`) | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/gmr_head/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/gmr_head/metadata.json) |

### 2. SAM 3D Body Weights (`ComfyUI/models/detection/`, for `GNM Body + Face`)
Hosted by ComfyUI at [`Comfy-Org/sam-3d-body`](https://huggingface.co/Comfy-Org/sam-3d-body) (shared with ComfyUI's built-in SAM 3D Body nodes):

| Model File | Size | Role | Direct Download |
|---|---|---|---|
| `sam_3d_body_dinov3_bf16.safetensors` | 2.83 GB | Auto full-body & hand 3D pose estimation when `body_pose` is not connected | [Download](https://huggingface.co/Comfy-Org/sam-3d-body/resolve/main/detection/sam_3d_body_dinov3_bf16.safetensors) |

**Expected Folder Layout**:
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

## Nodes Overview (`🧪AILab/GNM`)

### 1. `GNM Head` (`AILab_GNM_Head`)
Primary entry point: tracks and fits single or multi-person 3D heads from images or videos, outputting `IMAGE`, `MASK`, `GNM_DATA`, and `INFO`.
- **Presets**: `fast` (quick preview), `balanced` (default — full-frame GPU ViT-Large landmarks + keyframe GMR + anatomical constraints), `best` (full-frame ViT-Large + per-frame GMR).
- **Styles**: `gnm_studio` (MiniMax H3 FaceMotion standard), `silky_blue`, `per_person`, `regions`, `normals`, `depth`, `flat_gray`, `landmarks_729`, or `none`.
- **Optional `masks`**: Connect SAM 3.1 / RMBG masks to lock onto specific subjects in crowded scenes.

### 2. `GNM Body + Face` (`AILab_GNM_Body`)
Fits a **100% unified 37,105-vertex GNM v4 Body + Face** mesh (88 swing-twist LBS deformation joints, zero neck seam) directly on GPU with a simple 1-node front-end and full-precision back-end:
- **Auto Built-in SAM 3D Body**: When `body_pose` (`MHR_POSE_DATA`) is not connected, automatically runs ComfyUI's native SAM 3D Body (auto-downloading `sam_3d_body_dinov3_bf16.safetensors` into `ComfyUI/models/detection/` on first use and unloading VRAM right after) to capture real sitting, walking, prop-holding, and hand poses.
- **Full 2-Stage Body, Hand & Face Fitting**: Combines 3D/2D body keypoints, toe alignment, 2-stage palm-relative vectors & 15-segment finger bone directions, anatomical joint angle limits (fingers/thumbs/wrists/elbows), GNM Head 3D surface anchors (nose, chin, ears, eye centers), all 383 facial expressions, and shot-cut-aware temporal smoothing.
- Supports `arms_hands` policy (`full` / `auto` / `relaxed`), optional external `body_pose` / `head_data` / `masks`, and graceful head-aligned prior fallback if offline without SAM 3D Body weights.

### 3. `GNM Render` (`AILab_GNM_Render`)
Zero-refit multi-pass renderer supporting both `gnm_head_v4` and `gnm_body_v4` tracks. Outputs `IMAGE`, `MASK`, `DEPTH`, and `LANDMARKS_JSON` across 9 visual styles, `mesh_only` / `overlay` / `head_cutout` modes, optional `uv_texture`, `cutout_mask`, `clean_plate`, shadows, and supersampling.

### 4. `GNM Remix & Retarget` (`AILab_GNM_Remix`)
Instant parameter-space transformations:
- **Identity Swap**: `original`, `from_target` (donor portrait), or `clean_prior` (seeded synthetic head).
- **Motion Retargeting**: Transfers driving video/photo pose, 383 expressions (including 32 tongue dims), and eye gaze onto any target portrait with 3D head-center rigid-body pivot locking.

### 5. `GNM Texture Bake` (`AILab_GNM_TextureBake`)
GPU-vectorized UV texture baking from single photos (`best_frontal` / `first_frame`) or multi-view videos (`multi_view_blend`) onto GNM v4 UDIM 1001 with symmetric mirror fill and seam dilation.

### 6. `GNM Data Cache` (`AILab_GNM_DataCache`)
Lazy-evaluated `.gnm.npz` persistence under `ComfyUI/output/gnm_cache/` — skips upstream video tracking on cache hit and optionally exports `.landmarks.json`.

## Planned Example Workflows (V1.0.0)

- `01_gnm_head_basic.json`: 1-node `GNM Head` + `GNM Render` (`gnm_studio`, `normals`, `DEPTH`).
- `02_gnm_retarget_and_swap.json`: Driving video → target portrait identity & pose retargeting (`GNM Head` + `GNM Remix` + `GNM Render`).
- `03_gnm_h3_face_motion_guide.json`: One-step driving video → `gnm_studio` black-background 3D head guide video for MiniMax H3.
- `04_gnm_with_rmbg_ecosystem.json`: 1038lab ecosystem workflow pairing `ComfyUI-GNM` with `ComfyUI-RMBG`.
- `05_gnm_body_and_face.json`: Unified 37,105-vertex `GNM Body + Face` video guide workflow.
- `06_gnm_sam3_rmbg_tracking.json`: `ComfyUI-RMBG` SAM 3.1 text-prompt subject masking → `GNM Head` target-locked tracking & `head_cutout`.
- `07_gnm_to_minimax_h3.json`: Complete end-to-end `GNM Head` → native ComfyUI `MiniMaxH3ReferenceToVideo` AV generation workflow.

## Installation

### Option 1: ComfyUI Manager / Comfy Registry
Search for **`ComfyUI-GNM`** in ComfyUI Manager and install directly.

### Option 2: Manual Installation
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/1038lab/ComfyUI-GNM.git
cd ComfyUI-GNM
pip install -r requirements.txt
```

Restart ComfyUI after installation.

## License & Acknowledgments

- Powered by [Google GNM](https://github.com/google/GNM) (Apache-2.0 weights hosted at [1038lab/GNM](https://huggingface.co/1038lab/GNM)).
- Released under the [GNU General Public License v3.0](LICENSE).
