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

**ComfyUI-GNM** brings **Google GNM v4** (Generative Anthropometric Model) natively into ComfyUI for high-precision **3D face, 383-dim facial expression, and full-body + face** motion capture, identity swapping, portrait retargeting, GPU UV texture baking, and studio-grade multi-pass rendering.

https://github.com/user-attachments/assets/26fefead-d65a-4ea5-884e-1da697809642

Built for modern AI video motion control and portrait animation workflows (**MiniMax H3 FaceMotion**, Wan, Kling, HunyuanVideo, CogVideoX, FLUX, ControlNet), **ComfyUI-GNM** runs **100% natively on GPU inside ComfyUI's own PyTorch environment** — featuring a zero-dependency pure-PyTorch GPU executor for Google's `.tflite` predictors (up to **65× faster** than CPU-only LiteRT on ViT-Large landmarks). No separate virtual environments, no JAX or TensorFlow, no `onnxruntime-gpu` DLL conflicts, and no `nvdiffrast` or Mitsuba compilation required.

  <img src="https://github.com/user-attachments/assets/d6f129d0-6ae6-40be-9e50-9027489f4089" alt="ComfyUI-GNM Showcase: 9-Expression Multi-Face Capture, Overlay, Normals, and Depth" />

---

## What You Can Accomplish

| Task / Goal | How ComfyUI-GNM Helps | Example Workflow |
|---|---|---|
| **AI Video Face & Expression Motion Guides** | Capture 729-point facial landmarks, 383 expressions (including 32 tongue dimensions), and eye gaze from any driving video and export clean 3D guide videos for **MiniMax H3**, Wan, Kling, or ControlNet. | `03_gnm_h3_face_motion_guide.json`<br>`07_gnm_to_minimax_h3.json` |
| **Full-Body + Fine Facial Expression Guides** | Switch `GNM` to `mode = body+face` to combine native **SAM 3D Body (MHR)** body proportions, natural hands, and ankles with GNM Head's 383-dim expressions in one Z-buffer (`mhr_merge` with nose/eye face-Z alignment). | `05_gnm_body_and_face.json` |
| **Multi-Pass Studio & ControlNet Conditioning** | Render `studio_clay` (3-point warm porcelain lighting), `clay_gray`, `mint_clay`, `gnm_studio`, ControlNet-ready `#8080FF` `normals`, and `depth` maps from the same `GNM_DATA` in under a second — zero re-fitting. | `01_gnm_head_basic.json` |
| **Portrait Motion Retargeting & Identity Swap** | Transfer a driving video's expressions, head motion, and eye gaze onto any target portrait (`from_target`) or an anonymized synthetic identity (`clean_prior`) with 3D head-center pivot locking (zero drift). | `02_gnm_retarget_and_swap.json` |
| **GPU UV Skin Texture Baking & Editing** | Project a single portrait or multi-view video onto GNM v4's 1024×1024 UDIM 1001 UV space in ~1 second, inspect or paint custom makeup/patterns on the flat UV map, and re-render with `style = textured_uv`. | `08_gnm_texture_bake_and_cache.json` |
| **Crowded-Scene Target Locking & Head Cutout** | Pair directly with [`ComfyUI-RMBG`](https://github.com/1038lab/ComfyUI-RMBG) (e.g. SAM 3.1 text-prompt masks) via `mask` / `cutout_mask` to lock onto one person and cleanly erase hair/hats for `head_cutout` overlays. | `04_gnm_with_rmbg_ecosystem.json`<br>`06_gnm_sam3_rmbg_tracking.json` |
| **Reusable Long-Video Capture Archives** | Save fitted `GNM_DATA` as compact `.gnm.npz` archives with `GNM Data Cache` (`mode = save`) and reload later (`mode = load`) to iterate on styles or retargeting without re-running video tracking. | `08_gnm_texture_bake_and_cache.json` |

---

## Comparison: Approach & Efficiency

How **ComfyUI-GNM** differs from typical / legacy GNM custom node implementations:

| Dimension | Typical / Legacy GNM Custom Nodes | **ComfyUI-GNM (1038lab)** |
|---|---|---|
| **Runtime & Dependencies** | Separate JAX/TensorFlow virtual environments, CLI worker subprocesses, or heavy Mitsuba/CUDA extension builds | **100% Native ComfyUI PyTorch** — zero external venvs, zero subprocesses, zero CUDA/ORT DLL conflicts |
| **`.tflite` Predictor Speed** | CPU-only LiteRT (`glr_head_large` ViT-Large takes ~12–25s per frame) | **Pure-PyTorch GPU `.tflite` executor (~0.18s/frame, up to 65× faster)** with `< 0.001 px` numerical parity |
| **Node Count & Wiring** | 15–20+ fragmented nodes, mismatched socket names, and redundant pass-through options | **5 cohesive nodes** with 1:1 matching ports (`GNM_DATA` → `gnm_data`, `UV_TEXTURE` → `uv_texture`) and dynamic mode-aware UI |
| **Full-Body + Face Quality** | IK-only retargeting onto a neutral barrel template (prone to arm clipping & twisted ankles) or raw head-mean depth merge (neck/chin seam offset) | **Default `mhr_merge`** preserving native SAM 3D Body proportions/hands/ankles + **face-Z (nose & eyes) alignment** & cylindrical neck trim (`gnm_body` also available) |
| **UV Texture Baking** | Slow CPU per-triangle OpenCV loop (10–30s+) | **Pure-PyTorch GPU rasterization (~1.0s for 1024×1024)** with symmetric mirror fill & seam dilation |
| **Rendering Presets** | Basic flat/plastic blue shading; black-background normals | **12 selectable styles** including `studio_clay` (3-point warm studio lighting), `clay_gray`, `mint_clay`, and ControlNet-standard `#8080FF` `normals` |
| **Data Flow & Caching** | Temp `.npz`/`.npy` files scattered on disk or stale static-name lazy caches | **Content-hashed in-memory & disk cache** inside `GNM` + explicit `save` / `load` `.gnm.npz` archiving in `GNM Data Cache` |
| **Masking & Ecosystem** | Bundles 2–7 GB duplicate SAM weights inside the node pack | **Clean `mask` / `cutout_mask` sockets** that pair natively with `ComfyUI-RMBG` (SAM 3.1) |

---

## Normal Mode vs. `Advanced` Mode

Every primary node ships with a collapsible **`Advanced`** bar at the bottom and **mode-aware dynamic UI** so beginners get a clean 1-click panel while power users keep full low-level control:

<img alt="GNM (Face) Advanced Mode Expanded UI with Multi-Face Capture" src="https://github.com/user-attachments/assets/36d0d77a-694b-40a5-bf91-5013ce98fd2b" />

| Aspect | **Normal Mode (Default)** | **`Advanced` Mode (Click `Advanced` to Expand)** |
|---|---|---|
| **Visual Footprint** | Compact 3–5 essential controls only — zero clutter | Reveals full tracking, fitting, shading, and retargeting controls (node title appends `· Advanced`) |
| **`GNM`** | `mode` (`face` / `body+face`), `quality`, `arms_hands` *(body+face only)*, `style` (default `studio_clay`), `output_mode`, `unload_model` — **node title dynamically updates to `GNM (Face)` or `GNM (Body + Face)`** | **Mode-filtered**: `face` shows `max_people`, `landmark_model`, `gmr_warmstart`, `expression_freedom`, `temporal_smoothing`, `shot_detection`, `lost_frames`; `body+face` shows `body_engine`, `neck_cut`, `fit_steps`, `expression_scale`, `identity_mode`, `prior_seed` (plus shared `background_color`, `max_width`, `cache_mode`) |
| **`GNM Render`** | `style`, `output_mode`, `background_color` — **input sockets dynamically appear only when needed** (`background_image` for `overlay`/`head_cutout`, `uv_texture` for `textured_uv`, `cutout_mask` for `head_cutout`) | `persons` filter, `head_cut`, `supersample` (1–4×), `show_eyes`, `show_mouth_interior`, `show_ears`, `shadows`, `cutout_fill`, `cutout_expand`, `hair_extent`, `cutout_feather` |
| **`GNM Remix & Retarget`** | `identity_mode`, `expression_scale`, `pose_mode` (`target_image` auto-hides in `clean_prior` mode) | `expression_mode`, `gaze_mode`, `blend_frames`, `translation_scale`, `tongue_scale`, `prior_std`, `seed`, `reference_frame`, `motion_person` |
| **`GNM Texture Bake`** | `resolution`, `frame_mode`, `unload_model` | `person_index`, `num_blend_views`, `mirror_fill`, `edge_dilation_px` |
| **`GNM Data Cache`** | Explicit `cache_name` + `mode` (`save` / `load`) — `gnm_data` socket auto-hides in `load` mode | No hidden clutter — all controls are on the main panel |

---

## Nodes Overview (`🧪AILab/👤GNM`)

### 1. `GNM` (`AILab_GNM_Capture`)
Unified primary entry point switching seamlessly between `mode = face` and `mode = body+face`, outputting `IMAGE`, `MASK`, and `GNM_DATA`.
- **`face` mode**: Lightweight single or multi-person 3D head & 383-dim expression capture (`fast` / `balanced` / `best`), zero SAM 3D Body dependency.
- **`body+face` mode**: Full-body + high-precision face capture with built-in SAM 3D Body auto-execution (`sam_3d_body_dinov3_bf16.safetensors` auto-downloaded on first use). Defaults to **`mhr_merge`** (native body proportions/hands/ankles + face-Z aligned GNM Head), with optional `gnm_body` engine and `neck_cut` tuning.
- **Styles**: `studio_clay` (default), `clay_gray`, `mint_clay`, `gnm_studio`, `silky_blue`, `per_person`, `regions`, `normals` (`#8080FF`), `depth`, `flat_gray`, `landmarks_729`, or `none`.

### 2. `GNM Render` (`AILab_GNM_Render`)
Zero-refit multi-pass renderer supporting `gnm_head_v4`, `mhr_merge_v4`, and `gnm_body_v4` tracks. Outputs `IMAGE`, `MASK`, and `DEPTH` across 12 visual styles, `mesh_only` / `overlay` / `head_cutout` modes, and 4 studio backgrounds (`black` / `gray` / `light_gray` / `white`), with dynamic sockets for `background_image`, `uv_texture`, and `cutout_mask`.

| `studio_clay` | `gnm_studio` | `textured_uv` | `flat_gray` |
| :---: | :---: | :---: | :---: |
| <img src="https://github.com/user-attachments/assets/d730f67b-023f-40ae-a462-068f3e9654a4" alt="studio_clay" width="100%" /> | <img src="https://github.com/user-attachments/assets/77692d46-92e7-4df4-8427-6ea4325a1d65" alt="gnm_studio" width="100%" /> | <img src="https://github.com/user-attachments/assets/675247c8-6916-402f-a116-aa5ee507d626" alt="textured_uv" width="100%" /> | <img src="https://github.com/user-attachments/assets/7a5a26aa-087c-41be-87c4-d689302f1e5c" alt="flat_gray" width="100%" /> |

### 3. `GNM Remix & Retarget` (`AILab_GNM_Remix`)
Instant parameter-space transformations from `gnm_data` + optional `target_image` → `GNM_DATA`:
- **Identity Swap**: `original`, `from_target` (donor portrait), or `clean_prior` (seeded synthetic head).
- **Motion Retargeting**: Transfers driving pose, 383 expressions (including 32 tongue dims), and eye gaze onto any target portrait with 3D head-center rigid-body pivot locking.

### 4. `GNM Texture Bake` (`AILab_GNM_TextureBake`)
GPU-vectorized UV texture baking from single photos (`best_frontal` / `first_frame`) or multi-view videos (`multi_view_blend`) onto GNM v4 UDIM 1001 (`UV_TEXTURE`, `COVERAGE_MASK`, `GNM_DATA`) with symmetric mirror fill and seam dilation.

### 5. `GNM Data Cache` (`AILab_GNM_DataCache`)
Explicit `.gnm.npz` archive node under `ComfyUI/output/gnm_cache/` (`GNM_DATA` output): `save` writes fresh capture data to disk and passes it through (never returning stale data when inputs change); `load` reads a saved archive directly without re-running capture.

---

## Model Zoo & Manual Download

All models download automatically on first use. For offline environments or regions with restricted Hugging Face access (e.g., Mainland China, where you can set `HF_ENDPOINT=https://hf-mirror.com`), place files manually as shown below:

### 1. Google GNM v4 Weights (`ComfyUI/models/gnm/`)
Hosted at [`1038lab/GNM`](https://huggingface.co/1038lab/GNM) (Apache-2.0):

| Model File | Size | Role | Direct Download |
|---|---|---|---|
| `gnm_head_v4.npz` | 51.3 MB | GNM v4 3D Head model (383 expr, 253 id) | [Download](https://huggingface.co/1038lab/GNM/resolve/main/gnm_head_v4.npz) |
| `gnm_body_v4.npz` | 75.1 MB | GNM v4 Body template (optional `gnm_body` engine) | [Download](https://huggingface.co/1038lab/GNM/resolve/main/gnm_body_v4.npz) |
| `glr_head_small/` | 31.8 MB | Fast 729-point facial landmark tracker (`quality = fast`) | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_small/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_small/metadata.json) |
| `glr_head_large/` | 1.48 GB | High-precision ViT-Large 729-pt landmarks (`balanced` / `best`) | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_large/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/glr_head_large/metadata.json) |
| `gmr_head/` | 1.74 GB | ViT-Large identity & 383-expr warm start (`best` or `gmr_warmstart`) | [model.tflite](https://huggingface.co/1038lab/GNM/resolve/main/gmr_head/model.tflite) · [metadata.json](https://huggingface.co/1038lab/GNM/resolve/main/gmr_head/metadata.json) |

### 2. SAM 3D Body Weights (`ComfyUI/models/detection/`, for `mode = body+face`)
Hosted by ComfyUI at [`Comfy-Org/sam-3d-body`](https://huggingface.co/Comfy-Org/sam-3d-body):

| Model File | Size | Role | Direct Download |
|---|---|---|---|
| `sam_3d_body_dinov3_bf16.safetensors` | 2.83 GB | Full-body & hand 3D mesh/pose estimation for `body+face` mode | [Download](https://huggingface.co/Comfy-Org/sam-3d-body/resolve/main/detection/sam_3d_body_dinov3_bf16.safetensors) |

**Expected Folder Layout**:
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

## Example Workflows
<img src="https://github.com/user-attachments/assets/b79bd5d3-f7fa-4e92-9573-ed84f04f87be" alt="ComfyUI-GNM Video-to-3D Facial Motion Guide Workflow" width="95%" />

- `01_gnm_head_basic.json`: 1-node `GNM (Face)` + `GNM Render` (`gnm_studio`, `normals`, `DEPTH`).
- `02_gnm_retarget_and_swap.json`: Driving video → target portrait identity & pose retargeting (`GNM` + `GNM Remix` + `GNM Render`).
- `03_gnm_h3_face_motion_guide.json`: One-step driving video → `gnm_studio` black-background 3D head guide video for MiniMax H3.
- `04_gnm_with_rmbg_ecosystem.json`: 1038lab ecosystem workflow pairing `ComfyUI-GNM` with `ComfyUI-RMBG`.
- `05_gnm_body_and_face.json`: Full-body + face `GNM (Body + Face)` (`mhr_merge`, `studio_clay`) workflow.
- `06_gnm_sam3_rmbg_tracking.json`: `ComfyUI-RMBG` SAM 3.1 text-prompt subject masking → `GNM` target-locked tracking & `head_cutout`.
- `07_gnm_to_minimax_h3.json`: Complete end-to-end `GNM` → native ComfyUI `MiniMaxH3ReferenceToVideo` AV generation workflow.
- `08_gnm_texture_bake_and_cache.json`: `GNM` → `GNM Data Cache` (`.gnm.npz` archive) → `GNM Texture Bake` (1024×1024 UV texture preview) → `GNM Render` (`textured_uv` + `overlay`).

---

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
