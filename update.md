# ComfyUI-GNM Update Log

## V1.0.0 (2026/12/27)
### Unified 5-Node Architecture, GPU Acceleration & Studio Rendering
<img src="https://github.com/user-attachments/assets/d6f129d0-6ae6-40be-9e50-9027489f4089" alt="ComfyUI-GNM Showcase: 9-Expression Multi-Face Capture, Overlay, Normals, and Depth" />

- **Unified `GNM` (`AILab_GNM_Capture`)**: Consolidated `GNM Head` and `GNM Body + Face` into a single mode-switched entry node (`mode: face | body+face`, display name `GNM`, dynamic canvas title `GNM (Face)` / `GNM (Body + Face)`) with mode-filtered `Advanced` UI and dynamic socket visibility in `Advanced_nodes.js`; archived legacy split nodes to `backup/legacy_nodes/`.
- **Pure-PyTorch GPU `.tflite` Executor & Resident Model Cache**: Zero-dependency GPU execution for Google `.tflite` predictors with sequential weight loading, resident model caching (`unload_model` default `False`), and vectorized anatomical loss scheduling for fast image & video fitting.
- **High-Fidelity `mhr_merge` Full-Body Engine**: Native SAM 3D Body (MHR) mesh + seamless GNM Head unified 3D Z-buffer merge (`mhr_merge_v4`), featuring nose/eye face-Z depth alignment, cylindrical neck trim, and `neck_cut = 1.52` (retaining `gnm_body` as optional `body_engine`).
- **Studio Clay & ControlNet Rendering Styles**: Added `studio_clay` (3-point warm porcelain lighting + subtle vignette), `clay_gray`, `mint_clay`, `light_gray` studio background, and standard `#8080FF` camera-space normal map background.
- **Workflows & Localization**: 8 starter workflows (`01`–`08`, including `08_gnm_texture_bake_and_cache.json`), bilingual `README.md` / `README_zh.md`, and 100% 7-locale ComfyUI parity across all 5 active nodes.
<img alt="2026-12-27-21-30-25" src="https://github.com/user-attachments/assets/b9ac26e9-be21-45b4-86de-e76c27641c09" />

## V0.1.0 (2026/12/24)
### Core GNM Head Suite (Pre-Release)
- **5-Node Minimalist Suite**: Added `GNM Head`, `GNM Render`, `GNM Remix & Retarget`, `GNM Texture Bake`, and `GNM Data Cache` with collapsible `Advanced` panels and 1038lab theming.
- **Native PyTorch + LiteRT Performance**: cuBLAS-accelerated head fitting, pure-PyTorch GPU rasterization & UV texture baking (~1s for 1024x1024), and clean CPU XNNPACK `ai-edge-litert` inference without external venvs.
- **3D Rigid-Body Retargeting**: Added head-center pivot compensation for zero-drift portrait pose transfer and automatic single-image retargeting.
- **Unified Model Hub & Localization**: Auto-downloads Apache-2.0 GNM v4 models from `1038lab/GNM` into `ComfyUI/models/gnm/`, with full 7-locale ComfyUI translations (`en`, `zh`, `zh-TW`, `ja`, `ko`, `fr`, `ru`) and 4 starter workflows.
