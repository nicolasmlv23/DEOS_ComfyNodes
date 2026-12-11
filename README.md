# DEOS ComfyUI nodes

Custom nodes and workflows for the DEOS game characters:

- **DEOS_Concept**: keywords (Race, Ethnicity, Class, Clothing, Features, HairColor, HairDetail, Topper) → Qwen3-VL writes the character description → MiniMax H3 Image paints the front + back concept → `output/DEOS/<ID>_front.png` and `<ID>_back.png`.
- **DEOS_Concept_x4**: the same, with 1 to 4 versions (`versions`). Qwen3-VL checks each one and the best is kept. The report goes to `<ID>_qa.txt`, and while testing the rejected fronts are saved too.
- **DEOS_3D**: concept → 4-view model sheet → Hunyuan3D 2 MV high poly → Hi3D refine → LODTailor low poly (30k) → UltraTex textures → normal / AO bake → base rig fit → `output/DEOS/<ID>_rigged.glb`.
- **DEOS_3D_RunComfy**: DEOS_3D with the concept uploaded by hand (the two LoadImage nodes *Front concept* and *Back concept*) and Blender set to `auto`.

## Install

Clone into `ComfyUI/custom_nodes/`. Then install the requirements: `pip install -r requirements.txt` (numpy, scipy, scikit-image, uv).

On the first start, the files in `assets/` are copied into ComfyUI's `input/` folder. These are the sheet templates, the base rig `DEOS_BaseRig_Gen3.blend` and an example concept. A file that is already there is never overwritten.

On the first run of DEOS_3D the pack sets up two things by itself. Both need internet:

- **`_bpy/`**: a Python 3.11 environment with `bpy`, numpy, scipy and scikit-image, made with uv (several minutes). It is used by the low poly clean-up and the rig fit.
- **`_blender/`**: a portable Blender (about 400 MB), downloaded only when Blender is set to `auto` and no `blender` is on the PATH. LODTailor uses it. On Linux, Blender needs these system libraries: `libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libgl1`.

## Node packs

| Pack | Repository | Used by |
|---|---|---|
| ComfyUI core ≥ 0.46 (MiniMax H3, Hunyuan3D, mesh post-process, background removal) | https://github.com/comfyanonymous/ComfyUI | all |
| ComfyUI-QwenVL | https://github.com/1038lab/ComfyUI-QwenVL (llama-cpp-python with CUDA) | Concept |
| Aero-Ex-ComfyUI-Hi3D | https://github.com/Aero-Ex/Aero-Ex-ComfyUI-Hi3D | 3D |
| LODTailor The Mesh Trimmer | https://github.com/Mstafa-awad/LODTailor-The-Mesh-Trimmer-ComfyuiNode | 3D |
| UltraTex | https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes | 3D |
| ComfyUI-GGUF | https://github.com/city96/ComfyUI-GGUF | 3D (UltraTex Flux2 Klein) |
| ComfyUI-Memory-Cleaner | https://github.com/Mstafa-awad/ComfyUI-Memory-Cleaner | 3D |

## Models

| File | Folder | Size | Used by |
|---|---|---|---|
| minimax_h3_image_pruned_int8_convrot.safetensors | diffusion_models | 20 GB | Concept, 3D (sheet) |
| qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors | text_encoders | 15 GB | Concept, 3D (sheet) |
| minimax_h3_image_vae_fp16.safetensors | vae | 1.1 GB | Concept, 3D (sheet) |
| Qwen3VL-8B-Instruct-Q4_K_M.gguf + mmproj-Qwen3VL-8B-Instruct-F16.gguf | LLM/GGUF/Qwen/Qwen3-VL-8B-Instruct-GGUF | 6 GB | Concept |
| birefnet.safetensors | background_removal | – | 3D |
| hunyuan3d-dit-v2-mv_fp16.safetensors | checkpoints | 4.7 GB | 3D |
| hi3d_v1_int8.safetensors | checkpoints | 4.1 GB | 3D |
| dinov2-large.safetensors | clip_vision | 1.2 GB | 3D |
| clip-vit-large-patch14.safetensors | clip_vision | 1.6 GB | 3D |
| flux-2-klein-base-9b-Q4_0.gguf | diffusion_models | 5.4 GB | 3D (UltraTex) |
| flux2-vae.safetensors | vae | 0.3 GB | 3D (UltraTex) |
| Qwen3-8B-Q4_K_M.gguf | text_encoders | 4.8 GB | 3D (UltraTex) |
| ultratex_flux2.safetensors, ultratex_flux2_mr.safetensors | loras | 0.5 GB each | 3D (UltraTex) |
| ultratex_flux2_decoder.pt | ultratex | 0.1 GB | 3D (UltraTex) |

## Outputs

Every file goes to `output/DEOS/` and is named by the character ID:

- **Concept**: `<ID>_front.png`, `<ID>_back.png`, `<ID>_keywords.txt`, `<ID>_description.txt`, `<ID>_llm_raw.txt`, `<ID>_concept_prompt.txt`. The x4 workflow also writes `<ID>_qa.txt`.
- **3D**: `<ID>_sheet.png`, `<ID>_high.glb`, `<ID>_low.glb`, `<ID>_textured.glb`, `<ID>_rigged.glb`.

The GLB files are listed as `3d` outputs, like ComfyUI's SaveGLB node, so the API returns them.
