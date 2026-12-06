# Teveration 2 for ComfyUI

Four nodes, category **Teveration**:

| Node | Inputs | Outputs |
|---|---|---|
| Teveration Loader | device (auto, cuda, vulkan, cpu), vision | TEVERATION |
| Teveration Text to Image | model, prompt, seed, batch size | IMAGE (512 x 512) |
| Teveration Image to Image | model, image, task (hed, depth, colorize, anime, ghibli, watercolor), seed, caption | IMAGE (512 x 512) |
| Teveration Dense Prediction | model, image | segmentation, depth and normals as IMAGE; depth as MASK (1 = near) |

## Install

Copy this folder to `ComfyUI/custom_nodes/ComfyUI-Teveration`, together with the engine binding:

```bash
git clone https://github.com/DmitrofNETDev/Teveration-2
mkdir ComfyUI/custom_nodes/ComfyUI-Teveration
cp Teveration-2/comfyui/__init__.py ComfyUI/custom_nodes/ComfyUI-Teveration/
cp Teveration-2/teveration/engine.py ComfyUI/custom_nodes/ComfyUI-Teveration/teveration_engine.py
```

Restart ComfyUI. On first use the loader downloads the model (2.8 GB, to `ComfyUI/models/teveration`) and the engine for
your machine. No Python packages are needed beyond what ComfyUI has. The model does not run in ComfyUI's PyTorch: it
runs in the Teveration engine, which keeps the weights packed.

`workflow_api.json` in this folder is an example in ComfyUI's API format that uses every node (drop it on the canvas, or
post it to `/prompt`; it expects the three pictures of `assets/inputs` in `ComfyUI/input` with a `teveration_` prefix).
`tests/comfyui_run.py` runs exactly this workflow in a headless ComfyUI and checks the seven pictures it saves.
