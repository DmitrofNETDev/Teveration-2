"""ComfyUI nodes for Teveration 2.

Install: copy (or clone) this folder into ComfyUI/custom_nodes/ComfyUI-Teveration and restart ComfyUI. On first use the
nodes download the model (2.8 GB, into ComfyUI/models/teveration) and the engine for this machine. Nothing else is needed:
the engine is self-contained and does not use ComfyUI's PyTorch for the model.

Nodes (category "Teveration"):
    Teveration Loader           -> TEVERATION
    Teveration Text to Image    TEVERATION, prompt, seed, batch -> IMAGE
    Teveration Image to Image   TEVERATION, IMAGE, task, caption, seed -> IMAGE
    Teveration Dense Prediction TEVERATION, IMAGE -> segmentation IMAGE, depth IMAGE, normals IMAGE, depth MASK (0 = far, 1 = near)
"""
import os

import numpy as np
import torch

try:
    from .teveration_engine import I2I_TASKS, NYU13, Teveration
except ImportError:                      # used from a checkout of the repository
    from teveration.engine import I2I_TASKS, NYU13, Teveration

PALETTE = np.array([[230, 159, 0], [204, 121, 167], [240, 228, 186], [213, 94, 0], [166, 118, 82], [86, 180, 233], [0, 158, 115],
                    [240, 200, 60], [180, 70, 110], [120, 90, 200], [40, 40, 40], [200, 205, 215], [110, 200, 230]], dtype=np.float32)
_LOADED = {}


def _models_dir():
    try:
        import folder_paths
        return os.path.join(folder_paths.models_dir, "teveration")
    except ImportError:
        return None


def _to_comfy(images_u8):
    return torch.from_numpy(images_u8.astype(np.float32) / 255.0)


def _from_comfy(images):
    return (images.detach().cpu().numpy()[..., :3].clip(0, 1) * 255).round().astype(np.uint8)


class TeverationLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"device": (["auto", "cuda", "vulkan", "cpu"], {"default": "auto"}),
                             "vision": ("BOOLEAN", {"default": True, "tooltip": "needed for image-to-image and dense prediction (0.4 GB)"})}}

    RETURN_TYPES = ("TEVERATION",)
    FUNCTION = "load"
    CATEGORY = "Teveration"

    def load(self, device, vision):
        key = (device, vision)
        if key not in _LOADED:
            for old in list(_LOADED):
                _LOADED.pop(old).close()
            _LOADED[key] = Teveration(model=_models_dir(), device=device, vision=vision)
        return (_LOADED[key],)


class TeverationTextToImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("TEVERATION",),
                             "prompt": ("STRING", {"multiline": True, "default": "A lighthouse on a rocky cliff under a stormy sky."}),
                             "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 62}),
                             "batch_size": ("INT", {"default": 1, "min": 1, "max": 16})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "Teveration"

    def run(self, model, prompt, seed, batch_size):
        return (_to_comfy(model.text_to_image([prompt] * batch_size, seed=seed)),)


class TeverationImageToImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("TEVERATION",), "image": ("IMAGE",),
                             "task": (list(I2I_TASKS), {"default": "colorize"}),
                             "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 62})},
                "optional": {"caption": ("STRING", {"multiline": True, "default": "", "tooltip": "what the picture should show (hed and depth tasks)"})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "Teveration"

    def run(self, model, image, task, seed, caption=""):
        return (_to_comfy(model.image_to_image(_from_comfy(image), task, captions=caption, seed=seed)),)


class TeverationDense:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("TEVERATION",), "image": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("segmentation", "depth", "normals", "depth_mask")
    FUNCTION = "run"
    CATEGORY = "Teveration"

    def run(self, model, image):
        pics = _from_comfy(image)
        r = model.dense_predict(pics)
        seg = (0.85 * PALETTE[r["seg"]] + 0.15 * pics) / 255.0
        d = r["depth"]
        lo, hi = d.min(axis=(1, 2), keepdims=True), d.max(axis=(1, 2), keepdims=True)
        near = 1.0 - (d - lo) / np.maximum(hi - lo, 1e-3)
        return (torch.from_numpy(seg.astype(np.float32)), torch.from_numpy(np.repeat(near[..., None], 3, -1).astype(np.float32)),
                torch.from_numpy(((r["normal"] + 1) / 2).astype(np.float32)), torch.from_numpy(near.astype(np.float32)))


NODE_CLASS_MAPPINGS = {"TeverationLoader": TeverationLoader, "TeverationTextToImage": TeverationTextToImage,
                       "TeverationImageToImage": TeverationImageToImage, "TeverationDense": TeverationDense}
NODE_DISPLAY_NAME_MAPPINGS = {"TeverationLoader": "Teveration Loader", "TeverationTextToImage": "Teveration Text to Image",
                              "TeverationImageToImage": "Teveration Image to Image", "TeverationDense": "Teveration Dense Prediction"}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "NYU13"]
