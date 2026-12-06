"""Teveration 2 as a diffusers pipeline.

    from diffusers import DiffusionPipeline
    pipe = DiffusionPipeline.from_pretrained("DmitrofNET/Teveration-2", custom_pipeline="DmitrofNET/Teveration-2", trust_remote_code=True)
    image = pipe("A lighthouse on a rocky cliff under a stormy sky.", seed=0).images[0]
    image = pipe(image=photo, task="ghibli").images[0]                 # hed, depth, colorize, anime, ghibli, watercolor
    maps = pipe.dense_predict(photo)                                   # {"seg", "depth", "normal"}

The pipeline holds no PyTorch modules: the model runs in the Teveration engine (GGUF, weights packed in memory), which is
downloaded for this machine on first use. `pipe.to(...)` is accepted and ignored; choose the device with
`pipe.set_device("auto" | "cuda" | "vulkan" | "cpu")` before the first call.
"""
import numpy as np
from diffusers import DiffusionPipeline
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput

# <engine>
from teveration.engine import Teveration, local_model
# </engine>


class TeverationPipeline(DiffusionPipeline):
    def __init__(self):
        super().__init__()
        self._engine, self._device, self._model_dir, self._quality = None, "auto", None, "full"

    def set_device(self, device="auto", model_dir=None, quality="full"):
        """device: auto, cuda, vulkan or cpu; quality: full, t2i, fast or t2i-fast (which of the four files)"""
        self._device, self._model_dir, self._quality = device, model_dir, quality
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        return self

    @property
    def engine(self):
        if self._engine is None:
            folder = self._model_dir or local_model(getattr(self.config, "_name_or_path", None))
            self._engine = Teveration(model=folder, device=self._device, quality=self._quality)
        return self._engine

    def to(self, *args, **kwargs):                   # nothing lives in PyTorch
        return self

    def __call__(self, prompt=None, image=None, task=None, num_images_per_prompt=1, seed=None, generator=None, output_type="pil",
                 return_dict=True, **unused):
        """text-to-image: prompt (str or list). image-to-image: image + task (+ prompt as the caption for hed / depth).
        seed: int; or generator: a torch.Generator whose state gives the seed. output_type: "pil" or "np"."""
        if seed is None:
            if generator is not None:
                import torch
                seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=generator).item())
            else:
                seed = int(np.random.randint(0, 2 ** 31 - 1))
        if image is not None:
            assert task is not None, "image-to-image needs task= (hed, depth, colorize, anime, ghibli, watercolor)"
            caption = prompt if isinstance(prompt, str) else (prompt[0] if prompt else "")
            images = self.engine.image_to_image(image, task, captions=caption or "", seed=seed)
        else:
            prompts = [prompt] if isinstance(prompt, str) else list(prompt)
            images = self.engine.text_to_image([p for p in prompts for _ in range(num_images_per_prompt)], seed=seed)
        if output_type == "pil":
            images = self.numpy_to_pil(images.astype(np.float32) / 255.0)
        elif output_type != "np":
            raise ValueError("output_type must be 'pil' or 'np'")
        else:
            images = images.astype(np.float32) / 255.0
        return ImagePipelineOutput(images=images) if return_dict else (images,)

    def dense_predict(self, image):
        """segmentation (13 indoor classes), depth in meters and surface normals of one or more pictures"""
        return self.engine.dense_predict(image)
