"""FLUX.2 klein (Apache-2.0) edits pictures for sharing: another hall, other players.

Runs in its own Python environment (share_export.ensure_flux), so that its packages cannot break training.
`check` tells whether that environment is complete. `serve` is started by scene_swap.Flux and reads one JSON object per
line: first {"prompts": [...], "models": folder}, then jobs {"source", "target", "prompt": index, "steps", "start", "seed"}. Every line is
answered by one line. Nothing leaves this computer; only the model is downloaded once.
"""
from __future__ import annotations

import json
import math
import os
import sys

MODEL = "black-forest-labs/FLUX.2-klein-4B"
REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
FILES = ["*/*.json", "*.json", "*/*.jinja", "*/*.txt", "text_encoder/*", "transformer/*", "vae/*"]
REQUIREMENTS = ["torch", "torchvision", "diffusers>=0.43", "transformers>=5", "accelerate", "safetensors", "pillow", "numpy", "huggingface_hub"]
PIXELS = 1_000_000


def working_size(width: int, height: int) -> tuple[int, int]:
    """About a megapixel at most, in the model's steps of 16."""
    scale = min(1.0, math.sqrt(PIXELS / (width * height)))
    return tuple(max(64, round(side * scale / 16) * 16) for side in (width, height))


class Editor:
    def __init__(self, prompts: list[str], models: str = "") -> None:
        import torch
        from diffusers import Flux2KleinPipeline
        from huggingface_hub import snapshot_download

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        folder = snapshot_download(MODEL, revision=REVISION, allow_patterns=FILES, cache_dir=models or None)
        # The texts first and alone: their model is as large as the one that paints.
        reader = Flux2KleinPipeline.from_pretrained(folder, transformer=None, vae=None, torch_dtype=torch.bfloat16).to(self.device)
        with torch.inference_mode():
            self.texts = [reader.encode_prompt(prompt=prompt, device=self.device)[0] for prompt in prompts]
        del reader
        self.free()
        self.pipe = Flux2KleinPipeline.from_pretrained(folder, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    def free(self) -> None:
        """Give back what is no longer needed. Without it the Mac kept 42 GB for a 16 GB model and filled the disk."""
        import gc

        gc.collect()
        if self.device in ("cuda", "mps"):
            getattr(self.torch, self.device).empty_cache()

    def edit(self, source: str, target: str, prompt: int, steps: int, start: int, seed: int) -> None:
        """`start` steps are skipped: then the old picture shows through, and poses and places stay."""
        import numpy as np
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
        from PIL import Image

        torch, pipe = self.torch, self.pipe
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        whole = image.size
        width, height = working_size(*whole)
        image = image.resize((width, height), Image.LANCZOS)
        generator = torch.Generator("cpu").manual_seed(int(seed))
        sigmas = np.linspace(1.0, 1 / steps, steps)[start:]
        latents = None
        with torch.inference_mode():
            if start:
                pixels = pipe.image_processor.preprocess(image, height=height, width=width).to(self.device, pipe.vae.dtype)
                old = pipe._encode_vae_image(image=pixels, generator=generator)
                shift = math.exp(compute_empirical_mu(old.shape[-1] * old.shape[-2], steps))
                share = shift / (shift + 1 / float(sigmas[0]) - 1)  # the scheduler bends the steps the same way
                latents = share * torch.randn(old.shape, generator=generator).to(old) + (1 - share) * old
            result = pipe(image=image, prompt_embeds=self.texts[prompt], width=width, height=height, num_inference_steps=steps, sigmas=sigmas.tolist(),
                          guidance_scale=1.0, latents=latents, generator=generator).images[0]
        result.resize(whole, Image.LANCZOS).save(target)
        latents = None
        self.free()


def serve() -> None:
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)  # libraries print to stdout too
    os.dup2(2, 1)
    editor = None
    for line in sys.stdin:
        try:
            job = json.loads(line)
            if editor is None:
                editor = Editor(**job)
            else:
                editor.edit(**job)
            answer = {"ok": True}
        except Exception as error:  # noqa: BLE001 - the other side decides
            answer = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(answer), file=answers, flush=True)
        if editor is None:
            return


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        import torch  # noqa: F401
        from diffusers import Flux2KleinPipeline  # noqa: F401
    else:
        serve()
