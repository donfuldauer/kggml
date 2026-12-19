### New APIs

- **LoRA adapters for image generation** (#411): `DiffusionGenerationParams.loras` takes up to 16 `DiffusionLora(path, weight)` files (`.safetensors`, `.ckpt`, GGUF; kohya / diffusers / ComfyUI layouts) per generation, and `DiffusionEngineOptions.loraApplyMode` (`AUTO`, `MERGE`, `RUNTIME`) chooses whether they are merged into the weights or applied during sampling. A missing, empty or oversized file, a LoRA for another model architecture or one whose shapes do not fit the model throws `InvalidInputException` naming the file instead of being silently ignored or aborting the process. Experimental API.
- The showcase's Diffusion Studio has a LoRA file field and strength slider (#411).
