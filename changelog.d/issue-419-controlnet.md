### New APIs

- **ControlNet for diffusion** (#419, experimental): `DiffusionModelFiles(controlNetPath = …)` loads a ControlNet for an SD 1.x, 2.x or XL model, and `DiffusionGenerationParams(control = DiffusionControl(image, strength))` makes the picture follow the structure of a control image (edges, a sketch, a depth map, a pose). It combines with image-to-image, LoRAs, previews and batches. `DiffusionEngineOptions(keepControlNetOnCpu = true)` keeps the ControlNet out of GPU memory. A `control` without a loaded ControlNet throws `InvalidInputException`; a ControlNet that does not fit the model fails the load with `ModelLoadException`.
- **Canny edges** (#419, experimental): `DiffusionImages.cannyEdges(image)` makes the control image of a Canny ControlNet from any RGB picture, without an engine or model.
- C ABI (#419): `kggml_diffusion_context_params` gained `control_net_path` and `keep_control_net_on_cpu`, `kggml_diffusion_generate_params` gained `control_image` and `control_strength` (all appended; initialise the structs with their `*_default_params()`), and `kggml_diffusion_canny_edges()` is new.

### Upgrading

- Only for users of a `0.7.0-SNAPSHOT` build: code compiled against `DiffusionGenerationParams(…, count)` of an earlier snapshot has to be recompiled, because the constructor and `copy` with `count` now also take `control` (#419). Code compiled against a released version keeps working.
