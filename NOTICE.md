# Notice

The code in this extension is new and MIT-licensed (see LICENSE). It
implements methods published by others, and uses their calibration numbers:

| Method | Source | Licence |
|---|---|---|
| TeaCache | [ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache), [welltop-cn/ComfyUI-TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache). The rescaling coefficients in `lib_speedcache/core.py` (Flux, Lumina 2, Wan 2.1) are theirs. | Apache-2.0 |
| First-Block Cache | [chengzeyi/Comfy-WaveSpeed](https://github.com/chengzeyi/Comfy-WaveSpeed): which block to compare, and the SDXL / Flux thresholds. | MIT |
| DeepCache | [horseee/DeepCache](https://github.com/horseee/DeepCache) (Ma, Fang, Wang, CVPR 2024). | Apache-2.0 |

Papers: Liu et al., "Timestep Embedding Tells: It's Time to Cache for Video
Diffusion Model" (TeaCache, 2024); Ma et al., "DeepCache: Accelerating
Diffusion Models for Free" (CVPR 2024).
