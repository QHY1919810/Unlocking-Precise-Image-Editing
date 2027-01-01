# PIECE — Unlocking Precise Image Editing in Diffusion Models

**Haoyu Qiu · Zhejiang University · Research manuscript, 2027**

## Abstract

PIECE (Precise Image Editing through a Chain of Experiments) adapts the denoising program of a frozen diffusion editor to each request. In each Chain of Experiments (CoE), a coding agent inspects a result, diagnoses local errors and tests a revised program from the same initial noise. It can rearrange features, steer denoiser activations and optimize latents through the decoder.

Each full trial follows a single 28-step trajectory with Qwen-Image-Edit-2511. Edited pixels cannot re-enter generation and the final decoded image receives no retouching. The 31 December 2026 replay study covers 470 requests across VeriEdit-Bench and PaintBench, with detailed measurements of geometry, color and boundaries. The paired comparison includes additional computation and adaptive stopping.

[Project and examples](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/) · [Method](https://github.com/QHY1919810/Unlocking-Precise-Image-Editing/blob/main/docs/method.md) · [BibTeX](https://qhy1919810.github.io/Unlocking-Precise-Image-Editing/piece.bib) · [Public implementation](https://github.com/QHY1919810/Unlocking-Precise-Image-Editing)
