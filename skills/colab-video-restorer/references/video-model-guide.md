# Mainstream Open-Source Video Restoration Model & Engineering Guide

Every model and engineering trick below was verified on Google Colab (Python 3.13 + PyTorch 2.x + NVIDIA L4/T4).

## 1. Three Generations of Video Super-Resolution (Which One to Pick)

| Tier / Mode | Model | Typical Speed (L4) | Best Use Case | Strengths & Watch-outs |
| :--- | :--- | :---: | :--- | :--- |
| **Classic Ultra-Fast** (`--mode upscale --sr-model x4v3`) | `Real-ESRGAN` (`realesr-general-x4v3`) via `spandrel` + `h264_nvenc` | **~9.2 FPS** (~70 MB VRAM) | Quick clean-up of moderately compressed clips, T4 low-budget jobs | Zero disk png bloat via FFmpeg memory pipe; tends to over-smooth fine skin/cloth textures and can flicker on intricate repeating patterns |
| **Classic Sharp** (`--mode upscale --sr-model ultrasharp`) | `4x-UltraSharp` via `spandrel` | ~1.5–3 FPS | Crisp edges, architecture, static-camera footage, 4x→2x SSAA downscaling | Very sharp detail recovery; prone to slight crunchy over-sharpening—pair with `--film-grain` for natural look |
| **2026 Streaming Diffusion** (`--mode diffusion --engine flashvsr`) | `OpenImagingLab/FlashVSR_Plus` (`turbo` + pure-Triton `operators/flashvsr_attn`) | **~0.9–1.04 FPS** | **Best overall balance** for blurry real-world footage, vintage DV/VHS after `bwdif`, longer clips | Temporal consistency + realistic eyes/skin without harsh CNN ringing. **Key Colab trick**: `pip install -e operators/flashvsr_attn --no-deps` unlocks pure-Triton sparse attention with ZERO C++ compile; dimensions MUST be divisible by `128` (handled automatically by this skill, then Lanczos-rescaled cleanly to exact target aspect ratio) |
| **2026 One-Step Diffusion** (`--mode diffusion --engine seedvr2`) | ByteDance `SeedVR2 3B FP8` (`numz/ComfyUI-SeedVR2_VideoUpscaler`) | ~0.25–0.4 FPS | Severely degraded short clips needing maximum realistic texture & fabric recovery | Strongest realistic micro-texture reconstruction. `--batch_size` MUST satisfy `4n+1` (e.g. `5`, `13`, `17`) with `--color_correction lab`. **Never feed blurry PPT/Chinese/code text**—diffusion will hallucinate alien characters! |
| **Meeting / Lecture Rescue** (`--mode meeting-ppt`) | `FFmpeg` CFR lock + optional `CodeFormer` (`w=0.75, blend=0.65`) + crisp PPT overlay | Fast on T4/L4 | 360p VFR Zoom/Teams/Tencent Meeting recordings with blurry slides + webcam | Fixes VFR audio-video drift first, restores speaker face naturally without waxy skin (`w=0.75`), and composites original crisp PPT without AI text corruption |
| **Smooth 2× Frame Interpolation** (`--mode interpolate`) | `Practical-RIFE v4.25` (`Bash2X/RIFE-Models` full package) | **~35–40 FPS** (72→143 frames in 1.8s on L4) | Doubling 24→48fps or 30→60fps for smooth motion/B-roll | **Mandatory scene-cut detection** (`--scene-threshold 28.0`) prevents double-exposure ghosting across hard cuts. Avoid forcing 60fps on nostalgic cinema/vintage film unless you specifically want a hyper-smooth look |

## 2. Five Hidden Video Engineering Pitfalls (Handled Automatically by This Skill)

1. **VFR Audio-Video Drift**: Phone and meeting recordings often use Variable Frame Rate (e.g., `r_fps=60.0` vs `avg_fps=19.41`). Naive frame extraction and re-muxing at fixed 24fps causes **~18% drift** (5+ minutes out of sync on a 30-min recording!). Always run `-fps_mode cfr -r <fps> -vf fps=<fps> -af aresample=async=1000:first_pts=0` first.
2. **480i/576i Interlaced Zebra Stripes**: Old DV/VHS tapes store alternating odd/even scanlines (`field_order=tt/bb`). Feeding them directly into AI upscalers bakes horizontal combing teeth into permanent jagged zebra stripes and bloats file size nearly **3×**. Always deinterlace FIRST with `bwdif=mode=send_frame,hqdn3d=1.5:1.5:3:3`.
3. **Zero-Disk FFmpeg Memory Pipe**: Never dump 30,000 uncompressed 4K PNGs to Colab's ephemeral disk. Stream raw RGB frames directly between `ffmpeg` decode → GPU PyTorch inference → `ffmpeg` encode in RAM.
4. **BT.601 vs BT.709 Washed-Out Color Trap**: HD players expect `BT.709`, while naive FFmpeg pipes often default to `BT.601` or omit color tags, turning skin tones sickly and washing out blacks. Always enforce `scale=out_color_matrix=bt709:out_range=tv,format=yuv420p` plus `-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv`.
5. **Half-Resolution Film Grain (`--film-grain`)**: Classic upscalers can leave skin and skies overly smooth ("AI wax/plastic look"). Generating temporal noise at half resolution and compositing via `blend=all_mode=grainmerge` restores organic cinema grain without ringing.

## 3. Upstream Licenses

- `Real-ESRGAN`: BSD-3-Clause
- `4x-UltraSharp`: Open community ESRGAN weights (CC0 / permissive community release)
- `FlashVSR+` (`OpenImagingLab/FlashVSR_Plus`): Apache-2.0
- `SeedVR2` (`ByteDance-Seed` / `numz` CLI): Apache-2.0
- `Practical-RIFE` (`hzwer`): MIT
- `spandrel`: MIT
- `CodeFormer` (S-Lab, NTU): **Non-commercial research license** (for strictly commercial face restoration in meetings, omit `--crop-box` face redraw or use pure `FlashVSR+` / `SeedVR2`)
