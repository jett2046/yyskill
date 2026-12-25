---
name: colab-video-restorer
description: >
  Restore, upscale, deinterlace, denoise, and frame-interpolate low-resolution or vintage videos on Google Colab GPUs
  (T4/L4) via google-colab-cli using mainstream open-source models (Real-ESRGAN, 4x-UltraSharp, OpenImagingLab FlashVSR+
  Triton, ByteDance SeedVR2 3B FP8, CodeFormer, Practical-RIFE v4.25, FFmpeg). Includes automatic environment inspection
  & guided install, VFR/480i video triage, zero-disk FFmpeg memory piping, BT.709 color lock, half-res film grain,
  cross-platform auto-shutdown fuse, before/after preview boards, and verified zero-CU shutdown.
  Use when the user wants to upscale blurry videos, rescue 480i interlaced DV/VHS tapes, fix 360p VFR conference/PPT
  recordings, or smoothly interpolate 24/30fps clips to 48/60fps without scene-cut ghosting on Google Colab.
---

# Colab Video Restorer

Turn a user's Google Colab GPU (`T4` / `L4`) into a one-command, safe, reproducible video restoration pipeline using mainstream open-source models—solving VFR audio drift, 480i zebra-stripe combing, BT.601 color washout, `basicsr` Python 3.13 crashes, `FlashVSR+` Triton setup, and RIFE hard-cut ghosting out of the box.

## Quick Input / Output Contract

- **Supported Inputs** (`--input`):
  - A single video file (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.ts`, `.m2ts`, `.flv`) OR a folder of videos.
  - Optional `--ppt-overlay <image>` + `--crop-box x,y,w,h` + `--overlay-pos x,y` for `meeting-ppt` double-track restoration.
- **5 Built-in Modes** (`--mode`):
  - `upscale`: Fast zero-hallucination classic SR (`Real-ESRGAN x4v3` or `4x-UltraSharp` via `spandrel` + FFmpeg zero-disk memory pipe + BT.709 lock + optional `--film-grain`). Runs smoothly on `T4` or `L4`.
  - `diffusion`: 2026 temporally consistent video diffusion (`--engine flashvsr` default: `OpenImagingLab/FlashVSR_Plus` with in-tree pure-Triton `operators/flashvsr_attn` at ~1 FPS on L4 and automatic 128-divisible dimension handling; OR `--engine seedvr2`: ByteDance `SeedVR2 3B FP8` with automatic `4n+1` batch sizing and `lab` color correction). Requires **`--gpu L4`**.
  - `deinterlace`: Vintage 480i/576i DV/VHS rescue (`bwdif=mode=send_frame` + light `hqdn3d` BEFORE AI SR, preventing permanent baked-in zebra stripes; pairs with `--engine classic` 4x→2x SSAA or `--engine flashvsr`).
  - `meeting-ppt`: Blurry VFR conference/lecture rescue (mandatory VFR→CFR lock + `aresample=async=1000:first_pts=0` audio sync + optional webcam-only `CodeFormer w=0.75 blend=0.65` + crisp original PPT double-track overlay so Chinese/code text is never hallucinated).
  - `interpolate`: Smooth 2× frame interpolation via `Practical-RIFE v4.25` with **mandatory scene-change detection** (`--scene-threshold 28.0`) preventing hard-cut double-exposure ghosting.
- **Guaranteed Outputs** (saved into `--output-dir`, default `./colab_video_restored_<timestamp>/`):
  - `restored/`: BT.709-tagged `.mp4` videos with original audio cleanly preserved.
  - `compare_preview.png`: Synchronized before/after full-frame + zoomed-crop visual inspection board.
  - `session_log.ipynb`: Exported Colab notebook preserving commands and logs.
  - `run_report.json`: Video triage, per-file timing/throughput, GPU info, start/end CU balance, and verified zero-assignment shutdown status.

---

## Step-by-Step Execution Protocol

Locate `{skillDir}` = the directory containing this `SKILL.md`. Always quote paths in shell commands.

### Step 1: Environment Check & Guided Installation (Mandatory First Step)

Run the non-destructive environment inspector first:

```bash
python "{skillDir}/scripts/check_env.py" --json
```

Inspect the returned JSON carefully:
1. **If any dependency is missing** (`python >= 3.10`, `ffmpeg`, `ffprobe`, `Pillow`, `numpy`, `uv`, or `google-colab-cli`):
   - **Do NOT silently install software.** Present a concise missing checklist with the exact install commands and ask the user for confirmation before running them.
2. **If `colab_authenticated` is `false`**:
   - Instruct the user to run `colab usage` and **sign in with the Google account that holds their Colab compute units / Google AI subscription**. Never ask for passwords or cookies.
3. **If `active_assignments > 0`**:
   - Warn the user about running Colab sessions currently burning compute units; never terminate unrelated sessions without asking.

### Step 2: Video Triage & Red-Line Gate (Zero GPU Cost)

Read `{skillDir}/references/video-model-guide.md` and `{skillDir}/references/colab-safety-rules.md`, then inspect the input video(s) locally before allocating any GPU:

```bash
python "{skillDir}/scripts/inspect_video.py" "<user_input_path>" --json
```

Apply these engineering gates BEFORE spending GPU compute:
1. **Physical & Legal Red Line**: If the user wants to read an illegible dashcam/CCTV license plate or blurry small-print contract/code text, **stop and explain that AI video SR fabricates plausible-looking fake characters and cannot physically recover destroyed pixels**. For meeting/lecture PPT recordings, enforce the **double-track PPT overlay** (`--mode meeting-ppt`) rather than feeding text to diffusion models.
2. **Automatic Preprocessing Prescription**:
   - If `vfr_detected: true` (`r_fps` diverges from `avg_fps` or frame durations jitter): automatically lock CFR (`-fps_mode cfr`) + `aresample=async=1000:first_pts=0` before frame processing (otherwise a 30-min VFR clip drifts by minutes!).
   - If `interlaced: true` (`field_order=tt/bb` or `idet` interlaced frames detected): automatically switch to `--mode deinterlace` (or pass `--deinterlace`) so `bwdif` runs BEFORE AI SR.
3. **Smoke-Test First on Heavy/Long Clips**:
   - If the video is longer than 30 seconds or using `diffusion` (`FlashVSR+` / `SeedVR2`) for the first time, run **`--smoke`** first (processes only the first 2 seconds) to verify visual fidelity, speed, and color accuracy before running the full clip.
   - For videos longer than 3 minutes, split into 2–3 minute chunks locally first to stay safe against ephemeral VM disconnects.
4. **GPU Selection**:
   - `upscale` / `interpolate` / classic `deinterlace` / `meeting-ppt`: **`--gpu T4`** works well (~1.24 CU/hr); **`--gpu L4`** runs faster with NVENC (~2.33 CU/hr).
   - `diffusion` (`FlashVSR+` / `SeedVR2 3B FP8`): requires **`--gpu L4`** (`24 GB VRAM`).
   - Never request `A100` / `G4` / `--high-mem` without asking the user first.
5. **No-Colab Local Alternative Note**: If the user does not have Colab compute units and has a local NVIDIA/AMD GPU, mention free open-source **[Video2X](https://github.com/k4yt3x/video2x)** (`Real-ESRGAN` + `RIFE`) for casual local runs.

### Step 3: Execute End-to-End Video Restoration (Detached Remote Run + Auto Fuse + Verified Shutdown)

Use the unified orchestrator `{skillDir}/scripts/run_colab_video_restore.py`. It automatically enforces every rule in `references/colab-safety-rules.md`:
- Records starting `colab usage` balance & arms the cross-platform failsafe fuse (`scripts/colab_fuse.py`);
- Provisions an isolated session (`-s` + `--config` + `COLAB_CLI_ASSIGN_RETRIES=0`);
- Uploads inputs and `scripts/remote_video_restore.py`;
- Launches remote GPU processing **detached** via `colab exec -f` and polls cleanly until done (zero stdin hang, zero 30s idle timeout crash on multi-minute video diffusion!);
- Downloads BT.709-locked outputs + `session_log.ipynb`, and locally renders `compare_preview.png`;
- **Unconditionally stops the Colab session in `try...finally`**, double-verifies `Active assignments: 0` & `Usage rate: 0.00/hr`, and disarms the fuse once zero is confirmed.

#### Common Command Templates

```bash
# 1. 2-second smoke test with FlashVSR+ (pure Triton, zero C++ compile, L4 24GB)
python "{skillDir}/scripts/run_colab_video_restore.py" \
  --input "<path/to/blurry_clip.mp4>" \
  --mode diffusion --engine flashvsr --target-height 720 --gpu L4 --smoke \
  --output-dir "<output_dir>"

# 2. Full restoration with ByteDance SeedVR2 3B FP8 (heavy texture recovery, L4 24GB)
python "{skillDir}/scripts/run_colab_video_restore.py" \
  --input "<path/to/old_clip.mp4>" \
  --mode diffusion --engine seedvr2 --target-height 720 --gpu L4 \
  --output-dir "<output_dir>"

# 3. Fast zero-hallucination classic SR + half-res film grain (T4 or L4)
python "{skillDir}/scripts/run_colab_video_restore.py" \
  --input "<path/to/clip.mp4>" \
  --mode upscale --sr-model ultrasharp --target-height 1080 --film-grain --gpu T4 \
  --output-dir "<output_dir>"

# 4. Old 480i interlaced DV/VHS rescue (bwdif deinterlace -> FlashVSR+ or 4x->2x SSAA)
python "{skillDir}/scripts/run_colab_video_restore.py" \
  --input "<path/to/old_dv_480i.mp4>" \
  --mode deinterlace --engine flashvsr --target-height 960 --gpu L4 \
  --output-dir "<output_dir>"

# 5. Blurry 360p VFR meeting + PPT double-track rescue (CodeFormer w=0.75 + original PPT overlay)
python "{skillDir}/scripts/run_colab_video_restore.py" \
  --input "<path/to/meeting_vfr.mp4>" \
  --mode meeting-ppt --cfr-fps 24 --fidelity 0.75 --blend 0.65 \
  --ppt-overlay "<path/to/clean_ppt_720p.png>" --crop-box 440,85,188,175 --overlay-pos 880,170 --overlay-size 376,350 \
  --gpu T4 --output-dir "<output_dir>"

# 6. Smooth 2x frame interpolation via Practical-RIFE v4.25 with hard-cut protection
python "{skillDir}/scripts/run_colab_video_restore.py" \
  --input "<path/to/24fps_clip.mp4>" \
  --mode interpolate --scene-threshold 28.0 --gpu T4 \
  --output-dir "<output_dir>"
```

### Step 4: Visual Inspection & Clear Delivery Report

1. Visually inspect `<output_dir>/compare_preview.png` to check for faces, combing stripes, color cast, or text artifacts.
2. Read `<output_dir>/run_report.json` and clearly report to the user:
   - Exact paths to restored MP4(s), `compare_preview.png`, and `session_log.ipynb`;
   - Models used, GPU type, throughput (FPS), runtime, and compute units spent (`start_cu → end_cu`);
   - Confirmation that `Active assignments: 0` and the failsafe fuse was disarmed (plus reminder to re-check `colab usage` 5–10 minutes later for settled balance and license notice if `CodeFormer` was used).

---

## Failsafe Fuse Manual Commands (If Interrupted Mid-Run)

```bash
python "{skillDir}/scripts/colab_fuse.py" --status   # Check armed fuses and recent logs
python "{skillDir}/scripts/colab_fuse.py" --now      # Emergency stop all Colab sessions & verify zero
python "{skillDir}/scripts/colab_fuse.py" --cancel   # Disarm scheduled fuse after manual check
```
