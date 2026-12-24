---
name: colab-image-restorer
description: >
  Restore, upscale, enhance faces, and colorize blurry images or full folders on Google Colab GPUs (T4/L4)
  via google-colab-cli using mainstream open-source models (Real-ESRGAN, 4x-UltraSharp, CodeFormer, GFPGAN,
  Alibaba DDColor, ByteDance SeedVR2 3B FP8). Includes automatic environment inspection & guided install,
  input triage, cross-platform auto-shutdown fuse, before/after comparison boards, and verified zero-CU shutdown.
  Use when the user wants to upscale blurry photos, restore & colorize old black-and-white family photos,
  enhance anime wallpapers, or batch-restore a folder of compressed images using Google Colab.
---

# Colab Image Restorer

Turn a user's Google Colab GPU (`T4` / `L4`) into a one-command, safe, reproducible image restoration pipeline using mainstream open-source models—with zero legacy `basicsr` crashes on Python 3.12/3.13.

## Quick Input / Output Contract

- **Supported Inputs** (`--input`):
  - A single image file OR a folder of images (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff`).
- **5 Built-in Modes** (`--mode`):
  - `old-photo`: Vintage / blurry B&W or faded portrait restoration (`4x-UltraSharp` + `CodeFormer w=0.75 blend=0.65`, plus optional `--colorize` via Alibaba `DDColor`, or `--engine seedvr2` for heavy texture reconstruction).
  - `portrait`: Blurry human portrait restoration with identity preservation (`--fidelity 0.75 --blend 0.65`, or `--face-model gfpgan` for commercial-friendly Apache-2.0 usage).
  - `upscale`: General real-world photos, landscapes, architecture, or product shots (`4x-UltraSharp` default, `RealESRGAN_x4plus`, or `--engine seedvr2`; supports `--outscale 2` for 4x→2x SSAA supersampling).
  - `anime`: Illustrations, anime frames, stickers/memes (strictly uses `RealESRGAN_x4plus_anime_6B` to prevent dirty edges).
  - `batch`: Full-directory automated restoration for dozens of compressed photos in one GPU session.
- **Guaranteed Outputs** (saved into `--output-dir`, default `./colab_restored_<timestamp>/`):
  - `restored/`: Full-resolution restored `.png` files preserving relative filenames.
  - `compare_preview.png`: Clean before/after side-by-side comparison board with zoomed detail crops.
  - `session_log.ipynb`: Exported Colab notebook preserving commands and logs.
  - `run_report.json`: Per-image timing, GPU info, start/end compute-unit balance, and verified zero-assignment shutdown status.

---

## Step-by-Step Execution Protocol

Locate `{skillDir}` = the directory containing this `SKILL.md`. Always quote paths in shell commands.

### Step 1: Environment Check & Guided Installation (Mandatory First Step)

Run the non-destructive environment inspector first:

```bash
python "{skillDir}/scripts/check_env.py" --json
```

Inspect the returned JSON carefully:
1. **If any dependency is missing** (`python >= 3.10`, `Pillow`, `numpy`, `uv`, or `google-colab-cli`):
   - **Do NOT silently install software.** Show the user a concise checklist of what is missing and the exact install commands (`pip install pillow numpy`, installing `uv`, and `uv tool install google-colab-cli`), and ask for confirmation before running them.
   - After installing `google-colab-cli`, verify `colab --help` resolves on `PATH` (check `~/.local/bin` if needed).
2. **If `colab_authenticated` is `false`**:
   - Instruct the user to run `colab usage` (or run it once so the browser OAuth page opens) and **explicitly remind them to sign in with the Google account that holds their Colab compute units / Google AI subscription**. Never ask for passwords or cookies.
3. **If `active_assignments > 0`**:
   - Warn the user that existing Colab sessions are currently burning compute units; do NOT stop unrelated sessions without asking.
4. **If `balance_cu` is `0` or unreadable**:
   - Pause and confirm the signed-in account before proceeding.

### Step 2: Input Triage & Red-Line Gate (Zero GPU Cost)

Read `{skillDir}/references/model-guide.md` and `{skillDir}/references/colab-safety-rules.md`, then inspect the user's input image(s):

```bash
python "{skillDir}/scripts/inspect_images.py" "<user_input_path>" --json
```

Apply these checks before spending any GPU compute:
1. **Physical & Legal Red Line**: If the user wants to recover an unreadable license plate, surveillance evidence, or illegible small-print contract/code text, **stop and explain that AI super-resolution hallucinates plausible-looking fake characters and cannot physically recover destroyed pixels** (cite *State of Washington v. Puloka*, 2024). Only proceed if the user explicitly wants an educational demonstration labeled as synthetic.
2. **Casual Local Alternative Check**: If the user only has 1–2 moderately blurry regular photos (no colorization or heavy diffusion needed), briefly mention they can also use the free offline desktop tool **Upscayl** locally; proceed with Colab if they prefer cloud GPU quality or batch automation.
3. **Auto-Select Mode & GPU**:
   - Classic modes (`upscale`, `anime`, `portrait`, `old-photo`, `batch` with `--engine classic`): **`--gpu T4`** is usually instant and costs half as much (`~1.24 CU/hr`, <2.5 GB VRAM); `--gpu L4` is even faster (`~1s/image`).
   - Heavy diffusion (`--engine seedvr2`): requires **`--gpu L4`** (`24 GB VRAM`, runs `SeedVR2 3B FP8`).
   - Never request `A100` / `G4` / `--high-mem` without asking the user first.
   - If the input is a large batch (`> 10` images), run `--smoke` on 1 image first to verify visual quality before running the full directory.

### Step 3: Execute End-to-End Restoration (Auto Fuse + Remote Run + Verified Shutdown)

Use the unified orchestrator `{skillDir}/scripts/run_colab_restore.py`. It automatically enforces every rule in `references/colab-safety-rules.md`:
- Records starting `colab usage` balance;
- Arms the cross-platform failsafe fuse (`scripts/colab_fuse.py`, detached Windows Scheduled Task or detached POSIX timer) so GPUs shut down even if the agent crashes;
- Uses an isolated session name (`-s`) and state file (`--config`) with `COLAB_CLI_ASSIGN_RETRIES=0`;
- Uploads inputs cleanly (normalizing Windows backslashes inside ZIP archives);
- Installs lightweight Python 3.12/3.13-safe dependencies (`spandrel`, `spandrel_extra_arches`, `facexlib`, etc.) in ~3 seconds—zero legacy `basicsr` crashes;
- Runs `scripts/remote_restore.py` on Colab GPU with `--timeout 900`;
- Downloads restored outputs, exports `session_log.ipynb`, and renders `compare_preview.png`;
- **Unconditionally stops the Colab session in a `try...finally` block**, verifies `Active assignments: 0` & `Usage rate: 0.00/hr`, and cancels the failsafe fuse once zero is confirmed.

#### Common Command Templates

```bash
# 1. Old B&W portrait -> High-res + CodeFormer (w=0.75, 65% blend) + Alibaba DDColor colorization (T4 fast & cheap)
python "{skillDir}/scripts/run_colab_restore.py" \
  --input "<path/to/old_photo.jpg>" \
  --mode old-photo --colorize --gpu T4 \
  --output-dir "<output_dir>"

# 2. Severely blurry vintage photo -> ByteDance SeedVR2 3B FP8 diffusion + DDColor colorization (L4 24GB)
python "{skillDir}/scripts/run_colab_restore.py" \
  --input "<path/to/heavy_blur.jpg>" \
  --mode old-photo --engine seedvr2 --colorize --gpu L4 \
  --output-dir "<output_dir>"

# 3. Blurry human portrait -> Identity-safe restoration (adjust --fidelity 0.70-0.85, --blend 0.5-0.75)
python "{skillDir}/scripts/run_colab_restore.py" \
  --input "<path/to/portrait.jpg>" \
  --mode portrait --fidelity 0.75 --blend 0.65 --gpu T4 \
  --output-dir "<output_dir>"

# 4. Anime / illustration -> Clean lineart (use --outscale 2 on 600px+ inputs for 4x->2x SSAA)
python "{skillDir}/scripts/run_colab_restore.py" \
  --input "<path/to/anime.jpg>" \
  --mode anime --outscale 4 --gpu T4 \
  --output-dir "<output_dir>"

# 5. Full folder batch restoration (use --smoke first if >10 images)
python "{skillDir}/scripts/run_colab_restore.py" \
  --input "<path/to/folder>" \
  --mode batch --gpu T4 \
  --output-dir "<output_dir>"
```

### Step 4: Visual Inspection & Clear Delivery Report

1. Visually inspect `<output_dir>/compare_preview.png` (if your runtime supports image reading) to check for face artifacts, over-smoothing, color casts, or motion-blur failure.
2. Read `<output_dir>/run_report.json` and report back clearly to the user:
   - Exact paths to restored files, `compare_preview.png`, and `session_log.ipynb`;
   - Models used, GPU type, total runtime, and compute units spent (`start_cu → end_cu`);
   - Confirmation that `Active assignments: 0` and the failsafe fuse was disarmed;
   - Reminder that Colab balance display has a slight delay (a quick `colab usage` check 5–10 minutes later shows the final settled balance), plus license note if `CodeFormer` (non-commercial) was used.

---

## Failsafe Fuse Manual Commands (If Interrupted Mid-Run)

```bash
python "{skillDir}/scripts/colab_fuse.py" --status   # Check armed fuses and recent shutdown logs
python "{skillDir}/scripts/colab_fuse.py" --now      # Emergency stop all Colab sessions & verify zero
python "{skillDir}/scripts/colab_fuse.py" --cancel   # Disarm scheduled fuse after manual verification
```
