# Model Selection, Parameter Tuning & Physical Red Lines

## 1. Mainstream Open-Source Models Used

| Role | Model / Tool | License | When to Use |
| :--- | :--- | :--- | :--- |
| **General Realistic SR** | `4x-UltraSharp` / `RealESRGAN_x4plus` / `realesr-general-x4v3` | Open / BSD-3-Clause | Fast, crisp enlargement with zero semantic hallucination. Ideal for product photos, landscapes, and batch folders. |
| **Anime & Illustration SR** | `RealESRGAN_x4plus_anime_6B` | BSD-3-Clause | Cel-shaded anime, digital illustrations, stickers/memes. Never apply realistic models to anime (causes rough grain and dirty lineart). |
| **Face Restoration (Default)** | `CodeFormer` | Non-commercial research | Best face fidelity control via `--fidelity w` (`0.0` = heavy redraw/beautify, `1.0` = strict identity). Sweet spot: **`w = 0.75`** blended at **`0.65`** with the upscaled base. |
| **Face Restoration (Commercial-Friendly)** | `GFPGAN v1.4` | Apache-2.0 (with third-party terms) | Fast fallback when commercial-friendly licensing is required; tends to smooth skin more aggressively. |
| **B&W Photo Colorization** | `DDColor` (`piddnad/DDColor`, Alibaba DAMO) | Apache-2.0 | Natural semantic colorization for vintage B&W photos. Runs standalone via `scripts/infer.py --model_name ddcolor_modelscope` without legacy `basicsr`. |
| **Diffusion Texture Reconstruction** | `SeedVR2 3B FP8` (ByteDance-Seed, via `numz/ComfyUI-SeedVR2_VideoUpscaler`) | Apache-2.0 | One-step DiT diffusion on `L4 (24GB)`. Reconstructs realistic pores, hair strands, fabric weaves on severely blurry vintage/low-res photos. |
| **Zero-Crash Loader** | `spandrel` + `spandrel_extra_arches` | MIT | Replaces legacy `basicsr` / `realesrgan` packages that crash on Python 3.12/3.13 + `torchvision >= 0.17`. |

## 2. Proven Craft Rules

- **Fix the common `CodeFormer` `w` misconception**: In the official `sczhou/CodeFormer` repository, **lower `w` (e.g., `0.1`) prioritizes aggressive quality redraw** (risking identity drift / wax face), while **higher `w` (`0.70–0.85`) preserves authentic identity, wrinkles, and expression**. Always blend restored faces with the upscaled background (`--blend 0.65`) to prevent "sharp face / blurry neck" sticker artifacts.
- **4x → 2x SSAA Supersampling**: When the input image is already medium-resolution (e.g., 600–900px) and you only need a 2× final image, run a 4× model and downsample back to 2× with Lanczos (`--outscale 2`). This suppresses harsh GAN sharpening artifacts. For tiny inputs (≤360px), keep full `--outscale 4`.
- **When NOT to use Colab**: For 1–2 casual photos on a machine with a local GPU, recommend the free open-source desktop app **Upscayl** instead of spinning up a cloud GPU.
- **Unsalvageable motion blur**: Severe handheld night camera shake with long directional streaks cannot be physically inverted by super-resolution models; warn the user early rather than burning compute.

## 3. Physical & Legal Red Lines (Must Warn User)

- **AI super-resolution predicts statistically plausible textures; it cannot recover physically destroyed information.**
- **Never use for forensic evidence, license plates, or unreadable contracts/screenshots**:
  - Severely blurred license plates will be hallucinated into crisp but **wrong** characters (e.g., `8`/`B` turning into `0`, Chinese characters mutating into completely different characters).
  - Unreadable small Chinese/English text and code blocks will turn into sharp, convincing-looking gibberish.
  - Real-world legal precedent: in *State of Washington v. Puloka* (2024), a court excluded AI-upscaled video evidence after forensic experts demonstrated the model synthesized ~16× fabricated pixels.
- If the user asks to recover an unreadable license plate, surveillance face for legal use, or illegible small-print contract/code text, **explicitly refuse to present AI output as ground truth and explain this boundary**.
