#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Remote Colab GPU inference engine for colab-image-restorer.
Runs on Google Colab Python 3.12 / 3.13 + PyTorch 2.x with ZERO legacy basicsr dependency crashes.

Supported modes:
  - old-photo : 4x-UltraSharp (or SeedVR2 3B FP8) + optional CodeFormer/GFPGAN + optional Alibaba DDColor
  - portrait  : 4x-UltraSharp + CodeFormer (w=0.75, blend=0.65 default) or GFPGAN v1.4
  - upscale   : 4x-UltraSharp (or RealESRGAN_x4plus / realesr-general-x4v3 / SeedVR2 3B FP8)
  - anime     : RealESRGAN_x4plus_anime_6B (clean anime/illustration edges)
  - batch     : Directory batch restoration using selected model/engine
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def resolve_work_dir(custom_dir: str | None = None) -> Path:
    if custom_dir:
        base = Path(custom_dir).expanduser().resolve()
    elif Path("/content").exists() and os.access("/content", os.W_OK):
        base = Path("/content")
    else:
        base = Path.home() / ".cache" / "colab-image-restorer"
    base.mkdir(parents=True, exist_ok=True)
    return base

MODEL_URLS = {
    "RealESRGAN_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "realesr-general-x4v3.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    "RealESRGAN_x4plus_anime_6B.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    "4x-UltraSharp.pth": "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth",
    "GFPGANv1.4.pth": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
    "codeformer.pth": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
}

MODEL_ALIASES = {
    "ultrasharp": "4x-UltraSharp.pth",
    "x4plus": "RealESRGAN_x4plus.pth",
    "x4v3": "realesr-general-x4v3.pth",
    "anime": "RealESRGAN_x4plus_anime_6B.pth",
}


def download_weight(name: str, weights_dir: Path) -> Path:
    weights_dir.mkdir(parents=True, exist_ok=True)
    dest = weights_dir / name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    url = MODEL_URLS[name]
    print(f"[download] {name} <- {url}", flush=True)
    t0 = time.perf_counter()
    urllib.request.urlretrieve(url, dest)
    print(f"[download] {name} ({dest.stat().st_size/1024/1024:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    return dest


def img_to_tensor(img_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_to_img(t: torch.Tensor) -> np.ndarray:
    arr = t.squeeze(0).detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return np.round(arr * 255.0).astype(np.uint8)


def load_spandrel(weight_name: str, device: torch.device, weights_dir: Path):
    import spandrel
    import spandrel_extra_arches

    spandrel_extra_arches.install(ignore_duplicates=True)
    desc = spandrel.ModelLoader(device=device).load_from_file(str(download_weight(weight_name, weights_dir)))
    desc.model.eval().to(device)
    return desc


@torch.inference_mode()
def run_sr_tiled(desc, img_rgb: np.ndarray, device: torch.device, tile: int = 512, pad: int = 16) -> np.ndarray:
    h, w, _ = img_rgb.shape
    scale = desc.scale
    if h <= tile and w <= tile:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out = desc(img_to_tensor(img_rgb, device))
        return tensor_to_img(out)

    canvas = np.zeros((h * scale, w * scale, 3), dtype=np.uint8)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + tile + pad), min(w, x + tile + pad)
            patch = img_rgb[y0:y1, x0:x1]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                pred = tensor_to_img(desc(img_to_tensor(patch, device)))
            cy0 = (y - y0) * scale
            cx0 = (x - x0) * scale
            cy1 = cy0 + min(tile, h - y) * scale
            cx1 = cx0 + min(tile, w - x) * scale
            canvas[y * scale : min(h, y + tile) * scale, x * scale : min(w, x + tile) * scale] = pred[cy0:cy1, cx0:cx1]
    return canvas


@torch.inference_mode()
def restore_faces(
    bg_rgb: np.ndarray,
    orig_rgb: np.ndarray,
    face_desc,
    face_type: str,
    device: torch.device,
    fidelity: float,
    blend: float,
) -> tuple[np.ndarray, int]:
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper

    bg_bgr = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2BGR)
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    upscale_factor = max(1, int(round(bg_rgb.shape[1] / max(1, orig_rgb.shape[1]))))

    helper = FaceRestoreHelper(
        upscale_factor=upscale_factor,
        face_size=512,
        crop_ratio=(1, 1),
        det_model="retinaface_resnet50",
        save_ext="png",
        use_parse=True,
        device=device,
    )
    helper.read_image(orig_bgr)
    num_faces = helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
    if num_faces == 0:
        return bg_rgb, 0
    helper.align_warp_face()

    for cropped_bgr in helper.cropped_faces:
        cropped_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
        t = img_to_tensor(cropped_rgb, device)
        if face_type == "codeformer":
            # Pass custom fidelity weight directly to underlying CodeFormer module in [-1, 1] range
            raw_out = face_desc.model(t * 2.0 - 1.0, weight=fidelity, adain=True)
            if isinstance(raw_out, (tuple, list)):
                raw_out = raw_out[0]
            out_t = (raw_out.clamp(-1.0, 1.0) + 1.0) / 2.0
        else:
            out_t = face_desc(t)
        restored_rgb = tensor_to_img(out_t)
        helper.add_restored_face(cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2BGR))

    helper.get_inverse_affine(None)
    pasted_bgr = helper.paste_faces_to_input_image(upsample_img=bg_bgr)
    pasted_rgb = cv2.cvtColor(pasted_bgr, cv2.COLOR_BGR2RGB)
    if blend < 0.999:
        pasted_rgb = np.round(pasted_rgb.astype(np.float32) * blend + bg_rgb.astype(np.float32) * (1.0 - blend)).astype(np.uint8)
    return pasted_rgb, num_faces


def run_ddcolor_dir(in_dir: Path, out_dir: Path, work_dir: Path) -> float:
    dd_dir = work_dir / "DDColor"
    if not dd_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/piddnad/DDColor.git", str(dd_dir)], check=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = subprocess.run(
        [
            sys.executable,
            str(dd_dir / "scripts" / "infer.py"),
            "--model_name",
            "ddcolor_modelscope",
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--input_size",
            "512",
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"DDColor failed:\nSTDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}")
    return round(time.perf_counter() - t0, 2)


def ensure_seedvr2_repo(work_dir: Path) -> Path:
    repo = work_dir / "SeedVR2_CLI"
    if not repo.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git", str(repo)],
            check=True,
        )
    req = repo / "requirements.txt"
    if req.exists():
        pkgs = [
            l.strip()
            for l in req.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.strip().startswith("#") and not l.strip().lower().startswith(("torch", "xformers"))
        ]
        if pkgs:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    return repo


def run_seedvr2_one(repo: Path, in_path: Path, out_path: Path, target_short_edge: int, dit_model: str) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = subprocess.run(
        [
            sys.executable,
            str(repo / "inference_cli.py"),
            str(in_path),
            "--dit_model",
            dit_model,
            "--resolution",
            str(target_short_edge),
            "--color_correction",
            "lab",
            "--output",
            str(out_path),
        ],
        cwd=str(repo),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"SeedVR2 failed on {in_path.name}:\nSTDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}")
    return round(time.perf_counter() - t0, 2)


def main():
    parser = argparse.ArgumentParser(description="Remote Colab restoration engine")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--outputs", required=True)
    parser.add_argument("--mode", choices=["old-photo", "portrait", "upscale", "anime", "batch"], default="upscale")
    parser.add_argument("--engine", choices=["classic", "seedvr2"], default="classic")
    parser.add_argument("--sr-model", choices=list(MODEL_ALIASES.keys()), default="ultrasharp")
    parser.add_argument("--face-model", choices=["auto", "codeformer", "gfpgan", "none"], default="auto")
    parser.add_argument("--fidelity", type=float, default=0.75)
    parser.add_argument("--blend", type=float, default=0.65)
    parser.add_argument("--outscale", type=float, default=4.0)
    parser.add_argument("--colorize", action="store_true")
    parser.add_argument("--seedvr2-model", default="seedvr2_ema_3b_fp8_e4m3fn.safetensors")
    parser.add_argument("--seedvr2-short-edge", type=int, default=1024)
    parser.add_argument("--work-dir", default="", help="Cache dir for model weights/repos (defaults to /content on Colab or ~/.cache/colab-image-restorer locally)")
    parser.add_argument("--smoke", action="store_true", help="Process only the first image")
    args = parser.parse_args()

    work_dir = resolve_work_dir(args.work_dir or None)
    weights_dir = work_dir / "weights"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[env] Python={sys.version.split()[0]} Torch={torch.__version__} GPU={gpu_name} WorkDir={work_dir}", flush=True)

    in_root = Path(args.inputs)
    out_root = Path(args.outputs)
    restored_root = out_root / "restored"
    restored_root.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in in_root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not files:
        raise SystemExit(f"No images found in {in_root}")
    if args.smoke:
        files = files[:1]

    # Resolve defaults by mode
    sr_weight = MODEL_ALIASES["anime"] if args.mode == "anime" else MODEL_ALIASES[args.sr_model]
    if args.face_model == "auto":
        face_type = "codeformer" if args.mode in ("old-photo", "portrait") and args.engine == "classic" else "none"
    else:
        face_type = args.face_model

    records = []
    t_total0 = time.perf_counter()

    if args.engine == "seedvr2":
        repo = ensure_seedvr2_repo(work_dir)
        for f in files:
            rel = f.relative_to(in_root)
            dst = (restored_root / rel).with_suffix(".png")
            im = Image.open(f).convert("RGB")
            short_edge = args.seedvr2_short_edge if args.seedvr2_short_edge > 0 else min(1280, min(im.size) * int(round(args.outscale)))
            elapsed = run_seedvr2_one(repo, f, dst, short_edge, args.seedvr2_model)
            out_im = Image.open(dst)
            records.append({
                "input": rel.as_posix(),
                "output": dst.relative_to(restored_root).as_posix(),
                "in_size": list(im.size),
                "out_size": list(out_im.size),
                "engine": f"SeedVR2({args.seedvr2_model})",
                "faces_restored": 0,
                "elapsed_sec": elapsed,
            })
            print(f"[done] {rel.as_posix()} -> {out_im.size} in {elapsed}s", flush=True)
    else:
        sr_desc = load_spandrel(sr_weight, device, weights_dir)
        face_desc = None
        if face_type == "codeformer":
            face_desc = load_spandrel("codeformer.pth", device, weights_dir)
        elif face_type == "gfpgan":
            face_desc = load_spandrel("GFPGANv1.4.pth", device, weights_dir)

        for f in files:
            rel = f.relative_to(in_root)
            dst = (restored_root / rel).with_suffix(".png")
            dst.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            orig_rgb = np.asarray(Image.open(f).convert("RGB"))
            up_rgb = run_sr_tiled(sr_desc, orig_rgb, device)
            nfaces = 0
            if face_desc is not None:
                up_rgb, nfaces = restore_faces(up_rgb, orig_rgb, face_desc, face_type, device, args.fidelity, args.blend)
            if abs(args.outscale - sr_desc.scale) > 1e-3:
                nw = int(round(orig_rgb.shape[1] * args.outscale))
                nh = int(round(orig_rgb.shape[0] * args.outscale))
                up_rgb = np.asarray(Image.fromarray(up_rgb).resize((nw, nh), Image.Resampling.LANCZOS))
            Image.fromarray(up_rgb).save(dst, "PNG")
            elapsed = round(time.perf_counter() - t0, 3)
            peak_mb = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1) if device.type == "cuda" else 0.0
            records.append({
                "input": rel.as_posix(),
                "output": dst.relative_to(restored_root).as_posix(),
                "in_size": [orig_rgb.shape[1], orig_rgb.shape[0]],
                "out_size": [up_rgb.shape[1], up_rgb.shape[0]],
                "engine": sr_weight + (f"+{face_type}(w={args.fidelity},blend={args.blend})" if face_type != "none" else ""),
                "faces_restored": nfaces,
                "elapsed_sec": elapsed,
                "peak_vram_mb": peak_mb,
            })
            print(f"[done] {rel.as_posix()} -> {up_rgb.shape[1]}x{up_rgb.shape[0]} faces={nfaces} in {elapsed}s", flush=True)

        del sr_desc, face_desc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    colorize_sec = 0.0
    if args.colorize:
        # Flatten into temp dir for DDColor, then copy back preserving relative layout
        dd_in = work_dir / "tmp_dd_in"
        dd_out = work_dir / "tmp_dd_out"
        shutil.rmtree(dd_in, ignore_errors=True)
        shutil.rmtree(dd_out, ignore_errors=True)
        dd_in.mkdir(parents=True, exist_ok=True)
        mapping = {}
        for idx, rec in enumerate(records):
            src_png = restored_root / rec["output"]
            flat_name = f"item_{idx:04d}.png"
            shutil.copy2(src_png, dd_in / flat_name)
            mapping[flat_name] = src_png
        colorize_sec = run_ddcolor_dir(dd_in, dd_out, work_dir)
        for flat_name, dst_png in mapping.items():
            cand = dd_out / flat_name
            if not cand.exists():
                cand = dd_out / Path(flat_name).with_suffix(".jpg")
            if cand.exists():
                Image.open(cand).convert("RGB").save(dst_png, "PNG")
        print(f"[colorize] DDColor finished {len(mapping)} image(s) in {colorize_sec}s", flush=True)

    summary = {
        "gpu": gpu_name,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "mode": args.mode,
        "engine": args.engine,
        "colorized": args.colorize,
        "colorize_elapsed_sec": colorize_sec,
        "total_elapsed_sec": round(time.perf_counter() - t_total0, 2),
        "count": len(records),
        "items": records,
    }
    (out_root / "remote_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[REMOTE_DONE] count={len(records)} total={summary['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
