#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Remote GPU video restoration engine for colab-video-restorer (runs on Google Colab L4/T4).
Python 3.12/3.13 + PyTorch 2.x safe (uses `spandrel` instead of broken legacy `basicsr`).

Supported modes:
  - upscale:     Zero-disk FFmpeg memory pipe + Real-ESRGAN x4v3 / 4x-UltraSharp + BT.709 + optional half-res film grain
  - diffusion:   OpenImagingLab FlashVSR+ (pure Triton operators/flashvsr_attn, ~1 FPS on L4) OR ByteDance SeedVR2 3B FP8
  - deinterlace: Mandatory bwdif + light hqdn3d before SR (classic 4x->2x SSAA or FlashVSR+)
  - meeting-ppt: Mandatory VFR->CFR lock + aresample=async=1000 + optional CodeFormer face crop + crisp PPT overlay
  - interpolate: Practical-RIFE v4.25 2x interpolation with mandatory hard-cut scene detection
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import torch

VID_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".ts", ".m2ts", ".flv"}
WEIGHTS_DIR = Path("/content/video_sr_weights")
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_URLS = {
    "realesr-general-x4v3.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    "4x-UltraSharp.pth": "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth",
    "RealESRGAN_x4plus_anime_6B.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    "codeformer.pth": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
}


def run_ff(args: list[str]):
    p = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{p.stderr[-1500:]}\ncmd: {' '.join(args)}")


def ffprobe_info(path: Path) -> dict:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        text=True,
    )
    data = json.loads(raw)
    vs = next(s for s in data["streams"] if s["codec_type"] == "video")
    as_ = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    r_fps = float(Fraction(vs["r_frame_rate"])) if vs.get("r_frame_rate") not in (None, "0/0") else 24.0
    avg_fps = float(Fraction(vs["avg_frame_rate"])) if vs.get("avg_frame_rate") not in (None, "0/0") else r_fps
    dur = float(vs.get("duration") or data.get("format", {}).get("duration") or 0.0)
    return {
        "w": int(vs["width"]),
        "h": int(vs["height"]),
        "r_fps": r_fps,
        "avg_fps": avg_fps,
        "duration": dur,
        "has_audio": bool(as_),
        "field_order": (vs.get("field_order") or "unknown").lower(),
    }


def download_weight(name: str) -> Path:
    dest = WEIGHTS_DIR / name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    print(f"[download] {name}...", flush=True)
    urllib.request.urlretrieve(MODEL_URLS[name], dest)
    return dest


def load_spandrel(weight_name: str, device: torch.device):
    import spandrel
    import spandrel_extra_arches

    spandrel_extra_arches.install()
    desc = spandrel.ModelLoader(device=device).load_from_file(download_weight(weight_name))
    desc.model.eval().to(device)
    return desc


def has_nvenc() -> bool:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    return "h264_nvenc" in (p.stdout or "")


def ensure_even(n: int) -> int:
    return max(2, int(round(n / 2.0)) * 2)


def round_128(n: int) -> int:
    return max(256, int(round(n / 128.0)) * 128)


def infer_spandrel_frame(desc, rgb: np.ndarray, device: torch.device, tile: int = 512, pad: int = 24) -> np.ndarray:
    h, w, _ = rgb.shape
    scale = desc.scale
    if max(h, w) <= tile:
        t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device).float() / 255.0
        with torch.inference_mode():
            out = desc(t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return np.round(out * 255.0).astype(np.uint8)

    out_img = np.zeros((h * scale, w * scale, 3), dtype=np.uint8)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(w, x + tile + pad), min(h, y + tile + pad)
            patch = rgb[y0:y1, x0:x1]
            t = torch.from_numpy(patch.transpose(2, 0, 1)).unsqueeze(0).to(device).float() / 255.0
            with torch.inference_mode():
                up = desc(t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
            up_u8 = np.round(up * 255.0).astype(np.uint8)
            ox0, oy0 = (x - x0) * scale, (y - y0) * scale
            cw = min(tile, w - x) * scale
            ch = min(tile, h - y) * scale
            out_img[y * scale : y * scale + ch, x * scale : x * scale + cw] = up_u8[oy0 : oy0 + ch, ox0 : ox0 + cw]
    return out_img


def restore_faces_codeformer(rgb: np.ndarray, cf_desc, device: torch.device, fidelity: float = 0.75, blend: float = 0.65) -> np.ndarray:
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper

    helper = FaceRestoreHelper(upscale_factor=1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50", save_ext="png", use_parse=True, device=device)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    helper.read_image(bgr)
    helper.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)
    helper.align_warp_face()
    if not helper.cropped_faces:
        return rgb
    for cropped_bgr in helper.cropped_faces:
        c_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(c_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.inference_mode():
            out_t = cf_desc.model(t * 2.0 - 1.0, weight=float(fidelity), adain=True)
            if isinstance(out_t, (tuple, list)):
                out_t = out_t[0]
            out_rgb = ((out_t.clamp(-1, 1) + 1.0) * 0.5)[0].permute(1, 2, 0).cpu().numpy()
        blended = np.clip(out_rgb * blend + c_rgb * (1.0 - blend), 0.0, 1.0)
        helper.add_restored_face(cv2.cvtColor(np.round(blended * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR))
    helper.get_inverse_affine(None)
    pasted = helper.paste_faces_to_input_image()
    return cv2.cvtColor(pasted, cv2.COLOR_BGR2RGB)


def add_halfres_film_grain(in_video: Path, out_video: Path, strength: int = 9):
    info = ffprobe_info(in_video)
    w, h, fps = info["w"], info["h"], info["avg_fps"]
    hw, hh = max(2, (w // 2) & ~1), max(2, (h // 2) & ~1)
    run_ff([
        "-i", str(in_video),
        "-f", "lavfi", "-i", f"color=c=0x808080:s={hw}x{hh}:r={fps:.4f},format=yuv420p,noise=c0s={strength}:c0f=t+u,scale={w}:{h}:flags=bicubic",
        "-filter_complex", "[0:v]format=yuv420p[base];[base][1:v]blend=all_mode=grainmerge:shortest=1,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]",
        "-map", "[v]", "-map", "0:a?", "-c:a", "copy",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-movflags", "+faststart",
        str(out_video),
    ])


def lock_cfr_and_audio(src: Path, dest: Path, target_fps: float, smoke: bool = False):
    cmd = ["-i", str(src)]
    if smoke:
        cmd += ["-t", "2.0"]
    cmd += [
        "-fps_mode", "cfr", "-r", f"{target_fps:.4f}",
        "-vf", f"fps={target_fps:.4f}",
        "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p",
    ]
    info = ffprobe_info(src)
    if info["has_audio"]:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-af", "aresample=async=1000:first_pts=0"]
    else:
        cmd += ["-an"]
    cmd.append(str(dest))
    run_ff(cmd)


def upscale_classic_pipe(
    src: Path,
    dest: Path,
    sr_weight: str,
    target_w: int,
    target_h: int,
    device: torch.device,
    codeformer_desc=None,
    fidelity: float = 0.75,
    blend: float = 0.65,
    use_nvenc: bool = False,
) -> dict:
    info = ffprobe_info(src)
    in_w, in_h, fps = info["w"], info["h"], info["avg_fps"]
    desc = load_spandrel(sr_weight, device)

    dec_cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    enc_v = ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18", "-b:v", "0"] if (use_nvenc and has_nvenc()) else ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
    enc_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{target_w}x{target_h}", "-r", f"{fps:.4f}", "-i", "-",
        "-i", str(src), "-map", "0:v:0", "-map", "1:a:0?",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        *enc_v, "-c:a", "copy", "-shortest", "-movflags", "+faststart",
        str(dest),
    ]
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    frame_bytes = in_w * in_h * 3
    count = 0
    t0 = time.perf_counter()
    try:
        while True:
            raw = dec.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape((in_h, in_w, 3)).copy()
            up = infer_spandrel_frame(desc, rgb, device)
            if up.shape[1] != target_w or up.shape[0] != target_h:
                up = cv2.resize(up, (target_w, target_h), interpolation=cv2.INTER_AREA if up.shape[1] > target_w else cv2.INTER_LANCZOS4)
            if codeformer_desc is not None:
                up = restore_faces_codeformer(up, codeformer_desc, device, fidelity=fidelity, blend=blend)
            enc.stdin.write(up.tobytes())
            count += 1
    finally:
        dec.stdout.close()
        enc.stdin.close()
        dec.wait()
        enc.wait()

    elapsed = round(time.perf_counter() - t0, 2)
    del desc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"frames": count, "elapsed_sec": elapsed, "fps_throughput": round(count / max(elapsed, 0.01), 2)}


def ensure_flashvsr_env() -> Path:
    repo = Path("/content/FlashVSR_Plus")
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/OpenImagingLab/FlashVSR_Plus.git", str(repo)], check=True)
    req = repo / "requirements.txt"
    if req.exists():
        pkgs = [
            l.strip()
            for l in req.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.strip().startswith("#") and not l.strip().lower().startswith(("torch", "xformers", "block-sparse", "flash-attn"))
        ]
        if pkgs:
            subprocess.run(["pip", "install", "-q", *pkgs], check=True)
    subprocess.run(["pip", "install", "-q", "-e", str(repo), "--no-deps"], check=True)
    # CRITICAL Colab fix: install the in-tree pure-Triton sparse attention package (zero C++ compile!)
    attn_pkg = repo / "operators" / "flashvsr_attn"
    if attn_pkg.exists():
        subprocess.run(["pip", "install", "-q", "-e", str(attn_pkg), "--no-deps"], check=True)
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="ruchangyao/FlashVSR_plus",
        local_dir=str(repo / "ckpts"),
        allow_patterns=["*.json", "TCDecoder.ckpt", "Wan2.1_VAE.pth", "turbo/*", "*.pth", "*.ckpt"],
        ignore_patterns=["base/*", "v1/*"],
    )
    return repo


def run_flashvsr(src: Path, dest: Path, target_w: int, target_h: int) -> dict:
    repo = ensure_flashvsr_env()
    fw, fh = round_128(target_w), round_128(target_h)
    raw_out = dest.parent / f"_raw_flash_{dest.name}"
    t0 = time.perf_counter()
    res = subprocess.run(
        [
            "python3", "-m", "inference.run_stream",
            "--input", str(src),
            "--output", str(raw_out),
            "--mode", "turbo",
            "--attn-kernel", "triton_block_sparse",
            "--color-correction",
            "--width", str(fw),
            "--height", str(fh),
            "--decode-every", "16",
        ],
        cwd=str(repo),
        capture_output=True,
        text=True,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    if res.returncode != 0 or not raw_out.exists():
        raise RuntimeError(f"FlashVSR+ failed:\n{res.stdout[-1200:]}\n{res.stderr[-2000:]}")
    run_ff([
        "-i", str(raw_out), "-i", str(src),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-vf", f"scale={target_w}:{target_h}:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-c:v", "libx264", "-crf", "18", "-c:a", "copy", "-shortest", "-movflags", "+faststart",
        str(dest),
    ])
    raw_out.unlink(missing_ok=True)
    fcnt = int(subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(dest)],
        text=True,
    ).strip())
    return {"frames": fcnt, "elapsed_sec": elapsed, "fps_throughput": round(fcnt / max(elapsed, 0.01), 2), "internal_128_grid": f"{fw}x{fh}"}


def run_seedvr2(src: Path, dest: Path, target_w: int, target_h: int, batch_size: int = 17) -> dict:
    repo = Path("/content/SeedVR2_CLI")
    if not repo.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git", str(repo)], check=True)
        req = repo / "requirements.txt"
        if req.exists():
            pkgs = [
                l.strip()
                for l in req.read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.strip().startswith("#") and not l.strip().lower().startswith(("torch", "xformers"))
            ]
            if pkgs:
                subprocess.run(["pip", "install", "-q", *pkgs], check=True)
    # SeedVR2 requires batch_size == 4n + 1
    bs = max(5, ((batch_size - 1) // 4) * 4 + 1)
    raw_out = dest.parent / f"_raw_seedvr2_{dest.name}"
    t0 = time.perf_counter()
    res = subprocess.run(
        [
            "python3", str(repo / "inference_cli.py"),
            str(src),
            "--dit_model", "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
            "--resolution", str(min(target_w, target_h)),
            "--batch_size", str(bs),
            "--temporal_overlap", "4" if bs >= 9 else "0",
            "--vae_encode_tiled", "--vae_decode_tiled",
            "--color_correction", "lab",
            "--output", str(raw_out),
        ],
        cwd=str(repo),
        capture_output=True,
        text=True,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(f"SeedVR2 failed:\n{res.stdout[-1500:]}\n{res.stderr[-2000:]}")
    actual = raw_out if raw_out.exists() else next(dest.parent.glob(f"_raw_seedvr2_{dest.stem}*"))
    run_ff([
        "-i", str(actual), "-i", str(src),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-vf", f"scale={target_w}:{target_h}:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-c:v", "libx264", "-crf", "18", "-c:a", "copy", "-shortest", "-movflags", "+faststart",
        str(dest),
    ])
    actual.unlink(missing_ok=True)
    fcnt = int(subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(dest)],
        text=True,
    ).strip())
    return {"frames": fcnt, "elapsed_sec": elapsed, "fps_throughput": round(fcnt / max(elapsed, 0.01), 2), "batch_size": bs}


def run_rife_interpolate(src: Path, dest: Path, device: torch.device, scene_threshold: float = 28.0) -> dict:
    from huggingface_hub import hf_hub_download

    rife_dir = Path("/content/Practical-RIFE")
    if not rife_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/hzwer/Practical-RIFE.git", str(rife_dir)], check=True)
    train_log = rife_dir / "train_log"
    if not (train_log / "RIFE_HDv3.py").exists() or not (train_log / "flownet.pkl").exists():
        shutil.rmtree(train_log, ignore_errors=True)
        train_log.mkdir(parents=True, exist_ok=True)
        zip_path = hf_hub_download(repo_id="Bash2X/RIFE-Models", filename="RIFE_v4.25.zip")
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                if info.is_dir() or info.filename.startswith("__MACOSX"):
                    continue
                base = Path(info.filename).name
                if base and not base.startswith("._"):
                    with zf.open(info) as s, open(train_log / base, "wb") as d:
                        shutil.copyfileobj(s, d)
        (train_log / "__init__.py").touch()

    if str(rife_dir) not in sys.path:
        sys.path.insert(0, str(rife_dir))
    from train_log.RIFE_HDv3 import Model as RifeModel

    model = RifeModel()
    model.load_model(str(train_log), -1)
    model.eval()
    model.device()

    info = ffprobe_info(src)
    w, h, fps = info["w"], info["h"], info["avg_fps"]
    ph, pw = ((h - 1) // 32 + 1) * 32, ((w - 1) // 32 + 1) * 32
    padding = (0, pw - w, 0, ph - h)

    dec = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps * 2.0:.4f}", "-i", "-",
            "-i", str(src), "-map", "0:v:0", "-map", "1:a:0?",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-c:v", "libx264", "-crf", "18", "-c:a", "copy", "-shortest", "-movflags", "+faststart",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    frame_bytes = w * h * 3
    prev = None
    in_cnt, out_cnt = 0, 0
    cuts = []
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            while True:
                raw = dec.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                cur = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()
                if prev is not None:
                    enc.stdin.write(prev.tobytes())
                    out_cnt += 1
                    diff = float(np.mean(np.abs(prev.astype(np.float32) - cur.astype(np.float32))))
                    if scene_threshold > 0 and diff > scene_threshold:
                        cuts.append(in_cnt - 1)
                        enc.stdin.write(prev.tobytes())
                        out_cnt += 1
                    else:
                        i0 = torch.nn.functional.pad(torch.from_numpy(prev.transpose(2, 0, 1)).unsqueeze(0).to(device).float() / 255.0, padding)
                        i1 = torch.nn.functional.pad(torch.from_numpy(cur.transpose(2, 0, 1)).unsqueeze(0).to(device).float() / 255.0, padding)
                        mid = model.inference(i0, i1)[0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                        enc.stdin.write(np.round(mid * 255.0).astype(np.uint8).tobytes())
                        out_cnt += 1
                prev = cur
                in_cnt += 1
            if prev is not None:
                enc.stdin.write(prev.tobytes())
                out_cnt += 1
    finally:
        dec.stdout.close()
        enc.stdin.close()
        dec.wait()
        enc.wait()

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "input_frames": in_cnt,
        "output_frames": out_cnt,
        "out_fps": round(fps * 2.0, 2),
        "scene_cuts_detected_at": cuts,
        "elapsed_sec": elapsed,
        "fps_throughput": round(out_cnt / max(elapsed, 0.01), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Remote Colab video restoration engine")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--outputs", required=True)
    parser.add_argument("--mode", choices=["upscale", "diffusion", "deinterlace", "meeting-ppt", "interpolate"], default="upscale")
    parser.add_argument("--engine", choices=["classic", "flashvsr", "seedvr2"], default="classic")
    parser.add_argument("--sr-model", choices=["x4v3", "ultrasharp", "anime"], default="ultrasharp")
    parser.add_argument("--target-height", type=int, default=720)
    parser.add_argument("--cfr-fps", type=float, default=0.0, help="Force lock CFR FPS (0 = keep source avg_fps or 24 if VFR)")
    parser.add_argument("--film-grain", action="store_true")
    parser.add_argument("--fidelity", type=float, default=0.75)
    parser.add_argument("--blend", type=float, default=0.65)
    parser.add_argument("--ppt-overlay", default="")
    parser.add_argument("--crop-box", default="", help="x,y,w,h webcam crop for meeting-ppt")
    parser.add_argument("--overlay-pos", default="", help="x,y paste coordinates on PPT canvas")
    parser.add_argument("--overlay-size", default="", help="w,h upscaled webcam size on PPT canvas")
    parser.add_argument("--scene-threshold", type=float, default=28.0)
    parser.add_argument("--smoke", action="store_true", help="Only process first 2 seconds for quick validation")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[env] Python={sys.version.split()[0]} Torch={torch.__version__} GPU={gpu_name}", flush=True)

    in_root = Path(args.inputs)
    out_root = Path(args.outputs)
    restored_root = out_root / "restored"
    work_root = out_root / "_work"
    restored_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    sr_map = {"x4v3": "realesr-general-x4v3.pth", "ultrasharp": "4x-UltraSharp.pth", "anime": "RealESRGAN_x4plus_anime_6B.pth"}
    sr_weight = sr_map[args.sr_model]

    videos = [p for p in sorted(in_root.rglob("*")) if p.is_file() and p.suffix.lower() in VID_EXTS]
    if not videos:
        raise SystemExit(f"No supported videos found in {in_root}")

    items = []
    t_all = time.perf_counter()
    for src in videos:
        rel = src.relative_to(in_root)
        dest = (restored_root / rel).with_suffix(".mp4")
        dest.parent.mkdir(parents=True, exist_ok=True)
        info = ffprobe_info(src)
        is_vfr = abs(info["r_fps"] - info["avg_fps"]) / max(info["r_fps"], info["avg_fps"], 1.0) > 0.015

        # Stage 1: Preprocessing (deinterlace BEFORE any progressive re-encode -> then smoke/VFR CFR lock!)
        cur_in = src
        is_interlaced = args.mode == "deinterlace" or info["field_order"] in ("tt", "bb", "tb", "bt")
        if is_interlaced:
            deint_path = work_root / f"deint_{src.stem}.mp4"
            deint_cmd = ["-i", str(cur_in)]
            if args.smoke:
                deint_cmd += ["-t", "2.0"]
            deint_cmd += [
                "-vf", f"bwdif=mode=send_frame:deint=all,fps={info['avg_fps']:.4f},hqdn3d=1.5:1.5:3:3",
                "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "copy",
                str(deint_path),
            ]
            run_ff(deint_cmd)
            cur_in = deint_path
        elif args.smoke or is_vfr or args.cfr_fps > 0 or args.mode == "meeting-ppt":
            fps_lock = args.cfr_fps if args.cfr_fps > 0 else (24.0 if is_vfr else info["avg_fps"])
            cfr_path = work_root / f"cfr_{src.stem}.mp4"
            lock_cfr_and_audio(cur_in, cfr_path, fps_lock, smoke=args.smoke)
            cur_in = cfr_path

        pinfo = ffprobe_info(cur_in)
        target_h = ensure_even(args.target_height)
        target_w = ensure_even(round(pinfo["w"] * (target_h / pinfo["h"])))

        # Stage 2: Execute selected restoration mode
        stage_out = work_root / f"stage_{src.stem}.mp4" if args.film_grain else dest
        if args.mode == "interpolate":
            stats = run_rife_interpolate(cur_in, dest, device, scene_threshold=args.scene_threshold)
            engine_lbl = "Practical-RIFE v4.25 (2x, scene-detect)"
        elif args.mode == "meeting-ppt" and args.ppt_overlay and args.crop_box:
            cx, cy, cw, ch = map(int, args.crop_box.split(","))
            ox, oy = map(int, (args.overlay_pos or "880,170").split(","))
            ow, oh = map(int, (args.overlay_size or f"{cw*2},{ch*2}").split(","))
            cam_crop = work_root / f"cam_{src.stem}.mp4"
            cam_up = work_root / f"cam_up_{src.stem}.mp4"
            run_ff(["-i", str(cur_in), "-vf", f"crop={cw}:{ch}:{cx}:{cy}", "-c:v", "libx264", "-crf", "14", "-an", str(cam_crop)])
            cf_desc = load_spandrel("codeformer.pth", device)
            stats = upscale_classic_pipe(cam_crop, cam_up, sr_weight, ensure_even(ow), ensure_even(oh), device, codeformer_desc=cf_desc, fidelity=args.fidelity, blend=args.blend)
            del cf_desc
            run_ff([
                "-loop", "1", "-i", args.ppt_overlay,
                "-i", str(cam_up),
                "-i", str(cur_in),
                "-filter_complex", f"[0:v][1:v]overlay={ox}:{oy}:shortest=1,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[outv]",
                "-map", "[outv]", "-map", "2:a:0?", "-c:a", "copy", "-shortest",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-movflags", "+faststart",
                str(dest),
            ])
            engine_lbl = f"Double-Track PPT + CodeFormer(w={args.fidelity},blend={args.blend})"
        elif args.engine == "flashvsr" or (args.mode == "diffusion" and args.engine != "seedvr2"):
            stats = run_flashvsr(cur_in, stage_out, target_w, target_h)
            engine_lbl = "FlashVSR+ (turbo, Triton)"
        elif args.engine == "seedvr2":
            stats = run_seedvr2(cur_in, stage_out, target_w, target_h)
            engine_lbl = "SeedVR2 3B FP8 (lab)"
        else:
            cf_desc = load_spandrel("codeformer.pth", device) if args.mode == "meeting-ppt" else None
            stats = upscale_classic_pipe(
                cur_in, stage_out, sr_weight, target_w, target_h, device,
                codeformer_desc=cf_desc, fidelity=args.fidelity, blend=args.blend,
                use_nvenc=(args.sr_model == "x4v3"),
            )
            if cf_desc is not None:
                del cf_desc
            engine_lbl = sr_weight

        # Stage 3: Optional half-resolution film grain
        if args.film_grain and args.mode != "interpolate" and stage_out != dest and stage_out.exists():
            add_halfres_film_grain(stage_out, dest)

        out_info = ffprobe_info(dest)
        items.append({
            "input": rel.as_posix(),
            "output": dest.relative_to(restored_root).as_posix(),
            "engine": engine_lbl,
            "in_size": [info["w"], info["h"]],
            "out_size": [out_info["w"], out_info["h"]],
            "out_mb": round(dest.stat().st_size / 1024 / 1024, 2),
            "vfr_locked": is_vfr or args.cfr_fps > 0,
            "deinterlaced": args.mode == "deinterlace" or info["field_order"] in ("tt", "bb", "tb", "bt"),
            "film_grain": bool(args.film_grain),
            **stats,
        })
        print(f"[done] {rel.as_posix()} -> {dest.name} ({out_info['w']}x{out_info['h']}, {items[-1]['out_mb']} MB, {stats.get('elapsed_sec')}s)", flush=True)

    shutil.rmtree(work_root, ignore_errors=True)
    report = {
        "gpu": gpu_name,
        "mode": args.mode,
        "engine": args.engine,
        "smoke": bool(args.smoke),
        "count": len(items),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "items": items,
    }
    (out_root / "remote_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[REMOTE_VIDEO_RESTORE_DONE]", flush=True)


if __name__ == "__main__":
    main()
