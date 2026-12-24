#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-GPU pre-flight image inspector for colab-image-restorer.
Scans a single image or directory and reports dimensions, size, B&W detection,
sharpness variance, recommended GPU/mode, and red-line warnings.

Usage:
  python scripts/inspect_images.py <file_or_dir>
  python scripts/inspect_images.py <file_or_dir> --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def laplacian_variance(img: Image.Image) -> float:
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def is_effectively_bw(img: Image.Image) -> bool:
    if img.mode in ("L", "1"):
        return True
    arr = np.asarray(img.convert("RGB"), dtype=np.int16)
    max_diff = int(np.max(np.abs(arr[:, :, 0] - arr[:, :, 1])) + np.max(np.abs(arr[:, :, 1] - arr[:, :, 2])))
    mean_diff = float(np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 1] - arr[:, :, 2])))
    return max_diff < 12 or mean_diff < 2.5


def inspect_file(p: Path, base: Path) -> dict:
    with Image.open(p) as im:
        w, h = im.size
        mode = im.mode
        bw = is_effectively_bw(im)
        sharp = round(laplacian_variance(im), 1)
    size_kb = round(p.stat().st_size / 1024, 1)
    min_side = min(w, h)
    warnings = []
    if min_side <= 160:
        tier = "tiny"
        advice = "极低清(<=160px)：严禁用于还原糊车牌/合同/小字；纯人像/景物推荐 L4 + SeedVR2 3B 扩散重绘"
        warnings.append("EXTREME_LOW_RES_TEXT_REDLINE")
    elif min_side <= 450:
        tier = "low"
        advice = "低清(161-450px)：推荐 4x 放大；老照片可叠加 CodeFormer(w=0.75) 与 DDColor 上色，或 L4 + SeedVR2"
    elif min_side <= 900:
        tier = "medium"
        advice = "中清(451-900px)：推荐 --outscale 2（4x 超分后 Lanczos 缩回 2x SSAA 超采样）抑制生硬伪影"
    else:
        tier = "high"
        advice = "高分辨率(>900px)：建议 --outscale 2 或仅局部修脸/上色，避免盲目 4x 产生过大尺寸"
    if sharp < 35.0:
        warnings.append("VERY_BLURRY_CHECK_MOTION_SHAKE")
    return {
        "relative_path": p.relative_to(base).as_posix() if base.is_dir() else p.name,
        "width": w,
        "height": h,
        "size_kb": size_kb,
        "color_mode": mode,
        "is_bw": bw,
        "sharpness_var": sharp,
        "resolution_tier": tier,
        "warnings": warnings,
        "advice": advice,
    }


def main():
    parser = argparse.ArgumentParser(description="Inspect images before uploading to Colab")
    parser.add_argument("target", help="Path to a single image or folder")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args()

    target = Path(args.target).resolve()
    if target.is_file():
        if target.suffix.lower() not in IMG_EXTS:
            raise SystemExit(f"Unsupported file type: {target.suffix} (supported: {', '.join(sorted(IMG_EXTS))})")
        files = [target]
    elif target.is_dir():
        files = sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if not files:
            raise SystemExit(f"No supported images found in directory: {target}")
    else:
        raise SystemExit(f"Path not found: {target}")

    items = [inspect_file(f, target) for f in files]
    bw_count = sum(1 for x in items if x["is_bw"])
    report = {
        "input_path": str(target),
        "is_directory": target.is_dir(),
        "image_count": len(items),
        "bw_count": bw_count,
        "smoke_recommended": len(items) > 10,
        "local_upscayl_tip": len(items) <= 2 and bw_count == 0,
        "items": items,
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    print(f"Input: {target} | Total images: {len(items)} | B&W detected: {bw_count}")
    print("| File | Size | KB | B&W | Sharpness | Advice |")
    print("| :--- | :---: | :---: | :---: | :---: | :--- |")
    for r in items:
        print(
            f"| `{r['relative_path']}` | {r['width']}x{r['height']} | {r['size_kb']} | "
            f"{'Yes' if r['is_bw'] else 'No'} | {r['sharpness_var']} | {r['advice']} |"
        )
    if report["smoke_recommended"]:
        print("\nTip: >10 images detected. Run with `--smoke` on 1 image first before full batch.")
    if report["local_upscayl_tip"]:
        print("\nTip: For 1-2 casual photos on a machine with a local GPU, free offline Upscayl is also a quick alternative.")


if __name__ == "__main__":
    main()
