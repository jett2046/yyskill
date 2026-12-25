#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-GPU pre-flight video inspector for colab-video-restorer.
Runs ffprobe + FFmpeg idet filter (first ~150 frames) to diagnose:
  - Resolution, duration, frame count, codec, bitrate
  - VFR (Variable Frame Rate) vs CFR (Constant Frame Rate) -> prevents audio/video drift
  - Interlacing (480i/576i TFF/BFF combing) -> prescribes bwdif deinterlacing before SR
  - Color space / primaries / range -> warns on missing BT.709 metadata
  - Audio stream presence & codec
  - Recommended GPU (L4/T4), engine (classic/flashvsr/seedvr2), and chunking strategy

Usage:
  python scripts/inspect_video.py <video_file>
  python scripts/inspect_video.py <video_file> --json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def parse_rate(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    try:
        return round(float(Fraction(rate_str)), 4)
    except Exception:
        return None


def run_idet(video_path: Path, frames: int = 120) -> dict:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(video_path),
        "-vf",
        "idet",
        "-frames:v",
        str(frames),
        "-an",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
    txt = res.stderr or ""
    m = re.search(
        r"Multi frame detection:\s*TFF:\s*(\d+)\s*BFF:\s*(\d+)\s*Progressive:\s*(\d+)\s*Undetermined:\s*(\d+)",
        txt,
    )
    if not m:
        return {"tff": 0, "bff": 0, "progressive": 0, "undetermined": 0, "detected_interlaced": False}
    tff, bff, prog, undet = map(int, m.groups())
    interlaced_frames = tff + bff
    total_decided = interlaced_frames + prog
    detected = (interlaced_frames >= 8) and (total_decided > 0 and interlaced_frames / total_decided >= 0.25)
    return {
        "tff": tff,
        "bff": bff,
        "progressive": prog,
        "undetermined": undet,
        "detected_interlaced": detected,
    }


def inspect_video(video_path: Path, skip_idet: bool = False) -> dict:
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg / ffprobe not found on PATH. Please install FFmpeg first.")
    if not video_path.is_file():
        raise SystemExit(f"Video file not found: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    if res.returncode != 0:
        raise SystemExit(f"ffprobe failed: {res.stderr}")
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not vstream:
        raise SystemExit(f"No video stream found in {video_path}")

    width = int(vstream.get("width", 0))
    height = int(vstream.get("height", 0))
    r_fps = parse_rate(vstream.get("r_frame_rate"))
    avg_fps = parse_rate(vstream.get("avg_frame_rate"))
    duration = float(vstream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = vstream.get("nb_frames")
    est_frames = int(nb_frames_raw) if (nb_frames_raw and str(nb_frames_raw).isdigit()) else int(round(duration * (avg_fps or r_fps or 24)))
    bitrate_kbps = round(int(fmt.get("bit_rate", 0)) / 1000, 1) if fmt.get("bit_rate") else None

    # VFR detection: significant gap between r_frame_rate and avg_frame_rate, or check pkt_duration variance
    is_vfr = False
    if r_fps and avg_fps and abs(r_fps - avg_fps) / max(r_fps, avg_fps) > 0.015:
        is_vfr = True
    else:
        # Also sample packet pts deltas (first 120 frames) to catch subtle phone/Zoom VFR
        pkt_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pkt_duration_time",
            "-read_intervals",
            "%+#120",
            "-of",
            "csv=p=0",
            str(video_path),
        ]
        pr = subprocess.run(pkt_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
        durs = []
        for line in (pr.stdout or "").splitlines():
            line = line.strip().rstrip(",")
            try:
                v = float(line)
                if v > 0:
                    durs.append(v)
            except Exception:
                pass
        if len(durs) >= 10:
            mn, mx = min(durs), max(durs)
            if mx > mn * 1.15:
                is_vfr = True

    field_order = vstream.get("field_order") or "unknown"
    meta_interlaced = field_order.lower() in ("tt", "bb", "tb", "bt")
    idet = {"skipped": True, "detected_interlaced": False} if skip_idet else run_idet(video_path)
    is_interlaced = meta_interlaced or bool(idet.get("detected_interlaced"))

    color_space = vstream.get("color_space") or "unknown"
    color_primaries = vstream.get("color_primaries") or "unknown"
    color_transfer = vstream.get("color_transfer") or "unknown"
    color_range = vstream.get("color_range") or "unknown"
    missing_bt709 = color_space not in ("bt709",) or color_range != "tv"

    warnings = []
    prescriptions = []
    if is_vfr:
        warnings.append("VFR_DETECTED")
        prescriptions.append(
            f"检测到可变帧率(VFR, r_fps={r_fps}, avg_fps={avg_fps})：超分前必须强制锁 CFR 并对音频做 aresample=async=1000:first_pts=0 防音画飘移。"
        )
    if is_interlaced:
        warnings.append("INTERLACED_DETECTED")
        prescriptions.append(
            f"检测到隔行扫描(field_order={field_order}, idet={idet.get('tff',0)}/{idet.get('bff',0)})：严禁直接喂 AI，必须先跑 bwdif=mode=send_frame 去隔行防斑马梳齿！"
        )
    if missing_bt709:
        warnings.append("COLOR_METADATA_INCOMPLETE")
        prescriptions.append(
            f"源片色彩元数据不完整(space={color_space}, range={color_range})：封装高清成品时务必加 scale=out_color_matrix=bt709:out_range=tv 与 BT.709 容器标签防发灰偏色。"
        )
    if duration > 180:
        warnings.append("LONG_VIDEO_SLICE_RECOMMENDED")
        prescriptions.append("时长超过 3 分钟：建议先按 2–3 分钟分段切片处理，防 Colab 断连与爆盘。")

    recommended_gpu = "L4"
    if min(width, height) <= 480:
        recommended_engine = "flashvsr (稳帧快跑) 或 seedvr2 (重度烂片纹理重塑)"
    else:
        recommended_engine = "flashvsr (2026 流式扩散 1080p/4K) 或 classic (4x-UltraSharp/x4v3 极速零幻觉)"

    return {
        "file": str(video_path),
        "name": video_path.name,
        "size_mb": round(video_path.stat().st_size / 1024 / 1024, 2),
        "video": {
            "codec": vstream.get("codec_name"),
            "width": width,
            "height": height,
            "r_fps": r_fps,
            "avg_fps": avg_fps,
            "duration_sec": round(duration, 2),
            "est_frames": est_frames,
            "bitrate_kbps": bitrate_kbps,
            "is_vfr": is_vfr,
            "field_order": field_order,
            "is_interlaced": is_interlaced,
            "idet": idet,
            "color_space": color_space,
            "color_primaries": color_primaries,
            "color_transfer": color_transfer,
            "color_range": color_range,
        },
        "audio": {
            "present": bool(astream),
            "codec": astream.get("codec_name") if astream else None,
            "sample_rate": astream.get("sample_rate") if astream else None,
            "channels": astream.get("channels") if astream else None,
        },
        "warnings": warnings,
        "prescriptions": prescriptions,
        "recommended_gpu": recommended_gpu,
        "recommended_engine": recommended_engine,
    }


def main():
    parser = argparse.ArgumentParser(description="Pre-flight video inspector for colab-video-restorer")
    parser.add_argument("target", help="Path to input video file")
    parser.add_argument("--skip-idet", action="store_true", help="Skip idet frame interlacing scan")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    info = inspect_video(Path(args.target).resolve(), skip_idet=args.skip_idet)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return

    v = info["video"]
    a = info["audio"]
    print(f"File: {info['name']} ({info['size_mb']} MB)")
    print(f"Video: {v['width']}x{v['height']} | {v['codec']} | r_fps={v['r_fps']} avg_fps={v['avg_fps']} | {v['duration_sec']}s (~{v['est_frames']} frames) | {v['bitrate_kbps']} kbps")
    print(f"Flags: VFR={'YES' if v['is_vfr'] else 'NO'} | Interlaced={'YES' if v['is_interlaced'] else 'NO'} (field_order={v['field_order']}) | Color={v['color_space']}/{v['color_range']}")
    print(f"Audio: {'YES (' + str(a['codec']) + ', ' + str(a['sample_rate']) + 'Hz)' if a['present'] else 'NONE'}")
    print(f"Recommended: GPU={info['recommended_gpu']} | Engine={info['recommended_engine']}")
    if info["prescriptions"]:
        print("\nPre-processing Prescriptions:")
        for p in info["prescriptions"]:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
