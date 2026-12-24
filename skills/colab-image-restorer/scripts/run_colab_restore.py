#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Local end-to-end orchestrator for colab-image-restorer.

Guarantees:
  1. Audits starting Colab CU balance & arms detached cross-platform auto-shutdown fuse.
  2. Provisions an isolated GPU session (-s + --config + COLAB_CLI_ASSIGN_RETRIES=0).
  3. Uploads inputs with POSIX-normalized ZIP paths (prevents Windows backslash bugs).
  4. Installs Python 3.12/3.13-safe spandrel dependencies & runs remote_restore.py (--timeout 900).
  5. Downloads outputs, exports session_log.ipynb, and builds compare_preview.png locally.
  6. Unconditionally stops the Colab session in try...finally, double-verifies Active assignments: 0,
     cancels the fuse when zero is confirmed, and writes run_report.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

SCRIPT_DIR = Path(__file__).resolve().parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def build_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    local_bin = Path.home() / ".local" / "bin"
    if local_bin.exists():
        sep = ";" if os.name == "nt" else ":"
        cur = env.get("PATH", "")
        if str(local_bin).lower() not in cur.lower():
            env["PATH"] = f"{local_bin}{sep}{cur}"
    if extra:
        env.update(extra)
    return env


def find_colab_exe() -> str:
    env = build_env()
    found = shutil.which("colab", path=env.get("PATH"))
    if found:
        return found
    for suffix in (".exe", "") if os.name == "nt" else ("",):
        cand = Path.home() / ".local" / "bin" / f"colab{suffix}"
        if cand.exists():
            return str(cand)
    raise SystemExit("google-colab-cli (`colab`) not found. Run scripts/check_env.py first.")


def run_cmd(cmd: list[str], stdin_text: str | None = None, timeout: int = 900, extra_env: dict[str, str] | None = None) -> tuple[int, str, str]:
    res = subprocess.run(
        cmd,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=build_env(extra_env),
        timeout=timeout,
    )
    return res.returncode, res.stdout.strip(), res.stderr.strip()


def parse_usage(text: str) -> dict:
    bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", text, re.I)
    rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/hr", text, re.I)
    active = re.search(r"Active assignments:\s*([0-9]+)", text, re.I)
    return {
        "parsed": bool(bal and active),
        "balance_cu": float(bal.group(1)) if bal else None,
        "usage_rate_per_hr": float(rate.group(1)) if rate else None,
        "active_assignments": int(active.group(1)) if active else None,
    }


def load_font(size: int):
    for p in (
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_compare_preview(input_root: Path, is_dir: bool, restored_root: Path, remote_metrics: dict, dest: Path):
    items = remote_metrics.get("items", [])[:4]
    if not items:
        return
    card_w, card_h = 460, 340
    gap, pad = 20, 32
    header_h = 84
    row_h = card_h + 44
    cw = pad * 2 + card_w * 2 + gap
    ch = header_h + len(items) * (row_h + 18) + 34
    canvas = Image.new("RGB", (cw, ch), (248, 250, 252))
    d = ImageDraw.Draw(canvas)
    d.text((pad, 20), f"Colab Image Restorer Preview ({remote_metrics.get('mode')} / {remote_metrics.get('gpu')})", fill=(20, 28, 42), font=load_font(24))
    d.text(
        (pad, 52),
        f"Count: {remote_metrics.get('count')} | Total GPU Time: {remote_metrics.get('total_elapsed_sec')}s | Colorized: {remote_metrics.get('colorized')}",
        fill=(95, 108, 125),
        font=load_font(16),
    )

    def fit_contain(im: Image.Image, tw: int, th: int) -> Image.Image:
        im = im.convert("RGB")
        ratio = min(tw / im.width, th / im.height)
        nw, nh = max(1, int(im.width * ratio)), max(1, int(im.height * ratio))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS if im.width >= nw else Image.Resampling.BILINEAR)
        box = Image.new("RGB", (tw, th), (235, 239, 245))
        box.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
        return box

    y = header_h
    for it in items:
        src_p = (input_root / it["input"]) if is_dir else input_root
        out_p = restored_root / it["output"]
        if not src_p.exists() or not out_p.exists():
            continue
        def fit_label(text: str, fnt, max_px: int) -> str:
            if d.textbbox((0, 0), text, font=fnt)[2] <= max_px:
                return text
            while len(text) > 8 and d.textbbox((0, 0), text + "...", font=fnt)[2] > max_px:
                text = text[:-1]
            return text + "..."

        f_lbl = load_font(14)
        short_eng = it["engine"].replace(".pth", "").replace("4x-UltraSharp", "UltraSharp")
        for col, (lbl, p, color) in enumerate([
            (f"Before: {it['input']} ({it['in_size'][0]}x{it['in_size'][1]})", src_p, (88, 98, 114)),
            (f"After: {short_eng} ({it['out_size'][0]}x{it['out_size'][1]}, {it['elapsed_sec']}s)", out_p, (28, 126, 84)),
        ]):
            x = pad + col * (card_w + gap)
            d.rounded_rectangle([x, y, x + card_w, y + 34], radius=6, fill=color)
            d.text((x + 12, y + 8), fit_label(lbl, f_lbl, card_w - 24), fill=(255, 255, 255), font=f_lbl)
            canvas.paste(fit_contain(Image.open(p), card_w, card_h), (x, y + 38))
        y += row_h + 18

    d.text((pad, ch - 26), "Generated by colab-image-restorer (AI restoration preview)", fill=(120, 130, 145), font=load_font(14))
    canvas.save(dest, "PNG", optimize=True)


def main():
    parser = argparse.ArgumentParser(description="End-to-end Google Colab image restoration runner")
    parser.add_argument("--input", required=True, help="Single image path or directory of images")
    parser.add_argument("--output-dir", default="", help="Destination output directory")
    parser.add_argument("--mode", choices=["old-photo", "portrait", "upscale", "anime", "batch"], default="upscale")
    parser.add_argument("--engine", choices=["classic", "seedvr2"], default="classic")
    parser.add_argument("--sr-model", choices=["ultrasharp", "x4plus", "x4v3", "anime"], default="ultrasharp")
    parser.add_argument("--face-model", choices=["auto", "codeformer", "gfpgan", "none"], default="auto")
    parser.add_argument("--fidelity", type=float, default=0.75, help="CodeFormer w (0=heavy redraw, 1=strict identity)")
    parser.add_argument("--blend", type=float, default=0.65, help="Blend ratio of restored face over upscaled base")
    parser.add_argument("--outscale", type=float, default=4.0, help="Final output scale (use 2 for 4x->2x SSAA)")
    parser.add_argument("--colorize", action="store_true", help="Apply Alibaba DDColor colorization")
    parser.add_argument("--gpu", choices=["T4", "L4", "A100", "G4"], default="", help="Colab GPU (default T4 for classic, L4 for seedvr2)")
    parser.add_argument("--allow-high-tier", action="store_true", help="Explicitly confirm A100/G4 usage")
    parser.add_argument("--fuse-minutes", type=int, default=60, help="Auto-shutdown failsafe fuse minutes")
    parser.add_argument("--poll-attempts", type=int, default=8, help="Max GPU allocation attempts on 503")
    parser.add_argument("--smoke", action="store_true", help="Run only 1 image first to verify output")
    args = parser.parse_args()

    gpu = args.gpu or ("L4" if args.engine == "seedvr2" else "T4")
    if gpu in ("A100", "G4") and not args.allow_high_tier:
        raise SystemExit(f"GPU {gpu} requires explicit user approval. Re-run with --allow-high-tier after user confirmation.")

    in_path = Path(args.input).resolve()
    if not in_path.exists():
        raise SystemExit(f"Input path does not exist: {in_path}")

    if in_path.is_file():
        if in_path.suffix.lower() not in IMG_EXTS:
            raise SystemExit(f"Unsupported image extension: {in_path.suffix}")
        in_files = [(in_path, in_path.name)]
    else:
        in_files = [
            (p, p.relative_to(in_path).as_posix())
            for p in sorted(in_path.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]
        if not in_files:
            raise SystemExit(f"No supported images found in {in_path}")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (Path.cwd() / f"colab_restored_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    colab_exe = find_colab_exe()
    rc_u0, out_u0, err_u0 = run_cmd([colab_exe, "usage"], timeout=30)
    start_usage = parse_usage(f"{out_u0}\n{err_u0}")
    if rc_u0 != 0 or not start_usage["parsed"]:
        raise SystemExit(f"Could not read Colab usage balance. Run `colab usage` to sign in first.\n{out_u0}\n{err_u0}")
    print(f"[audit] Start balance: {start_usage['balance_cu']} CU | Active: {start_usage['active_assignments']}", flush=True)

    session_name = f"imgsr_{uuid.uuid4().hex[:6]}"
    work_tmp = Path(tempfile.mkdtemp(prefix="colab_imgsr_"))
    state_file = work_tmp / f"{session_name}.json"
    inputs_zip = work_tmp / "inputs.zip"
    outputs_zip = work_tmp / "outputs.zip"

    with zipfile.ZipFile(inputs_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for abs_f, rel_posix in in_files:
            zf.write(abs_f, rel_posix)
    print(f"[pack] Packed {len(in_files)} image(s) -> {inputs_zip.stat().st_size/1024:.1f} KB", flush=True)

    # Arm detached failsafe fuse before allocating GPU
    fuse_script = str(SCRIPT_DIR / "colab_fuse.py")
    rc_f, out_f, err_f = run_cmd(
        [sys.executable, fuse_script, "--after", str(args.fuse_minutes), "--name", session_name, "--reason", f"colab-image-restorer:{args.mode}", "--json"],
        timeout=30,
    )
    fuse_task_name = None
    if rc_f == 0:
        try:
            fuse_task_name = json.loads(out_f).get("task_name")
            print(f"[fuse] Armed detached fuse: {fuse_task_name}", flush=True)
        except Exception:
            pass
    else:
        print(f"[fuse] Warning: could not arm fuse ({err_f or out_f})", flush=True)

    session_created = False
    remote_metrics = {}
    verified_zero = False
    end_usage = {"parsed": False, "balance_cu": None, "usage_rate_per_hr": None, "active_assignments": None}

    try:
        # Allocate GPU with COLAB_CLI_ASSIGN_RETRIES=0 to prevent orphan runtimes
        for attempt in range(1, args.poll_attempts + 1):
            print(f"[gpu] Attempt {attempt}/{args.poll_attempts}: requesting {gpu} (session={session_name})...", flush=True)
            rc_n, out_n, err_n = run_cmd(
                [colab_exe, "--config", str(state_file), "new", "-s", session_name, "--gpu", gpu],
                timeout=120,
                extra_env={"COLAB_CLI_ASSIGN_RETRIES": "0"},
            )
            if rc_n == 0:
                session_created = True
                print(f"[gpu] Session {session_name} ({gpu}) READY.", flush=True)
                break
            msg = f"{out_n}\n{err_n}".strip()
            if "503" in msg or "unavailable" in msg.lower() or "capacity" in msg.lower():
                if attempt < args.poll_attempts:
                    time.sleep(20)
                    continue
            raise RuntimeError(f"Failed to provision Colab {gpu}:\n{msg}")
        if not session_created:
            raise RuntimeError(f"Could not acquire {gpu} after {args.poll_attempts} attempts.")

        # Upload inputs.zip and remote_restore.py
        for local_f, remote_f in [(inputs_zip, "/content/inputs.zip"), (SCRIPT_DIR / "remote_restore.py", "/content/remote_restore.py")]:
            rc_up, out_up, err_up = run_cmd([colab_exe, "--config", str(state_file), "upload", "-s", session_name, str(local_f), remote_f], timeout=300)
            if rc_up != 0:
                raise RuntimeError(f"Upload failed for {local_f.name}: {err_up or out_up}")

        # Build remote execution script
        cli_args = [
            "python3",
            "/content/remote_restore.py",
            "--inputs", "/content/job/inputs",
            "--outputs", "/content/job/outputs",
            "--mode", args.mode,
            "--engine", args.engine,
            "--sr-model", args.sr_model,
            "--face-model", args.face_model,
            "--fidelity", str(args.fidelity),
            "--blend", str(args.blend),
            "--outscale", str(args.outscale),
        ]
        if args.colorize:
            cli_args.append("--colorize")
        if args.smoke:
            cli_args.append("--smoke")

        remote_driver = f"""
import os, shutil, subprocess, zipfile
from pathlib import Path

in_root = Path('/content/job/inputs')
out_root = Path('/content/job/outputs')
shutil.rmtree(in_root, ignore_errors=True)
shutil.rmtree(out_root, ignore_errors=True)
in_root.mkdir(parents=True, exist_ok=True)
out_root.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile('/content/inputs.zip') as zf:
    for info in zf.infolist():
        rel = info.filename.replace('\\\\', '/').lstrip('/')
        if not rel or rel.endswith('/'):
            continue
        dest = in_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as s, open(dest, 'wb') as d:
            shutil.copyfileobj(s, d)

deps = ['spandrel', 'spandrel_extra_arches', 'facexlib', 'timm', 'einops', 'huggingface_hub']
subprocess.run(['pip', 'install', '-q', *deps], check=True)

p = subprocess.run({json.dumps(cli_args)}, capture_output=True, text=True)
print(p.stdout)
if p.returncode != 0:
    print('=== REMOTE STDERR ===\\n' + p.stderr[-3500:])
    raise SystemExit(p.returncode)

with zipfile.ZipFile('/content/outputs.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(out_root.rglob('*')):
        if f.is_file():
            zf.write(f, f.relative_to(out_root).as_posix())
print('PACKED_OUTPUTS_MB:', round(Path('/content/outputs.zip').stat().st_size / 1024 / 1024, 2))
"""
        print("[run] Executing remote restoration on Colab GPU...", flush=True)
        rc_ex, out_ex, err_ex = run_cmd(
            [colab_exe, "--config", str(state_file), "exec", "-s", session_name, "--timeout", "900"],
            stdin_text=remote_driver,
            timeout=960,
        )
        print(out_ex, flush=True)
        if rc_ex != 0:
            raise RuntimeError(f"Remote execution failed (rc={rc_ex}):\n{err_ex or out_ex}")

        # Download outputs.zip and export session_log.ipynb
        rc_dl, out_dl, err_dl = run_cmd(
            [colab_exe, "--config", str(state_file), "download", "-s", session_name, "/content/outputs.zip", str(outputs_zip)],
            timeout=300,
        )
        if rc_dl != 0:
            raise RuntimeError(f"Download failed: {err_dl or out_dl}")

        ipynb_path = out_dir / "session_log.ipynb"
        run_cmd([colab_exe, "--config", str(state_file), "log", "-s", session_name, "-o", str(ipynb_path)], timeout=60)

        with zipfile.ZipFile(outputs_zip) as zf:
            zf.extractall(out_dir)

        rm_path = out_dir / "remote_metrics.json"
        if rm_path.exists():
            remote_metrics = json.loads(rm_path.read_text(encoding="utf-8"))
        build_compare_preview(in_path, in_path.is_dir(), out_dir / "restored", remote_metrics, out_dir / "compare_preview.png")
    finally:
        if session_created:
            print(f"[stop] Shutting down session {session_name} and double-verifying zero...", flush=True)
            for attempt in range(1, 4):
                run_cmd([colab_exe, "--config", str(state_file), "stop", "-s", session_name], timeout=60)
                time.sleep(6)
                rc_u1, out_u1, err_u1 = run_cmd([colab_exe, "usage"], timeout=30)
                end_usage = parse_usage(f"{out_u1}\n{err_u1}")
                if end_usage["parsed"] and end_usage["active_assignments"] == 0 and end_usage["usage_rate_per_hr"] == 0.0:
                    verified_zero = True
                    break
                # Fallback stop --all if own session somehow stayed orphaned
                if attempt >= 2 and start_usage["active_assignments"] == 0:
                    run_cmd([colab_exe, "stop", "--all"], timeout=60)
        else:
            rc_u1, out_u1, err_u1 = run_cmd([colab_exe, "usage"], timeout=30)
            end_usage = parse_usage(f"{out_u1}\n{err_u1}")
            verified_zero = bool(end_usage["parsed"] and end_usage["active_assignments"] == 0)

        if verified_zero and fuse_task_name:
            run_cmd([sys.executable, fuse_script, "--cancel", fuse_task_name], timeout=30)
            print(f"[fuse] Disarmed fuse {fuse_task_name} after verified zero.", flush=True)
        elif not verified_zero:
            print("[CRITICAL] Could not confirm Active assignments: 0! Keeping fuse armed. Check https://colab.research.google.com/ manually!", flush=True)

        shutil.rmtree(work_tmp, ignore_errors=True)

    delta_cu = None
    if start_usage["balance_cu"] is not None and end_usage["balance_cu"] is not None:
        delta_cu = round(start_usage["balance_cu"] - end_usage["balance_cu"], 3)

    report = {
        "status": "success",
        "output_dir": str(out_dir),
        "restored_dir": str(out_dir / "restored"),
        "compare_preview": str(out_dir / "compare_preview.png"),
        "session_log_ipynb": str(out_dir / "session_log.ipynb"),
        "gpu_requested": gpu,
        "remote_metrics": remote_metrics,
        "billing": {
            "start_balance_cu": start_usage["balance_cu"],
            "end_balance_cu": end_usage["balance_cu"],
            "immediate_delta_cu": delta_cu,
            "verified_zero_assignments": verified_zero,
            "note": "Colab compute-unit reporting has a short settlement delay; check `colab usage` again 5-10 minutes later for final settled delta.",
        },
    }
    report_path = out_dir / "run_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
