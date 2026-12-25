#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Local end-to-end orchestrator for colab-video-restorer.

Guarantees:
  1. Audits starting Colab CU balance & arms detached cross-platform auto-shutdown fuse.
  2. Provisions an isolated GPU session (-s + --config + COLAB_CLI_ASSIGN_RETRIES=0).
  3. Uploads inputs & remote_video_restore.py with POSIX-normalized ZIP paths.
  4. Launches remote GPU job DETACHED via `colab exec -f` and polls cleanly (zero stdin hang / zero 30s idle timeout).
  5. Downloads BT.709 outputs, exports session_log.ipynb, and builds synchronized compare_preview.png locally.
  6. Unconditionally stops Colab session in try...finally, double-verifies Active assignments: 0,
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

import numpy as np
from PIL import Image, ImageDraw, ImageFont

for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

SCRIPT_DIR = Path(__file__).resolve().parent
VID_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".ts", ".m2ts", ".flv"}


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


def run_cmd(cmd: list[str], timeout: int = 300, extra_env: dict[str, str] | None = None) -> tuple[int, str, str]:
    res = subprocess.run(
        cmd,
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


def get_video_meta(mp4: Path) -> tuple[int, int, float]:
    raw_info = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "json", str(mp4)],
        text=True,
    )
    meta = json.loads(raw_info)
    w = int(meta["streams"][0]["width"])
    h = int(meta["streams"][0]["height"])
    dur = float(meta.get("format", {}).get("duration") or 1.0)
    return w, h, dur


def extract_frame_at(mp4: Path, seek_sec: float) -> Image.Image:
    w, h, dur = get_video_meta(mp4)
    seek = max(0.0, min(seek_sec, max(0.0, dur - 0.15)))
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-ss", f"{seek:.3f}", "-i", str(mp4), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    arr = np.frombuffer(raw, dtype=np.uint8)[: w * h * 3].reshape((h, w, 3))
    return Image.fromarray(arr)


def build_video_compare_preview(input_root: Path, is_dir: bool, restored_root: Path, remote_metrics: dict, dest: Path):
    items = remote_metrics.get("items", [])[:3]
    if not items:
        return
    card_w, card_h = 540, 320
    gap, pad = 20, 32
    header_h = 84
    row_h = card_h + 44
    cw = pad * 2 + card_w * 2 + gap
    ch = header_h + len(items) * (row_h + 18) + 34
    canvas = Image.new("RGB", (cw, ch), (248, 250, 252))
    d = ImageDraw.Draw(canvas)
    d.text((pad, 20), f"Colab Video Restorer Preview ({remote_metrics.get('mode')} / {remote_metrics.get('gpu')})", fill=(20, 28, 42), font=load_font(24))
    d.text(
        (pad, 52),
        f"Clips: {remote_metrics.get('count')} | GPU Time: {remote_metrics.get('total_elapsed_sec')}s | Smoke: {remote_metrics.get('smoke')}",
        fill=(95, 108, 125),
        font=load_font(16),
    )

    def fit_contain(im: Image.Image, tw: int, th: int) -> Image.Image:
        ratio = min(tw / im.width, th / im.height)
        nw, nh = max(1, int(im.width * ratio)), max(1, int(im.height * ratio))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS if im.width >= nw else Image.Resampling.BILINEAR)
        box = Image.new("RGB", (tw, th), (230, 235, 242))
        box.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
        return box

    y = header_h
    f_lbl = load_font(14)
    for it in items:
        src_p = (input_root / it["input"]) if is_dir else input_root
        out_p = restored_root / it["output"]
        if not src_p.exists() or not out_p.exists():
            continue
        _, _, dur_in = get_video_meta(src_p)
        _, _, dur_out = get_video_meta(out_p)
        sync_seek = max(0.0, min(dur_in, dur_out) * 0.4)
        im_in = extract_frame_at(src_p, sync_seek)
        im_out = extract_frame_at(out_p, sync_seek)
        for col, (lbl, im_cur, color) in enumerate([
            (f"Before: {it['input']} ({it['in_size'][0]}x{it['in_size'][1]})", im_in, (88, 98, 114)),
            (f"After: {it['engine']} ({it['out_size'][0]}x{it['out_size'][1]}, {it.get('elapsed_sec')}s)", im_out, (13, 148, 136)),
        ]):
            x = pad + col * (card_w + gap)
            d.rounded_rectangle([x, y, x + card_w, y + 34], radius=6, fill=color)
            d.text((x + 12, y + 8), lbl[:68], fill=(255, 255, 255), font=f_lbl)
            canvas.paste(fit_contain(im_cur, card_w, card_h), (x, y + 38))
        y += row_h + 18

    d.text((pad, ch - 26), "Generated by colab-video-restorer (AI video restoration preview, BT.709 locked)", fill=(120, 130, 145), font=load_font(14))
    canvas.save(dest, "PNG", optimize=True)


def main():
    parser = argparse.ArgumentParser(description="End-to-end Google Colab video restoration runner")
    parser.add_argument("--input", required=True, help="Single video file or directory of videos")
    parser.add_argument("--output-dir", default="", help="Destination output directory")
    parser.add_argument("--mode", choices=["upscale", "diffusion", "deinterlace", "meeting-ppt", "interpolate"], default="upscale")
    parser.add_argument("--engine", choices=["classic", "flashvsr", "seedvr2"], default="classic")
    parser.add_argument("--sr-model", choices=["x4v3", "ultrasharp", "anime"], default="ultrasharp")
    parser.add_argument("--target-height", type=int, default=720)
    parser.add_argument("--cfr-fps", type=float, default=0.0)
    parser.add_argument("--film-grain", action="store_true")
    parser.add_argument("--fidelity", type=float, default=0.75)
    parser.add_argument("--blend", type=float, default=0.65)
    parser.add_argument("--ppt-overlay", default="")
    parser.add_argument("--crop-box", default="")
    parser.add_argument("--overlay-pos", default="")
    parser.add_argument("--overlay-size", default="")
    parser.add_argument("--scene-threshold", type=float, default=28.0)
    parser.add_argument("--gpu", choices=["T4", "L4", "A100", "G4"], default="", help="Colab GPU (default L4 for diffusion, T4 for classic/interpolate)")
    parser.add_argument("--allow-high-tier", action="store_true")
    parser.add_argument("--fuse-minutes", type=int, default=90)
    parser.add_argument("--poll-attempts", type=int, default=8)
    parser.add_argument("--poll-interval", type=int, default=15)
    parser.add_argument("--max-wait-min", type=int, default=45)
    parser.add_argument("--smoke", action="store_true", help="Only process first 2 seconds for quick validation")
    args = parser.parse_args()

    effective_engine = args.engine
    if args.mode == "diffusion" and effective_engine == "classic":
        effective_engine = "flashvsr"
    gpu = args.gpu or ("L4" if effective_engine in ("flashvsr", "seedvr2") else "T4")
    if gpu in ("A100", "G4") and not args.allow_high_tier:
        raise SystemExit(f"GPU {gpu} requires explicit user approval. Re-run with --allow-high-tier after user confirmation.")

    in_path = Path(args.input).resolve()
    if not in_path.exists():
        raise SystemExit(f"Input path does not exist: {in_path}")
    if in_path.is_file():
        if in_path.suffix.lower() not in VID_EXTS:
            raise SystemExit(f"Unsupported video extension: {in_path.suffix}")
        in_files = [(in_path, in_path.name)]
    else:
        in_files = [
            (p, p.relative_to(in_path).as_posix())
            for p in sorted(in_path.rglob("*"))
            if p.is_file() and p.suffix.lower() in VID_EXTS
        ]
        if not in_files:
            raise SystemExit(f"No supported videos found in {in_path}")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (Path.cwd() / f"colab_video_restored_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    colab_exe = find_colab_exe()
    rc_u0, out_u0, err_u0 = run_cmd([colab_exe, "usage"], timeout=30)
    start_usage = parse_usage(f"{out_u0}\n{err_u0}")
    if rc_u0 != 0 or not start_usage["parsed"]:
        raise SystemExit(f"Could not read Colab usage balance. Run `colab usage` to sign in first.\n{out_u0}\n{err_u0}")
    print(f"[audit] Start balance: {start_usage['balance_cu']} CU | Active: {start_usage['active_assignments']}", flush=True)

    session_name = f"vidsr_{uuid.uuid4().hex[:6]}"
    work_tmp = Path(tempfile.mkdtemp(prefix="colab_vidsr_"))
    state_file = work_tmp / f"{session_name}.json"
    inputs_zip = work_tmp / "vinputs.zip"
    outputs_zip = work_tmp / "voutputs.zip"

    with zipfile.ZipFile(inputs_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for abs_f, rel_posix in in_files:
            zf.write(abs_f, rel_posix)
    print(f"[pack] Packed {len(in_files)} video(s) -> {inputs_zip.stat().st_size / 1024 / 1024:.2f} MB", flush=True)

    fuse_script = str(SCRIPT_DIR / "colab_fuse.py")
    rc_f, out_f, err_f = run_cmd(
        [sys.executable, fuse_script, "--after", str(args.fuse_minutes), "--name", session_name, "--reason", f"colab-video-restorer:{args.mode}", "--json"],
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

        # Upload inputs.zip, optional PPT overlay, and remote_video_restore.py
        uploads = [(inputs_zip, "/content/vinputs.zip"), (SCRIPT_DIR / "remote_video_restore.py", "/content/remote_video_restore.py")]
        remote_ppt = ""
        if args.ppt_overlay:
            ppt_p = Path(args.ppt_overlay).resolve()
            if not ppt_p.is_file():
                raise RuntimeError(f"PPT overlay file not found: {ppt_p}")
            remote_ppt = f"/content/ppt_overlay{ppt_p.suffix}"
            uploads.append((ppt_p, remote_ppt))

        for local_f, remote_f in uploads:
            rc_up, out_up, err_up = run_cmd([colab_exe, "--config", str(state_file), "upload", "-s", session_name, str(local_f), remote_f], timeout=600)
            if rc_up != 0:
                raise RuntimeError(f"Upload failed for {local_f.name}: {err_up or out_up}")

        # Build remote command arguments
        cli_args = [
            "python3", "-u", "/content/remote_video_restore.py",
            "--inputs", "/content/vjob/inputs",
            "--outputs", "/content/vjob/outputs",
            "--mode", args.mode,
            "--engine", effective_engine,
            "--sr-model", args.sr_model,
            "--target-height", str(args.target_height),
            "--cfr-fps", str(args.cfr_fps),
            "--fidelity", str(args.fidelity),
            "--blend", str(args.blend),
            "--scene-threshold", str(args.scene_threshold),
        ]
        if args.film_grain:
            cli_args.append("--film-grain")
        if args.smoke:
            cli_args.append("--smoke")
        if remote_ppt:
            cli_args += ["--ppt-overlay", remote_ppt]
        if args.crop_box:
            cli_args += ["--crop-box", args.crop_box]
        if args.overlay_pos:
            cli_args += ["--overlay-pos", args.overlay_pos]
        if args.overlay_size:
            cli_args += ["--overlay-size", args.overlay_size]

        # Write local driver + launcher + poller files (using `colab exec -f` prevents stdin hangs!)
        setup_and_launch = work_tmp / "launch_job.py"
        setup_and_launch.write_text(
            f"""
import json, shlex, shutil, subprocess, zipfile
from pathlib import Path

in_root = Path('/content/vjob/inputs')
out_root = Path('/content/vjob/outputs')
shutil.rmtree(in_root, ignore_errors=True)
shutil.rmtree(out_root, ignore_errors=True)
in_root.mkdir(parents=True, exist_ok=True)
out_root.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile('/content/vinputs.zip') as zf:
    for info in zf.infolist():
        rel = info.filename.replace('\\\\', '/').lstrip('/')
        if not rel or rel.endswith('/'):
            continue
        dest = in_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as s, open(dest, 'wb') as d:
            shutil.copyfileobj(s, d)

deps = ['spandrel', 'spandrel_extra_arches', 'facexlib', 'timm', 'einops', 'huggingface_hub', 'opencv-python-headless']
subprocess.run(['pip', 'install', '-q', *deps], check=True)

cmd_str = ' '.join(shlex.quote(c) for c in {json.dumps(cli_args)})
pack_py = (
    "import zipfile; from pathlib import Path; "
    "out=Path('/content/vjob/outputs'); "
    "zf=zipfile.ZipFile('/content/voutputs.zip','w',zipfile.ZIP_DEFLATED); "
    "[zf.write(f, f.relative_to(out).as_posix()) for f in sorted(out.rglob('*')) if f.is_file()]; "
    "zf.close()"
)
# Write wrapper script and run detached
Path('/content/run_vjob.sh').write_text(
    "#!/usr/bin/env bash\\nset -o pipefail\\n"
    + cmd_str + "\\nrc=$?\\n"
    + "if [ $rc -eq 0 ]; then python3 -c " + shlex.quote(pack_py) + "; rc=$?; fi\\n"
    + "echo $rc > /content/vjob.done\\n",
    encoding='utf-8',
)
Path('/content/vjob.done').unlink(missing_ok=True)
p = subprocess.Popen(['bash', '-c', 'bash /content/run_vjob.sh > /content/vjob.log 2>&1'], start_new_session=True)
print('LAUNCHED_VJOB_PID', p.pid)
""",
            encoding="utf-8",
        )
        poll_py = work_tmp / "poll_job.py"
        poll_py.write_text(
            """
from pathlib import Path
done = Path('/content/vjob.done')
log = Path('/content/vjob.log')
state = done.read_text().strip() if done.exists() else 'RUNNING'
print('STATE:' + state)
if log.exists():
    lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
    print('\\n'.join(lines[-25:]))
""",
            encoding="utf-8",
        )

        print("[run] Installing lightweight deps and launching detached GPU video job...", flush=True)
        rc_l, out_l, err_l = run_cmd([colab_exe, "--config", str(state_file), "exec", "-s", session_name, "-f", str(setup_and_launch), "--timeout", "180"], timeout=240)
        print(out_l, flush=True)
        if rc_l != 0 or "LAUNCHED_VJOB_PID" not in out_l:
            raise RuntimeError(f"Failed to launch remote job:\n{err_l or out_l}")

        # Poll cleanly until done
        deadline = time.time() + args.max_wait_min * 60
        last_log_tail = ""
        while True:
            time.sleep(args.poll_interval)
            rc_p, out_p, err_p = run_cmd([colab_exe, "--config", str(state_file), "exec", "-s", session_name, "-f", str(poll_py), "--timeout", "60"], timeout=90)
            if rc_p != 0:
                print(f"[poll] transient warning: {err_p or out_p}", flush=True)
                if time.time() > deadline:
                    raise RuntimeError("Timed out waiting for remote video job.")
                continue
            lines = out_p.splitlines()
            state_line = next((l for l in lines if l.startswith("STATE:")), "STATE:RUNNING")
            state = state_line.split(":", 1)[1].strip()
            tail = "\n".join(lines[1:])
            if tail and tail != last_log_tail:
                print(f"[remote] {tail.splitlines()[-1]}", flush=True)
                last_log_tail = tail
            if state != "RUNNING":
                if state != "0":
                    raise RuntimeError(f"Remote video job failed (exit={state}):\n{tail}")
                print("[remote] Job completed with exit=0!", flush=True)
                break
            if time.time() > deadline:
                raise RuntimeError(f"Remote video job exceeded --max-wait-min {args.max_wait_min}.")

        # Download outputs.zip & export session_log.ipynb
        rc_dl, out_dl, err_dl = run_cmd([colab_exe, "--config", str(state_file), "download", "-s", session_name, "/content/voutputs.zip", str(outputs_zip)], timeout=600)
        if rc_dl != 0:
            raise RuntimeError(f"Download failed: {err_dl or out_dl}")

        ipynb_path = out_dir / "session_log.ipynb"
        run_cmd([colab_exe, "--config", str(state_file), "log", "-s", session_name, "-o", str(ipynb_path)], timeout=60)

        with zipfile.ZipFile(outputs_zip) as zf:
            zf.extractall(out_dir)

        rm_path = out_dir / "remote_metrics.json"
        if rm_path.exists():
            remote_metrics = json.loads(rm_path.read_text(encoding="utf-8"))
        build_video_compare_preview(in_path, in_path.is_dir(), out_dir / "restored", remote_metrics, out_dir / "compare_preview.png")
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
