#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-platform environment inspector for colab-video-restorer.
Checks Python >= 3.10, ffmpeg, ffprobe, Pillow, NumPy, uv, google-colab-cli,
OAuth login status, compute-unit balance, and active Colab sessions. Non-destructive.

Usage:
  python scripts/check_env.py
  python scripts/check_env.py --json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    local_bin = Path.home() / ".local" / "bin"
    if local_bin.exists():
        sep = ";" if os.name == "nt" else ":"
        cur = env.get("PATH", "")
        if str(local_bin).lower() not in cur.lower():
            env["PATH"] = f"{local_bin}{sep}{cur}"
    return env


def find_exe(name: str) -> str | None:
    env = build_env()
    found = shutil.which(name, path=env.get("PATH"))
    if found:
        return found
    for suffix in (".exe", "") if os.name == "nt" else ("",):
        cand = Path.home() / ".local" / "bin" / f"{name}{suffix}"
        if cand.exists():
            return str(cand)
    return None


def run_cmd(cmd: list[str], timeout: int = 30) -> tuple[int, str, str]:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=build_env(),
            timeout=timeout,
        )
        return res.returncode, res.stdout.strip(), res.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"Command timed out after {timeout}s (likely waiting for browser OAuth login)"
    except Exception as exc:
        return -1, "", str(exc)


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


def main():
    parser = argparse.ArgumentParser(description="Inspect local environment for colab-video-restorer")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    parser.add_argument("--skip-auth-check", action="store_true", help="Skip calling colab usage")
    args = parser.parse_args()

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 10)
    pillow_ok = importlib.util.find_spec("PIL") is not None
    numpy_ok = importlib.util.find_spec("numpy") is not None
    ffmpeg_path = find_exe("ffmpeg")
    ffprobe_path = find_exe("ffprobe")
    uv_path = find_exe("uv")
    colab_path = find_exe("colab")

    missing = []
    install_commands = []

    if not py_ok:
        missing.append("python>=3.10")
        install_commands.append("Install Python 3.10+ from https://www.python.org/downloads/")

    if not ffmpeg_path or not ffprobe_path:
        missing.append("ffmpeg/ffprobe")
        if os.name == "nt":
            install_commands.append("winget install Gyan.FFmpeg")
        elif platform.system() == "Darwin":
            install_commands.append("brew install ffmpeg")
        else:
            install_commands.append("sudo apt-get update && sudo apt-get install -y ffmpeg")

    py_pkgs = []
    if not pillow_ok:
        missing.append("Pillow")
        py_pkgs.append("pillow")
    if not numpy_ok:
        missing.append("numpy")
        py_pkgs.append("numpy")
    if py_pkgs:
        install_commands.append(f'"{sys.executable}" -m pip install ' + " ".join(py_pkgs))

    if not uv_path:
        missing.append("uv")
        if os.name == "nt":
            install_commands.append('powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"')
        else:
            install_commands.append("curl -LsSf https://astral.sh/uv/install.sh | sh")

    if not colab_path:
        missing.append("google-colab-cli")
        install_commands.append("uv tool install google-colab-cli")

    colab_version = None
    colab_auth = False
    usage_info = {"parsed": False, "balance_cu": None, "usage_rate_per_hr": None, "active_assignments": None}
    auth_note = ""

    if colab_path:
        rc_v, out_v, err_v = run_cmd([colab_path, "version"], timeout=15)
        if rc_v == 0:
            colab_version = (out_v or err_v).splitlines()[0].strip() if (out_v or err_v) else "installed"
        if not args.skip_auth_check:
            rc_u, out_u, err_u = run_cmd([colab_path, "usage"], timeout=20)
            combined = f"{out_u}\n{err_u}".strip()
            usage_info = parse_usage(combined)
            if rc_u == 0 and usage_info["parsed"]:
                colab_auth = True
            else:
                auth_note = combined or "Unable to read Colab usage. Run `colab usage` manually to complete browser OAuth login."

    ready = (
        py_ok
        and bool(ffmpeg_path)
        and bool(ffprobe_path)
        and pillow_ok
        and numpy_ok
        and bool(colab_path)
        and (colab_auth or args.skip_auth_check)
    )
    report = {
        "ready": ready,
        "os": platform.system(),
        "python": {"executable": sys.executable, "version": py_ver, "ok": py_ok},
        "packages": {"Pillow": pillow_ok, "numpy": numpy_ok},
        "tools": {
            "ffmpeg": {"installed": bool(ffmpeg_path), "path": ffmpeg_path},
            "ffprobe": {"installed": bool(ffprobe_path), "path": ffprobe_path},
            "uv": {"installed": bool(uv_path), "path": uv_path},
            "colab": {"installed": bool(colab_path), "path": colab_path, "version": colab_version},
        },
        "colab_authenticated": colab_auth,
        "colab_usage": usage_info,
        "auth_note": auth_note,
        "missing": missing,
        "suggested_install_commands": install_commands,
        "next_step": (
            "Environment ready! Proceed to Step 2 (inspect_video.py)."
            if ready
            else (
                "Ask user confirmation before running suggested_install_commands."
                if missing
                else "Ask user to run `colab usage` and sign in with their Colab subscription Google account."
            )
        ),
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"OS: {report['os']} | Python: {py_ver} ({'OK' if py_ok else 'NEED >=3.10'})")
        print(f"Media: ffmpeg={ffmpeg_path or 'MISSING'} | ffprobe={ffprobe_path or 'MISSING'}")
        print(f"Packages: Pillow={'OK' if pillow_ok else 'MISSING'}, numpy={'OK' if numpy_ok else 'MISSING'}")
        print(f"Tools: uv={uv_path or 'MISSING'} | colab={colab_path or 'MISSING'} ({colab_version or '-'})")
        if colab_auth:
            print(
                f"Colab Auth: OK | Balance: {usage_info['balance_cu']} CU | "
                f"Rate: {usage_info['usage_rate_per_hr']}/hr | Active: {usage_info['active_assignments']}"
            )
        elif colab_path and not args.skip_auth_check:
            print(f"Colab Auth: NOT READY ({auth_note})")
        if install_commands:
            print("\nSuggested install commands (ask user before running):")
            for c in install_commands:
                print(f"  {c}")
        print(f"\nStatus: {'READY' if ready else 'ACTION_REQUIRED'}")

    sys.exit(0 if ready else 1)


if __name__ == "__main__":
    main()
