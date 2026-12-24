#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-platform detached Colab auto-shutdown fuse (failsafe against idle GPU billing).
- Windows: registers a one-shot Windows Scheduled Task (survives terminal/IDE exit).
- macOS / Linux: spawns a detached background process (start_new_session=True) with PID state tracking.

Usage:
  python scripts/colab_fuse.py --after 90 --reason "image restore"
  python scripts/colab_fuse.py --status
  python scripts/colab_fuse.py --cancel
  python scripts/colab_fuse.py --now --reason "emergency stop"
"""
from __future__ import annotations

import argparse
import base64
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

TASK_PREFIX = "ColabSkills_Fuse"
FUSE_HOME = Path.home() / ".cache" / "colab-skills-fuse"
LOGS_DIR = FUSE_HOME / "logs"
POSIX_STATE = FUSE_HOME / "posix_fuses.json"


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


def find_colab_exe() -> str | None:
    env = build_env()
    found = shutil.which("colab", path=env.get("PATH"))
    if found:
        return found
    for suffix in (".exe", "") if os.name == "nt" else ("",):
        cand = Path.home() / ".local" / "bin" / f"colab{suffix}"
        if cand.exists():
            return str(cand)
    return None


def run_colab(colab_exe: str, args: list[str], timeout: int = 90) -> tuple[int, str, str]:
    try:
        res = subprocess.run(
            [colab_exe, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=build_env(),
            timeout=timeout,
        )
        return res.returncode, res.stdout.strip(), res.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)


def parse_usage(text: str) -> dict:
    bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", text, re.I)
    rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/hr", text, re.I)
    active = re.search(r"Active assignments:\s*([0-9]+)", text, re.I)
    return {
        "parsed": bool(active and rate),
        "balance": float(bal.group(1)) if bal else None,
        "rate": float(rate.group(1)) if rate else None,
        "active": int(active.group(1)) if active else None,
    }


def ps_quote(val: str) -> str:
    return "'" + str(val).replace("'", "''") + "'"


def run_ps(script: str) -> tuple[int, str, str]:
    wrapped = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $OutputEncoding=[System.Text.Encoding]::UTF8;\n" + script
    enc = base64.b64encode(wrapped.encode("utf-16le")).decode("ascii")
    res = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", enc],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    return res.returncode, res.stdout.strip(), res.stderr.strip()


def sanitize_tag(s: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "", s or "")[:20]
    return cleaned or "auto"


def register_fuse(after_minutes: int, reason: str, tag: str) -> dict:
    if after_minutes < 1 or after_minutes > 720:
        raise ValueError("--after must be between 1 and 720 minutes")
    FUSE_HOME.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    target_dt = datetime.datetime.now() + datetime.timedelta(minutes=after_minutes)
    stamp = target_dt.strftime("%Y%m%d_%H%M%S")
    task_name = f"{TASK_PREFIX}_{stamp}_{sanitize_tag(tag)}"
    script_path = str(Path(__file__).resolve())

    if os.name == "nt":
        inner = (
            f"& {ps_quote(sys.executable)} {ps_quote(script_path)} "
            f"'--execute-task' {ps_quote(task_name)} '--reason' {ps_quote(reason or 'scheduled fuse')}"
        )
        inner_enc = base64.b64encode(inner.encode("utf-16le")).decode("ascii")
        action_args = f"-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -EncodedCommand {inner_enc}"
        desc = f"ColabSkills Fuse | reason={reason or 'auto'} | at={target_dt.strftime('%Y-%m-%d %H:%M:%S')}"
        ps = f"""
$ErrorActionPreference = 'Stop'
$t = Get-Date -Year {target_dt.year} -Month {target_dt.month} -Day {target_dt.day} -Hour {target_dt.hour} -Minute {target_dt.minute} -Second {target_dt.second}
$act = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument {ps_quote(action_args)}
$trg = New-ScheduledTaskTrigger -Once -At $t
$cfg = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
Register-ScheduledTask -TaskName {ps_quote(task_name)} -Action $act -Trigger $trg -Settings $cfg -Description {ps_quote(desc)} -Force | Out-Null
Write-Output ("REGISTERED:" + {ps_quote(task_name)})
"""
        rc, out, err = run_ps(ps)
        if rc != 0 or f"REGISTERED:{task_name}" not in out:
            raise RuntimeError(f"Failed to register Windows Scheduled Task: {err or out}")
        return {
            "backend": "windows-scheduled-task",
            "task_name": task_name,
            "trigger_at": target_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "reason": reason,
        }

    # POSIX detached background sleeper
    delay_sec = after_minutes * 60
    proc = subprocess.Popen(
        [
            sys.executable,
            script_path,
            "--posix-sleep",
            str(delay_sec),
            "--execute-task",
            task_name,
            "--reason",
            reason or "scheduled fuse",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    records = load_posix_records()
    records.append({
        "task_name": task_name,
        "pid": proc.pid,
        "trigger_at": target_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "reason": reason,
    })
    save_posix_records(records)
    return {
        "backend": "posix-detached-timer",
        "task_name": task_name,
        "pid": proc.pid,
        "trigger_at": target_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "reason": reason,
    }


def load_posix_records() -> list[dict]:
    if not POSIX_STATE.exists():
        return []
    try:
        items = json.loads(POSIX_STATE.read_text(encoding="utf-8"))
    except Exception:
        return []
    alive = []
    for it in items:
        pid = it.get("pid")
        if pid:
            try:
                os.kill(int(pid), 0)
                alive.append(it)
            except OSError:
                pass
    return alive


def save_posix_records(records: list[dict]):
    FUSE_HOME.mkdir(parents=True, exist_ok=True)
    POSIX_STATE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def list_fuses() -> list[dict]:
    if os.name == "nt":
        ps = f"""
$ErrorActionPreference = 'SilentlyContinue'
$tasks = Get-ScheduledTask | Where-Object {{ $_.TaskName -like {ps_quote(TASK_PREFIX + '*')} }}
$items = @()
foreach ($t in $tasks) {{
  $info = Get-ScheduledTaskInfo -TaskName $t.TaskName -ErrorAction SilentlyContinue
  $next = if ($info -and $info.NextRunTime -and $info.NextRunTime.Year -gt 1900) {{ $info.NextRunTime.ToString('yyyy-MM-dd HH:mm:ss') }} else {{ '' }}
  $items += [PSCustomObject]@{{ task_name=$t.TaskName; state=[string]$t.State; trigger_at=$next; description=[string]$t.Description }}
}}
if ($items.Count -eq 0) {{ Write-Output '[]' }} else {{ ConvertTo-Json -InputObject @($items) -Compress }}
"""
        rc, out, _ = run_ps(ps)
        if rc != 0 or not out:
            return []
        try:
            data = json.loads(out)
            return data if isinstance(data, list) else [data]
        except Exception:
            return []
    return load_posix_records()


def cancel_fuses(target_name: str | None = None) -> list[str]:
    if os.name == "nt":
        flt = f"$_.TaskName -eq {ps_quote(target_name)}" if target_name else f"$_.TaskName -like {ps_quote(TASK_PREFIX + '*')}"
        ps = f"""
$ErrorActionPreference = 'SilentlyContinue'
$tasks = Get-ScheduledTask | Where-Object {{ {flt} }}
$removed = @()
foreach ($t in $tasks) {{
  Unregister-ScheduledTask -TaskName $t.TaskName -Confirm:$false -ErrorAction SilentlyContinue
  $removed += $t.TaskName
}}
if ($removed.Count -eq 0) {{ Write-Output '[]' }} else {{ ConvertTo-Json -InputObject @($removed) -Compress }}
"""
        rc, out, _ = run_ps(ps)
        if rc != 0 or not out:
            return []
        try:
            data = json.loads(out)
            return data if isinstance(data, list) else [data]
        except Exception:
            return []

    records = load_posix_records()
    kept = []
    removed = []
    for r in records:
        if target_name and r["task_name"] != target_name:
            kept.append(r)
            continue
        try:
            os.kill(int(r["pid"]), signal.SIGTERM)
        except OSError:
            pass
        removed.append(r["task_name"])
    save_posix_records(kept)
    return removed


def execute_stop_and_verify(mode: str, task_name: str | None, reason: str) -> dict:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now()
    colab_exe = find_colab_exe()
    lines = [
        "=== Colab Skills Failsafe Fuse Report ===",
        f"Time: {now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Mode: {mode}",
        f"Task: {task_name or '-'}",
        f"Reason: {reason or '-'}",
        f"Colab CLI: {colab_exe or 'NOT_FOUND'}",
    ]
    ok_zero = False
    final_usage = {"parsed": False, "balance": None, "rate": None, "active": None}

    if colab_exe:
        for attempt in range(1, 4):
            rc_s, out_s, err_s = run_colab(colab_exe, ["stop", "--all"])
            lines.append(f"[Attempt {attempt}/3] colab stop --all (rc={rc_s}): {out_s or err_s or '-'}")
            time.sleep(6)
            rc_ls, out_ls, err_ls = run_colab(colab_exe, ["sessions"])
            rc_u, out_u, err_u = run_colab(colab_exe, ["usage"])
            lines.append(f"  sessions (rc={rc_ls}): {out_ls or err_ls or '-'}")
            lines.append(f"  usage (rc={rc_u}): {out_u or err_u or '-'}")
            final_usage = parse_usage(f"{out_u}\n{err_u}")
            if final_usage["parsed"] and final_usage["active"] == 0 and final_usage["rate"] == 0.0:
                ok_zero = True
                lines.append(f"  VERIFIED_ZERO: Active=0, Rate=0.00/hr, Balance={final_usage['balance']} CU")
                break
        if not ok_zero:
            lines.append("[CRITICAL] Could not confirm Active assignments: 0! Manually disconnect at https://colab.research.google.com/")

    if task_name:
        cancel_fuses(task_name)

    log_file = LOGS_DIR / f"{now.strftime('%Y%m%d_%H%M%S')}_{sanitize_tag(mode)}.log"
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rec = {
        "timestamp": now.isoformat(timespec="seconds"),
        "mode": mode,
        "task_name": task_name,
        "reason": reason,
        "ok_zero": ok_zero,
        "balance_cu": final_usage["balance"],
        "active_assignments": final_usage["active"],
        "log_file": str(log_file),
    }
    with (FUSE_HOME / "history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def main():
    parser = argparse.ArgumentParser(description="Cross-platform Colab auto-shutdown fuse")
    parser.add_argument("--after", type=int, help="Auto-stop all Colab sessions after N minutes (1-720)")
    parser.add_argument("--name", default="auto", help="Short label for the scheduled fuse")
    parser.add_argument("--reason", default="", help="Reason note")
    parser.add_argument("--status", action="store_true", help="List armed fuses and recent history")
    parser.add_argument("--cancel", nargs="?", const="__ALL__", help="Cancel all fuses or a specific task name")
    parser.add_argument("--now", action="store_true", help="Immediately stop all Colab sessions and verify zero")
    parser.add_argument("--execute-task", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--posix-sleep", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    if args.posix_sleep > 0:
        time.sleep(args.posix_sleep)

    if args.execute_task:
        res = execute_stop_and_verify("scheduled", args.execute_task, args.reason)
        sys.exit(0 if res["ok_zero"] else 1)

    if args.now:
        res = execute_stop_and_verify("manual-now", None, args.reason or "manual stop")
        print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else f"Stop verified zero: {res['ok_zero']} | Balance: {res['balance_cu']} CU | Log: {res['log_file']}")
        sys.exit(0 if res["ok_zero"] else 1)

    if args.status:
        active = list_fuses()
        hist = []
        hp = FUSE_HOME / "history.jsonl"
        if hp.exists():
            for line in hp.read_text(encoding="utf-8").splitlines()[-5:]:
                try:
                    hist.append(json.loads(line))
                except Exception:
                    pass
        if args.json:
            print(json.dumps({"active_fuses": active, "recent_history": hist}, ensure_ascii=False, indent=2))
        else:
            print(f"Active fuses ({len(active)}):")
            for f in active:
                print(f"  - {f.get('task_name')} | trigger_at={f.get('trigger_at')}")
            print(f"Recent history ({len(hist)}):")
            for h in hist:
                print(f"  - [{h.get('timestamp')}] {h.get('mode')} | zero={h.get('ok_zero')} | balance={h.get('balance_cu')} CU")
        return

    if args.cancel is not None:
        target = None if args.cancel == "__ALL__" else args.cancel
        removed = cancel_fuses(target)
        print(json.dumps({"removed": removed}, ensure_ascii=False, indent=2) if args.json else f"Cancelled {len(removed)} fuse(s): {', '.join(removed) or 'none'}")
        return

    if args.after is not None:
        reg = register_fuse(args.after, args.reason, args.name)
        print(json.dumps(reg, ensure_ascii=False, indent=2) if args.json else f"Armed fuse {reg['task_name']} at {reg['trigger_at']} ({reg['backend']})")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
