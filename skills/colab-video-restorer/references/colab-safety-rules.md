# Colab Video Compute Budget & Safety Guardrails

Always follow these 9 rules whenever provisioning or operating Google Colab GPUs for video restoration via `google-colab-cli`:

1. **Audit Before Provisioning**: Run `colab usage` and `colab sessions` before creating any session. Record the starting compute-unit (CU) balance and active assignments.
2. **Tiered GPU Approval & Exact Spelling**:
   - `T4` (15 GB, ~1.24 CU/hr) and `L4` (24 GB, ~2.33 CU/hr) may be provisioned directly as needed.
   - `A100`, `G4`, `H100`, or `--high-mem` require explicit user confirmation before requesting.
   - Always pass exact uppercase GPU names (`T4`, `L4`, `A100`, `G4`). Unrecognized names can silently fall back to `A100`.
3. **Session & State Isolation**: Always pass a unique session name (`-s <name>`) and an isolated state file via the global flag BEFORE the subcommand: `colab --config <state.json> new -s <name> --gpu L4`.
4. **Zero-Retry Polling Against Orphan Runtimes**: Always set `COLAB_CLI_ASSIGN_RETRIES=0` when allocating GPUs so HTTP 503 capacity rejections return immediately instead of creating orphan sessions if interrupted.
5. **Smoke-Test First (`--smoke`)**: Video diffusion processes dozens to thousands of frames. Always validate a 2-second clip (`--smoke`) before committing a long clip to `FlashVSR+` or `SeedVR2 3B`. Split clips longer than 3 minutes locally into 2–3 minute segments.
6. **Detached File-Based Execution (`colab exec -f`)**: Never pipe long multi-minute video scripts over stdin or rely on default 30-second timeouts. Launch remote video processing detached via `colab exec -f`, log to `/content/<job>.log` + `.done`, and poll cleanly until completion.
7. **Mandatory Shutdown & Zero-Assignment Double Check**: Regardless of success or error, always terminate the session (`colab --config <state.json> stop -s <name>`), wait ~6 seconds, then verify both `colab sessions` (no active sessions) and `colab usage` (`Active assignments: 0` and `Usage rate: 0.00/hr`). Keep the OS-level failsafe fuse (`scripts/colab_fuse.py`) armed until zero is confirmed.
8. **Export Reproducible Notebook**: Before stopping the VM, export session history (`colab log -s <name> -o <path>.ipynb`) so commands, parameters, and logs are preserved after teardown.
9. **Never Purchase Units**: Never run `colab pay` or initiate any billing purchase on the user's behalf.

## Video GPU Selection Cheat Sheet

| GPU | VRAM | Typical Rate (Pro) | Best For |
| :--- | :---: | :---: | :--- |
| `T4` | 15 GB | ~1.24 CU/hr | Fast classic SR (`Real-ESRGAN x4v3`, `4x-UltraSharp`), `CodeFormer` meeting rescue, `Practical-RIFE v4.25` 2× interpolation |
| `L4` | 24 GB | ~2.33 CU/hr | 2026 video diffusion (`FlashVSR+` Triton ~1.0 FPS, `SeedVR2 3B FP8`), NVENC high-speed pipes, 480i DV diffusion rescue |
| `A100` | 40/80 GB | ~8.16 CU/hr | Ask user first; only needed for 4K multi-minute diffusion or `SeedVR2 7B FP16` |
