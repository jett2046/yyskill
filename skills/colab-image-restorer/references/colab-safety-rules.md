# Colab Compute Budget & Safety Guardrails

Always follow these 9 rules whenever provisioning or operating Google Colab GPUs through `google-colab-cli`:

1. **Audit Before Provisioning**: Run `colab usage` and `colab sessions` before creating any session. Record the starting compute-unit (CU) balance and active assignments. If authentication has expired or balance cannot be read, stop and ask the user to authorize in their browser.
2. **Tiered GPU Approval & Exact Spelling**:
   - `T4` (15 GB, ~1.24 CU/hr) and `L4` (24 GB, ~2.33 CU/hr) may be provisioned directly as needed.
   - `A100`, `G4`, `H100`, or `--high-mem` require explicit user confirmation before requesting.
   - Always pass exact uppercase GPU names (`T4`, `L4`, `A100`, `G4`). Unrecognized values in `google-colab-cli` can silently fall back to `A100`.
3. **Session & State Isolation**: Always pass a unique session name (`-s <name>`) and an isolated state file via the global flag BEFORE the subcommand: `colab --config <state.json> new -s <name> --gpu L4`. Never touch or stop sessions started by other tasks unless running an emergency `--all` fuse.
4. **Zero-Retry Polling Against Orphan Runtimes**: Set `COLAB_CLI_ASSIGN_RETRIES=0` during GPU polling so a 503 capacity rejection returns immediately instead of hanging and risking orphaned runtimes when interrupted.
5. **Smoke-Test First on Heavy Batches**: When running a large batch (>10 images) or heavy diffusion model for the first time, validate 1 sample image first (`--smoke`) to confirm VRAM and visual fidelity before launching the full job.
6. **Extended Execution Timeout**: `colab exec` defaults to a 30-second idle timeout. Always pass `--timeout 900` for model downloads, diffusion inference, or batch runs.
7. **Mandatory Shutdown & Zero-Assignment Double Check**: Regardless of success or error, always terminate the session (`colab --config <state.json> stop -s <name>`), wait ~6 seconds, then verify both `colab sessions` (no active sessions) and `colab usage` (`Active assignments: 0` and `Usage rate: 0.00/hr`). If not zero after retries, immediately alert the user to disconnect manually at `https://colab.research.google.com/`.
8. **Export Reproducible Notebook**: Before stopping the VM, export session history (`colab log -s <name> -o <path>.ipynb`) so code, parameters, and logs are preserved after ephemeral VM teardown.
9. **Never Purchase Units**: Never run `colab pay` or initiate any billing purchase on the user's behalf.

## GPU Selection Cheat Sheet

| GPU | VRAM | Typical Rate (Pro) | Best For |
| :--- | :---: | :---: | :--- |
| `T4` | 15 GB | ~1.24 CU/hr | Fast classic SR (`Real-ESRGAN`, `4x-UltraSharp`, `anime_6B`), `GFPGAN`, `CodeFormer`, `DDColor`, batch folders |
| `L4` | 24 GB | ~2.33 CU/hr | Heavy diffusion reconstruction (`SeedVR2 3B FP8`), large high-res batches, combined `SeedVR2 + DDColor` |
| `A100` | 40/80 GB | ~8.16 CU/hr | Ask user first; only needed for `SeedVR2 7B FP16` |
