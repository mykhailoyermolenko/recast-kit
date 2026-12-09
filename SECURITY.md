# Security Policy

## Reporting a Vulnerability

If you discover a security issue — such as archive path traversal, unsafe checkpoint deserialization, shell injection in model adapters, or accidental credential persistence — please **do not** open a public issue.

Report it privately through GitHub's private vulnerability reporting: open a private advisory at https://github.com/mykhailoyermolenko/recast-kit/security/advisories/new (Security tab → "Report a vulnerability") with reproduction steps.

## Security Design Invariants

RecastKit enforces several strict local and cloud safety boundaries:

- **No unsafe pickle loading**: Official FSDP2 checkpoints are converted under strict allowlists (`weights_only=True` where supported) and verified by SHA-256.
- **No shell expansion in finishing adapters**: External commands (`GIMM-VFI`, `MatAnyone 2`, `RelayVSR X2`) are invoked strictly via argv lists (`subprocess.run(..., shell=False)`).
- **Path containment**: Archive extraction (`safe_extract`), manifest asset resolution, and delivery publishing explicitly block path traversal (`..` / symlinks escaping root).
- **Zero credential persistence**: `HF_TOKEN` is read from the environment and never written to `model-paths.json`, manifests, or run reports.
