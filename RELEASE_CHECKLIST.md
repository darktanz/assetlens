# Release & SignPath Foundation Checklist

## Pre-Release Verification
- [ ] Version matches across `src-tauri/Cargo.toml`, `src-tauri/tauri.conf.json`, and `builds/AssetLens-v<version>-win64-portable.zip` (`1.0.1`).
- [ ] `cargo check --manifest-path src-tauri\Cargo.toml --message-format=short` passes with 0 errors.
- [ ] `cargo test --manifest-path src-tauri\Cargo.toml --lib --message-format=short` passes with 0 failures.
- [ ] `run_frontend_tests.py` passes (`IPC_CONTRACT_OK`, `0` JS/CSP errors, `0` horizontal overflow, all-tab layout checks).
- [ ] `builds\AssetLens-v1.0.1-win64-portable.zip` verified clean:
  - Contains `assetlens.exe`, `DirectML.dll`, `models\*.json`, `models\shape\*\*.json`, `scripts\download_models.ps1`, `LICENSE`, `THIRD_PARTY_NOTICES.md`, `README.md`, `SHA256SUMS.txt`.
  - Contains **0** files from `data\`, `sessions\`, `.env`, `eval_swarm\`, `AGENTS.md`, `.agents\`, `*.log`, or `*.onnx`.
- [ ] `SHA256SUMS.txt` digest matches extracted `assetlens.exe`.
- [ ] Upstream Hugging Face FP16 model digests pinned to 40-char commit hashes in `scripts\download_models.ps1` and `src-tauri\src\model_dl.rs`.

## SignPath Foundation Eligibility (Free Open-Source Code Signing)
- [ ] Public GitHub repository under an OSI-approved license (`MIT`, see `LICENSE`) — non-commercial open-source project.
- [ ] Builds produced reproducibly by public GitHub Actions (`.github/workflows/release.yml`), never uploaded from a developer laptop.
- [ ] Sign **only project-owned binaries** (`assetlens.exe`); keep Microsoft's upstream `DirectML.dll` unmodified/unsigned by us.
- [ ] Consistent product name (`AssetLens`) and version (`1.0.1`) across `Cargo.toml`, `tauri.conf.json`, and PE metadata.
- [ ] Transparent publisher/privacy policy in `README.md` (local-only storage, user-supplied Telegram keys, no telemetry, clear `data/` uninstall note).
- [ ] Community traction / active public commit history ready for SignPath Foundation review.
- [ ] Until SignPath approval is active, keep draft/unsigned release notes transparent (`More info -> Run anyway` + `SHA256SUMS.txt`).
