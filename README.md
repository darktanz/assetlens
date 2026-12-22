# AssetLens: Local Telegram Channel & 3D Asset Image Search

A local Windows desktop app for searching 3D models, PBR textures, and Telegram channel catalogs by image, shape, or text.

Website: [https://darktanz.github.io/assetlens/](https://darktanz.github.io/assetlens/)

[![Listed on Rustyard](https://rustyard.store/badge.svg)](https://rustyard.store/apps/assetlens/)

![AssetLens image search preview](docs/assets/search-preview.png)

[Download the latest Windows portable release](../../releases/latest)

## Why I built it

Finding a specific chair, lamp, or travertine texture across dozens of Telegram 3D asset channels and local folders takes too long with filename search alone. AssetLens indexes preview thumbnails on your own machine so you can drop a reference image, crop to one object, and get visually similar results fast.

## Install (Windows 10 / 11 x64)

1. Download `AssetLens-v1.0.1-win64-portable.zip` (~26 MB) from the [latest release](../../releases/latest).
2. Verify the download before extracting by comparing `Get-FileHash .\AssetLens-v1.0.1-win64-portable.zip -Algorithm SHA256` against the checksum listed in the release notes.
3. Extract the zip to a writable folder (for example `C:\Apps\AssetLens`) and run `assetlens.exe`.
   - This v1.0.1 build is unsigned. If Windows SmartScreen appears, check `SHA256SUMS.txt` first, then choose **More info -> Run anyway**.
4. Open **Settings** (a red dot appears on the Settings tab while models are missing) and click **Download Models** (~1.56 GB of free open-source ONNX models).
   - You can also run `powershell -ExecutionPolicy Bypass -File .\scripts\download_models.ps1` from the extracted folder.
5. Keep **Hardware Profile** set to **Auto (Recommended)** so batch size and VRAM guards adjust to your GPU automatically.

![AssetLens Settings preview showing first-run model download card](docs/assets/settings-preview.png)

## What it does

- **Image search and cropping:** Drop, paste (`Ctrl+V`), or load a reference image URL, crop around a single object, and search across indexed Telegram posts.
- **Shape similarity:** Toggle background removal (BiRefNet cutout) and shape-only search (DINOv2) to match silhouettes even when colors or materials differ.
- **Hybrid text search:** Combines CLIP embeddings with SQLite FTS5 keyword search so queries like `oak lounge chair` or `travertine slab` work offline.
- **Telegram channel sync:** Connect your own Telegram API keys, pick public channels or groups, and run Auto Download and Auto Analyze independently.
- **Local library matching:** Point AssetLens at a local folder of archives and textures, browse items offline, and jump to visually similar catalog posts.
- **Dark and Light themes:** Switch modes from the top-right toggle without restarting.

## How it works

- **Desktop app:** Rust and Tauri v2 with a single-file WebView2 UI.
- **Local AI inference:** ONNX Runtime (`ort`) with DirectML GPU acceleration and CPU fallback. Uses FP16 CLIP ViT-L/14@336 (image and text), DINOv2-with-registers-Large (shape), and BiRefNet-Lite-512 (foreground cutout).
- **Storage and indexes:** Append-only packfile (`data/thumbs.pak`), SQLite WAL with FTS5 (`data/metadata.db`), and USearch F16 vector indexes (`data/vectors.usearch`, `data/shape_vectors.usearch`).
- **Telegram client:** `grammers-client` with multi-account session support stored locally in `data/sessions/`.

## Limitations

- Windows x64 only for now.
- Tested primarily on NVIDIA GPUs via DirectML; other GPUs and CPU fallback should work but may run slower.
- v1.0.1 is unsigned until open-source code signing is set up.
- Requires your own Telegram `API_ID` and `API_HASH` from [my.telegram.org](https://my.telegram.org) to sync Telegram channels.
- AI model weights (~1.56 GB) are downloaded separately on first run rather than bundled inside the zip.

## Privacy

AssetLens runs locally with no telemetry. Your Telegram keys, sessions, database, thumbnails, and vector indexes stay inside the `data/` folder next to `assetlens.exe` (or `%LOCALAPPDATA%\AssetLens\data` if the install folder is read-only). To uninstall, delete the extracted folder and `%LOCALAPPDATA%\com.assetlens.desktop`. Never share your `data/sessions/`, `data/telegram_config.json`, or `.env` files.

## Build from source

Requires Rust (stable MSVC toolchain) and Windows 10/11 with WebView2.

```powershell
cargo check --manifest-path src-tauri\Cargo.toml --message-format=short
cargo test --manifest-path src-tauri\Cargo.toml --lib --message-format=short
.\build_release.bat nopause
```

To package a clean portable zip after building:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\package_portable.ps1
```

## FAQ

- **Can I search Telegram channels by image?** Yes. Connect your own Telegram API keys from my.telegram.org, select channels or groups to index, and drop or paste a reference image to find visually matching posts locally.
- **How do I match 3D models or PBR textures by photo or shape?** Use the Image Search tab with BiRefNet cutout and DINOv2 shape-only mode to match silhouettes across colors and materials, or browse local folders in the Library tab and jump to similar catalog items.
- **Does AssetLens upload my files or require a cloud account?** No. Everything stays inside your local `data/` folder with zero telemetry and no AssetLens account.
- **How big are the AI models and what GPU is needed?** The portable zip is about 26 MB; the optional first-run FP16 ONNX models are about 1.56 GB total. It runs through DirectML on Windows 10/11 x64 GPUs (tested primarily on NVIDIA) with CPU fallback.

## License

MIT License. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependency and model weight licenses.
