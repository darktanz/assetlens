# Third-Party Notices

AssetLens is licensed under the MIT License (see [LICENSE](LICENSE)). It uses the following open-source libraries, model weights, and runtime binaries.

## Direct Rust Dependencies (`src-tauri/Cargo.toml`)
| Crate | Version | License |
| :--- | :--- | :--- |
| `ort` | `2.0.0-rc.15` | `MIT OR Apache-2.0` |
| `tauri` | `2.13.1` | `Apache-2.0 OR MIT` |
| `grammers-client` | `0.12.0` | `MIT OR Apache-2.0` |
| `grammers-session` | `0.12.0` | `MIT OR Apache-2.0` |
| `usearch` | `2.26.6` | `Apache-2.0` |
| `rusqlite` | `0.32.1` | `MIT` |
| `tokenizers` | `0.21.4` | `Apache-2.0` |
| `image` | `0.25.10` | `MIT OR Apache-2.0` |
| `ureq` | `3.6.0` | `MIT OR Apache-2.0` |
| `rfd` | `0.15.4` | `MIT` |
| `qrcode` | `0.14.1` | `MIT OR Apache-2.0` |
| `memmap2` | `0.9.12` | `MIT OR Apache-2.0` |
| `sha2` | `0.11.3` | `MIT OR Apache-2.0` |
| `rayon` | `1.10` | `MIT OR Apache-2.0` |
| `dotenvy` | `0.15.7` | `MIT` |
| `onig_sys` | `69.9.3` | `MIT` |

### Unmodified Transitive `MPL-2.0` Crates
The following five transitive crates pulled in by Tauri/WebView dependencies are licensed under the weak-copyleft Mozilla Public License 2.0 (`MPL-2.0`) and are used **unmodified**:
- `cssparser` (`0.38.0`)
- `cssparser-macros` (`0.7.1`)
- `dtoa-short` (`0.3.5`)
- `option-ext` (`0.2.0`)
- `selectors` (`0.41.0`)

Source code for these crates is available from crates.io under the terms of `MPL-2.0`.

## AI Model Weights (Not Bundled in Git)
| Model | Source / Variant | License |
| :--- | :--- | :--- |
| `CLIP ViT-L/14@336` (vision & text ONNX) | OpenAI CLIP | `MIT` |
| `dinov2-with-registers-large` (`model.fp16.onnx`) | `facebook/dinov2-with-registers-large` (`onnx-community/dinov2-with-registers-large`) | `Apache-2.0` |
| `birefnet-lite-512` (`model.fp16.onnx`) | `studioludens/birefnet-lite-512` | `MIT` |

## Runtime Binaries
- **`DirectML.dll`** — Redistributed with Windows release builds under Microsoft's DirectML SDK / NuGet redistributable license terms.
- **ONNX Runtime** — Loaded via `ort` under the MIT License (Microsoft Corporation).
