use serde::Serialize;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct ModelSpec {
    pub rel_path: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub const MODEL_MANIFEST: &[ModelSpec] = &[
    ModelSpec {
        rel_path: "clip_vit_l14_336_vision.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-large-patch14-336/resolve/2e62e9b1fb2cc5e0ed013d49bb2c467c5502fe02/onnx/vision_model_fp16.onnx",
        size: 609_348_786,
        sha256: "c239ad31ae2ef2cad521633a4fb673b822c734acaa24db19322ad9acd75787f9",
    },
    ModelSpec {
        rel_path: "clip_vit_l14_336_text.onnx",
        url: "https://huggingface.co/Xenova/clip-vit-large-patch14-336/resolve/2e62e9b1fb2cc5e0ed013d49bb2c467c5502fe02/onnx/text_model_fp16.onnx",
        size: 247_784_246,
        sha256: "8c618a36769d0613797ac7f401b0adada87eb861313e2e775da8e36fdf2c2ca4",
    },
    ModelSpec {
        rel_path: "shape/dinov2-with-registers-large/model.fp16.onnx",
        url: "https://huggingface.co/onnx-community/dinov2-with-registers-large/resolve/e91ea061a0cb94e6bb9d4b6d8d55ba2bba2287d3/onnx/model_fp16.onnx",
        size: 609_319_098,
        sha256: "eb7a8eed9e7b156293895082de172f3ebf2f4ed89d14559edfc0fb0c61ef03ac",
    },
    ModelSpec {
        rel_path: "shape/birefnet-lite-512/model.fp16.onnx",
        url: "https://huggingface.co/studioludens/birefnet-lite-512/resolve/962e67969ec6acec9c19fab76acee4f5e22e990c/onnx/model_fp16.onnx",
        size: 98_484_532,
        sha256: "eff9216bb2f9d3f023d9c2b7196845a7485739ab1f231593633e4d2344ffc516",
    },
];

#[derive(Default)]
pub struct ModelDownloadState {
    pub downloading: AtomicBool,
    pub cancel: AtomicBool,
    pub done: AtomicBool,
    pub downloaded_bytes: AtomicU64,
    pub total_bytes: AtomicU64,
    pub speed_bps: AtomicU64,
    pub current_file: Mutex<String>,
    pub error: Mutex<String>,
}

#[derive(Serialize, Debug, Clone)]
pub struct ModelStatusResp {
    pub all_ready: bool,
    pub missing_files: Vec<String>,
    pub total_missing_bytes: u64,
    pub downloading: bool,
    pub current_file: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub error: String,
    pub done: bool,
}

fn target_path(models_dir: &Path, rel_path: &str) -> PathBuf {
    rel_path
        .split('/')
        .fold(models_dir.to_path_buf(), |p, seg| p.join(seg))
}

fn file_present_non_empty(path: &Path) -> bool {
    fs::metadata(path).map(|m| m.is_file() && m.len() > 0).unwrap_or(false)
}

pub fn check_manifest_presence(models_dir: &Path) -> (Vec<String>, u64) {
    let mut missing = Vec::new();
    let mut total_missing = 0u64;
    for spec in MODEL_MANIFEST {
        if !file_present_non_empty(&target_path(models_dir, spec.rel_path)) {
            missing.push(spec.rel_path.to_string());
            total_missing += spec.size;
        }
    }
    (missing, total_missing)
}

pub fn get_status(models_dir: &Path, dl: &ModelDownloadState) -> ModelStatusResp {
    let (missing_files, total_missing_bytes) = check_manifest_presence(models_dir);
    let all_ready = missing_files.is_empty();
    let current_file = dl.current_file.lock().map(|s| s.clone()).unwrap_or_default();
    let error = dl.error.lock().map(|s| s.clone()).unwrap_or_default();
    ModelStatusResp {
        all_ready,
        missing_files,
        total_missing_bytes,
        downloading: dl.downloading.load(Ordering::Relaxed),
        current_file,
        downloaded_bytes: dl.downloaded_bytes.load(Ordering::Relaxed),
        total_bytes: dl.total_bytes.load(Ordering::Relaxed),
        speed_bps: dl.speed_bps.load(Ordering::Relaxed),
        error,
        done: dl.done.load(Ordering::Relaxed) || all_ready,
    }
}

pub fn cancel(dl: &ModelDownloadState) {
    dl.cancel.store(true, Ordering::SeqCst);
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn verify_sha256_or_delete_part(part_path: &Path, expected_hex: &str) -> Result<bool, String> {
    let mut f = File::open(part_path).map_err(|e| format!("open part for hash: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read part for hash: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hex_lower(&hasher.finalize());
    if digest.eq_ignore_ascii_case(expected_hex) {
        Ok(true)
    } else {
        let _ = fs::remove_file(part_path);
        Ok(false)
    }
}

fn download_one_file(
    agent: &ureq::Agent,
    spec: &ModelSpec,
    dest: &Path,
    dl: &ModelDownloadState,
    base_done: u64,
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let mut part_name = dest
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_default();
    part_name.push(".part");
    let part_path = dest.with_file_name(part_name);

    let existing_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    let mut req = agent.get(spec.url);
    if existing_len > 0 && existing_len < spec.size {
        req = req.header("Range", &format!("bytes={existing_len}-"));
    }

    let mut resp = req
        .call()
        .map_err(|e| format!("download {} failed: {e}", spec.rel_path))?;

    let status = resp.status().as_u16();
    let mut resume_from = 0u64;
    if status == 206 && existing_len > 0 {
        let cr_ok = resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with(&format!("bytes {existing_len}-")));
        if cr_ok {
            resume_from = existing_len;
        }
    }

    let mut file = if resume_from > 0 {
        OpenOptions::new()
            .append(true)
            .open(&part_path)
            .map_err(|e| format!("open part for resume: {e}"))?
    } else {
        File::create(&part_path).map_err(|e| format!("create part: {e}"))?
    };

    let mut reader = resp
        .body_mut()
        .with_config()
        .limit(spec.size.saturating_add(1_048_576))
        .reader();

    let mut written_this_file = resume_from;
    dl.downloaded_bytes
        .store(base_done.saturating_add(written_this_file), Ordering::Relaxed);

    let mut buf = vec![0u8; 128 * 1024];
    let t0 = Instant::now();
    let mut last_tick = t0;
    let mut last_bytes = resume_from;

    loop {
        if dl.cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled".to_string());
        }
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("read stream {}: {e}", spec.rel_path))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("write part {}: {e}", spec.rel_path))?;
        written_this_file += n as u64;
        let now = Instant::now();
        let dt = now.duration_since(last_tick).as_secs_f64();
        if dt >= 0.25 {
            let db = written_this_file.saturating_sub(last_bytes);
            let bps = (db as f64 / dt) as u64;
            dl.speed_bps.store(bps, Ordering::Relaxed);
            dl.downloaded_bytes
                .store(base_done.saturating_add(written_this_file), Ordering::Relaxed);
            last_tick = now;
            last_bytes = written_this_file;
        }
    }
    file.flush()
        .map_err(|e| format!("flush part {}: {e}", spec.rel_path))?;
    drop(file);

    dl.downloaded_bytes
        .store(base_done.saturating_add(written_this_file), Ordering::Relaxed);

    let ok = verify_sha256_or_delete_part(&part_path, spec.sha256)?;
    if !ok {
        return Err(format!("SHA-256 mismatch for {}", spec.rel_path));
    }

    fs::rename(&part_path, dest).map_err(|e| {
        let _ = fs::remove_file(&part_path);
        format!("rename part to {}: {e}", spec.rel_path)
    })?;

    Ok(())
}

pub fn start_download(
    models_dir: PathBuf,
    dl: Arc<ModelDownloadState>,
    on_complete: Box<dyn FnOnce() + Send>,
) -> ModelStatusResp {
    let (missing, total_missing) = check_manifest_presence(&models_dir);
    if missing.is_empty() {
        dl.done.store(true, Ordering::Relaxed);
        return get_status(&models_dir, &dl);
    }
    if dl
        .downloading
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return get_status(&models_dir, &dl);
    }

    dl.cancel.store(false, Ordering::SeqCst);
    dl.done.store(false, Ordering::SeqCst);
    dl.downloaded_bytes.store(0, Ordering::Relaxed);
    dl.total_bytes.store(total_missing, Ordering::Relaxed);
    dl.speed_bps.store(0, Ordering::Relaxed);
    if let Ok(mut e) = dl.error.lock() {
        e.clear();
    }

    let dl_bg = Arc::clone(&dl);
    let models_bg = models_dir.clone();
    std::thread::spawn(move || {
        let agent = ureq::Agent::new_with_defaults();
        let mut base_done = 0u64;
        let mut failed: Option<String> = None;

        for spec in MODEL_MANIFEST {
            let dest = target_path(&models_bg, spec.rel_path);
            if file_present_non_empty(&dest) {
                continue;
            }
            if dl_bg.cancel.load(Ordering::Relaxed) {
                failed = Some("Download cancelled".to_string());
                break;
            }
            if let Ok(mut cur) = dl_bg.current_file.lock() {
                *cur = spec.rel_path.to_string();
            }
            match download_one_file(&agent, spec, &dest, &dl_bg, base_done) {
                Ok(()) => {
                    base_done = base_done.saturating_add(spec.size);
                    dl_bg.downloaded_bytes.store(base_done, Ordering::Relaxed);
                }
                Err(msg) => {
                    failed = Some(msg);
                    break;
                }
            }
        }

        dl_bg.speed_bps.store(0, Ordering::Relaxed);
        if let Ok(mut cur) = dl_bg.current_file.lock() {
            cur.clear();
        }
        if let Some(err) = failed {
            if let Ok(mut e) = dl_bg.error.lock() {
                *e = err;
            }
            dl_bg.downloading.store(false, Ordering::SeqCst);
        } else {
            dl_bg.done.store(true, Ordering::SeqCst);
            dl_bg.downloading.store(false, Ordering::SeqCst);
            on_complete();
        }
    });

    get_status(&models_dir, &dl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_manifest_presence_check() {
        let tmp = std::env::temp_dir().join(format!("assetlens_mdl_pres_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let (missing, total) = check_manifest_presence(&tmp);
        assert_eq!(missing.len(), MODEL_MANIFEST.len());
        assert!(total > 0);

        for spec in MODEL_MANIFEST {
            let p = target_path(&tmp, spec.rel_path);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"ok").unwrap();
        }
        let (missing2, total2) = check_manifest_presence(&tmp);
        assert!(missing2.is_empty());
        assert_eq!(total2, 0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_sha256_verifier_accepts_and_rejects_corrupt_part() {
        let tmp = std::env::temp_dir().join(format!("assetlens_mdl_sha_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let ok_part = tmp.join("ok.onnx.part");
        fs::write(&ok_part, b"hello").unwrap();
        let hello_sha = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
        assert!(verify_sha256_or_delete_part(&ok_part, hello_sha).unwrap());
        assert!(ok_part.exists());

        let bad_part = tmp.join("bad.onnx.part");
        fs::write(&bad_part, b"corrupt").unwrap();
        assert!(!verify_sha256_or_delete_part(&bad_part, hello_sha).unwrap());
        assert!(!bad_part.exists());

        let _ = fs::remove_dir_all(&tmp);
    }
}
