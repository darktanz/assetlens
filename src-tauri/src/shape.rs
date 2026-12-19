use anyhow::Result;
use image::imageops::FilterType;
use image::{DynamicImage, Rgb, RgbImage};
use ort::session::Session;
use ort::value::{Tensor, TensorRef};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::inference::{
    build_session_with_ep_opts, build_session_with_ep_profile, dot, l2_normalize, load_use_nvrtx,
    shared_ort_env, GPU_EXEC_LOCK,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShapeModelMeta {
    pub model_id: String,
    pub onnx_file: String,
    pub input_name: String,
    pub output_name: String,
    #[serde(default)]
    pub patch_output_name: String,
    pub dim: usize,
    pub input_size: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    #[serde(default)]
    pub num_register_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CutoutModelMeta {
    pub model_id: String,
    pub onnx_file: String,
    pub input_name: String,
    pub output_name: String,
    pub input_size: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

pub enum ShapeLoadState {
    Ready(Arc<ShapeEngine>),
    Deferred(ShapeModelMeta, bool),
    Missing,
    Error(String),
}

pub struct ShapeEngine {
    sess: Mutex<Session>,
    pub meta: ShapeModelMeta,
    pub device_label: String,
    pub use_fp16: bool,
    pub use_nvrtx: bool,
    trt_cache_dir: Option<PathBuf>,
    cutout_dir: Option<PathBuf>,
    cutout_meta: Option<CutoutModelMeta>,
    cutout_sess: Mutex<Option<(Session, String)>>,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn resolve_shape_model_dir(models_dir: &Path) -> Option<(PathBuf, ShapeModelMeta)> {
    let shape_root = models_dir.join("shape");
    if !shape_root.is_dir() {
        return None;
    }
    let candidates = [
        "dinov3-vitl16",
        "dinov2-with-registers-large",
        "dinov2-large",
    ];
    // Prefer candidates that have a verified shape_meta.json from probing
    for name in candidates {
        let dir = shape_root.join(name);
        let meta_path = dir.join("shape_meta.json");
        if meta_path.is_file() {
            if let Ok(txt) = fs::read_to_string(&meta_path) {
                if let Ok(meta) = serde_json::from_str::<ShapeModelMeta>(&txt) {
                    if dir.join(&meta.onnx_file).is_file() || dir.join("model.fp16.onnx").is_file() {
                        return Some((dir, meta));
                    }
                }
            }
        }
    }
    // Fallback if weights were dropped manually without running the probe script
    for name in ["dinov2-with-registers-large", "dinov2-large"] {
        let dir = shape_root.join(name);
        if dir.join("model.onnx").is_file() || dir.join("model.fp16.onnx").is_file() {
            let meta = ShapeModelMeta {
                model_id: name.to_string(),
                onnx_file: "model.onnx".to_string(),
                input_name: "pixel_values".to_string(),
                output_name: "last_hidden_state".to_string(),
                patch_output_name: "last_hidden_state".to_string(),
                dim: 1024,
                input_size: 224,
                mean: [0.485, 0.456, 0.406],
                std: [0.229, 0.224, 0.225],
                num_register_tokens: if name.contains("registers") { 4 } else { 0 },
            };
            return Some((dir, meta));
        }
    }
    None
}

pub fn resolve_cutout_dir(models_dir: &Path) -> Option<(PathBuf, CutoutModelMeta)> {
    let shape_root = models_dir.join("shape");
    if !shape_root.is_dir() {
        return None;
    }
    for name in ["birefnet-lite-512", "birefnet-lite-1024"] {
        let dir = shape_root.join(name);
        let meta_path = dir.join("cutout_meta.json");
        if meta_path.is_file() {
            if let Ok(txt) = fs::read_to_string(&meta_path) {
                if let Ok(meta) = serde_json::from_str::<CutoutModelMeta>(&txt) {
                    if dir.join(&meta.onnx_file).is_file() || dir.join("model.fp16.onnx").is_file() {
                        return Some((dir, meta));
                    }
                }
            }
        }
        let default_onnx = if name.contains("1024") { "model_fp16.onnx" } else { "model.onnx" };
        if dir.join(default_onnx).is_file() || dir.join("model.fp16.onnx").is_file() {
            let meta = CutoutModelMeta {
                model_id: name.to_string(),
                onnx_file: default_onnx.to_string(),
                input_name: "input_image".to_string(),
                output_name: "output_image".to_string(),
                input_size: if name.contains("1024") { 1024 } else { 512 },
                mean: [0.485, 0.456, 0.406],
                std: [0.229, 0.224, 0.225],
            };
            return Some((dir, meta));
        }
    }
    None
}

pub fn letterbox_with_bg(rgb: &RgbImage, size: u32, bg: Rgb<u8>) -> RgbImage {
    let (w, h) = (rgb.width().max(1), rgb.height().max(1));
    let scale = (size as f32) / (w.max(h) as f32);
    let nw = ((w as f32) * scale).round().clamp(1.0, size as f32) as u32;
    let nh = ((h as f32) * scale).round().clamp(1.0, size as f32) as u32;
    let resized = if nw == w && nh == h {
        rgb.clone()
    } else {
        image::imageops::resize(rgb, nw, nh, FilterType::CatmullRom)
    };
    let mut canvas = RgbImage::from_pixel(size, size, bg);
    let ox = (size.saturating_sub(nw)) / 2;
    let oy = (size.saturating_sub(nh)) / 2;
    image::imageops::overlay(&mut canvas, &resized, i64::from(ox), i64::from(oy));
    canvas
}

pub fn to_grayscale_3ch(rgb: &RgbImage) -> RgbImage {
    let mut out = RgbImage::new(rgb.width(), rgb.height());
    for (x, y, p) in rgb.enumerate_pixels() {
        let luma = (0.299 * (p[0] as f32) + 0.587 * (p[1] as f32) + 0.114 * (p[2] as f32))
            .round()
            .clamp(0.0, 255.0) as u8;
        out.put_pixel(x, y, Rgb([luma, luma, luma]));
    }
    out
}

/// Crop foreground strictly around `alpha_01 > 0.5` with ~7% padding, composite onto `bg`,
/// and aspect-preserving letterbox to `target_size x target_size`.
pub fn cutout_crop_and_letterbox(
    rgb: &RgbImage,
    alpha_01: &[f32],
    alpha_w: u32,
    alpha_h: u32,
    target_size: u32,
    bg: Rgb<u8>,
) -> RgbImage {
    let (w, h) = (rgb.width().max(1), rgb.height().max(1));
    if alpha_w == 0 || alpha_h == 0 || alpha_01.len() < (alpha_w as usize) * (alpha_h as usize) {
        return letterbox_with_bg(rgb, target_size, bg);
    }

    let mut min_x = alpha_w;
    let mut min_y = alpha_h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;

    for ay in 0..alpha_h {
        let row = (ay as usize) * (alpha_w as usize);
        for ax in 0..alpha_w {
            if alpha_01[row + ax as usize] > 0.5 {
                found = true;
                min_x = min_x.min(ax);
                min_y = min_y.min(ay);
                max_x = max_x.max(ax);
                max_y = max_y.max(ay);
            }
        }
    }

    if !found {
        return letterbox_with_bg(rgb, target_size, bg);
    }

    let sx = (w as f32) / (alpha_w as f32);
    let sy = (h as f32) / (alpha_h as f32);
    let rx0 = ((min_x as f32) * sx).floor() as u32;
    let ry0 = ((min_y as f32) * sy).floor() as u32;
    let rx1 = (((max_x + 1) as f32) * sx).ceil().min(w as f32) as u32;
    let ry1 = (((max_y + 1) as f32) * sy).ceil().min(h as f32) as u32;

    let bw = rx1.saturating_sub(rx0).max(1);
    let bh = ry1.saturating_sub(ry0).max(1);
    let pad = ((bw.max(bh) as f32) * 0.07).round() as u32;

    let cx0 = rx0.saturating_sub(pad);
    let cy0 = ry0.saturating_sub(pad);
    let cx1 = (rx1 + pad).min(w);
    let cy1 = (ry1 + pad).min(h);
    let cw = cx1.saturating_sub(cx0).max(1);
    let ch = cy1.saturating_sub(cy0).max(1);

    let mut comp = RgbImage::new(cw, ch);
    for dy in 0..ch {
        let src_y = cy0 + dy;
        let ay = (((src_y as f32 + 0.5) * (alpha_h as f32)) / (h as f32))
            .floor()
            .clamp(0.0, (alpha_h - 1) as f32) as u32;
        for dx in 0..cw {
            let src_x = cx0 + dx;
            let ax = (((src_x as f32 + 0.5) * (alpha_w as f32)) / (w as f32))
                .floor()
                .clamp(0.0, (alpha_w - 1) as f32) as u32;
            let a = alpha_01[(ay as usize) * (alpha_w as usize) + (ax as usize)].clamp(0.0, 1.0);
            let p = rgb.get_pixel(src_x, src_y).0;
            let blend = |fg: u8, b: u8| -> u8 {
                ((fg as f32) * a + (b as f32) * (1.0 - a))
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            comp.put_pixel(dx, dy, Rgb([blend(p[0], bg[0]), blend(p[1], bg[1]), blend(p[2], bg[2])]));
        }
    }

    letterbox_with_bg(&comp, target_size, bg)
}

fn rgb_to_chw_norm_into(img: &RgbImage, mean: [f32; 3], std: [f32; 3], out: &mut [f32]) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let plane = w * h;
    for (idx, p) in img.pixels().enumerate() {
        out[idx] = (p[0] as f32 / 255.0 - mean[0]) / std[0];
        out[plane + idx] = (p[1] as f32 / 255.0 - mean[1]) / std[1];
        out[2 * plane + idx] = (p[2] as f32 / 255.0 - mean[2]) / std[2];
    }
}

fn rgb_to_chw_norm(img: &RgbImage, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut out = vec![0.0f32; 3 * w * h];
    rgb_to_chw_norm_into(img, mean, std, &mut out);
    out
}

/// Horizontal-flip vector pooling: `L2_norm(L2_norm(v_orig) + L2_norm(v_flip))`.
pub fn pool_hflip_vectors(v_orig: &[f32], v_flip: &[f32]) -> Vec<f32> {
    if v_orig.len() != v_flip.len() || v_orig.is_empty() {
        return Vec::new();
    }
    let mut a = v_orig.to_vec();
    let mut b = v_flip.to_vec();
    l2_normalize(&mut a);
    l2_normalize(&mut b);
    let mut pooled = vec![0.0f32; a.len()];
    for d in 0..a.len() {
        pooled[d] = a[d] + b[d];
    }
    l2_normalize(&mut pooled);
    pooled
}

/// Symmetric Chamfer MaxSim over row-major L2-normalized patch tokens (`nq x dim`, `nc x dim`).
pub fn rerank_patch_similarity(query_patches: &[f32], cand_patches: &[f32], dim: usize) -> f32 {
    if dim == 0 || query_patches.len() < dim || cand_patches.len() < dim {
        return 0.0;
    }
    let nq = query_patches.len() / dim;
    let nc = cand_patches.len() / dim;
    if nq == 0 || nc == 0 {
        return 0.0;
    }

    let mut q_to_c = 0.0f32;
    for qi in 0..nq {
        let qv = &query_patches[qi * dim..(qi + 1) * dim];
        let mut best = f32::NEG_INFINITY;
        for cj in 0..nc {
            let cv = &cand_patches[cj * dim..(cj + 1) * dim];
            let s = dot(qv, cv);
            if s > best {
                best = s;
            }
        }
        q_to_c += best.max(0.0);
    }

    let mut c_to_q = 0.0f32;
    for cj in 0..nc {
        let cv = &cand_patches[cj * dim..(cj + 1) * dim];
        let mut best = f32::NEG_INFINITY;
        for qi in 0..nq {
            let qv = &query_patches[qi * dim..(qi + 1) * dim];
            let s = dot(cv, qv);
            if s > best {
                best = s;
            }
        }
        c_to_q += best.max(0.0);
    }

    0.5 * ((q_to_c / nq as f32) + (c_to_q / nc as f32))
}

fn resolve_optional_fp32_fallback(
    models_dir: &Path,
    trt_cache_dir: Option<&Path>,
    model_id: &str,
    onnx_file: &str,
) -> Option<PathBuf> {
    let candidates = [
        models_dir.parent().map(|p| p.join("optional_fp32_fallback").join("shape")),
        trt_cache_dir
            .and_then(|c| c.parent())
            .map(|d| d.join("optional_fp32_fallback").join("shape")),
    ];
    for base in candidates.into_iter().flatten() {
        let p = base.join(model_id).join(onnx_file);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

impl ShapeEngine {
    pub fn load(models_dir: &Path) -> Result<Option<Self>> {
        Self::load_with_options(models_dir, None, true)
    }

    pub fn load_with_fp16(models_dir: &Path, use_fp16: bool) -> Result<Option<Self>> {
        Self::load_with_options(models_dir, None, use_fp16)
    }

    pub fn load_with_options(models_dir: &Path, data_dir: Option<&Path>, use_fp16: bool) -> Result<Option<Self>> {
        let trt_cache_dir = data_dir.map(|d| d.join("trt_cache"));
        let use_nvrtx = data_dir.map(load_use_nvrtx).unwrap_or(cfg!(feature = "nvrtx"));
        let explicit_fp16 = data_dir.and_then(crate::gpu_probe::explicit_fp16_shape_override);
        Self::load_with_ep(models_dir, trt_cache_dir.as_deref(), use_fp16, use_nvrtx, explicit_fp16)
    }

    pub fn load_with_ep(
        models_dir: &Path,
        trt_cache_dir: Option<&Path>,
        use_fp16: bool,
        use_nvrtx: bool,
        explicit_fp16: Option<bool>,
    ) -> Result<Option<Self>> {
        let Some((dir, mut meta)) = resolve_shape_model_dir(models_dir) else {
            return Ok(None);
        };
        let env = shared_ort_env()?;
        let trt_cache_dir = trt_cache_dir.map(|p| p.to_path_buf());
        let fp16_path = dir.join("model.fp16.onnx");
        let local_fp32 = dir.join(&meta.onnx_file);
        let fp32_path = if local_fp32.is_file() {
            Some(local_fp32)
        } else {
            resolve_optional_fp32_fallback(models_dir, trt_cache_dir.as_deref(), &meta.model_id, &meta.onnx_file)
        };
        if !use_fp16 && fp32_path.is_none() {
            eprintln!(
                "[SHAPE] GPU lacks native FP16 shader ops and FP32 fallback {} is not in models\\shape\\ or optional_fp32_fallback\\; using model.fp16.onnx",
                meta.onnx_file
            );
        }
        let shape_profile = (
            format!("{}:2x3x{}x{}", meta.input_name, meta.input_size, meta.input_size),
            format!("{}:32x3x{}x{}", meta.input_name, meta.input_size, meta.input_size),
            format!("{}:32x3x{}x{}", meta.input_name, meta.input_size, meta.input_size),
        );
        let prof_ref = Some((shape_profile.0.as_str(), shape_profile.1.as_str(), shape_profile.2.as_str()));
        let (mut sess, dev, using_fp16) = if (use_fp16 || fp32_path.is_none()) && fp16_path.is_file() {
            match build_session_with_ep_profile(env, &fp16_path, trt_cache_dir.as_deref(), use_nvrtx, prof_ref) {
                Ok((s, "CPU")) if explicit_fp16 != Some(true) => {
                    if let Some(ref f32p) = fp32_path {
                        drop(s);
                        let (s32, d32) = build_session_with_ep_profile(env, f32p, trt_cache_dir.as_deref(), use_nvrtx, prof_ref)?;
                        (s32, d32, false)
                    } else {
                        meta.onnx_file = "model.fp16.onnx".to_string();
                        (s, "CPU", true)
                    }
                }
                Ok((s, d)) => {
                    meta.onnx_file = "model.fp16.onnx".to_string();
                    (s, d, true)
                }
                Err(e) => {
                    if let Some(ref f32p) = fp32_path {
                        let (s, d) = build_session_with_ep_profile(env, f32p, trt_cache_dir.as_deref(), use_nvrtx, prof_ref)?;
                        (s, d, false)
                    } else {
                        return Err(e);
                    }
                }
            }
        } else if let Some(ref f32p) = fp32_path {
            let (s, d) = build_session_with_ep_profile(env, f32p, trt_cache_dir.as_deref(), use_nvrtx, prof_ref)?;
            (s, d, false)
        } else {
            anyhow::bail!("Neither model.fp16.onnx nor FP32 fallback found for {}", meta.model_id);
        };

        // Dummy warmup off the UI thread so GPU shader/engine compilation happens cleanly once
        let sz = meta.input_size.max(224) as usize;
        if let Ok(wt) = Tensor::from_array(([2usize, 3, sz, sz], vec![0.0f32; 2 * 3 * sz * sz])) {
            let _ = sess.run(ort::inputs![meta.input_name.as_str() => wt]);
        }

        let (cutout_dir, cutout_meta) = match resolve_cutout_dir(models_dir) {
            Some((d, m)) => (Some(d), Some(m)),
            None => (None, None),
        };

        Ok(Some(Self {
            sess: Mutex::new(sess),
            meta,
            device_label: if using_fp16 { format!("{dev} FP16") } else { dev.to_string() },
            use_fp16: using_fp16,
            use_nvrtx,
            trt_cache_dir,
            cutout_dir,
            cutout_meta,
            cutout_sess: Mutex::new(None),
        }))
    }

    pub fn has_cutout_model(&self) -> bool {
        self.cutout_dir.is_some() && self.cutout_meta.is_some()
    }

    fn ensure_cutout_loaded(
        &self,
        guard: &mut Option<(Session, String)>,
        dir: &Path,
        cmeta: &CutoutModelMeta,
    ) -> Option<()> {
        if guard.is_some() {
            return Some(());
        }
        let env = shared_ort_env().ok()?;
        let fp16_cutout = dir.join("model.fp16.onnx");
        let local_f32 = dir.join(&cmeta.onnx_file);
        let models_dir = dir.parent().and_then(|p| p.parent()).unwrap_or(dir);
        let f32_cutout = if local_f32.is_file() {
            Some(local_f32)
        } else {
            resolve_optional_fp32_fallback(
                models_dir,
                self.trt_cache_dir.as_deref(),
                &cmeta.model_id,
                &cmeta.onnx_file,
            )
        };
        let cache = self.trt_cache_dir.as_deref();
        let (sess, dev) = if (self.use_fp16 || f32_cutout.is_none()) && fp16_cutout.is_file() {
            build_session_with_ep_opts(env, &fp16_cutout, cache, self.use_nvrtx)
                .or_else(|e| match f32_cutout.as_deref() {
                    Some(p) => build_session_with_ep_opts(env, p, cache, self.use_nvrtx),
                    None => Err(e),
                })
                .ok()?
        } else if let Some(p) = f32_cutout.as_deref() {
            build_session_with_ep_opts(env, p, cache, self.use_nvrtx).ok()?
        } else {
            return None;
        };
        *guard = Some((sess, dev.to_string()));
        Some(())
    }

    /// Pre-loads BiRefNet lazily off the UI thread so the first interactive cutout search avoids a ~5s cold stall.
    pub fn warmup_cutout(&self) {
        if !self.has_cutout_model() {
            return;
        }
        let Some(cmeta) = self.cutout_meta.as_ref() else { return; };
        let Some(dir) = self.cutout_dir.as_ref() else { return; };
        let cs = cmeta.input_size.max(256) as usize;
        crate::inference::yield_for_interactive_search();
        let Ok(_gpu_guard) = GPU_EXEC_LOCK.lock() else { return; };
        let Ok(mut guard) = self.cutout_sess.lock() else { return; };
        self.ensure_cutout_loaded(&mut guard, dir, cmeta);
        if let Some((sess, _)) = guard.as_mut() {
            if let Ok(wt) = Tensor::from_array(([1usize, 3, cs, cs], vec![0.0f32; 3 * cs * cs])) {
                let _ = sess.run(ort::inputs![cmeta.input_name.as_str() => wt]);
            }
        }
    }

    /// Runs BiRefNet lazily on demand to isolate the foreground 3D object on a clean canvas.
    pub fn cutout_rgb_image(&self, img: &DynamicImage, out_size: u32) -> Option<RgbImage> {
        self.cutout_rgb_image_with_guard(img, out_size, false)
    }

    /// Runs BiRefNet only returning a cutout when foreground isolation meaningfully trims background
    /// (avoids degrading full-frame scenes/textures away from the un-cutout DINOv2 catalog index).
    pub fn cutout_rgb_image_focused(&self, img: &DynamicImage, out_size: u32) -> Option<RgbImage> {
        self.cutout_rgb_image_with_guard(img, out_size, true)
    }

    fn cutout_rgb_image_with_guard(
        &self,
        img: &DynamicImage,
        out_size: u32,
        skip_if_fullframe: bool,
    ) -> Option<RgbImage> {
        let dir = self.cutout_dir.as_ref()?;
        let cmeta = self.cutout_meta.as_ref()?;
        let cs = cmeta.input_size.max(256);

        let rgb = img.to_rgb8();
        let canvas = letterbox_with_bg(&rgb, cs, Rgb([242, 242, 242]));
        let chw = rgb_to_chw_norm(&canvas, cmeta.mean, cmeta.std);
        let tensor = Tensor::from_array(([1usize, 3, cs as usize, cs as usize], chw)).ok()?;

        let _gpu_guard = GPU_EXEC_LOCK.lock().ok()?;
        let mut guard = self.cutout_sess.lock().ok()?;
        self.ensure_cutout_loaded(&mut guard, dir, cmeta)?;
        let (sess, _) = guard.as_mut()?;
        let outputs = sess.run(ort::inputs![cmeta.input_name.as_str() => tensor]).ok()?;
        let (shape, raw) = outputs[cmeta.output_name.as_str()].try_extract_tensor::<f32>().ok()?;
        let (ah, aw) = if shape.len() >= 4 {
            (shape[2].max(1) as u32, shape[3].max(1) as u32)
        } else {
            (cs, cs)
        };

        // Some BiRefNet exports emit probabilities [0,1] while others emit logits; apply sigmoid if outside [0,1]
        let is_logits = raw.iter().any(|&v| v < -0.05 || v > 1.05);
        let alpha_01: Vec<f32> = if is_logits {
            raw.iter().map(|&v| sigmoid(v)).collect()
        } else {
            raw.iter().map(|&v| v.clamp(0.0, 1.0)).collect()
        };

        if skip_if_fullframe && !alpha_01.is_empty() {
            let fg_cnt = alpha_01.iter().filter(|&&a| a > 0.5).count();
            let fg_frac = fg_cnt as f32 / alpha_01.len() as f32;
            // Full-frame scene / wall / texture / dense plant: keep raw image aligned with index
            if fg_frac > 0.68 || fg_frac < 0.02 {
                return None;
            }
        }

        Some(cutout_crop_and_letterbox(
            &canvas,
            &alpha_01,
            aw,
            ah,
            out_size,
            Rgb([242, 242, 242]),
        ))
    }

    pub fn prepare_single_rgb(&self, img: &DynamicImage, use_cutout: bool, shape_only: bool) -> RgbImage {
        let sz = self.meta.input_size.max(224);
        let mut prepared = if use_cutout {
            self.cutout_rgb_image(img, sz).unwrap_or_else(|| {
                let rgb = img.to_rgb8();
                let c0 = rgb.get_pixel(0, 0).to_owned();
                letterbox_with_bg(&rgb, sz, c0)
            })
        } else {
            let rgb = img.to_rgb8();
            let c0 = rgb.get_pixel(0, 0).to_owned();
            letterbox_with_bg(&rgb, sz, c0)
        };
        if shape_only {
            prepared = to_grayscale_3ch(&prepared);
        }
        prepared
    }

    pub fn item_floats(&self) -> usize {
        let sz = self.meta.input_size.max(224) as usize;
        2 * 3 * sz * sz
    }

    pub fn fill_2views_into(&self, img: &DynamicImage, use_cutout: bool, shape_only: bool, out: &mut [f32]) {
        let sz = self.meta.input_size.max(224) as usize;
        let view_floats = 3 * sz * sz;
        debug_assert!(out.len() >= 2 * view_floats);
        let v1 = self.prepare_single_rgb(img, use_cutout, shape_only);
        let v2 = image::imageops::flip_horizontal(&v1);
        rgb_to_chw_norm_into(&v1, self.meta.mean, self.meta.std, &mut out[0..view_floats]);
        rgb_to_chw_norm_into(&v2, self.meta.mean, self.meta.std, &mut out[view_floats..2 * view_floats]);
    }

    fn run_batch_view(&self, real_items: usize, tensor_items: usize, flat_chw: &[f32]) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let sz = self.meta.input_size.max(224) as usize;
        let dim = self.meta.dim;
        let n_tensor_items = tensor_items.max(real_items);
        let need_floats = n_tensor_items * 2 * 3 * sz * sz;
        if flat_chw.len() < need_floats {
            anyhow::bail!("shape flat buffer too small: {} < {}", flat_chw.len(), need_floats);
        }
        let n_views = n_tensor_items * 2;
        let tensor = TensorRef::from_array_view(([n_views, 3usize, sz, sz], &flat_chw[..need_floats]))?;
        let _gpu_guard = GPU_EXEC_LOCK.lock().map_err(|_| anyhow::anyhow!("gpu lock"))?;
        let mut sess = self.sess.lock().map_err(|_| anyhow::anyhow!("shape lock"))?;
        let outputs = sess.run(ort::inputs![self.meta.input_name.as_str() => tensor])?;
        let (shape, data) = outputs[self.meta.output_name.as_str()].try_extract_tensor::<f32>()?;

        let mut pooled_out = Vec::with_capacity(real_items);
        let mut patches_out = Vec::with_capacity(real_items);

        if shape.len() == 2 {
            // [2*N, dim] pooled output
            for i in 0..real_items {
                let base_o = (i * 2) * dim;
                let base_f = (i * 2 + 1) * dim;
                pooled_out.push(pool_hflip_vectors(
                    &data[base_o..base_o + dim],
                    &data[base_f..base_f + dim],
                ));
                patches_out.push(Vec::new());
            }
        } else {
            // [2*N, seq_len, dim] transformer hidden states: index 0 is CLS, 1+num_regs..seq_len are patches
            let seq_len = shape.get(1).copied().unwrap_or(1).max(1) as usize;
            let patch_start = (1 + self.meta.num_register_tokens).min(seq_len);
            for i in 0..real_items {
                let cls_o = (i * 2) * seq_len * dim;
                let cls_f = (i * 2 + 1) * seq_len * dim;
                pooled_out.push(pool_hflip_vectors(
                    &data[cls_o..cls_o + dim],
                    &data[cls_f..cls_f + dim],
                ));

                let mut patches = Vec::with_capacity((seq_len - patch_start) * dim);
                for p in patch_start..seq_len {
                    let off = cls_o + p * dim;
                    let mut tok = data[off..off + dim].to_vec();
                    l2_normalize(&mut tok);
                    patches.extend_from_slice(&tok);
                }
                patches_out.push(patches);
            }
        }

        Ok((pooled_out, patches_out))
    }

    pub fn encode_prepped_flat(&self, flat: &[f32], real_items: usize, tensor_items: usize) -> Result<Vec<Vec<f32>>> {
        if real_items == 0 {
            return Ok(Vec::new());
        }
        let (vecs, _) = self.run_batch_view(real_items, tensor_items, flat)?;
        Ok(vecs)
    }

    pub fn encode_images_batch(
        &self,
        imgs: &[&DynamicImage],
        use_cutout: bool,
        shape_only: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        let item_len = self.item_floats();
        let mut flat = vec![0.0f32; imgs.len() * item_len];
        flat.par_chunks_mut(item_len)
            .zip(imgs.par_iter())
            .for_each(|(dst, img)| {
                self.fill_2views_into(img, use_cutout, shape_only, dst);
            });
        let (vecs, _) = self.run_batch_view(imgs.len(), imgs.len(), &flat)?;
        Ok(vecs)
    }

    pub fn encode_image_with_patches(
        &self,
        img: &DynamicImage,
        use_cutout: bool,
        shape_only: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut flat = vec![0.0f32; self.item_floats()];
        self.fill_2views_into(img, use_cutout, shape_only, &mut flat);
        let (mut vecs, mut patches) = self.run_batch_view(1, 1, &flat)?;
        Ok((
            vecs.pop().unwrap_or_else(|| vec![0.0; self.meta.dim]),
            patches.pop().unwrap_or_default(),
        ))
    }

    pub fn encode_image_bytes(
        &self,
        bytes: &[u8],
        use_cutout: bool,
        shape_only: bool,
    ) -> Result<Vec<f32>> {
        let img = image::load_from_memory(bytes)?;
        let mut vecs = self.encode_images_batch(&[&img], use_cutout, shape_only)?;
        Ok(vecs.pop().unwrap_or_else(|| vec![0.0; self.meta.dim]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cutout_crop_and_letterbox_tight_bbox_and_aspect() {
        // Off-center 40x20 red subject inside 120x100 dark cluttered frame
        let mut img = RgbImage::from_pixel(120, 100, Rgb([30, 40, 50]));
        let mut alpha = vec![0.02f32; 120 * 100];
        for y in 20..40 {
            for x in 60..100 {
                img.put_pixel(x, y, Rgb([210, 30, 30]));
                alpha[(y as usize) * 120 + (x as usize)] = 0.98;
            }
        }
        let bg = Rgb([242, 242, 242]);
        let out = cutout_crop_and_letterbox(&img, &alpha, 120, 100, 224, bg);
        assert_eq!((out.width(), out.height()), (224, 224));

        // Top letterbox strip must be neutral bg (aspect ratio preserved, not vertical stretch)
        let top = out.get_pixel(112, 10).0;
        let center = out.get_pixel(112, 112).0;
        assert!(top[0] > 235 && top[1] > 235 && top[2] > 235, "top letterbox expected clean bg, got {top:?}");
        assert!(center[0] > 180 && center[1] < 70, "center expected red subject, got {center:?}");
    }

    #[test]
    fn test_grayscale_3ch_and_hflip_l2_pooling() {
        let mut img = RgbImage::new(4, 2);
        img.put_pixel(0, 0, Rgb([200, 50, 10]));
        img.put_pixel(1, 0, Rgb([20, 180, 90]));
        let g = to_grayscale_3ch(&img);
        for p in g.pixels() {
            assert_eq!(p[0], p[1]);
            assert_eq!(p[1], p[2]);
        }

        let pooled = pool_hflip_vectors(&[3.0, 4.0, 0.0], &[0.0, 1.0, 0.0]);
        let norm = pooled.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "pooled vector must be L2 normalized: {norm}");
        assert!(pooled[1] > pooled[0] && pooled[2].abs() < 1e-6);
    }

    #[test]
    fn test_rerank_patch_similarity_chamfer_order_invariance() {
        // 3 orthogonal unit patch tokens (dim = 4)
        let mut q = vec![0.0f32; 3 * 4];
        q[0] = 1.0;
        q[4 + 1] = 1.0;
        q[8 + 2] = 1.0;

        // Reordered patches (same geometry / shifted layout) vs unrelated patches
        let mut c_same = vec![0.0f32; 3 * 4];
        c_same[2] = 1.0;
        c_same[4] = 1.0;
        c_same[8 + 1] = 1.0;

        let mut c_diff = vec![0.0f32; 3 * 4];
        c_diff[3] = 1.0;
        c_diff[4 + 3] = 1.0;
        c_diff[8 + 3] = 1.0;

        let s_same = rerank_patch_similarity(&q, &c_same, 4);
        let s_diff = rerank_patch_similarity(&q, &c_diff, 4);
        assert!((s_same - 1.0).abs() < 1e-5, "permuted identical patches should score ~1.0: {s_same}");
        assert!(s_diff.abs() < 1e-5, "orthogonal patches should score ~0.0: {s_diff}");
    }
}
