mod gpu_probe;
mod inference;
mod media_pool;
mod model_dl;
mod shape;
mod storage;
mod telegram;
#[cfg(test)]
mod eval_swarm;

use inference::{
    contains_phrase_boundary, fold_diacritics_ascii, parse_search_query, ClipEngine, ContrastivePlan,
};
use serde::{Deserialize, Serialize};
use shape::{rerank_patch_similarity, ShapeEngine, ShapeLoadState};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use storage::{ChannelInfo, SearchResultItem, StorageEngine};
use tauri::http::header::{
    ACCESS_CONTROL_ALLOW_ORIGIN, CACHE_CONTROL, CONTENT_TYPE, ETAG, IF_NONE_MATCH,
};
use tauri::http::{Response, StatusCode};
use tauri::{Manager, State};
use telegram::{
    ArchiveInfo, DownloadArchiveResp, DownloadProgress, QrStartResp, QrStatusResp, SendCodeResp,
    SyncProgress, TelegramAccountInfo, TelegramDialog, TelegramPool, TelegramStatusResp,
    VerifyCodeResp,
};

pub struct LocalLibraryCache {
    pub dir_key: String,
    pub items: Vec<LocalLibraryItem>,
    pub by_filename: HashMap<String, String>,
}

#[derive(Default)]
pub struct ShapeBackfillState {
    pub running: AtomicBool,
    pub stop_requested: AtomicBool,
    pub done: AtomicUsize,
    pub total: AtomicUsize,
    pub error: Mutex<String>,
}

#[derive(Serialize)]
pub struct ShapeBackfillProgress {
    pub running: bool,
    pub done: usize,
    pub total: usize,
    pub shape_vectors_count: usize,
    pub error: String,
}

const QUERY_EMBED_CACHE_CAP: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
struct QueryEmbedKey {
    bytes_hash: u64,
    bytes_len: usize,
    mode: String,
    use_cutout: bool,
    only_shape: bool,
    use_patch_rerank: bool,
}

#[derive(Clone)]
struct CachedQueryEmbed {
    clip_vec: Vec<f32>,
    shape_vec: Option<Vec<f32>>,
    q_patches: Vec<f32>,
}

#[derive(Default)]
pub struct QueryEmbedCache {
    entries: std::collections::VecDeque<(QueryEmbedKey, CachedQueryEmbed)>,
}

impl QueryEmbedCache {
    fn key_for(
        image_bytes: &[u8],
        mode: &str,
        use_cutout: bool,
        only_shape: bool,
        use_patch_rerank: bool,
    ) -> QueryEmbedKey {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in image_bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        QueryEmbedKey {
            bytes_hash: h,
            bytes_len: image_bytes.len(),
            mode: mode.to_string(),
            use_cutout,
            only_shape,
            use_patch_rerank,
        }
    }

    fn get(&mut self, key: &QueryEmbedKey) -> Option<CachedQueryEmbed> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let item = self.entries.remove(pos)?;
        let val = item.1.clone();
        self.entries.push_back(item);
        Some(val)
    }

    fn insert(&mut self, key: QueryEmbedKey, val: CachedQueryEmbed) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= QUERY_EMBED_CACHE_CAP {
            self.entries.pop_front();
        }
        self.entries.push_back((key, val));
    }
}

pub struct AppState {
    pub data_dir: PathBuf,
    pub models_dir: PathBuf,
    pub storage: Arc<StorageEngine>,
    pub clip: Arc<OnceLock<std::result::Result<Arc<ClipEngine>, String>>>,
    pub shape: Arc<OnceLock<ShapeLoadState>>,
    pub shape_backfill: Arc<ShapeBackfillState>,
    pub catalog_index: Arc<CatalogIndexState>,
    pub query_cache: Arc<Mutex<QueryEmbedCache>>,
    pub classes: Vec<String>,
    pub tg_pool: Arc<TelegramPool>,
    pub lib_cache: Arc<RwLock<Option<LocalLibraryCache>>>,
    pub allowed_roots: Arc<RwLock<Vec<PathBuf>>>,
    pub gpu: gpu_probe::GpuProfile,
    pub eco_mode: bool,
    pub use_fp16_shape: bool,
    pub models_gate: Arc<(Mutex<bool>, std::sync::Condvar)>,
    pub model_dl: Arc<model_dl::ModelDownloadState>,
    pub engines_spawned: Arc<AtomicBool>,
    pub seq_load: bool,
    pub boot_instant: std::time::Instant,
}

fn open_models_gate(gate: &(Mutex<bool>, std::sync::Condvar)) {
    if let Ok(mut ready) = gate.0.lock() {
        if !*ready {
            *ready = true;
            gate.1.notify_all();
        }
    }
}

fn wait_models_gate(gate: &(Mutex<bool>, std::sync::Condvar), max_wait: std::time::Duration) {
    if let Ok(guard) = gate.0.lock() {
        if !*guard {
            let _ = gate.1.wait_timeout_while(guard, max_wait, |ready| !*ready);
        }
    }
}

const DEFAULT_RATE_TAU_S: f64 = 75.0;
const RATE_IDLE_PAUSE_GAP_S: f64 = 4.0;
const BASELINE_BLEND_S: f64 = 5.0;

pub struct RollingRateTracker {
    last_t: Option<f64>,
    last_count: u64,
    last_paused_s: f64,
    accum_dt: f64,
    accum_dc: u64,
    active_elapsed_s: f64,
    ewma_ips: f64,
    baseline_ips: f64,
    sample_count: u32,
    recent_samples: std::collections::VecDeque<f64>,
    tau_s: f64,
    stall_s: f64,
    is_paused: bool,
}

impl Default for RollingRateTracker {
    fn default() -> Self {
        Self::new_with_baseline(0.0, DEFAULT_RATE_TAU_S)
    }
}

impl RollingRateTracker {
    pub fn new_with_baseline(baseline_ips: f64, tau_s: f64) -> Self {
        Self {
            last_t: None,
            last_count: 0,
            last_paused_s: 0.0,
            accum_dt: 0.0,
            accum_dc: 0,
            active_elapsed_s: 0.0,
            ewma_ips: 0.0,
            baseline_ips: if baseline_ips.is_finite() && baseline_ips > 0.0 {
                baseline_ips
            } else {
                0.0
            },
            sample_count: 0,
            recent_samples: std::collections::VecDeque::with_capacity(8),
            tau_s: tau_s.max(5.0),
            stall_s: 0.0,
            is_paused: false,
        }
    }

    pub fn set_baseline(&mut self, baseline_ips: f64) {
        if baseline_ips.is_finite() && baseline_ips > 0.0 {
            self.baseline_ips = baseline_ips;
        }
    }

    pub fn baseline(&self) -> f64 {
        self.baseline_ips
    }

    pub fn is_paused_or_stalled(&self) -> bool {
        self.is_paused || self.stall_s >= 8.0
    }

    pub fn calibrated_rate(&self) -> Option<f64> {
        if self.sample_count >= 3 && self.ewma_ips.is_finite() && self.ewma_ips > 0.1 {
            Some(self.ewma_ips)
        } else {
            None
        }
    }

    fn trimmed_sample(&self) -> f64 {
        if self.recent_samples.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<f64> = self.recent_samples.iter().copied().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len();
        if n >= 4 {
            let slice = &sorted[1..n - 1];
            slice.iter().sum::<f64>() / slice.len() as f64
        } else if n == 3 {
            sorted[1]
        } else {
            sorted.iter().sum::<f64>() / n as f64
        }
    }

    /// Pause-excluded, outlier-trimmed, baseline-blended EWMA throughput estimator (`img/s`).
    /// `paused_s_total` is a monotonic cumulative counter of pause durations (flood cooldown,
    /// `save_index()` checkpoints, and interactive search GPU yields).
    pub fn record_with_pause(
        &mut self,
        now_s: f64,
        running: bool,
        count: u64,
        paused_s_total: f64,
    ) -> f64 {
        if !running {
            if let Some(cal) = self.calibrated_rate() {
                self.baseline_ips = cal;
            }
            self.last_t = None;
            self.last_count = 0;
            self.last_paused_s = paused_s_total.max(0.0);
            self.accum_dt = 0.0;
            self.accum_dc = 0;
            self.active_elapsed_s = 0.0;
            self.ewma_ips = 0.0;
            self.sample_count = 0;
            self.recent_samples.clear();
            self.stall_s = 0.0;
            self.is_paused = false;
            return 0.0;
        }

        let Some(prev_t) = self.last_t else {
            self.last_t = Some(now_s);
            self.last_count = count;
            self.last_paused_s = paused_s_total.max(0.0);
            self.is_paused = false;
            return self.baseline_ips;
        };

        if count < self.last_count {
            // New session restarted counter from 0.
            self.last_t = Some(now_s);
            self.last_count = count;
            self.last_paused_s = paused_s_total.max(0.0);
            self.accum_dt = 0.0;
            self.accum_dc = 0;
            self.active_elapsed_s = 0.0;
            self.ewma_ips = 0.0;
            self.sample_count = 0;
            self.recent_samples.clear();
            self.stall_s = 0.0;
            self.is_paused = false;
            return self.baseline_ips;
        }

        let dt = (now_s - prev_t).max(0.0);
        let dp = (paused_s_total.max(0.0) - self.last_paused_s).max(0.0);
        let dc = count.saturating_sub(self.last_count);
        self.last_t = Some(now_s);
        self.last_count = count;
        self.last_paused_s = paused_s_total.max(0.0);

        let dt_active = (dt - dp).max(0.0);
        if dp > 0.2 && dt_active < 0.2 && dc == 0 {
            self.is_paused = true;
            return self.current_estimate();
        }
        if dc == 0 && dt_active >= RATE_IDLE_PAUSE_GAP_S {
            // Long zero-progress gap (channel switch / checkpoint / cooldown): exclude from rate.
            self.is_paused = true;
            return self.current_estimate();
        }
        if dc == 0 {
            self.stall_s += dt_active;
            self.is_paused = dp > 0.2;
        } else {
            self.stall_s = 0.0;
            self.is_paused = false;
        }

        self.accum_dt += dt_active;
        self.accum_dc = self.accum_dc.saturating_add(dc);
        self.active_elapsed_s += dt_active;

        if self.accum_dt >= 1.0 && self.accum_dc > 0 {
            let mut raw = self.accum_dc as f64 / self.accum_dt;
            if self.sample_count == 0 && self.baseline_ips > 0.1 && raw > self.baseline_ips * 3.0 {
                // Reject extreme startup bursts against persisted hardware baseline.
                raw = self.baseline_ips;
            } else if self.sample_count >= 2 && self.ewma_ips > 0.05 {
                raw = raw.clamp(self.ewma_ips * 0.35, self.ewma_ips * 2.2);
            }
            if self.recent_samples.len() >= 7 {
                self.recent_samples.pop_front();
            }
            self.recent_samples.push_back(raw);
            let trimmed = self.trimmed_sample();
            if self.sample_count == 0 {
                self.ewma_ips = trimmed;
            } else {
                let alpha = (1.0 - (-self.accum_dt / self.tau_s).exp()).clamp(0.02, 0.50);
                self.ewma_ips = alpha * trimmed + (1.0 - alpha) * self.ewma_ips;
            }
            self.sample_count = self.sample_count.saturating_add(1);
            self.accum_dt = 0.0;
            self.accum_dc = 0;
        }

        self.current_estimate()
    }

    fn current_estimate(&self) -> f64 {
        if self.sample_count == 0 {
            return self.baseline_ips;
        }
        if self.active_elapsed_s < BASELINE_BLEND_S && self.baseline_ips > 0.0 {
            let w_live = (self.active_elapsed_s / BASELINE_BLEND_S).clamp(0.0, 1.0);
            (1.0 - w_live) * self.baseline_ips + w_live * self.ewma_ips
        } else {
            self.ewma_ips
        }
    }

    pub fn record_at(&mut self, now_s: f64, running: bool, count: u64) -> f64 {
        self.record_with_pause(now_s, running, count, 0.0)
    }
}

fn compute_selected_download_remaining_from_channels(
    channels: &[ChannelInfo],
    selected_ids: &[i64],
) -> usize {
    if selected_ids.is_empty() {
        return 0;
    }
    let selected: std::collections::HashSet<i64> = selected_ids.iter().copied().collect();
    channels
        .iter()
        .filter(|c| selected.contains(&c.chat_id) && c.total_in_telegram > 0 && !c.is_complete)
        .map(|c| (c.total_in_telegram - c.count).max(0) as usize)
        .sum()
}

fn compute_index_drain_eta(
    pending_index: usize,
    index_rate_ips: f64,
    dl_running: bool,
    dl_inflow_canonical_ips: f64,
) -> (bool, f64) {
    if pending_index == 0 {
        return (false, 0.0);
    }
    if index_rate_ips <= 0.0 {
        return (false, 0.0);
    }
    if dl_running && dl_inflow_canonical_ips >= 0.9 * index_rate_ips {
        return (true, -1.0);
    }
    let net_rate = if dl_running {
        (index_rate_ips - dl_inflow_canonical_ips).max(index_rate_ips * 0.05)
    } else {
        index_rate_ips
    };
    (false, pending_index as f64 / net_rate)
}

/// Cumulative milliseconds Stage B spent inside `save_index()` checkpoints (excluded from ETA rate).
static SAVE_PAUSE_MS_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Default)]
pub struct CachedPipelineRemaining {
    pub fetched_at_s: f64,
    pub last_dl_running: bool,
    pub selected_ids: Vec<i64>,
    pub download_remaining: usize,
}

#[derive(Default)]
pub struct CatalogIndexState {
    pub running: AtomicBool,
    pub stop_requested: AtomicBool,
    pub done: AtomicUsize,
    pub total: AtomicUsize,
    pub error: Mutex<String>,
    pub dl_rate: Mutex<RollingRateTracker>,
    pub idx_rate: Mutex<RollingRateTracker>,
    pub inflow_rate: Mutex<RollingRateTracker>,
    pub rem_cache: Mutex<CachedPipelineRemaining>,
    pub last_baseline_persist_s: Mutex<f64>,
}

#[derive(Serialize)]
pub struct PipelineStatus {
    pub phase: String,
    pub download_running: bool,
    pub downloaded: u64,
    pub download_message: String,
    pub download_remaining: usize,
    pub download_rate_ips: f64,
    pub download_eta_s: f64,
    pub download_paused: bool,
    pub download_wait_reason: String,
    pub dl_inflow_canonical_ips: f64,
    pub index_running: bool,
    pub index_done: usize,
    pub index_total: usize,
    pub index_error: String,
    pub index_rate_ips: f64,
    pub index_paused: bool,
    pub index_growing: bool,
    pub index_net_eta_s: f64,
    pub pending_index: usize,
    pub clip_indexed_total: usize,
    pub total_catalog: usize,
    pub total_mirrors: usize,
    pub baseline_dl_rate_ips: f64,
    pub baseline_idx_rate_ips: f64,
    pub engine_ready: bool,
    pub shape_ready: bool,
    pub active_chat_ids: Vec<i64>,
    pub accounts: Vec<telegram::TelegramAccountInfo>,
}

fn shape_engine_state(
    shape: &OnceLock<ShapeLoadState>,
) -> (&'static str, bool, String, String, bool, String) {
    match shape.get() {
        Some(ShapeLoadState::Ready(s)) => (
            "ready",
            true,
            s.meta.model_id.clone(),
            s.device_label.clone(),
            s.has_cutout_model(),
            String::new(),
        ),
        Some(ShapeLoadState::Deferred(meta, has_cutout)) => (
            "ready",
            true,
            meta.model_id.clone(),
            "DirectML (Low-VRAM Deferred)".to_string(),
            *has_cutout,
            String::new(),
        ),
        Some(ShapeLoadState::Missing) => (
            "missing",
            false,
            String::new(),
            String::new(),
            false,
            String::new(),
        ),
        Some(ShapeLoadState::Error(e)) => (
            "error",
            false,
            String::new(),
            "Error".to_string(),
            false,
            e.clone(),
        ),
        None => (
            "loading",
            false,
            String::new(),
            "Loading...".to_string(),
            false,
            String::new(),
        ),
    }
}

fn require_clip(clip: &OnceLock<std::result::Result<Arc<ClipEngine>, String>>) -> Result<Arc<ClipEngine>, String> {
    match clip.get() {
        Some(Ok(c)) => Ok(Arc::clone(c)),
        Some(Err(e)) => Err(format!("AI engine failed to load: {e}")),
        None => Err("AI models are still loading...".to_string()),
    }
}

fn engine_state(clip: &OnceLock<std::result::Result<Arc<ClipEngine>, String>>) -> (&'static str, bool, String, String) {
    match clip.get() {
        Some(Ok(c)) => ("ready", true, c.device_label.clone(), String::new()),
        Some(Err(e)) => ("error", false, "Error".to_string(), e.clone()),
        None => ("loading", false, "Loading...".to_string(), String::new()),
    }
}

#[derive(Deserialize)]
pub struct SearchParams {
    pub query: String,
    pub category: Option<String>,
    pub top_k: Option<usize>,
    pub include_chats: Option<Vec<i64>>,
    pub exclude_chats: Option<Vec<i64>>,
}

#[derive(Deserialize)]
pub struct SimilarItemRef {
    pub uid: Option<i64>,
    pub chat_id: Option<i64>,
    pub msg_id: Option<i64>,
}

#[derive(Serialize)]
pub struct SearchResponse {
    pub results: Vec<SearchResultItem>,
    pub total: usize,
}

#[derive(Serialize)]
pub struct CategoryGroup {
    pub master: String,
    pub subcategories: Vec<String>,
}

#[derive(Serialize)]
pub struct CategoryTreeResp {
    pub tree: Vec<CategoryGroup>,
    pub categories: Vec<String>,
}

fn encode_query_with_explicit_negs(clip: &ClipEngine, full_query: &str) -> anyhow::Result<Option<Vec<f32>>> {
    let mut pos_parts = Vec::new();
    let mut neg_parts = Vec::new();
    for tok in full_query.split_whitespace() {
        if let Some(nt) = tok.strip_prefix('-') {
            let trimmed = nt.trim_matches(|c: char| !c.is_alphanumeric());
            if !trimmed.is_empty() {
                neg_parts.push(trimmed.to_string());
            }
        } else {
            pos_parts.push(tok);
        }
    }
    let pos_clean = pos_parts.join(" ");
    if pos_clean.is_empty() {
        return Ok(None);
    }
    let mut q_vec = clip.encode_text(&pos_clean)?;
    if !neg_parts.is_empty() {
        let neg_prompts: Vec<String> = neg_parts.into_iter().map(|n| format!("a 3D model of {n}")).collect();
        if let Ok((neg_vecs, _, _)) = clip.encode_prompts_cached(&neg_prompts) {
            if !neg_vecs.is_empty() {
                let mut neg_mean = vec![0.0f32; 768];
                let inv = 1.0 / (neg_vecs.len() as f32);
                for nv in neg_vecs {
                    for d in 0..768 {
                        neg_mean[d] += nv[d] * inv;
                    }
                }
                for d in 0..768 {
                    q_vec[d] -= 0.30 * neg_mean[d];
                }
                let norm = q_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 1e-8 {
                    for x in q_vec.iter_mut() {
                        *x /= norm;
                    }
                }
            }
        }
    }
    Ok(Some(q_vec))
}

fn rerank_contrastive_results(
    storage: &StorageEngine,
    clip: &ClipEngine,
    full_query: &str,
    results: Vec<SearchResultItem>,
) -> anyhow::Result<(Vec<SearchResultItem>, Option<ContrastivePlan>)> {
    if results.len() <= 1 {
        return Ok((results, None));
    }
    let cand_caps: Vec<&str> = results.iter().take(60).map(|r| r.caption.as_str()).collect();
    let Some(plan) = clip.prepare_contrastive_plan(full_query, &cand_caps)? else {
        return Ok((results, None));
    };
    let n_rerank = results.len().min(400);
    let mut scored: Vec<(usize, f32)> = results[..n_rerank]
        .iter()
        .enumerate()
        .map(|(rank_idx, item)| {
            let base_rank_score = 1.0 / (60.0 + (rank_idx + 1) as f32);
            let c_score = storage
                .get_vector_by_uid(item.uid)
                .map(|v| plan.score_visual(&v))
                .unwrap_or(0.0);
            let cap_adj = plan.caption_adjustment(&item.caption);
            (rank_idx, base_rank_score + 0.06 * c_score + cap_adj)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut reordered: Vec<SearchResultItem> = Vec::with_capacity(results.len());
    let mut drained: Vec<Option<SearchResultItem>> = results.into_iter().map(Some).collect();
    for (orig_idx, _) in scored {
        if let Some(it) = drained[orig_idx].take() {
            reordered.push(it);
        }
    }
    for rem in drained.into_iter().flatten() {
        reordered.push(rem);
    }
    Ok((reordered, Some(plan)))
}

pub(crate) fn search_text_core(
    clip: &ClipEngine,
    storage: &StorageEngine,
    q: &str,
    cat: &str,
    top_k: usize,
    inc: &[i64],
    exc: &[i64],
) -> anyhow::Result<Vec<SearchResultItem>> {
    let _ig = inference::InteractiveSearchGuard::enter();
    let q_vec = encode_query_with_explicit_negs(clip, q)?;
    let results = storage.search_hybrid(q_vec.as_deref(), q, cat, top_k, inc, exc)?;
    let (reordered, _) = rerank_contrastive_results(storage, clip, q, results)?;
    Ok(reordered)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_image_core(
    clip: &ClipEngine,
    shape_opt: Option<&ShapeEngine>,
    storage: &StorageEngine,
    image_bytes: &[u8],
    tq: &str,
    cat: &str,
    mode: &str,
    top_k: usize,
    inc: &[i64],
    exc: &[i64],
    use_cutout: bool,
    only_shape: bool,
    use_patch_rerank: bool,
) -> anyhow::Result<Vec<SearchResultItem>> {
    search_image_core_cached(
        clip,
        shape_opt,
        storage,
        None,
        image_bytes,
        tq,
        cat,
        mode,
        top_k,
        inc,
        exc,
        use_cutout,
        only_shape,
        use_patch_rerank,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn search_image_core_cached(
    clip: &ClipEngine,
    shape_opt: Option<&ShapeEngine>,
    storage: &StorageEngine,
    embed_cache: Option<&Mutex<QueryEmbedCache>>,
    image_bytes: &[u8],
    tq: &str,
    cat: &str,
    mode: &str,
    top_k: usize,
    inc: &[i64],
    exc: &[i64],
    use_cutout: bool,
    only_shape: bool,
    use_patch_rerank: bool,
) -> anyhow::Result<Vec<SearchResultItem>> {
    let _ig = inference::InteractiveSearchGuard::enter();
    let pos_clean: String = tq
        .split_whitespace()
        .filter(|t| !t.starts_with('-'))
        .collect::<Vec<_>>()
        .join(" ");

    let cache_key = embed_cache.map(|_| {
        QueryEmbedCache::key_for(image_bytes, mode, use_cutout, only_shape, use_patch_rerank)
    });
    let cached_embed = cache_key
        .as_ref()
        .and_then(|k| embed_cache.and_then(|c| c.lock().ok().and_then(|mut g| g.get(k))));

    let (base_clip_vec, shape_vec_opt, q_patches) = if let Some(hit) = cached_embed {
        (hit.clip_vec, hit.shape_vec, hit.q_patches)
    } else {
        // Single JPEG decode shared across BiRefNet, DINOv2, and CLIP (eliminates double decode & clone).
        let dyn_img = image::load_from_memory(image_bytes)?;
        let need_cutout = mode != "clip" && use_cutout && shape_opt.is_some_and(|se| se.has_cutout_model());
        let clip_needs_raw = !(only_shape && mode == "clip");

        // Overlap CLIP CPU 3-view preprocessing (~50ms) with BiRefNet GPU cutout (~177ms).
        let (cutout_dyn, prepped_clip_opt) = if need_cutout && clip_needs_raw {
            std::thread::scope(|sc| {
                let h_clip = sc.spawn(|| {
                    let mut buf = vec![0.0f32; inference::CLIP_ITEM_FLOATS];
                    if only_shape {
                        let gray_im = image::DynamicImage::ImageRgb8(shape::to_grayscale_3ch(&dyn_img.to_rgb8()));
                        inference::fill_3views_into(&gray_im, &mut buf);
                    } else {
                        inference::fill_3views_into(&dyn_img, &mut buf);
                    }
                    buf
                });
                let cut = shape_opt.and_then(|se| {
                    if mode == "shape" {
                        se.cutout_rgb_image(&dyn_img, 336)
                    } else {
                        se.cutout_rgb_image_focused(&dyn_img, 336)
                    }
                }).map(image::DynamicImage::ImageRgb8);
                (cut, h_clip.join().ok())
            })
        } else {
            let cut = if need_cutout {
                shape_opt.and_then(|se| {
                    if mode == "shape" {
                        se.cutout_rgb_image(&dyn_img, 336)
                    } else {
                        se.cutout_rgb_image_focused(&dyn_img, 336)
                    }
                }).map(image::DynamicImage::ImageRgb8)
            } else {
                None
            };
            (cut, None)
        };

        let (sv_opt, qp): (Option<Vec<f32>>, Vec<f32>) = if mode != "clip" {
            if let Some(se) = shape_opt {
                let src = cutout_dyn.as_ref().unwrap_or(&dyn_img);
                if use_patch_rerank {
                    let (sv, qp) = se.encode_image_with_patches(src, false, only_shape)?;
                    (Some(sv), qp)
                } else {
                    let mut vs = se.encode_images_batch(&[src], false, only_shape)?;
                    (vs.pop(), Vec::new())
                }
            } else {
                (None, Vec::new())
            }
        } else {
            (None, Vec::new())
        };

        // CLIP index (`vectors.usearch`) was built on full un-cutout images; keep CLIP aligned with
        // the index distribution (grayscale raw when `only_shape`, RGB raw otherwise).
        let mut clip_buf = match prepped_clip_opt {
            Some(buf) => buf,
            None => {
                let mut buf = vec![0.0f32; inference::CLIP_ITEM_FLOATS];
                if only_shape && mode != "clip" {
                    let gray_im = image::DynamicImage::ImageRgb8(shape::to_grayscale_3ch(&dyn_img.to_rgb8()));
                    inference::fill_3views_into(&gray_im, &mut buf);
                } else if only_shape {
                    let base_im = cutout_dyn.as_ref().unwrap_or(&dyn_img).to_rgb8();
                    let gray_im = image::DynamicImage::ImageRgb8(shape::to_grayscale_3ch(&base_im));
                    inference::fill_3views_into(&gray_im, &mut buf);
                } else {
                    inference::fill_3views_into(&dyn_img, &mut buf);
                }
                buf
            }
        };
        let base_clip = clip
            .encode_prepped_flat(&clip_buf, 1, 1)?
            .into_iter()
            .next()
            .unwrap_or_else(|| vec![0.0; 768]);
        clip_buf.clear();

        if let (Some(k), Some(cache)) = (cache_key, embed_cache) {
            if let Ok(mut g) = cache.lock() {
                g.insert(
                    k,
                    CachedQueryEmbed {
                        clip_vec: base_clip.clone(),
                        shape_vec: sv_opt.clone(),
                        q_patches: qp.clone(),
                    },
                );
            }
        }
        (base_clip, sv_opt, qp)
    };

    let mut clip_vec = base_clip_vec;
    if !pos_clean.is_empty() {
        let tv = clip.encode_text(&pos_clean)?;
        for (a, b) in clip_vec.iter_mut().zip(tv.iter()) {
            *a += 0.35 * b;
        }
        let norm = clip_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-8 {
            for a in &mut clip_vec {
                *a /= norm;
            }
        }
    }
    let clip_vec_opt = Some(clip_vec);

    let mut results = storage.search_image_dual(
        clip_vec_opt.as_deref(),
        shape_vec_opt.as_deref(),
        tq,
        cat,
        mode,
        top_k,
        inc,
        exc,
    )?;

    if !pos_clean.is_empty() && results.len() > 1 {
        if let Ok((reordered, _)) = rerank_contrastive_results(storage, clip, tq, results.clone()) {
            results = reordered;
        }
    }

    if use_patch_rerank && !q_patches.is_empty() && results.len() > 1 {
        if let Some(se) = shape_opt {
            let n_rerank = results.len().min(32);
            let mut scored: Vec<(usize, f32)> = results[..n_rerank]
                .iter()
                .enumerate()
                .map(|(rank_idx, item)| {
                    let base_rrf = 1.0 / (60.0 + (rank_idx + 1) as f32);
                    let p_sim = storage
                        .get_thumb_bytes(item.uid)
                        .and_then(|b| image::load_from_memory(&b).ok())
                        .and_then(|im| se.encode_image_with_patches(&im, false, only_shape).ok())
                        .map(|(_, cp)| rerank_patch_similarity(&q_patches, &cp, se.meta.dim))
                        .unwrap_or(0.0);
                    (rank_idx, base_rrf + 0.05 * p_sim)
                })
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut reordered = Vec::with_capacity(results.len());
            let mut drained: Vec<Option<SearchResultItem>> = results.into_iter().map(Some).collect();
            for (orig_idx, _) in scored {
                if let Some(it) = drained[orig_idx].take() {
                    reordered.push(it);
                }
            }
            for rem in drained.into_iter().flatten() {
                reordered.push(rem);
            }
            results = reordered;
        }
    }

    Ok(results)
}

#[tauri::command]
async fn search_text(state: State<'_, AppState>, params: SearchParams) -> Result<SearchResponse, String> {
    let q = params.query.trim().to_string();
    let cat = params.category.unwrap_or_else(|| "all".to_string());
    let top_k = params.top_k.unwrap_or(250);
    let inc = params.include_chats.unwrap_or_default();
    let exc = params.exclude_chats.unwrap_or_default();
    let clip = require_clip(&state.clip)?;
    let storage = Arc::clone(&state.storage);

    let results = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<SearchResultItem>> {
        search_text_core(&clip, &storage, &q, &cat, top_k, &inc, &exc)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let total = results.len();
    Ok(SearchResponse { results, total })
}

#[tauri::command]
async fn search_image(
    state: State<'_, AppState>,
    image_bytes: Vec<u8>,
    text_query: Option<String>,
    category: Option<String>,
    top_k: Option<usize>,
    include_chats: Option<Vec<i64>>,
    exclude_chats: Option<Vec<i64>>,
    engine_mode: Option<String>,
    shape_cutout: Option<bool>,
    shape_only: Option<bool>,
    patch_rerank: Option<bool>,
) -> Result<SearchResponse, String> {
    let tq = text_query.unwrap_or_default();
    let cat = category.unwrap_or_else(|| "auto".to_string());
    let top_k = top_k.unwrap_or(150);
    let inc = include_chats.unwrap_or_default();
    let exc = exclude_chats.unwrap_or_default();
    let mode = engine_mode
        .unwrap_or_else(|| "auto".to_string())
        .to_lowercase();
    let use_cutout = shape_cutout.unwrap_or(true);
    let only_shape = shape_only.unwrap_or(false);
    let use_patch_rerank = patch_rerank.unwrap_or(false);

    let clip = require_clip(&state.clip)?;
    let mut temp_shape: Option<Arc<ShapeEngine>> = None;
    let shape_opt = match state.shape.get() {
        Some(ShapeLoadState::Ready(se)) => Some(Arc::clone(se)),
        Some(ShapeLoadState::Deferred(_, _)) if mode != "clip" => {
            if let Ok(Some(se)) = ShapeEngine::load_with_options(
                &state.models_dir,
                Some(&state.data_dir),
                state.use_fp16_shape,
            ) {
                temp_shape = Some(Arc::new(se));
            }
            temp_shape.clone()
        }
        _ => None,
    };
    let storage = Arc::clone(&state.storage);
    let qcache = Arc::clone(&state.query_cache);

    let results = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<SearchResultItem>> {
        search_image_core_cached(
            &clip,
            shape_opt.as_deref(),
            &storage,
            Some(&qcache),
            &image_bytes,
            &tq,
            &cat,
            &mode,
            top_k,
            &inc,
            &exc,
            use_cutout,
            only_shape,
            use_patch_rerank,
        )
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let total = results.len();
    Ok(SearchResponse { results, total })
}

#[tauri::command]
async fn search_similar(
    state: State<'_, AppState>,
    items: Vec<SimilarItemRef>,
    text_query: Option<String>,
    category: Option<String>,
    top_k: Option<usize>,
    include_chats: Option<Vec<i64>>,
    exclude_chats: Option<Vec<i64>>,
    engine_mode: Option<String>,
) -> Result<SearchResponse, String> {
    let tq = text_query.unwrap_or_default();
    let cat = category.unwrap_or_else(|| "auto".to_string());
    let top_k = top_k.unwrap_or(250);
    let inc = include_chats.unwrap_or_default();
    let exc = exclude_chats.unwrap_or_default();
    let mode = engine_mode
        .unwrap_or_else(|| "auto".to_string())
        .to_lowercase();
    let clip = require_clip(&state.clip)?;
    let storage = Arc::clone(&state.storage);

    let results = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<SearchResultItem>> {
        let mut blended = vec![0.0f32; 768];
        let mut count = 0usize;
        let mut shape_blended: Vec<f32> = Vec::new();
        let mut shape_count = 0usize;

        for it in items.iter().take(3) {
            let uid_opt = it.uid.filter(|&u| u > 0).or_else(|| {
                match (it.chat_id, it.msg_id) {
                    (Some(c), Some(m)) => storage.resolve_uid_by_chat_msg(c, m),
                    _ => None,
                }
            });
            if let Some(u) = uid_opt {
                if let Some(v) = storage.get_vector_by_uid(u) {
                    for (a, b) in blended.iter_mut().zip(v.iter()) {
                        *a += *b;
                    }
                    count += 1;
                }
                if mode != "clip" {
                    if let Some(sv) = storage.get_shape_vector_by_uid(u) {
                        if shape_blended.is_empty() {
                            shape_blended = vec![0.0f32; sv.len()];
                        }
                        if shape_blended.len() == sv.len() {
                            for (a, b) in shape_blended.iter_mut().zip(sv.iter()) {
                                *a += *b;
                            }
                            shape_count += 1;
                        }
                    }
                }
            }
        }
        if count == 0 && shape_count == 0 {
            return Ok(Vec::new());
        }
        let pos_clean: String = tq
            .split_whitespace()
            .filter(|t| !t.starts_with('-'))
            .collect::<Vec<_>>()
            .join(" ");
        if !pos_clean.is_empty() && count > 0 {
            let tv = clip.encode_text(&pos_clean)?;
            for (a, b) in blended.iter_mut().zip(tv.iter()) {
                *a += 0.35 * (count as f32) * b;
            }
        }
        let norm = blended.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-8 {
            for a in &mut blended {
                *a /= norm;
            }
        }
        let shape_opt = if shape_count > 0 {
            let snorm = shape_blended.iter().map(|x| x * x).sum::<f32>().sqrt();
            if snorm > 1e-8 {
                for a in &mut shape_blended {
                    *a /= snorm;
                }
                Some(shape_blended)
            } else {
                None
            }
        } else {
            None
        };
        storage.search_image_dual(
            (count > 0).then_some(blended.as_slice()),
            shape_opt.as_deref(),
            &tq,
            &cat,
            &mode,
            top_k,
            &inc,
            &exc,
        )
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let total = results.len();
    Ok(SearchResponse { results, total })
}

#[tauri::command]
async fn search_similar_uid(
    state: State<'_, AppState>,
    uid: i64,
    top_k: Option<usize>,
    category: Option<String>,
    engine_mode: Option<String>,
) -> Result<SearchResponse, String> {
    search_similar(
        state,
        vec![SimilarItemRef {
            uid: Some(uid),
            chat_id: None,
            msg_id: None,
        }],
        None,
        category,
        top_k,
        None,
        None,
        engine_mode,
    )
    .await
}

#[derive(Serialize)]
pub struct EngineStatusResp {
    pub ready: bool,
    pub engine_ready: bool,
    pub engine_status: String,
    pub engine_error: String,
    pub shape_engine_status: String,
    pub shape_engine_ready: bool,
    pub shape_model_id: String,
    pub shape_has_cutout: bool,
    pub total_indexed: i64,
    pub shape_vectors_count: usize,
    pub trace_enabled: bool,
}

#[tauri::command]
async fn get_engine_status(app: tauri::AppHandle) -> Result<EngineStatusResp, String> {
    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let st = state.storage.stats().map_err(|e| e.to_string())?;
        let (engine_status, engine_ready, _dev, engine_error) = engine_state(&state.clip);
        let (shape_status, shape_ready, shape_model_id, _sdev, shape_has_cutout, _serr) =
            shape_engine_state(&state.shape);
        Ok(EngineStatusResp {
            ready: true,
            engine_ready,
            engine_status: engine_status.to_string(),
            engine_error,
            shape_engine_status: shape_status.to_string(),
            shape_engine_ready: shape_ready,
            shape_model_id,
            shape_has_cutout,
            total_indexed: st.total_photos,
            shape_vectors_count: st.shape_vectors_count,
            trace_enabled: telegram::trace_enabled(),
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Serialize)]
pub struct StatsResp {
    pub total_photos: i64,
    pub total_mirrors: i64,
    pub vectors_count: usize,
    pub shape_vectors_count: usize,
    pub shape_model_id: String,
    pub shape_dim: usize,
    pub shape_engine_status: String,
    pub shape_engine_ready: bool,
    pub shape_has_cutout: bool,
    pub pak_mb: f64,
    pub device: String,
    pub engine_status: String,
    pub engine_ready: bool,
}

#[tauri::command]
async fn get_stats(app: tauri::AppHandle) -> Result<StatsResp, String> {
    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let st = state.storage.stats().map_err(|e| e.to_string())?;
        let (engine_status, engine_ready, device, _err) = engine_state(&state.clip);
        let (shape_status, shape_ready, shape_model_id, _sdev, shape_has_cutout, _serr) =
            shape_engine_state(&state.shape);
        Ok(StatsResp {
            total_photos: st.total_photos,
            total_mirrors: st.total_mirrors,
            vectors_count: st.vectors_count,
            shape_vectors_count: st.shape_vectors_count,
            shape_model_id: if st.shape_model_id.is_empty() {
                shape_model_id
            } else {
                st.shape_model_id
            },
            shape_dim: st.shape_dim,
            shape_engine_status: shape_status.to_string(),
            shape_engine_ready: shape_ready,
            shape_has_cutout,
            pak_mb: st.pak_mb,
            device,
            engine_status: engine_status.to_string(),
            engine_ready,
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

fn build_shape_backfill_progress(storage: &StorageEngine, bf: &ShapeBackfillState) -> ShapeBackfillProgress {
    let shape_vectors_count = storage.stats().map(|s| s.shape_vectors_count).unwrap_or(0);
    let err = bf.error.lock().map(|g| g.clone()).unwrap_or_default();
    ShapeBackfillProgress {
        running: bf.running.load(Ordering::Relaxed),
        done: bf.done.load(Ordering::Relaxed),
        total: bf.total.load(Ordering::Relaxed),
        shape_vectors_count,
        error: err,
    }
}

#[tauri::command]
async fn start_shape_backfill(app: tauri::AppHandle) -> Result<ShapeBackfillProgress, String> {
    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let mut deferred_shape: Option<Arc<ShapeEngine>> = None;
        let shape_eng = match state.shape.get() {
            Some(ShapeLoadState::Ready(s)) => Arc::clone(s),
            Some(ShapeLoadState::Deferred(_, _)) => {
                match ShapeEngine::load_with_options(&state.models_dir, Some(&state.data_dir), state.use_fp16_shape) {
                    Ok(Some(s)) => {
                        let arc_s = Arc::new(s);
                        deferred_shape = Some(Arc::clone(&arc_s));
                        arc_s
                    }
                    Ok(None) => return Err("Shape encoder model not installed in models/shape/".to_string()),
                    Err(e) => return Err(format!("Shape encoder failed: {e}")),
                }
            }
            Some(ShapeLoadState::Missing) => return Err("Shape encoder model not installed in models/shape/".to_string()),
            Some(ShapeLoadState::Error(e)) => return Err(format!("Shape encoder failed: {e}")),
            None => return Err("Shape encoder is still loading...".to_string()),
        };
        let _keep_deferred = deferred_shape;
        if state.shape_backfill.running.swap(true, Ordering::SeqCst) {
            return Ok(build_shape_backfill_progress(&state.storage, &state.shape_backfill));
        }
        state.shape_backfill.stop_requested.store(false, Ordering::SeqCst);
        state.shape_backfill.done.store(0, Ordering::Relaxed);
        if let Ok(mut e) = state.shape_backfill.error.lock() {
            e.clear();
        }

        let storage = Arc::clone(&state.storage);
        let bf = Arc::clone(&state.shape_backfill);
        let _ = storage.ensure_shape_index(&shape_eng.meta.model_id, shape_eng.meta.dim);
        let initial_missing = storage.list_uids_missing_shape(usize::MAX).len();
        bf.total.store(initial_missing, Ordering::Relaxed);

        std::thread::spawn(move || {
            use rayon::prelude::*;
            let mut since_save = 0usize;
            loop {
                if bf.stop_requested.load(Ordering::Relaxed) {
                    break;
                }
                let chunk = storage.list_uids_missing_shape(16);
                if chunk.is_empty() {
                    break;
                }
                let decoded: Vec<(i64, Option<image::DynamicImage>)> = chunk
                    .into_par_iter()
                    .map(|uid| {
                        let im = storage
                            .get_thumb_bytes(uid)
                            .and_then(|b| image::load_from_memory(&b).ok());
                        (uid, im)
                    })
                    .collect();

                let mut valid_uids = Vec::with_capacity(decoded.len());
                let mut valid_imgs = Vec::with_capacity(decoded.len());
                for (u, im_opt) in decoded {
                    if let Some(im) = im_opt {
                        valid_uids.push(u);
                        valid_imgs.push(im);
                    }
                }
                if valid_imgs.is_empty() {
                    break;
                }
                let refs: Vec<&image::DynamicImage> = valid_imgs.iter().collect();
                match shape_eng.encode_images_batch(&refs, false, false) {
                    Ok(vecs) => {
                        let pairs: Vec<(i64, Vec<f32>)> = valid_uids.into_iter().zip(vecs.into_iter()).collect();
                        match storage.add_shape_vectors_batch(&pairs) {
                            Ok(added) => {
                                bf.done.fetch_add(added, Ordering::Relaxed);
                                since_save += added;
                                if since_save >= 256 {
                                    if let Err(e) = storage.save_index() {
                                        eprintln!("[shape_backfill] save_index failed: {e}");
                                        if let Ok(mut err) = bf.error.lock() {
                                            if err.is_empty() {
                                                *err = format!("Index save failed: {e}");
                                            }
                                        }
                                    }
                                    since_save = 0;
                                }
                            }
                            Err(e) => {
                                if let Ok(mut err) = bf.error.lock() {
                                    *err = e.to_string();
                                }
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        if let Ok(mut err) = bf.error.lock() {
                            *err = e.to_string();
                        }
                        break;
                    }
                }
            }
            if since_save > 0 {
                if let Err(e) = storage.save_index() {
                    eprintln!("[shape_backfill] final save_index failed: {e}");
                    if let Ok(mut err) = bf.error.lock() {
                        if err.is_empty() {
                            *err = format!("Index save failed: {e}");
                        }
                    }
                }
            }
            bf.running.store(false, Ordering::SeqCst);
        });

        Ok(build_shape_backfill_progress(&state.storage, &state.shape_backfill))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn stop_shape_backfill(state: State<'_, AppState>) -> bool {
    state.shape_backfill.stop_requested.store(true, Ordering::SeqCst);
    true
}

#[tauri::command]
async fn get_shape_backfill_progress(app: tauri::AppHandle) -> Result<ShapeBackfillProgress, String> {
    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        build_shape_backfill_progress(&state.storage, &state.shape_backfill)
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn list_channels(app: tauri::AppHandle) -> Result<Vec<ChannelInfo>, String> {
    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        state.storage.list_channels().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn list_categories(state: State<'_, AppState>) -> CategoryTreeResp {
    let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for c in &state.classes {
        if let Some((m, s)) = c.split_once("::") {
            grouped.entry(m.to_string()).or_default().push(s.to_string());
        } else {
            grouped.entry(c.clone()).or_default();
        }
    }
    let tree = grouped
        .into_iter()
        .map(|(master, subcategories)| CategoryGroup {
            master,
            subcategories,
        })
        .collect();
    CategoryTreeResp {
        tree,
        categories: state.classes.clone(),
    }
}

#[tauri::command]
async fn get_telegram_status(state: State<'_, AppState>) -> Result<TelegramStatusResp, String> {
    Ok(state.tg_pool.get_telegram_status().await)
}

#[tauri::command(rename_all = "snake_case")]
fn save_telegram_config_cmd(
    state: State<'_, AppState>,
    api_id: serde_json::Value,
    api_hash: String,
) -> Result<serde_json::Value, String> {
    let aid = match &api_id {
        serde_json::Value::Number(n) => n.as_i64().unwrap_or(0) as i32,
        serde_json::Value::String(s) => s.trim().parse::<i32>().unwrap_or(0),
        _ => 0,
    };
    state
        .tg_pool
        .save_config(aid, &api_hash)
        .map_err(|e| e.to_string())?;
    Ok(serde_json::json!({ "ok": true, "configured": true, "connected": false }))
}

#[tauri::command(rename_all = "snake_case")]
fn delete_telegram_config(state: State<'_, AppState>) -> Result<(), String> {
    state.tg_pool.delete_config().map_err(|e| e.to_string())
}

#[tauri::command(rename_all = "snake_case")]
async fn start_qr_login(state: State<'_, AppState>, slot: Option<u8>) -> Result<QrStartResp, String> {
    state.tg_pool.start_qr_login(slot).await.map_err(|e| e.to_string())
}

#[tauri::command(rename_all = "snake_case")]
fn get_qr_status(state: State<'_, AppState>) -> QrStatusResp {
    state.tg_pool.get_qr_status()
}

#[tauri::command(rename_all = "snake_case")]
async fn verify_qr_2fa(
    state: State<'_, AppState>,
    password: String,
) -> Result<TelegramAccountInfo, String> {
    state.tg_pool.verify_qr_2fa(&password).await.map_err(|e| e.to_string())
}

#[tauri::command(rename_all = "snake_case")]
async fn cancel_qr_login(state: State<'_, AppState>) -> Result<(), String> {
    state.tg_pool.cancel_qr_login().await;
    Ok(())
}

#[tauri::command]
async fn logout_telegram(state: State<'_, AppState>) -> Result<(), String> {
    state.tg_pool.logout_primary().await.map_err(|e| e.to_string())
}

#[tauri::command]
fn list_telegram_accounts(state: State<'_, AppState>) -> Vec<TelegramAccountInfo> {
    state.tg_pool.list_accounts()
}

#[tauri::command]
async fn send_telegram_code(
    state: State<'_, AppState>,
    phone: String,
    slot: Option<u8>,
) -> Result<SendCodeResp, String> {
    state.tg_pool.send_code(&phone, slot).await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn verify_telegram_code(
    state: State<'_, AppState>,
    slot: Option<u8>,
    code: String,
    password: Option<String>,
) -> Result<VerifyCodeResp, String> {
    state
        .tg_pool
        .verify_code(slot, &code, password.as_deref().unwrap_or(""))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn list_telegram_dialogs(state: State<'_, AppState>) -> Result<Vec<TelegramDialog>, String> {
    state.tg_pool.list_dialogs().await.map_err(|e| e.to_string())
}

#[tauri::command]
fn stop_telegram_sync(state: State<'_, AppState>) {
    telegram::append_trace_log(&state.data_dir, "CMD", "stop_telegram_sync called");
    state.tg_pool.stop_sync();
}

#[tauri::command]
fn remove_telegram_account(state: State<'_, AppState>, slot: u8) -> Result<(), String> {
    state.tg_pool.remove_account(slot).map_err(|e| e.to_string())
}

#[tauri::command]
fn set_auto_join_helpers(state: State<'_, AppState>, enabled: bool) -> bool {
    state.tg_pool.auto_join_helpers.store(enabled, Ordering::Relaxed);
    enabled
}

#[tauri::command]
async fn start_telegram_download(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    chat_ids: Option<Vec<i64>>,
    auto_join_helpers: Option<bool>,
    max_posts: Option<usize>,
    force_refresh_totals: Option<bool>,
) -> Result<(), String> {
    let aj = auto_join_helpers
        .unwrap_or_else(|| state.tg_pool.auto_join_helpers.load(Ordering::Relaxed));
    state
        .tg_pool
        .start_download_workers(
            app,
            chat_ids.unwrap_or_default(),
            aj,
            Arc::clone(&state.storage),
            max_posts.filter(|&n| n > 0),
            force_refresh_totals.unwrap_or(false),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn refresh_group_totals(
    state: State<'_, AppState>,
    chat_ids: Option<Vec<i64>>,
) -> Result<usize, String> {
    let ids = match chat_ids {
        Some(v) => v,
        None => {
            let p = state.data_dir.join("settings.json");
            fs::read_to_string(p)
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .and_then(|v| {
                    v.get("selected_group_ids").and_then(|a| a.as_array()).map(|arr| {
                        arr.iter().filter_map(|x| x.as_i64()).collect::<Vec<i64>>()
                    })
                })
                .unwrap_or_default()
        }
    };
    state
        .tg_pool
        .refresh_all_group_totals(&state.storage, &ids)
        .await
        .map_err(|e| e.to_string())
}

fn compute_live_index_total(
    idx_running: bool,
    idx_done: usize,
    stored_total: usize,
    live_pending: usize,
) -> usize {
    if idx_running {
        idx_done.saturating_add(live_pending).max(stored_total)
    } else {
        stored_total.max(idx_done)
    }
}

fn build_pipeline_status(state: &AppState) -> PipelineStatus {
    let dl_running = state.tg_pool.sync_running.load(Ordering::Relaxed);
    let idx_running = state.catalog_index.running.load(Ordering::Relaxed);
    let phase = if dl_running {
        state.tg_pool.current_phase()
    } else if idx_running {
        if state.catalog_index.stop_requested.load(Ordering::Relaxed) {
            "stopping".to_string()
        } else {
            "indexing".to_string()
        }
    } else {
        "idle".to_string()
    };
    let dl_msg = state
        .tg_pool
        .status_msg
        .lock()
        .map(|s| s.clone())
        .unwrap_or_else(|_| "Idle".into());
    let idx_err = state
        .catalog_index
        .error
        .lock()
        .map(|s| s.clone())
        .unwrap_or_default();
    let stats = state.storage.stats().ok();
    let engine_ready = matches!(state.clip.get(), Some(Ok(_)));
    let shape_ready = matches!(
        state.shape.get(),
        Some(ShapeLoadState::Ready(_)) | Some(ShapeLoadState::Deferred(_, _))
    );
    let dl_count = state.tg_pool.downloaded.load(Ordering::Relaxed);
    let dl_canonical_count = state.tg_pool.indexed.load(Ordering::Relaxed);
    let dl_paused_s = state.tg_pool.paused_ms_total.load(Ordering::Relaxed) as f64 / 1000.0;
    let idx_done = state.catalog_index.done.load(Ordering::Relaxed);
    let idx_paused_s = (inference::INTERACTIVE_PAUSE_MS_TOTAL.load(Ordering::Relaxed)
        + SAVE_PAUSE_MS_TOTAL.load(Ordering::Relaxed)) as f64
        / 1000.0;
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let (download_rate_ips, download_paused, baseline_dl_rate_ips, cal_dl) = state
        .catalog_index
        .dl_rate
        .lock()
        .map(|mut t| {
            let r = t.record_with_pause(now_s, dl_running, dl_count, dl_paused_s);
            (r, dl_running && t.is_paused_or_stalled(), t.baseline(), t.calibrated_rate())
        })
        .unwrap_or((0.0, false, 0.0, None));
    let dl_inflow_canonical_ips = state
        .catalog_index
        .inflow_rate
        .lock()
        .map(|mut t| t.record_with_pause(now_s, dl_running, dl_canonical_count, dl_paused_s))
        .unwrap_or(0.0);
    let (index_rate_ips, index_paused, baseline_idx_rate_ips, cal_idx) = state
        .catalog_index
        .idx_rate
        .lock()
        .map(|mut t| {
            let r = t.record_with_pause(now_s, idx_running, idx_done as u64, idx_paused_s);
            (r, idx_running && t.is_paused_or_stalled(), t.baseline(), t.calibrated_rate())
        })
        .unwrap_or((0.0, false, 0.0, None));

    // Persist calibrated hardware baselines at most once every 60s so cold starts skip "Calculating...".
    if cal_dl.is_some() || cal_idx.is_some() {
        let should_save = state
            .catalog_index
            .last_baseline_persist_s
            .lock()
            .map(|mut last| {
                if now_s - *last >= 60.0 {
                    *last = now_s;
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if should_save {
            persist_rate_baselines(&state.data_dir, cal_dl, cal_idx);
        }
    }

    // Cache `selected_group_ids` + `list_channels()` aggregation for 2.5s so 1s status polls avoid 51ms SQLite overhead.
    let download_remaining = state
        .catalog_index
        .rem_cache
        .lock()
        .ok()
        .map(|mut cache| {
            let expired = now_s - cache.fetched_at_s >= 2.5 || cache.last_dl_running != dl_running;
            if expired || cache.fetched_at_s == 0.0 {
                let ids: Vec<i64> = read_app_settings_json(&state.data_dir)
                    .get("selected_group_ids")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
                    .unwrap_or_default();
                let rem = state
                    .storage
                    .list_channels()
                    .map(|chs| compute_selected_download_remaining_from_channels(&chs, &ids))
                    .unwrap_or(0);
                cache.fetched_at_s = now_s;
                cache.last_dl_running = dl_running;
                cache.selected_ids = ids;
                cache.download_remaining = rem;
            }
            cache.download_remaining
        })
        .unwrap_or(0);

    let pending_index = stats
        .as_ref()
        .map(|s| s.pending_index_count as usize)
        .unwrap_or(0);
    let stored_index_total = state.catalog_index.total.load(Ordering::Relaxed);
    let live_index_total =
        compute_live_index_total(idx_running, idx_done, stored_index_total, pending_index);
    let download_eta_s = if download_remaining == 0 || download_rate_ips <= 0.0 {
        0.0
    } else {
        download_remaining as f64 / download_rate_ips
    };
    let (index_growing, index_net_eta_s) =
        compute_index_drain_eta(pending_index, index_rate_ips, dl_running, dl_inflow_canonical_ips);
    let download_wait_reason = if !download_paused {
        String::new()
    } else if dl_msg.to_lowercase().contains("flood") {
        "Waiting (Rate Limit)".to_string()
    } else {
        "Waiting...".to_string()
    };

    PipelineStatus {
        phase,
        download_running: dl_running,
        downloaded: dl_count,
        download_message: dl_msg,
        download_remaining,
        download_rate_ips,
        download_eta_s,
        download_paused,
        download_wait_reason,
        dl_inflow_canonical_ips,
        index_running: idx_running,
        index_done: idx_done,
        index_total: live_index_total,
        index_error: idx_err,
        index_rate_ips,
        index_paused,
        index_growing,
        index_net_eta_s,
        pending_index,
        clip_indexed_total: stats.as_ref().map(|s| s.clip_indexed_count as usize).unwrap_or(0),
        total_catalog: stats.as_ref().map(|s| s.total_photos as usize).unwrap_or(0),
        total_mirrors: stats.as_ref().map(|s| s.total_mirrors as usize).unwrap_or(0),
        baseline_dl_rate_ips,
        baseline_idx_rate_ips,
        engine_ready,
        shape_ready,
        active_chat_ids: state.tg_pool.active_chat_ids(),
        accounts: state.tg_pool.list_accounts(),
    }
}

#[tauri::command]
async fn get_pipeline_status(app: tauri::AppHandle) -> Result<PipelineStatus, String> {
    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        build_pipeline_status(&state)
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn stop_catalog_indexing(app: tauri::AppHandle) -> Result<PipelineStatus, String> {
    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        telegram::append_trace_log(&state.data_dir, "CMD", "stop_catalog_indexing called");
        state
            .catalog_index
            .stop_requested
            .store(true, Ordering::SeqCst);
        build_pipeline_status(&state)
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn start_catalog_indexing(app: tauri::AppHandle) -> Result<PipelineStatus, String> {
    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        telegram::append_trace_log(&state.data_dir, "CMD", "start_catalog_indexing called");
        let clip_eng = require_clip(&state.clip)?;
        spawn_catalog_indexing_inner(
            &state.data_dir,
            &state.models_dir,
            &state.storage,
            &clip_eng,
            &state.shape,
            &state.catalog_index,
            &state.gpu,
            state.use_fp16_shape,
        );
        Ok(build_pipeline_status(&state))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[allow(clippy::too_many_arguments)]
fn spawn_catalog_indexing_inner(
    data_dir: &Path,
    models_dir: &Path,
    storage: &Arc<StorageEngine>,
    clip_eng: &Arc<ClipEngine>,
    shape: &Arc<OnceLock<ShapeLoadState>>,
    idx_state: &Arc<CatalogIndexState>,
    gpu: &gpu_probe::GpuProfile,
    use_fp16_shape: bool,
) {
    if idx_state.running.swap(true, Ordering::SeqCst) {
        return;
    }
    idx_state.stop_requested.store(false, Ordering::SeqCst);
    idx_state.done.store(0, Ordering::Relaxed);
    if let Ok(mut e) = idx_state.error.lock() {
        e.clear();
    }

    let (shape_opt, has_shape_model) = match shape.get() {
        Some(ShapeLoadState::Ready(s)) => {
            let _ = storage.ensure_shape_index(&s.meta.model_id, s.meta.dim);
            (Some(Arc::clone(s)), true)
        }
        Some(ShapeLoadState::Deferred(meta, _)) => {
            let _ = storage.ensure_shape_index(&meta.model_id, meta.dim);
            (None, true)
        }
        _ => (None, false),
    };
    let initial_pending = storage.count_pending_index(has_shape_model).max(0) as usize;
    idx_state.total.store(initial_pending, Ordering::Relaxed);
    telegram::append_trace_log(
        data_dir,
        "STAGE_B",
        &format!("spawn_catalog_indexing_inner pending={initial_pending} has_shape={has_shape_model}"),
    );
    if initial_pending == 0 {
        idx_state.running.store(false, Ordering::SeqCst);
        return;
    }

    let runtime_cfg = gpu_probe::effective_stage_b_config(data_dir, gpu);
    inference::ECO_MODE.store(runtime_cfg.eco_mode, Ordering::Relaxed);

    let storage = Arc::clone(storage);
    let clip_eng = Arc::clone(clip_eng);
    let idx_state = Arc::clone(idx_state);
    let initial_bs = runtime_cfg.batch_size;
    let sequential_load = runtime_cfg.sequential_load;
    let cpu_threads = runtime_cfg.cpu_threads;
    let models_dir_bg = models_dir.to_path_buf();
    let data_dir_bg = data_dir.to_path_buf();

    std::thread::spawn(move || {
        if sequential_load && has_shape_model {
            // Low-VRAM / Eco guardrail: run CLIP pass first, then load DINOv2 separately for Shape pass.
            run_stage_b_pipeline(&storage, &clip_eng, None, &idx_state, initial_bs, cpu_threads);
            if !idx_state.stop_requested.load(Ordering::Relaxed) {
                let seq_shape = shape_opt.or_else(|| {
                    ShapeEngine::load_with_options(&models_dir_bg, Some(&data_dir_bg), use_fp16_shape)
                        .ok()
                        .flatten()
                        .map(Arc::new)
                });
                if let Some(sh) = seq_shape {
                    run_stage_b_pipeline(&storage, &clip_eng, Some(&sh), &idx_state, initial_bs, cpu_threads);
                }
            }
        } else {
            run_stage_b_pipeline(&storage, &clip_eng, shape_opt.as_ref(), &idx_state, initial_bs, cpu_threads);
        }
        idx_state.running.store(false, Ordering::SeqCst);
    });
}

fn should_auto_start_download(data_dir: &Path) -> Option<Vec<i64>> {
    let j = gpu_probe::read_settings_json(data_dir)?;
    if j.get("auto_update").and_then(|v| v.as_bool()) == Some(false) {
        return None;
    }
    let ids: Vec<i64> = j
        .get("selected_group_ids")
        .and_then(|a| a.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_i64()).collect())
        .unwrap_or_default();
    if ids.is_empty() {
        None
    } else {
        Some(ids)
    }
}

fn should_auto_start_analyze(data_dir: &Path) -> bool {
    gpu_probe::read_settings_json(data_dir)
        .and_then(|j| j.get("auto_index").and_then(|v| v.as_bool()))
        .unwrap_or(true)
}

fn maybe_auto_start_download(
    app: tauri::AppHandle,
    data_dir: &Path,
    storage: &Arc<StorageEngine>,
    tg_pool: &Arc<TelegramPool>,
) {
    let Some(selected_ids) = should_auto_start_download(data_dir) else {
        telegram::append_trace_log(data_dir, "BOOT", "maybe_auto_start_download skipped: disabled or no selected_group_ids");
        return;
    };
    let has_session = (1..=5u8).any(|s| tg_pool.slot_path(s).exists());
    if !has_session {
        telegram::append_trace_log(data_dir, "BOOT", "maybe_auto_start_download skipped: no session files");
        return;
    }
    if tg_pool.sync_running.load(Ordering::Relaxed) || tg_pool.cancel_requested.load(Ordering::Relaxed) {
        telegram::append_trace_log(data_dir, "BOOT", "maybe_auto_start_download skipped: sync_running or cancel_requested");
        return;
    }
    telegram::append_trace_log(
        data_dir,
        "BOOT",
        &format!("maybe_auto_start_download scheduling ({} selected groups)", selected_ids.len()),
    );
    let data_bg = data_dir.to_path_buf();
    let storage_bg = Arc::clone(storage);
    let pool_bg = Arc::clone(tg_pool);
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        for attempt in 0..4u8 {
            if pool_bg.sync_running.load(Ordering::Relaxed)
                || pool_bg.cancel_requested.load(Ordering::Relaxed)
                || should_auto_start_download(&data_bg).is_none()
            {
                return;
            }
            let aj = pool_bg.auto_join_helpers.load(Ordering::Relaxed);
            match pool_bg
                .start_download_workers(
                    app.clone(),
                    selected_ids.clone(),
                    aj,
                    Arc::clone(&storage_bg),
                    None,
                    false,
                )
                .await
            {
                Ok(()) => {
                    telegram::append_trace_log(
                        &data_bg,
                        "BOOT",
                        &format!("auto-download workers launched ({} groups, attempt={})", selected_ids.len(), attempt + 1),
                    );
                    return;
                }
                Err(e) => {
                    telegram::append_trace_log(
                        &data_bg,
                        "BOOT",
                        &format!("auto-download launch attempt {} failed: {e}", attempt + 1),
                    );
                    if attempt < 3 {
                        tokio::time::sleep(std::time::Duration::from_secs(3)).await;
                    }
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn maybe_auto_start_analyze(
    data_dir: &Path,
    models_dir: &Path,
    storage: &Arc<StorageEngine>,
    clip: &Arc<OnceLock<std::result::Result<Arc<ClipEngine>, String>>>,
    shape: &Arc<OnceLock<ShapeLoadState>>,
    idx_state: &Arc<CatalogIndexState>,
    gpu: &gpu_probe::GpuProfile,
    use_fp16_shape: bool,
) {
    let enabled = should_auto_start_analyze(data_dir);
    if !enabled {
        telegram::append_trace_log(data_dir, "BOOT", "maybe_auto_start_analyze skipped: auto_index=false");
        return;
    }
    if idx_state.running.load(Ordering::Relaxed) {
        return;
    }
    let Some(Ok(clip_eng)) = clip.get() else {
        telegram::append_trace_log(data_dir, "BOOT", "maybe_auto_start_analyze deferred: waiting for ClipEngine");
        return;
    };
    if shape.get().is_none() {
        telegram::append_trace_log(data_dir, "BOOT", "maybe_auto_start_analyze deferred: waiting for ShapeEngine");
        return;
    }
    telegram::append_trace_log(data_dir, "BOOT", "maybe_auto_start_analyze launching Stage B");
    spawn_catalog_indexing_inner(
        data_dir,
        models_dir,
        storage,
        clip_eng,
        shape,
        idx_state,
        gpu,
        use_fp16_shape,
    );
}

struct StageBPreppedBatch {
    items: Vec<(storage::PendingIndexItem, u64)>,
    clip_flat: Vec<f32>,
    shape_flat: Vec<f32>,
    valid_cnt: usize,
    padded_bs: usize,
}

fn encode_clip_with_stepdown(
    clip: &ClipEngine,
    flat: &[f32],
    real_items: usize,
    tensor_items: usize,
    active_bs: &std::sync::atomic::AtomicUsize,
) -> Result<Vec<Vec<f32>>, String> {
    if let Ok(v) = clip.encode_prepped_flat(flat, real_items, tensor_items) {
        return Ok(v);
    }
    let mut sub_bs = (tensor_items / 2).max(1);
    loop {
        active_bs.store(sub_bs, Ordering::Relaxed);
        let mut out = Vec::with_capacity(real_items);
        let mut ok = true;
        let mut start = 0usize;
        while start < real_items {
            let rem = (real_items - start).min(sub_bs);
            let t_items = if (start + sub_bs) * inference::CLIP_ITEM_FLOATS <= flat.len() {
                sub_bs
            } else {
                rem
            };
            match clip.encode_prepped_flat(&flat[start * inference::CLIP_ITEM_FLOATS..], rem, t_items) {
                Ok(mut part) => out.append(&mut part),
                Err(e) => {
                    if sub_bs == 1 {
                        return Err(e.to_string());
                    }
                    ok = false;
                    break;
                }
            }
            start += rem;
        }
        if ok {
            return Ok(out);
        }
        sub_bs = (sub_bs / 2).max(1);
    }
}

fn encode_shape_with_stepdown(
    shape: &ShapeEngine,
    flat: &[f32],
    real_items: usize,
    tensor_items: usize,
    active_bs: &std::sync::atomic::AtomicUsize,
) -> Option<Vec<Vec<f32>>> {
    if let Ok(v) = shape.encode_prepped_flat(flat, real_items, tensor_items) {
        return Some(v);
    }
    let item_len = shape.item_floats();
    let mut sub_bs = (tensor_items / 2).max(1);
    loop {
        active_bs.store(sub_bs, Ordering::Relaxed);
        let mut out = Vec::with_capacity(real_items);
        let mut ok = true;
        let mut start = 0usize;
        while start < real_items {
            let rem = (real_items - start).min(sub_bs);
            let t_items = if (start + sub_bs) * item_len <= flat.len() {
                sub_bs
            } else {
                rem
            };
            match shape.encode_prepped_flat(&flat[start * item_len..], rem, t_items) {
                Ok(mut part) => out.append(&mut part),
                Err(_) => {
                    if sub_bs == 1 {
                        return None;
                    }
                    ok = false;
                    break;
                }
            }
            start += rem;
        }
        if ok {
            return Some(out);
        }
        sub_bs = (sub_bs / 2).max(1);
    }
}

/// 3-stage overlapped Stage B pipeline:
/// Stage 1 (Reader+CPU): sequential `thumbs.pak` read -> single JPEG decode -> parallel CLIP + Shape views into pooled buffers.
/// Stage 2 (GPU): zero-copy fixed-shape ONNX execution (with automatic VRAM batch step-down).
/// Stage 3 (Writer): dedicated off-loop SQLite + USearch commit and periodic checkpoint save.
fn run_stage_b_pipeline(
    storage: &Arc<StorageEngine>,
    clip_eng: &Arc<ClipEngine>,
    shape_opt: Option<&Arc<ShapeEngine>>,
    idx_state: &Arc<CatalogIndexState>,
    initial_bs: usize,
    cpu_threads: usize,
) {
    use rayon::prelude::*;
    use std::sync::atomic::AtomicUsize;

    let max_bs = initial_bs.clamp(1, 32);
    let active_bs = Arc::new(AtomicUsize::new(max_bs));
    let has_shape = shape_opt.is_some();
    let shape_floats = shape_opt.map(|s| s.item_floats()).unwrap_or(0);
    let prep_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cpu_threads.max(1))
        .build()
        .ok();

    let (prep_tx, prep_rx) = std::sync::mpsc::sync_channel::<StageBPreppedBatch>(2);
    let (write_tx, write_rx) = std::sync::mpsc::sync_channel::<Vec<storage::IndexedUpdate>>(2);
    let (recycle_tx, recycle_rx) = std::sync::mpsc::sync_channel::<StageBPreppedBatch>(3);

    std::thread::scope(|scope| {
        // Stage 1: Sequential pak read + single JPEG decode + parallel tensor prep
        let prep_storage = Arc::clone(storage);
        let prep_idx = Arc::clone(idx_state);
        let prep_bs = Arc::clone(&active_bs);
        let prep_shape = shape_opt.cloned();
        scope.spawn(move || {
            let mut after_uid = 0i64;
            loop {
                if prep_idx.stop_requested.load(Ordering::Relaxed) {
                    break;
                }
                let cur_bs = prep_bs.load(Ordering::Relaxed).clamp(1, max_bs);
                let batch = prep_storage.fetch_pending_index_batch_after(cur_bs, has_shape, after_uid);
                if batch.is_empty() {
                    break;
                }
                let max_uid = batch.iter().map(|b| b.uid).max().unwrap_or(after_uid);
                after_uid = max_uid;

                let decode_batch = || -> Vec<(storage::PendingIndexItem, Option<image::DynamicImage>, u64)> {
                    batch
                        .into_par_iter()
                        .map(|item| {
                            let im = image::load_from_memory(&item.jpeg_bytes).ok();
                            let dh = im
                                .as_ref()
                                .map(inference::compute_dhash_u64_from_image)
                                .unwrap_or(0);
                            (item, im, dh)
                        })
                        .collect()
                };
                let decoded = match prep_pool.as_ref() {
                    Some(pool) => pool.install(decode_batch),
                    None => decode_batch(),
                };

                let mut valid_items = Vec::with_capacity(decoded.len());
                let mut valid_imgs = Vec::with_capacity(decoded.len());
                for (item, im_opt, dh) in decoded {
                    if let Some(im) = im_opt {
                        valid_imgs.push(im);
                        valid_items.push((item, dh));
                    }
                }
                if valid_imgs.is_empty() {
                    continue;
                }

                let mut buf = recycle_rx.try_recv().unwrap_or_else(|_| StageBPreppedBatch {
                    items: Vec::with_capacity(max_bs),
                    clip_flat: vec![0.0f32; max_bs * inference::CLIP_ITEM_FLOATS],
                    shape_flat: if has_shape { vec![0.0f32; max_bs * shape_floats] } else { Vec::new() },
                    valid_cnt: 0,
                    padded_bs: cur_bs,
                });
                buf.items.clear();
                buf.items.append(&mut valid_items);
                let valid_cnt = buf.items.len();
                let padded_bs = if valid_cnt <= cur_bs { cur_bs } else { valid_cnt };
                buf.valid_cnt = valid_cnt;
                buf.padded_bs = padded_bs;

                let all_clip_done = buf.items.iter().all(|(it, _)| it.clip_indexed);
                let mut fill_views = || {
                    if !all_clip_done {
                        let need_clip = valid_cnt * inference::CLIP_ITEM_FLOATS;
                        buf.clip_flat[..need_clip]
                            .par_chunks_mut(inference::CLIP_ITEM_FLOATS)
                            .zip(valid_imgs.par_iter())
                            .for_each(|(dst, im)| {
                                inference::fill_3views_into(im, dst);
                            });
                        let pad_clip = padded_bs * inference::CLIP_ITEM_FLOATS;
                        if pad_clip > need_clip {
                            buf.clip_flat[need_clip..pad_clip].fill(0.0);
                        }
                    }

                    if let Some(ref sh) = prep_shape {
                        let need_shape = valid_cnt * shape_floats;
                        buf.shape_flat[..need_shape]
                            .par_chunks_mut(shape_floats)
                            .zip(valid_imgs.par_iter())
                            .for_each(|(dst, im)| {
                                sh.fill_2views_into(im, false, false, dst);
                            });
                        let pad_shape = padded_bs * shape_floats;
                        if pad_shape > need_shape {
                            buf.shape_flat[need_shape..pad_shape].fill(0.0);
                        }
                    }
                };
                match prep_pool.as_ref() {
                    Some(pool) => pool.install(fill_views),
                    None => fill_views(),
                }

                if prep_tx.send(buf).is_err() {
                    break;
                }
            }
            drop(prep_tx);
        });

        // Stage 3: Off-loop SQLite + USearch writer & periodic save
        let wr_storage = Arc::clone(storage);
        let wr_idx = Arc::clone(idx_state);
        let wr_data = storage.data_dir.clone();
        scope.spawn(move || {
            let mut since_save = 0usize;
            let mut first_logged = false;
            while let Ok(updates) = write_rx.recv() {
                match wr_storage.commit_indexed_batch(updates) {
                    Ok((committed, _collapsed)) => {
                        let c = committed as usize;
                        let total_done = wr_idx.done.fetch_add(c, Ordering::Relaxed) + c;
                        if !first_logged && c > 0 {
                            first_logged = true;
                            telegram::append_trace_log(
                                &wr_data,
                                "STAGE_B",
                                &format!("analyze_batch_started first_committed={c}"),
                            );
                        }
                        since_save += c;
                        if since_save >= 256 {
                            let t_save = std::time::Instant::now();
                            let save_res = wr_storage.save_index();
                            SAVE_PAUSE_MS_TOTAL.fetch_add(t_save.elapsed().as_millis() as u64, Ordering::Relaxed);
                            match save_res {
                                Ok(()) => {
                                    let (clip_tot, shape_tot) = wr_storage
                                        .stats()
                                        .map(|s| (s.vectors_count, s.shape_vectors_count))
                                        .unwrap_or((0, 0));
                                    telegram::append_trace_log(
                                        &wr_data,
                                        "STAGE_B",
                                        &format!(
                                            "analyze_batch_saved done={total_done}/{} clip_vecs={clip_tot} shape_vecs={shape_tot}",
                                            wr_idx.total.load(Ordering::Relaxed)
                                        ),
                                    );
                                }
                                Err(e) => {
                                    telegram::append_trace_log(&wr_data, "STAGE_B", &format!("save_index ERR: {e}"));
                                    if let Ok(mut err) = wr_idx.error.lock() {
                                        if err.is_empty() {
                                            *err = format!("Index save failed: {e}");
                                        }
                                    }
                                }
                            }
                            since_save = 0;
                        }
                    }
                    Err(e) => {
                        telegram::append_trace_log(&wr_data, "STAGE_B", &format!("commit_indexed_batch ERR: {e}"));
                        if let Ok(mut err) = wr_idx.error.lock() {
                            *err = e.to_string();
                        }
                        break;
                    }
                }
            }
            if since_save > 0 {
                if let Err(e) = wr_storage.save_index() {
                    telegram::append_trace_log(&wr_data, "STAGE_B", &format!("final save_index ERR: {e}"));
                    if let Ok(mut err) = wr_idx.error.lock() {
                        if err.is_empty() {
                            *err = format!("Index save failed: {e}");
                        }
                    }
                }
            }
        });

        // Stage 2: GPU Inference loop (overlapped with Stage 1 prep and Stage 3 disk writes)
        while let Ok(mut b) = prep_rx.recv() {
            if idx_state.stop_requested.load(Ordering::Relaxed) {
                break;
            }
            let valid_cnt = b.valid_cnt;
            let padded_bs = b.padded_bs;
            let all_clip_done = b.items.iter().all(|(it, _)| it.clip_indexed);

            let clip_vecs = if all_clip_done {
                vec![Vec::new(); valid_cnt]
            } else {
                inference::yield_for_interactive_search();
                match encode_clip_with_stepdown(clip_eng, &b.clip_flat, valid_cnt, padded_bs, &active_bs) {
                    Ok(v) => v,
                    Err(e) => {
                        if let Ok(mut err) = idx_state.error.lock() {
                            *err = e;
                        }
                        break;
                    }
                }
            };

            let shape_vecs = shape_opt.and_then(|sh| {
                inference::yield_for_interactive_search();
                encode_shape_with_stepdown(sh, &b.shape_flat, valid_cnt, padded_bs, &active_bs)
            });

            let mut updates = Vec::with_capacity(valid_cnt);
            for (i, (item, dh)) in b.items.drain(..).enumerate() {
                let cvec = clip_vecs.get(i).cloned().unwrap_or_default();
                let cat = if !item.category.is_empty() {
                    item.category
                } else if !cvec.is_empty() {
                    clip_eng.classify_vector(&cvec)
                } else {
                    String::new()
                };
                let svec = shape_vecs.as_ref().and_then(|sv| sv.get(i).cloned());
                updates.push(storage::IndexedUpdate {
                    uid: item.uid,
                    dhash_u64: dh,
                    category: cat,
                    clip_vec: cvec,
                    shape_vec: svec,
                });
            }

            let _ = recycle_tx.try_send(b);
            if write_tx.send(updates).is_err() {
                break;
            }
            if inference::ECO_MODE.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
        }
        drop(write_tx);
    });
    if idx_state.done.load(Ordering::Relaxed) >= 32 {
        if let Ok(caps) = storage.load_indexed_captions() {
            clip_eng.refresh_sibling_lexicon(&caps);
        }
    }
}

#[tauri::command]
async fn start_telegram_sync(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    chat_ids: Option<Vec<i64>>,
    auto_join_helpers: Option<bool>,
    max_posts: Option<usize>,
) -> Result<(), String> {
    let clip = require_clip(&state.clip)?;
    let aj = auto_join_helpers.unwrap_or_else(|| state.tg_pool.auto_join_helpers.load(Ordering::Relaxed));
    state
        .tg_pool
        .start_isolated_workers(
            app,
            chat_ids.unwrap_or_default(),
            aj,
            Arc::clone(&state.storage),
            clip,
            Some(Arc::clone(&state.shape)),
            max_posts.filter(|&n| n > 0),
        )
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn get_sync_progress(state: State<'_, AppState>) -> SyncProgress {
    let msg = state
        .tg_pool
        .status_msg
        .lock()
        .map(|s| s.clone())
        .unwrap_or_else(|_| "Idle".into());
    SyncProgress {
        running: state.tg_pool.sync_running.load(Ordering::Relaxed),
        phase: state.tg_pool.current_phase(),
        downloaded: state.tg_pool.downloaded.load(Ordering::Relaxed),
        indexed: state.tg_pool.indexed.load(Ordering::Relaxed),
        collapsed: state.tg_pool.collapsed.load(Ordering::Relaxed),
        message: msg,
        active_chat_ids: state.tg_pool.active_chat_ids(),
        accounts: state.tg_pool.list_accounts(),
    }
}

fn persist_rate_baselines(data_dir: &Path, dl_ips: Option<f64>, idx_ips: Option<f64>) {
    if dl_ips.is_none() && idx_ips.is_none() {
        return;
    }
    let p = data_dir.join("settings.json");
    let mut cur = fs::read_to_string(&p)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .unwrap_or_else(|| serde_json::json!({}));
    if let Some(obj) = cur.as_object_mut() {
        if let Some(v) = dl_ips.filter(|x| x.is_finite() && *x > 0.1) {
            obj.insert("last_download_rate_ips".to_string(), serde_json::json!((v * 100.0).round() / 100.0));
        }
        if let Some(v) = idx_ips.filter(|x| x.is_finite() && *x > 0.1) {
            obj.insert("last_index_rate_ips".to_string(), serde_json::json!((v * 100.0).round() / 100.0));
        }
    }
    let tmp = data_dir.join("settings.json.tmp");
    if let Ok(txt) = serde_json::to_string_pretty(&cur) {
        if fs::write(&tmp, txt).is_ok() {
            let _ = fs::rename(tmp, &p);
        }
    }
}

fn read_app_settings_json(data_dir: &Path) -> serde_json::Value {
    let p = data_dir.join("settings.json");
    let mut val = fs::read_to_string(p)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .unwrap_or_else(|| serde_json::json!({ "auto_update": true, "auto_index": true }));
    let hw_profile = gpu_probe::load_hardware_profile(data_dir);
    if let Some(obj) = val.as_object_mut() {
        obj.entry("auto_update".to_string())
            .or_insert_with(|| serde_json::json!(true));
        obj.entry("auto_index".to_string())
            .or_insert_with(|| serde_json::json!(true));
        obj.entry("photo_thumb_mode".to_string())
            .or_insert_with(|| serde_json::json!("x"));
        obj.entry("hardware_profile".to_string())
            .or_insert_with(|| serde_json::json!(hw_profile.as_str()));
    }
    val
}

#[tauri::command]
async fn get_app_settings(app: tauri::AppHandle) -> Result<serde_json::Value, String> {
    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        read_app_settings_json(&state.data_dir)
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn save_app_settings(
    app: tauri::AppHandle,
    patch: serde_json::Value,
) -> Result<serde_json::Value, String> {
    tokio::task::spawn_blocking(move || {
        let state = app.state::<AppState>();
        let keys: Vec<String> = patch
            .as_object()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        telegram::append_trace_log(&state.data_dir, "CMD", &format!("save_app_settings keys={keys:?}"));
        let p = state.data_dir.join("settings.json");
        let mut cur = fs::read_to_string(&p)
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .unwrap_or_else(|| serde_json::json!({}));
        if let (Some(c_obj), Some(p_obj)) = (cur.as_object_mut(), patch.as_object()) {
            for (k, v) in p_obj {
                c_obj.insert(k.clone(), v.clone());
            }
        }
        let tmp = state.data_dir.join("settings.json.tmp");
        fs::write(&tmp, serde_json::to_string_pretty(&cur).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        fs::rename(tmp, &p).map_err(|e| e.to_string())?;
        if patch.get("hardware_profile").is_some() || patch.get("eco_mode").is_some() {
            let runtime_cfg = gpu_probe::effective_stage_b_config(&state.data_dir, &state.gpu);
            inference::ECO_MODE.store(runtime_cfg.eco_mode, Ordering::Relaxed);
        }
        if patch.get("auto_index").and_then(|v| v.as_bool()) == Some(true) {
            maybe_auto_start_analyze(
                &state.data_dir,
                &state.models_dir,
                &state.storage,
                &state.clip,
                &state.shape,
                &state.catalog_index,
                &state.gpu,
                state.use_fp16_shape,
            );
        }
        if patch.get("default_save_dir").is_some() {
            if let Ok(mut g) = state.lib_cache.write() {
                *g = None;
            }
            refresh_allowed_roots(&state.data_dir, &state.allowed_roots);
        }
        if patch.get("selected_group_ids").is_some() {
            if let Ok(mut rc) = state.catalog_index.rem_cache.lock() {
                rc.fetched_at_s = 0.0;
            }
        }
        Ok(cur)
    })
    .await
    .map_err(|e| e.to_string())?
}

fn is_forbidden_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_multicast()
                || v4.is_broadcast()
                || v4.is_documentation()
                || (o[0] == 100 && (o[1] & 0b1100_0000) == 64)
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_forbidden_ip(std::net::IpAddr::V4(v4));
            }
            let seg0 = v6.segments()[0];
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (seg0 & 0xffc0) == 0xfe80
                || (seg0 & 0xfe00) == 0xfc00
        }
    }
}

fn validate_public_http_url(raw: &str) -> anyhow::Result<()> {
    let (scheme, rest) = raw
        .trim()
        .split_once("://")
        .ok_or_else(|| anyhow::anyhow!("Invalid URL"))?;
    let is_https = if scheme.eq_ignore_ascii_case("https") {
        true
    } else if scheme.eq_ignore_ascii_case("http") {
        false
    } else {
        anyhow::bail!("Invalid URL scheme");
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or("");
    let (host, port) = if host_port.starts_with('[') {
        let end = host_port
            .find(']')
            .ok_or_else(|| anyhow::anyhow!("Invalid IPv6 host"))?;
        let h = &host_port[1..end];
        let p = host_port[end + 1..]
            .strip_prefix(':')
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(if is_https { 443 } else { 80 });
        (h, p)
    } else if let Some((h, p_str)) = host_port.rsplit_once(':') {
        let p = p_str
            .parse::<u16>()
            .map_err(|_| anyhow::anyhow!("Invalid port"))?;
        (h, p)
    } else {
        (host_port, if is_https { 443 } else { 80 })
    };
    if host.is_empty() || host.eq_ignore_ascii_case("localhost") {
        anyhow::bail!("Blocked local/private host");
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        if is_forbidden_ip(ip) {
            anyhow::bail!("Blocked private/loopback IP");
        }
        return Ok(());
    }
    use std::net::ToSocketAddrs;
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| anyhow::anyhow!("DNS resolution failed: {e}"))?
        .collect();
    if addrs.is_empty() || addrs.iter().any(|a| is_forbidden_ip(a.ip())) {
        anyhow::bail!("Blocked private/loopback host");
    }
    Ok(())
}

#[tauri::command]
async fn fetch_image_url(url: String) -> Result<Vec<u8>, String> {
    validate_public_http_url(&url).map_err(|e| e.to_string())?;
    tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<u8>> {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_secs(15)))
            .max_redirects(0)
            .http_status_as_error(false)
            .build()
            .new_agent();
        let mut current = url;
        for _ in 0..=3 {
            validate_public_http_url(&current)?;
            let mut resp = agent
                .get(&current)
                .header("User-Agent", "Mozilla/5.0")
                .call()?;
            let status = resp.status().as_u16();
            if (300..400).contains(&status) {
                let loc = resp
                    .headers()
                    .get("location")
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| anyhow::anyhow!("Redirect missing Location"))?;
                current = loc.to_string();
                continue;
            }
            if status >= 400 {
                anyhow::bail!("HTTP {status}");
            }
            let bytes = resp
                .body_mut()
                .with_config()
                .limit(25 * 1024 * 1024)
                .read_to_vec()?;
            return Ok(bytes);
        }
        anyhow::bail!("Too many redirects")
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn pick_folder() -> Result<Option<String>, String> {
    let picked = rfd::AsyncFileDialog::new().pick_folder().await;
    Ok(picked.map(|h| h.path().to_string_lossy().to_string()))
}

#[derive(Serialize)]
pub struct LocalLibraryStatus {
    pub default_save_dir: String,
    pub total_files: usize,
    pub total_count: usize,
    pub matched_models: usize,
}

#[derive(Clone, Serialize)]
pub struct LocalLibraryItem {
    pub title: String,
    pub name: String,
    pub display_name: String,
    pub archive_path: String,
    pub rel_path: String,
    pub folder: String,
    pub display_folder: String,
    pub image_path: String,
    pub thumb_url: String,
    pub category: String,
    pub ext: String,
    pub size_mb: f64,
    pub date: String,
    #[serde(default)]
    pub uid: Option<i64>,
    #[serde(default)]
    pub caption: String,
}

#[derive(Serialize)]
pub struct LocalLibraryResp {
    pub status: LocalLibraryStatus,
    pub items: Vec<LocalLibraryItem>,
    pub total_count: usize,
    pub offset: usize,
    pub limit: usize,
}

fn percent_encode_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(*b as char),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn percent_decode_path(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

/// Single-pass uncapped recursive scan (no nested per-archive `read_dir` calls).
fn scan_dir_models_uncapped(root: &Path, dir: &Path, out: &mut Vec<LocalLibraryItem>, depth: usize) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut subdirs: Vec<PathBuf> = Vec::new();
    let mut archives: Vec<(PathBuf, f64)> = Vec::new();
    let mut imgs_by_stem: HashMap<String, PathBuf> = HashMap::new();
    let mut first_img: Option<PathBuf> = None;

    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !matches!(name, "$RECYCLE.BIN" | "System Volume Information" | ".git" | "__pycache__" | "_Duplicates_Trash") {
                subdirs.push(p);
            }
            continue;
        }
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "webp") {
            let stem_low = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if first_img.is_none() {
                first_img = Some(p.clone());
            }
            imgs_by_stem.entry(stem_low).or_insert(p);
        } else if matches!(ext.as_str(), "rar" | "zip" | "7z" | "max" | "fbx" | "obj" | "blend" | "c4d") {
            let size_mb = entry.metadata().map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
            archives.push((p, size_mb));
        }
    }

    for (p, size_mb) in archives {
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("Model").to_string();
        let file_name = p.file_name().and_then(|s| s.to_str()).unwrap_or(&stem).to_string();
        let rel_path = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().to_string();
        let folder_rel = p
            .parent()
            .and_then(|d| d.strip_prefix(root).ok())
            .map(|d| d.to_string_lossy().replace('\\', "/"))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| ".".to_string());
        let display_folder = if folder_rel == "." {
            "Library Root".to_string()
        } else {
            folder_rel.replace('/', " / ")
        };
        let category = p
            .parent()
            .and_then(|d| d.strip_prefix(root).ok())
            .map(|d| d.to_string_lossy().replace('\\', "::"))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Local".to_string());
        let preview = imgs_by_stem.get(&stem.to_ascii_lowercase()).or(first_img.as_ref());
        let image_path = preview.map(|img| img.to_string_lossy().to_string()).unwrap_or_default();
        let thumb_url = if !image_path.is_empty() {
            format!("http://libthumb.localhost/?path={}", percent_encode_path(&image_path))
        } else {
            String::new()
        };
        out.push(LocalLibraryItem {
            title: stem.clone(),
            name: file_name,
            display_name: stem,
            archive_path: p.to_string_lossy().to_string(),
            rel_path,
            folder: folder_rel,
            display_folder,
            image_path,
            thumb_url,
            category,
            ext: ext.to_ascii_uppercase(),
            size_mb: (size_mb * 100.0).round() / 100.0,
            date: String::new(),
            uid: None,
            caption: String::new(),
        });
    }

    for sub in subdirs {
        scan_dir_models_uncapped(root, &sub, out, depth + 1);
    }
}

fn scan_dir_models(dir: &Path, out: &mut Vec<LocalLibraryItem>, depth: usize) {
    scan_dir_models_uncapped(dir, dir, out, depth);
}

fn resolve_target_save_dir(state: &AppState, dir_opt: Option<&str>) -> String {
    if let Some(d) = dir_opt.map(str::trim).filter(|s| !s.is_empty()) {
        return d.to_string();
    }
    let p = state.data_dir.join("settings.json");
    fs::read_to_string(p)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("default_save_dir").and_then(|s| s.as_str()).map(|s| s.trim().to_string()))
        .unwrap_or_default()
}

fn enrich_library_items_readonly(items: &mut [LocalLibraryItem], storage: &StorageEngine) {
    let lookup = storage.read_catalog_id_lookup();
    if lookup.is_empty() {
        return;
    }
    for it in items.iter_mut() {
        let low = it.title.to_ascii_lowercase();
        let norm_key = low.replace('_', ".");
        let hit = lookup.get(&low).or_else(|| lookup.get(&norm_key)).or_else(|| {
            let parts: Vec<&str> = low.split(['.', '_']).collect();
            if parts.len() >= 2 {
                // Match leading `digits.hex` 3dsky token if present
                let cand = format!("{}.{}", parts[0], parts[1]);
                lookup.get(&cand).cloned()
            } else {
                None
            }
            .as_ref()
            .and(None)
        });
        let matched = hit.cloned().or_else(|| {
            let parts: Vec<&str> = low.split(['.', '_']).collect();
            if parts.len() >= 2 {
                let cand = format!("{}.{}", parts[0], parts[1]);
                lookup.get(&cand).cloned()
            } else {
                None
            }
        });
        if let Some((uid, cap, cat)) = matched {
            it.uid = Some(uid);
            it.caption = cap;
            if (it.category == "Local" || it.category.is_empty()) && !cat.is_empty() {
                it.category = cat;
            }
        }
    }
}

fn load_or_scan_library_cache(
    lib_cache: &RwLock<Option<LocalLibraryCache>>,
    target: &str,
    force: bool,
) -> Vec<LocalLibraryItem> {
    if target.is_empty() || !Path::new(target).is_dir() {
        return Vec::new();
    }
    let dir_key = fs::canonicalize(target)
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| target.to_string());
    if !force {
        if let Ok(guard) = lib_cache.read() {
            if let Some(ref c) = *guard {
                if c.dir_key == dir_key {
                    return c.items.clone();
                }
            }
        }
    }
    let mut items = Vec::new();
    scan_dir_models(Path::new(target), &mut items, 0);
    items.sort_by(|a, b| a.display_name.to_lowercase().cmp(&b.display_name.to_lowercase()));
    let mut by_filename = HashMap::with_capacity(items.len());
    for it in &items {
        by_filename.entry(it.name.to_ascii_lowercase()).or_insert_with(|| it.archive_path.clone());
    }
    if let Ok(mut guard) = lib_cache.write() {
        *guard = Some(LocalLibraryCache {
            dir_key,
            items: items.clone(),
            by_filename,
        });
    }
    items
}

fn library_item_searchable_text(it: &LocalLibraryItem) -> String {
    let clean_name = it.display_name.replace(['_', '-', '.'], " ");
    let clean_folder = it.folder.replace(['_', '-', '/'], " ");
    let clean_cat = it.category.replace("::", " ");
    if it.caption.is_empty() {
        format!("{clean_name} {clean_folder} {clean_cat} {}", it.ext)
    } else {
        format!("{clean_name} {clean_folder} {clean_cat} {} {}", it.caption, it.ext)
    }
}

fn search_library_unified(
    items: &[LocalLibraryItem],
    query: &str,
    category: &str,
    ext_filter: &str,
    matched_only: bool,
    storage_opt: Option<&StorageEngine>,
    clip_opt: Option<&ClipEngine>,
) -> Vec<LocalLibraryItem> {
    let cat_low = category.trim().to_lowercase();
    let ext_low = ext_filter.trim().to_lowercase();
    let parsed = parse_search_query(query);

    let prefiltered: Vec<&LocalLibraryItem> = items
        .iter()
        .filter(|it| {
            if matched_only && it.image_path.is_empty() {
                return false;
            }
            if !ext_low.is_empty() && !it.ext.to_lowercase().eq(&ext_low) {
                return false;
            }
            if !cat_low.is_empty() {
                let it_cat = it.category.to_lowercase();
                if it_cat != cat_low && !it_cat.starts_with(&(cat_low.clone() + "::")) && !it_cat.contains(&cat_low) {
                    return false;
                }
            }
            true
        })
        .collect();

    if parsed.pos_terms.is_empty() && parsed.neg_terms.is_empty() {
        return prefiltered.into_iter().cloned().collect();
    }

    // Build shared visual ContrastivePlan + CLIP query vector when CLIP is warm
    let sample_caps: Vec<String> = prefiltered
        .iter()
        .take(60)
        .map(|it| library_item_searchable_text(it))
        .collect();
    let sample_refs: Vec<&str> = sample_caps.iter().map(|s| s.as_str()).collect();
    let plan_opt = clip_opt.and_then(|c| c.prepare_contrastive_plan(query, &sample_refs).ok().flatten());
    let text_plan_opt = if plan_opt.is_none() {
        clip_opt.and_then(|c| c.try_contrastive_plan_text(query, &sample_refs))
    } else {
        None
    };
    let q_vec_opt = if !parsed.pos_clean.is_empty() {
        clip_opt.and_then(|c| encode_query_with_explicit_negs(c, query).ok().flatten())
    } else {
        None
    };

    let mut scored: Vec<(f32, &LocalLibraryItem)> = Vec::new();
    for it in prefiltered {
        let hay_raw = library_item_searchable_text(it);
        let hay = fold_diacritics_ascii(&hay_raw);

        // Enforce explicit -term exclusions on UTF-8 phrase boundaries
        if parsed.neg_terms.iter().any(|nt| contains_phrase_boundary(&hay, nt)) {
            continue;
        }
        if !parsed.phrases.is_empty()
            && !parsed.phrases.iter().all(|ph| {
                contains_phrase_boundary(&hay, ph)
                    || parsed.aliases.iter().any(|al| contains_phrase_boundary(&hay, al))
            })
        {
            continue;
        }

        let mut lex_score = 0.0f32;
        if !parsed.aliases.is_empty()
            && parsed.aliases.iter().any(|al| {
                let glued = al.replace(' ', "");
                contains_phrase_boundary(&hay, al) || (glued.len() >= 5 && contains_phrase_boundary(&hay, &glued))
            })
        {
            lex_score += 2.5;
        }
        let token_hits = parsed
            .pos_terms
            .iter()
            .filter(|tok| contains_phrase_boundary(&hay, tok) || (tok.len() >= 5 && hay.contains(tok.as_str())))
            .count();
        if parsed.pos_terms.len() <= 1 || token_hits == parsed.pos_terms.len() {
            lex_score += (token_hits as f32) * 1.25;
        } else if token_hits > 0 && lex_score > 0.0 {
            lex_score += (token_hits as f32) * 0.4;
        }

        // Semantic CLIP + Contrastive visual scoring for catalog-matched local items (zero extra GPU cost!)
        let mut sem_score = 0.0f32;
        let mut vis_contrast = 0.0f32;
        if let (Some(uid), Some(st)) = (it.uid, storage_opt) {
            if let Some(vec) = st.get_vector_by_uid(uid) {
                if let Some(ref qv) = q_vec_opt {
                    let dot: f32 = qv.iter().zip(vec.iter()).map(|(a, b)| a * b).sum();
                    if dot > 0.23 {
                        sem_score = dot;
                    }
                }
                if let Some(ref plan) = plan_opt {
                    vis_contrast = plan.score_visual(&vec);
                }
            }
        }

        if lex_score <= 0.0 && sem_score <= 0.0 {
            continue;
        }

        // Caption/sibling contrast adjustment (empty-caption/no-title safe)
        let cap_adj = if let Some(ref plan) = plan_opt {
            plan.caption_adjustment(&hay_raw) * 15.0
        } else if let Some((_, ref pos_aliases, ref neg_phrases)) = text_plan_opt {
            let has_pos = pos_aliases.iter().any(|al| contains_phrase_boundary(&hay, al));
            if has_pos {
                0.25
            } else if neg_phrases.iter().any(|np| contains_phrase_boundary(&hay, np)) {
                -1.2
            } else {
                0.0
            }
        } else {
            0.0
        };

        let folder_low = fold_diacritics_ascii(&it.folder.replace(['_', '-', '/'], " "));
        let folder_boost = if !parsed.aliases.is_empty()
            && parsed.aliases.iter().any(|al| contains_phrase_boundary(&folder_low, al))
        {
            0.6
        } else {
            0.0
        };

        let total = lex_score + folder_boost + (sem_score * 3.0) + (vis_contrast * 1.5) + cap_adj;
        scored.push((total, it));
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.display_name.to_lowercase().cmp(&b.1.display_name.to_lowercase()))
    });
    scored.into_iter().map(|(_, it)| it.clone()).collect()
}

#[cfg(test)]
fn filter_library_items(
    items: &[LocalLibraryItem],
    query: &str,
    category: &str,
    ext_filter: &str,
    matched_only: bool,
) -> Vec<LocalLibraryItem> {
    search_library_unified(items, query, category, ext_filter, matched_only, None, None)
}

fn paginate_items(items: Vec<LocalLibraryItem>, offset: usize, limit: Option<usize>) -> (Vec<LocalLibraryItem>, usize, usize) {
    let total = items.len();
    let start = offset.min(total);
    let page = match limit {
        Some(lim) if lim > 0 => items.into_iter().skip(start).take(lim).collect(),
        _ => items.into_iter().skip(start).collect(),
    };
    let eff_limit = limit.unwrap_or(total);
    (page, start, eff_limit)
}

#[tauri::command]
async fn scan_local_library(
    state: State<'_, AppState>,
    dir: Option<String>,
    force: Option<bool>,
    offset: Option<usize>,
    limit: Option<usize>,
) -> Result<LocalLibraryResp, String> {
    let target = resolve_target_save_dir(&state, dir.as_deref());
    let cache_arc = Arc::clone(&state.lib_cache);
    let storage_arc = Arc::clone(&state.storage);
    let clip_opt = state.clip.get().and_then(|r| r.as_ref().ok()).map(Arc::clone);
    let force_scan = force.unwrap_or(false);
    let off = offset.unwrap_or(0);
    tokio::task::spawn_blocking(move || {
        let mut all_items = load_or_scan_library_cache(&cache_arc, &target, force_scan);
        if all_items.first().is_some_and(|i| i.uid.is_none() && i.caption.is_empty()) {
            enrich_library_items_readonly(&mut all_items, &storage_arc);
            if let Ok(mut guard) = cache_arc.write() {
                if let Some(ref mut c) = *guard {
                    c.items = all_items.clone();
                }
            }
            if let Some(clip) = clip_opt.as_deref() {
                if let Ok(mut caps) = storage_arc.load_indexed_captions() {
                    caps.extend(all_items.iter().map(library_item_searchable_text));
                    clip.refresh_sibling_lexicon(&caps);
                }
            }
        }
        let total = all_items.len();
        let matched = all_items.iter().filter(|it| !it.image_path.is_empty() || it.uid.is_some()).count();
        let (items, start, eff_lim) = paginate_items(all_items, off, limit);
        LocalLibraryResp {
            status: LocalLibraryStatus {
                default_save_dir: target,
                total_files: total,
                total_count: total,
                matched_models: matched.max(total),
            },
            items,
            total_count: total,
            offset: start,
            limit: eff_lim,
        }
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn search_local_library(
    state: State<'_, AppState>,
    query: String,
    category: Option<String>,
    ext: Option<String>,
    matched_only: Option<bool>,
    offset: Option<usize>,
    limit: Option<usize>,
) -> Result<LocalLibraryResp, String> {
    let target = resolve_target_save_dir(&state, None);
    let cache_arc = Arc::clone(&state.lib_cache);
    let storage_arc = Arc::clone(&state.storage);
    let clip_opt = state.clip.get().and_then(|r| r.as_ref().ok()).map(Arc::clone);
    let cat = category.unwrap_or_default();
    let ext_f = ext.unwrap_or_default();
    let m_only = matched_only.unwrap_or(false);
    let off = offset.unwrap_or(0);
    tokio::task::spawn_blocking(move || {
        let mut all_items = load_or_scan_library_cache(&cache_arc, &target, false);
        if all_items.first().is_some_and(|i| i.uid.is_none() && i.caption.is_empty()) {
            enrich_library_items_readonly(&mut all_items, &storage_arc);
            if let Ok(mut guard) = cache_arc.write() {
                if let Some(ref mut c) = *guard {
                    c.items = all_items.clone();
                }
            }
        }
        let filtered = search_library_unified(
            &all_items,
            &query,
            &cat,
            &ext_f,
            m_only,
            Some(storage_arc.as_ref()),
            clip_opt.as_deref(),
        );
        let total = filtered.len();
        let (items, start, eff_lim) = paginate_items(filtered, off, limit);
        LocalLibraryResp {
            status: LocalLibraryStatus {
                default_save_dir: target,
                total_files: total,
                total_count: total,
                matched_models: all_items.len(),
            },
            items,
            total_count: total,
            offset: start,
            limit: eff_lim,
        }
    })
    .await
    .map_err(|e| e.to_string())
}

fn sanitize_folder_segment(seg: &str) -> String {
    let cleaned: String = seg
        .trim()
        .chars()
        .map(|c| if "<>:\"/\\|?*".contains(c) { '_' } else { c })
        .collect();
    let trimmed = cleaned.trim_end_matches(|c| c == '.' || c == ' ');
    if trimmed.is_empty() {
        "Uncategorized".to_string()
    } else {
        trimmed.to_string()
    }
}

fn resolve_category_save_dir(base_dir: &std::path::Path, category: &str) -> (PathBuf, String) {
    let cat = category.trim();
    if cat.is_empty() || cat.eq_ignore_ascii_case("auto") || cat.eq_ignore_ascii_case("all") {
        let p = base_dir.join("Uncategorized");
        return (p, "Uncategorized".to_string());
    }
    if let Some((master, sub)) = cat.split_once("::") {
        let m = sanitize_folder_segment(master);
        let s = sanitize_folder_segment(sub);
        return (base_dir.join(&m).join(&s), format!("{m} / {s}"));
    }
    let m = sanitize_folder_segment(cat);
    (base_dir.join(&m), m)
}

#[derive(Serialize)]
pub struct ArchiveListResp {
    pub archives: Vec<ArchiveInfo>,
}

#[tauri::command]
async fn get_album_siblings(
    state: State<'_, AppState>,
    uid: i64,
) -> Result<Vec<storage::AlbumSibling>, String> {
    let storage = Arc::clone(&state.storage);
    tokio::task::spawn_blocking(move || storage.get_album_siblings(uid))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn backfill_grouped_ids(
    state: State<'_, AppState>,
    chat_ids: Option<Vec<i64>>,
    limit: Option<usize>,
) -> Result<serde_json::Value, String> {
    state
        .tg_pool
        .backfill_grouped_ids(&state.storage, chat_ids, limit.unwrap_or(200))
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn get_adjacent_archives(
    state: State<'_, AppState>,
    chat_id: i64,
    msg_id: i32,
) -> Result<ArchiveListResp, String> {
    let archives = state
        .tg_pool
        .get_adjacent_archives(chat_id, msg_id)
        .await
        .map_err(|e| e.to_string())?;
    Ok(ArchiveListResp { archives })
}

#[tauri::command]
fn get_download_progress(
    state: State<'_, AppState>,
    chat_id: i64,
    msg_id: i64,
) -> DownloadProgress {
    state.tg_pool.get_download_progress(chat_id, msg_id)
}

#[tauri::command]
fn cancel_archive_download(
    state: State<'_, AppState>,
    chat_id: i64,
    msg_id: i64,
) -> serde_json::Value {
    let cancelled = state.tg_pool.cancel_download(chat_id, msg_id);
    serde_json::json!({ "ok": true, "cancelled": cancelled })
}

#[tauri::command]
async fn download_telegram_archive(
    state: State<'_, AppState>,
    uid: Option<i64>,
    chat_id: i64,
    msg_id: i32,
    target_dir: Option<String>,
    category: Option<String>,
) -> Result<DownloadArchiveResp, String> {
    let raw_target = target_dir.unwrap_or_default().trim().to_string();
    let default_dir = read_app_settings_json(&state.data_dir)
        .get("default_save_dir")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if raw_target.is_empty() && default_dir.is_empty() {
        return Err("No save folder configured. Set a Default Save Location in Settings first.".into());
    }
    let (dest_path, category_rel) = if !raw_target.is_empty() {
        (PathBuf::from(&raw_target), String::new())
    } else {
        resolve_category_save_dir(
            std::path::Path::new(&default_dir),
            category.as_deref().unwrap_or(""),
        )
    };
    let preview_bytes = uid.and_then(|u| state.storage.get_thumb_bytes(u));
    let dl_res = state
        .tg_pool
        .download_archive(
            chat_id,
            msg_id,
            &dest_path,
            &category_rel,
            preview_bytes.as_deref(),
        )
        .await
        .map_err(|e| e.to_string())?;
    if let Ok(mut g) = state.lib_cache.write() {
        *g = None;
    }
    Ok(dl_res)
}

#[tauri::command]
fn check_local_archive(state: State<'_, AppState>, name: Option<String>) -> serde_json::Value {
    let needle = name.unwrap_or_default().trim().to_ascii_lowercase();
    let default_dir = resolve_target_save_dir(&state, None);
    if needle.is_empty() || default_dir.is_empty() || !Path::new(&default_dir).is_dir() {
        return serde_json::json!({ "downloaded": false, "local_path": "" });
    }
    let _ = load_or_scan_library_cache(&state.lib_cache, &default_dir, false);
    if let Ok(guard) = state.lib_cache.read() {
        if let Some(ref c) = *guard {
            if let Some(path) = c.by_filename.get(&needle) {
                return serde_json::json!({ "downloaded": true, "local_path": path });
            }
        }
    }
    serde_json::json!({ "downloaded": false, "local_path": "" })
}

#[tauri::command(rename_all = "snake_case")]
fn log_ui_trace(state: State<'_, AppState>, level: String, message: String) {
    telegram::append_trace_log(&state.data_dir, &format!("UI:{level}"), &message);
}

fn build_theme_icon(light: bool) -> tauri::image::Image<'static> {
    let size = 32u32;
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let (bg, border, fg) = if light {
        ([0xE6u8, 0xE9, 0xED, 0xFF], [0xB8u8, 0xC0, 0xCC, 0xFF], [0x1Au8, 0x1D, 0x21, 0xFF])
    } else {
        ([0x14u8, 0x14, 0x14, 0xFF], [0x40u8, 0x40, 0x40, 0xFF], [0xFFu8, 0xFF, 0xFF, 0xFF])
    };
    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            let on_edge = x < 2 || y < 2 || x >= size - 2 || y >= size - 2;
            let in_corner_mark = ((x == 6 || x == 7) && ((6..=11).contains(&y) || (20..=25).contains(&y)))
                || ((x == 24 || x == 25) && ((6..=11).contains(&y) || (20..=25).contains(&y)))
                || ((y == 6 || y == 7) && ((6..=11).contains(&x) || (20..=25).contains(&x)))
                || ((y == 24 || y == 25) && ((6..=11).contains(&x) || (20..=25).contains(&x)));
            let in_center_cube = (11..=20).contains(&x) && (11..=20).contains(&y)
                && (x <= 12 || x >= 19 || y <= 12 || y >= 19 || x == y || x + y == 31);
            let px = if in_corner_mark || in_center_cube {
                fg
            } else if on_edge {
                border
            } else {
                bg
            };
            rgba[idx..idx + 4].copy_from_slice(&px);
        }
    }
    tauri::image::Image::new_owned(rgba, size, size)
}

#[tauri::command]
fn set_window_theme(theme: String, window: tauri::WebviewWindow) {
    let is_light = theme.eq_ignore_ascii_case("light");
    if is_light {
        let _ = window.set_theme(Some(tauri::Theme::Light));
        let _ = window.set_background_color(Some(tauri::window::Color(0xEC, 0xEF, 0xF2, 0xFF)));
        let _ = window.set_icon(build_theme_icon(true));
    } else {
        let _ = window.set_theme(Some(tauri::Theme::Dark));
        let _ = window.set_background_color(Some(tauri::window::Color(0x12, 0x12, 0x12, 0xFF)));
        let _ = window.set_icon(build_theme_icon(false));
    }
}

#[tauri::command]
fn show_main_window(window: tauri::WebviewWindow, state: State<'_, AppState>) {
    let _ = window.maximize();
    let _ = window.show();
    let _ = window.set_focus();
    telegram::append_trace_log(
        &state.data_dir,
        "BOOT",
        &format!("show_main_window_ms={}", state.boot_instant.elapsed().as_millis()),
    );
    open_models_gate(&state.models_gate);
}

fn validate_explorer_path(allowed_roots: &[PathBuf], raw_path: &str) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err("Empty path".into());
    }
    let canon = fs::canonicalize(trimmed).map_err(|e| format!("Path not found: {e}"))?;
    if !canon.is_file() && !canon.is_dir() {
        return Err("Path is not a file or directory".into());
    }
    if !allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return Err("Path is outside allowed roots".into());
    }
    Ok(canon)
}

#[tauri::command]
fn open_in_explorer(state: State<'_, AppState>, path: String) -> Result<(), String> {
    if path.trim().is_empty() {
        return Ok(());
    }
    let roots = state
        .allowed_roots
        .read()
        .map_err(|_| "Allowed roots lock poisoned".to_string())?;
    let canon = validate_explorer_path(&roots, &path)?;
    #[cfg(target_os = "windows")]
    {
        let raw_str = canon.to_string_lossy();
        let display_path = raw_str.strip_prefix(r"\\?\").unwrap_or(&raw_str).replace('/', "\\");
        std::process::Command::new("explorer")
            .arg(format!("/select,{display_path}"))
            .spawn()
            .map_err(|e| format!("Failed to open Explorer: {e}"))?;
    }
    Ok(())
}

fn is_dir_writable(dir: &Path) -> bool {
    if fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(".write_probe_{}", std::process::id()));
    match fs::OpenOptions::new().create(true).write(true).truncate(true).open(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn fallback_local_appdata_dir() -> PathBuf {
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(local).join("AssetLens").join("data");
    }
    if let Some(home) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join("AppData").join("Local").join("AssetLens").join("data");
    }
    std::env::temp_dir().join("AssetLens").join("data")
}

fn resolve_app_dirs() -> (PathBuf, PathBuf) {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    if exe_dir.join("models").is_dir() {
        let portable_data = exe_dir.join("data");
        if is_dir_writable(&portable_data) {
            return (portable_data, exe_dir.join("models"));
        }
        let fallback = fallback_local_appdata_dir();
        return (fallback, exe_dir.join("models"));
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for base in exe_dir.ancestors().chain(cwd.ancestors()) {
        if base.join("models").is_dir() {
            let cand_data = base.join("data");
            if is_dir_writable(&cand_data) {
                return (cand_data, base.join("models"));
            }
            return (fallback_local_appdata_dir(), base.join("models"));
        }
    }
    let cand_data = cwd.join("data");
    if is_dir_writable(&cand_data) {
        (cand_data, cwd.join("models"))
    } else {
        (fallback_local_appdata_dir(), cwd.join("models"))
    }
}

fn compute_allowed_roots(data_dir: &Path) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(canon_data) = fs::canonicalize(data_dir) {
        roots.push(canon_data);
    }
    if let Ok(txt) = fs::read_to_string(data_dir.join("settings.json")) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) {
            if let Some(dir) = val.get("default_save_dir").and_then(|v| v.as_str()) {
                let d = dir.trim();
                if !d.is_empty() {
                    if let Ok(canon_lib) = fs::canonicalize(d) {
                        roots.push(canon_lib);
                    }
                }
            }
        }
    }
    roots
}

fn refresh_allowed_roots(data_dir: &Path, target: &RwLock<Vec<PathBuf>>) {
    let new_roots = compute_allowed_roots(data_dir);
    if let Ok(mut guard) = target.write() {
        *guard = new_roots;
    }
}

const TAURI_ORIGIN: &str = "http://tauri.localhost";

fn serve_libthumb_response(
    allowed_roots: &[PathBuf],
    path_str: &str,
    if_none_match: Option<&str>,
) -> Response<Vec<u8>> {
    let low = path_str.to_ascii_lowercase();
    let allowed_ext = low.ends_with(".jpg")
        || low.ends_with(".jpeg")
        || low.ends_with(".png")
        || low.ends_with(".webp");
    if !allowed_ext || path_str.is_empty() {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Vec::new())
            .unwrap();
    }
    let Ok(canon_file) = fs::canonicalize(path_str) else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Vec::new())
            .unwrap();
    };
    if !allowed_roots.iter().any(|root| canon_file.starts_with(root)) {
        return Response::builder()
            .status(StatusCode::FORBIDDEN)
            .body(Vec::new())
            .unwrap();
    }
    if !canon_file.is_file() {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Vec::new())
            .unwrap();
    }
    let meta = match fs::metadata(&canon_file) {
        Ok(m) => m,
        Err(_) => {
            return Response::builder()
                .status(StatusCode::NOT_FOUND)
                .body(Vec::new())
                .unwrap();
        }
    };
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let etag = format!("\"{}-{mtime_ns}\"", meta.len());
    if let Some(inm) = if_none_match {
        if inm.trim() == etag {
            return Response::builder()
                .status(StatusCode::NOT_MODIFIED)
                .header(ETAG, &etag)
                .header(CACHE_CONTROL, "public, max-age=86400, immutable")
                .header(ACCESS_CONTROL_ALLOW_ORIGIN, TAURI_ORIGIN)
                .body(Vec::new())
                .unwrap();
        }
    }
    let mime = if low.ends_with(".png") {
        "image/png"
    } else if low.ends_with(".webp") {
        "image/webp"
    } else {
        "image/jpeg"
    };
    if let Ok(bytes) = fs::read(&canon_file) {
        return Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, mime)
            .header(ETAG, etag)
            .header(CACHE_CONTROL, "public, max-age=86400, immutable")
            .header(ACCESS_CONTROL_ALLOW_ORIGIN, TAURI_ORIGIN)
            .body(bytes)
            .unwrap();
    }
    Response::builder()
        .status(StatusCode::NOT_FOUND)
        .body(Vec::new())
        .unwrap()
}

fn run_one_time_unticked_totals_cleanup(data_dir: &Path, storage: &StorageEngine) -> usize {
    let p = data_dir.join("settings.json");
    let mut cur = fs::read_to_string(&p)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .unwrap_or_else(|| serde_json::json!({}));
    if cur
        .get("unticked_totals_cleaned")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        return 0;
    }
    let ticked: Vec<i64> = cur
        .get("selected_group_ids")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
        .unwrap_or_default();
    let cleared = storage.clear_unticked_channel_totals(&ticked).unwrap_or(0);
    if let Some(obj) = cur.as_object_mut() {
        obj.insert("unticked_totals_cleaned".to_string(), serde_json::json!(true));
        let tmp = data_dir.join("settings.json.tmp");
        if let Ok(txt) = serde_json::to_string_pretty(&cur) {
            if fs::write(&tmp, txt).is_ok() {
                let _ = fs::rename(tmp, &p);
            }
        }
    }
    cleared
}

#[allow(clippy::too_many_arguments)]
fn spawn_engines_if_needed(
    models_dir: PathBuf,
    data_dir: PathBuf,
    storage: Arc<StorageEngine>,
    clip: Arc<OnceLock<std::result::Result<Arc<ClipEngine>, String>>>,
    shape: Arc<OnceLock<ShapeLoadState>>,
    catalog_index: Arc<CatalogIndexState>,
    gpu: gpu_probe::GpuProfile,
    models_gate: Arc<(Mutex<bool>, std::sync::Condvar)>,
    engines_spawned: Arc<AtomicBool>,
    seq_load: bool,
    eco_mode: bool,
    use_fp16_shape: bool,
    boot_instant: std::time::Instant,
    wait_for_gate: bool,
) {
    if !model_dl::check_manifest_presence(&models_dir).0.is_empty() {
        telegram::append_trace_log(&data_dir, "BOOT", "models_missing_defer_engine_load");
        return;
    }
    if engines_spawned
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    {
        let clip_bg = Arc::clone(&clip);
        let models_bg = models_dir.clone();
        let data_bg = data_dir.clone();
        let storage_bg = Arc::clone(&storage);
        let shape_bg = Arc::clone(&shape);
        let idx_bg = Arc::clone(&catalog_index);
        let gpu_bg = gpu.clone();
        let gate_bg = Arc::clone(&models_gate);
        std::thread::spawn(move || {
            if wait_for_gate {
                wait_models_gate(&gate_bg, std::time::Duration::from_millis(2000));
            }
            let t_clip = std::time::Instant::now();
            telegram::append_trace_log(&data_bg, "BOOT", &format!("clip_load_start_ms={}", boot_instant.elapsed().as_millis()));
            let res = ClipEngine::load(&models_bg, &data_bg)
                .map(|eng| {
                    if let Ok(caps) = storage_bg.load_indexed_captions() {
                        eng.refresh_sibling_lexicon(&caps);
                    }
                    Arc::new(eng)
                })
                .map_err(|e| {
                    telegram::append_trace_log(&data_bg, "PANIC", &format!("ClipEngine::load failed: {e}"));
                    e.to_string()
                });
            let _ = clip_bg.set(res);
            telegram::append_trace_log(
                &data_bg,
                "BOOT",
                &format!("clip_ready_ms={} (load_dur_ms={})", boot_instant.elapsed().as_millis(), t_clip.elapsed().as_millis()),
            );
            maybe_auto_start_analyze(
                &data_bg,
                &models_bg,
                &storage_bg,
                &clip_bg,
                &shape_bg,
                &idx_bg,
                &gpu_bg,
                use_fp16_shape,
            );
        });
    }
    {
        let shape_bg = Arc::clone(&shape);
        let models_bg = models_dir;
        let data_bg = data_dir;
        let storage_bg = storage;
        let clip_bg = clip;
        let idx_bg = catalog_index;
        let gpu_bg = gpu;
        let gate_bg = models_gate;
        std::thread::spawn(move || {
            if wait_for_gate {
                wait_models_gate(&gate_bg, std::time::Duration::from_millis(2000));
            }
            let wait_clip_t0 = std::time::Instant::now();
            while clip_bg.get().is_none() && wait_clip_t0.elapsed() < std::time::Duration::from_secs(15) {
                std::thread::sleep(std::time::Duration::from_millis(120));
            }
            let t_shape = std::time::Instant::now();
            telegram::append_trace_log(&data_bg, "BOOT", &format!("shape_load_start_ms={}", boot_instant.elapsed().as_millis()));
            let state = if seq_load {
                match shape::resolve_shape_model_dir(&models_bg) {
                    Some((_, meta)) => {
                        let _ = storage_bg.ensure_shape_index(&meta.model_id, meta.dim);
                        let has_cutout = shape::resolve_cutout_dir(&models_bg).is_some();
                        ShapeLoadState::Deferred(meta, has_cutout)
                    }
                    None => ShapeLoadState::Missing,
                }
            } else {
                match ShapeEngine::load_with_options(&models_bg, Some(&data_bg), use_fp16_shape) {
                    Ok(Some(eng)) => {
                        let _ = storage_bg.ensure_shape_index(&eng.meta.model_id, eng.meta.dim);
                        ShapeLoadState::Ready(Arc::new(eng))
                    }
                    Ok(None) => ShapeLoadState::Missing,
                    Err(e) => {
                        telegram::append_trace_log(&data_bg, "SHAPE", &format!("ShapeEngine::load failed: {e}"));
                        ShapeLoadState::Error(e.to_string())
                    }
                }
            };
            let warm_shape = match &state {
                ShapeLoadState::Ready(eng) => Some(Arc::clone(eng)),
                _ => None,
            };
            let _ = shape_bg.set(state);
            telegram::append_trace_log(
                &data_bg,
                "BOOT",
                &format!("shape_ready_ms={} (load_dur_ms={})", boot_instant.elapsed().as_millis(), t_shape.elapsed().as_millis()),
            );
            maybe_auto_start_analyze(
                &data_bg,
                &models_bg,
                &storage_bg,
                &clip_bg,
                &shape_bg,
                &idx_bg,
                &gpu_bg,
                use_fp16_shape,
            );
            if let Some(eng) = warm_shape {
                let free_vram_mb = gpu_probe::query_free_vram_mb();
                let do_prewarm = gpu_probe::should_prewarm_cutout(eco_mode, free_vram_mb);
                telegram::append_trace_log(
                    &data_bg,
                    "GPU",
                    &format!(
                        "birefnet_prewarm={} eco_mode={} free_vram_mb={} min_required_mb={}",
                        do_prewarm,
                        eco_mode,
                        free_vram_mb.map_or("unknown".to_string(), |v| v.to_string()),
                        gpu_probe::BIREFNET_PREWARM_MIN_FREE_VRAM_MB
                    ),
                );
                if do_prewarm {
                    eng.warmup_cutout();
                }
            }
        });
    }
}

#[tauri::command]
async fn get_model_status(state: State<'_, AppState>) -> Result<model_dl::ModelStatusResp, String> {
    let models_dir = state.models_dir.clone();
    let dl = Arc::clone(&state.model_dl);
    tokio::task::spawn_blocking(move || model_dl::get_status(&models_dir, &dl))
        .await
        .map_err(|e| format!("get_model_status join: {e}"))
}

#[tauri::command]
async fn start_model_download(state: State<'_, AppState>) -> Result<model_dl::ModelStatusResp, String> {
    let models_dir = state.models_dir.clone();
    let dl = Arc::clone(&state.model_dl);
    let data_dir = state.data_dir.clone();
    let storage = Arc::clone(&state.storage);
    let clip = Arc::clone(&state.clip);
    let shape = Arc::clone(&state.shape);
    let catalog_index = Arc::clone(&state.catalog_index);
    let gpu = state.gpu.clone();
    let models_gate = Arc::clone(&state.models_gate);
    let engines_spawned = Arc::clone(&state.engines_spawned);
    let seq_load = state.seq_load;
    let eco_mode = state.eco_mode;
    let use_fp16_shape = state.use_fp16_shape;
    let boot_instant = state.boot_instant;

    tokio::task::spawn_blocking(move || {
        let models_done = models_dir.clone();
        model_dl::start_download(
            models_dir,
            dl,
            Box::new(move || {
                spawn_engines_if_needed(
                    models_done,
                    data_dir,
                    storage,
                    clip,
                    shape,
                    catalog_index,
                    gpu,
                    models_gate,
                    engines_spawned,
                    seq_load,
                    eco_mode,
                    use_fp16_shape,
                    boot_instant,
                    false,
                );
            }),
        )
    })
    .await
    .map_err(|e| format!("start_model_download join: {e}"))
}

#[tauri::command]
async fn cancel_model_download(state: State<'_, AppState>) -> Result<bool, String> {
    model_dl::cancel(&state.model_dl);
    Ok(true)
}

pub fn run() {
    let (data_dir, models_dir) = resolve_app_dirs();
    let _ = fs::create_dir_all(&data_dir);
    let exe_dir_str = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.display().to_string()))
        .unwrap_or_else(|| "?".into());
    let cwd_str = std::env::current_dir()
        .map(|d| d.display().to_string())
        .unwrap_or_else(|_| "?".into());
    let boot_settings = read_app_settings_json(&data_dir);
    let boot_au = boot_settings.get("auto_update").and_then(|v| v.as_bool()).unwrap_or(true);
    let boot_ai = boot_settings.get("auto_index").and_then(|v| v.as_bool()).unwrap_or(true);
    let boot_groups = boot_settings
        .get("selected_group_ids")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let env_path = data_dir.parent().map(|p| p.join(".env")).unwrap_or_else(|| PathBuf::from(".env"));
    telegram::append_trace_log(
        &data_dir,
        "BOOT",
        &format!(
            "startup exe_dir={} cwd={} data_dir={} models_dir={} env_path={} auto_update={} auto_index={} selected_groups={}",
            exe_dir_str,
            cwd_str,
            data_dir.display(),
            models_dir.display(),
            env_path.display(),
            boot_au,
            boot_ai,
            boot_groups
        ),
    );
    let panic_dir = data_dir.clone();
    std::panic::set_hook(Box::new(move |info| {
        telegram::append_trace_log(&panic_dir, "PANIC", &info.to_string());
    }));
    let boot_instant = std::time::Instant::now();
    let storage_t0 = std::time::Instant::now();
    let storage = Arc::new(StorageEngine::open(data_dir.clone()).expect("init storage"));
    let storage_open_ms = storage_t0.elapsed().as_millis();
    storage.warmup_mmap_background();
    if boot_settings.get("unticked_totals_cleaned").and_then(|v| v.as_bool()) != Some(true) {
        let d_clean = data_dir.clone();
        let s_clean = Arc::clone(&storage);
        std::thread::spawn(move || {
            let _ = run_one_time_unticked_totals_cleanup(&d_clean, &s_clean);
        });
    }
    let gpu_t0 = std::time::Instant::now();
    let gpu = gpu_probe::probe_gpu();
    let gpu_probe_ms = gpu_t0.elapsed().as_millis();
    let runtime_cfg = gpu_probe::effective_stage_b_config(&data_dir, &gpu);
    let eco_mode = runtime_cfg.eco_mode;
    let use_fp16_shape = gpu_probe::load_use_fp16_shape_for_gpu(&data_dir, &gpu);
    inference::ECO_MODE.store(eco_mode, Ordering::Relaxed);
    telegram::append_trace_log(
        &data_dir,
        "GPU",
        &format!(
            "{} profile={} bs={} seq={} eco_mode={} threads={} use_fp16_shape={} storage_open_ms={} gpu_probe_ms={}",
            gpu.summary_line(),
            runtime_cfg.mode.as_str(),
            runtime_cfg.batch_size,
            runtime_cfg.sequential_load,
            eco_mode,
            runtime_cfg.cpu_threads,
            use_fp16_shape,
            storage_open_ms,
            gpu_probe_ms
        ),
    );
    let classes = inference::load_category_classes(&models_dir).unwrap_or_default();
    let clip: Arc<OnceLock<std::result::Result<Arc<ClipEngine>, String>>> = Arc::new(OnceLock::new());
    let shape: Arc<OnceLock<ShapeLoadState>> = Arc::new(OnceLock::new());
    let shape_backfill = Arc::new(ShapeBackfillState::default());
    let shape_backfill_exit = Arc::clone(&shape_backfill);
    let catalog_index = Arc::new(CatalogIndexState::default());
    {
        let s_boot = read_app_settings_json(&data_dir);
        if let Some(v) = s_boot.get("last_download_rate_ips").and_then(|x| x.as_f64()) {
            if let Ok(mut t) = catalog_index.dl_rate.lock() {
                t.set_baseline(v);
            }
        }
        if let Some(v) = s_boot.get("last_index_rate_ips").and_then(|x| x.as_f64()) {
            if let Ok(mut t) = catalog_index.idx_rate.lock() {
                t.set_baseline(v);
            }
        }
    }
    let catalog_index_exit = Arc::clone(&catalog_index);
    let models_gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let model_dl_state = Arc::new(model_dl::ModelDownloadState::default());
    let engines_spawned = Arc::new(AtomicBool::new(false));
    let seq_load = runtime_cfg.sequential_load;
    spawn_engines_if_needed(
        models_dir.clone(),
        data_dir.clone(),
        Arc::clone(&storage),
        Arc::clone(&clip),
        Arc::clone(&shape),
        Arc::clone(&catalog_index),
        gpu.clone(),
        Arc::clone(&models_gate),
        Arc::clone(&engines_spawned),
        seq_load,
        eco_mode,
        use_fp16_shape,
        boot_instant,
        true,
    );
    let tg_pool = Arc::new(TelegramPool::new(&data_dir));
    {
        let data_w = data_dir.clone();
        let models_w = models_dir.clone();
        let storage_w = Arc::clone(&storage);
        let clip_w = Arc::clone(&clip);
        let shape_w = Arc::clone(&shape);
        let idx_w = Arc::clone(&catalog_index);
        let gpu_w = gpu.clone();
        tg_pool.set_auto_index_wake(Arc::new(move || {
            maybe_auto_start_analyze(
                &data_w,
                &models_w,
                &storage_w,
                &clip_w,
                &shape_w,
                &idx_w,
                &gpu_w,
                use_fp16_shape,
            );
        }));
    }
    let tg_pool_exit = Arc::clone(&tg_pool);
    let lib_cache = Arc::new(RwLock::new(None));
    let query_cache = Arc::new(Mutex::new(QueryEmbedCache::default()));
    let allowed_roots = Arc::new(RwLock::new(compute_allowed_roots(&data_dir)));
    let allowed_roots_proto = Arc::clone(&allowed_roots);

    let app = tauri::Builder::default()
        .manage(AppState {
            data_dir,
            models_dir,
            storage: Arc::clone(&storage),
            clip,
            shape,
            shape_backfill,
            catalog_index,
            query_cache,
            classes,
            tg_pool,
            lib_cache,
            allowed_roots,
            gpu,
            eco_mode,
            use_fp16_shape,
            models_gate: Arc::clone(&models_gate),
            model_dl: model_dl_state,
            engines_spawned,
            seq_load,
            boot_instant,
        })
        .setup(|app| {
            let st = app.state::<AppState>();
            telegram::append_trace_log(
                &st.data_dir,
                "BOOT",
                &format!("setup_entered_ms={}", st.boot_instant.elapsed().as_millis()),
            );
            let gate_setup = Arc::clone(&st.models_gate);
            if let Some(win) = app.get_webview_window("main") {
                let win_cb = win.clone();
                tauri::async_runtime::spawn(async move {
                    // Fallback show on the main thread if WebView2 hasn't invoked show_main_window yet.
                    tokio::time::sleep(std::time::Duration::from_millis(1200)).await;
                    let win_show = win_cb.clone();
                    let _ = win_cb.run_on_main_thread(move || {
                        let _ = win_show.maximize();
                        let _ = win_show.show();
                    });
                    open_models_gate(&gate_setup);
                });
            }
            let h_dl = app.handle().clone();
            let d_dl = st.data_dir.clone();
            let s_dl = Arc::clone(&st.storage);
            let p_dl = Arc::clone(&st.tg_pool);
            let gate_dl = Arc::clone(&st.models_gate);
            tauri::async_runtime::spawn(async move {
                // Defer auto-download kickoff briefly so initial window paint & UI IPC stay crisp.
                let _ = tokio::task::spawn_blocking(move || {
                    wait_models_gate(&gate_dl, std::time::Duration::from_millis(1800));
                })
                .await;
                maybe_auto_start_download(h_dl, &d_dl, &s_dl, &p_dl);
            });
            Ok(())
        })
        .register_uri_scheme_protocol("libthumb", move |_ctx, req| {
            let raw_q = req.uri().query().unwrap_or("");
            let path_enc = raw_q.strip_prefix("path=").unwrap_or("");
            let path_str = percent_decode_path(path_enc);
            let inm = req
                .headers()
                .get(IF_NONE_MATCH)
                .and_then(|v| v.to_str().ok());
            let roots = allowed_roots_proto
                .read()
                .map(|g| g.clone())
                .unwrap_or_default();
            serve_libthumb_response(&roots, &path_str, inm)
        })
        .register_uri_scheme_protocol("thumb", move |_ctx, req| {
            let uid_str = req.uri().path().trim_start_matches('/');
            if let Ok(uid) = uid_str.parse::<i64>() {
                if let Some(bytes) = storage.get_thumb_bytes(uid) {
                    return Response::builder()
                        .status(StatusCode::OK)
                        .header(CONTENT_TYPE, "image/jpeg")
                        .header(CACHE_CONTROL, "public, max-age=86400, immutable")
                        .header(ACCESS_CONTROL_ALLOW_ORIGIN, TAURI_ORIGIN)
                        .body(bytes)
                        .unwrap();
                }
            }
            Response::builder()
                .status(StatusCode::NOT_FOUND)
                .body(Vec::new())
                .unwrap()
        })
        .invoke_handler(tauri::generate_handler![
            get_engine_status,
            get_model_status,
            start_model_download,
            cancel_model_download,
            search_text,
            search_image,
            search_similar,
            search_similar_uid,
            get_stats,
            start_shape_backfill,
            stop_shape_backfill,
            get_shape_backfill_progress,
            list_channels,
            list_categories,
            get_telegram_status,
            save_telegram_config_cmd,
            delete_telegram_config,
            start_qr_login,
            get_qr_status,
            verify_qr_2fa,
            cancel_qr_login,
            logout_telegram,
            list_telegram_accounts,
            list_telegram_dialogs,
            send_telegram_code,
            verify_telegram_code,
            remove_telegram_account,
            set_auto_join_helpers,
            refresh_group_totals,
            start_telegram_download,
            start_telegram_sync,
            stop_telegram_sync,
            get_sync_progress,
            start_catalog_indexing,
            stop_catalog_indexing,
            get_pipeline_status,
            get_app_settings,
            save_app_settings,
            fetch_image_url,
            pick_folder,
            scan_local_library,
            search_local_library,
            get_adjacent_archives,
            get_album_siblings,
            backfill_grouped_ids,
            get_download_progress,
            cancel_archive_download,
            download_telegram_archive,
            check_local_archive,
            log_ui_trace,
            set_window_theme,
            show_main_window,
            open_in_explorer,
        ])
        .build(tauri::generate_context!())
        .expect("error while building AssetLens");

    app.run(move |_handle, event| {
        if let tauri::RunEvent::Exit = event {
            shape_backfill_exit.stop_requested.store(true, Ordering::SeqCst);
            catalog_index_exit.stop_requested.store(true, Ordering::SeqCst);
            tg_pool_exit.stop_sync();
            tauri::async_runtime::block_on(tg_pool_exit.drop_all_slot_clients());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_library_cache_uncapped_pagination_and_search() {
        let tmp = std::env::temp_dir().join(format!("assetlens_libcache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let sofa_dir = tmp.join("Furniture").join("Sofa");
        let lamp_dir = tmp.join("Lighting").join("Floor lamp");
        fs::create_dir_all(&sofa_dir).unwrap();
        fs::create_dir_all(&lamp_dir).unwrap();

        // Create 1,250 synthetic archives (> old 1,000 cap) + 1 preview image
        for i in 0..1249 {
            fs::write(sofa_dir.join(format!("oak_sofa_{i:04}.rar")), b"x").unwrap();
        }
        fs::write(lamp_dir.join("brass_arc_lamp.zip"), b"y").unwrap();
        fs::write(lamp_dir.join("brass_arc_lamp.jpg"), b"jpgbytes").unwrap();

        let cache: RwLock<Option<LocalLibraryCache>> = RwLock::new(None);
        let items = load_or_scan_library_cache(&cache, &tmp.to_string_lossy(), false);
        assert_eq!(items.len(), 1250, "must scan all 1,250 archives without 1,000 cap");

        // Cache hit verification: delete one file on disk, cached read still returns 1,250 until force=true
        fs::remove_file(sofa_dir.join("oak_sofa_0000.rar")).unwrap();
        assert_eq!(load_or_scan_library_cache(&cache, &tmp.to_string_lossy(), false).len(), 1250);
        assert_eq!(load_or_scan_library_cache(&cache, &tmp.to_string_lossy(), true).len(), 1249);

        // Multi-token search + alias & negative boundary parity + pagination
        let all = load_or_scan_library_cache(&cache, &tmp.to_string_lossy(), false);
        let m_lamp = filter_library_items(&all, "brass lamp", "", "ZIP", true);
        assert_eq!(m_lamp.len(), 1);
        assert_eq!(m_lamp[0].name, "brass_arc_lamp.zip");
        // Synonym alias in Library ("couch" finds "oak_sofa_...") + negative exclusion ("-0001")
        let m_couch = filter_library_items(&all, "couch -0001", "", "", false);
        assert_eq!(m_couch.len(), 1247);
        // Word boundary check ("car" must never match "arc")
        let m_car = filter_library_items(&all, "car", "", "", false);
        assert_eq!(m_car.len(), 0);

        let (page, off, lim) = paginate_items(all, 100, Some(25));
        assert_eq!((page.len(), off, lim), (25, 100, 25));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_libthumb_security_and_etag_304() {
        let tmp = std::env::temp_dir().join(format!("assetlens_libthumb_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let allowed = tmp.join("allowed");
        let outside = tmp.join("outside");
        fs::create_dir_all(&allowed).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let good_img = allowed.join("preview.jpg");
        let bad_txt = allowed.join("secret.txt");
        let ext_img = outside.join("leak.jpg");
        fs::write(&good_img, b"\xFF\xD8\xFFtestjpeg").unwrap();
        fs::write(&bad_txt, b"nope").unwrap();
        fs::write(&ext_img, b"\xFF\xD8\xFFoutside").unwrap();

        let roots = vec![fs::canonicalize(&allowed).unwrap()];

        // Traversal outside allowed root -> 403 (no CORS header)
        let trav = format!("{}\\..\\outside\\leak.jpg", allowed.display());
        let r403 = serve_libthumb_response(&roots, &trav, None);
        assert_eq!(r403.status(), StatusCode::FORBIDDEN);
        assert!(r403.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).is_none());
        // Non-image extension -> 404 (no CORS header)
        let r404 = serve_libthumb_response(&roots, &bad_txt.to_string_lossy(), None);
        assert_eq!(r404.status(), StatusCode::NOT_FOUND);
        assert!(r404.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).is_none());

        // Valid image -> 200 with exact Tauri origin (no wildcard *), ETag + Cache-Control
        let resp = serve_libthumb_response(&roots, &good_img.to_string_lossy(), None);
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap().to_str().unwrap(), TAURI_ORIGIN);
        let etag = resp.headers().get(ETAG).unwrap().to_str().unwrap().to_string();
        assert!(resp.headers().get(CACHE_CONTROL).unwrap().to_str().unwrap().contains("max-age=86400"));

        // Revalidation with matching ETag -> 304 Not Modified with exact Tauri origin
        let r304 = serve_libthumb_response(&roots, &good_img.to_string_lossy(), Some(&etag));
        assert_eq!(r304.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(r304.headers().get(ACCESS_CONTROL_ALLOW_ORIGIN).unwrap().to_str().unwrap(), TAURI_ORIGIN);
        // Mismatched ETag -> 200 OK
        let r200 = serve_libthumb_response(&roots, &good_img.to_string_lossy(), Some("\"stale-etag\""));
        assert_eq!(r200.status(), StatusCode::OK);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_fetch_image_url_blocks_private_and_loopback() {
        for bad in [
            "file:///C:/Windows/win.ini",
            "http://127.0.0.1/test.jpg",
            "http://localhost/test.jpg",
            "http://192.168.1.10/test.jpg",
            "http://10.0.0.5/test.jpg",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/test.jpg",
            "http://[::ffff:127.0.0.1]/test.jpg",
            "http://[fe80::1]/test.jpg",
        ] {
            assert!(validate_public_http_url(bad).is_err(), "expected {bad} to be blocked");
        }
        assert!(validate_public_http_url("https://93.184.216.34/model.jpg").is_ok());
    }

    #[test]
    fn test_live_index_total_tracks_concurrent_downloads() {
        // Repro: Stage B started with 755 pending, Stage A downloaded more concurrently,
        // so done reached 1,375 with 2,422 still pending -> live total must be 3,797 (>= done).
        assert_eq!(compute_live_index_total(true, 1375, 755, 2422), 3797);
        assert_eq!(compute_live_index_total(true, 0, 755, 500), 755);
        assert_eq!(compute_live_index_total(true, 755, 755, 0), 755);
        assert_eq!(compute_live_index_total(false, 1375, 755, 0), 1375);
    }

    #[test]
    fn test_rolling_rate_tracker_and_selected_remaining() {
        let mut rt = RollingRateTracker::default();
        assert_eq!(rt.record_at(10.0, true, 0), 0.0, "single sample warms up");
        let r1 = rt.record_at(11.5, true, 15);
        assert!((r1 - 10.0).abs() < 0.05, "expected ~10 img/s, got {r1}");
        let r2 = rt.record_at(14.0, true, 40);
        assert!((r2 - 10.0).abs() < 0.05, "expected ~10 img/s, got {r2}");
        assert_eq!(rt.record_at(15.0, false, 40), 0.0, "stop resets live window");
        // After stop without 3 calibrated samples, baseline remains 0.0
        assert_eq!(rt.record_at(20.0, true, 5), 0.0, "restart after uncalibrated stop warms up");

        let chs = vec![
            ChannelInfo {
                chat_id: 1,
                title: "A".into(),
                count: 500,
                clip_indexed_count: 500,
                total_in_telegram: 1200,
                last_count_checked_at: 0,
                is_complete: false,
                last_msg_id: 100,
                updated_at: 0,
            },
            ChannelInfo {
                chat_id: 2,
                title: "B (Deleted Gap Complete)".into(),
                count: 5002,
                clip_indexed_count: 5002,
                total_in_telegram: 5826, // proven scan_floor_id == 1 complete -> excluded from remaining!
                last_count_checked_at: 0,
                is_complete: true,
                last_msg_id: 19130,
                updated_at: 0,
            },
            ChannelInfo {
                chat_id: 3,
                title: "Unselected".into(),
                count: 0,
                clip_indexed_count: 0,
                total_in_telegram: 9999,
                last_count_checked_at: 0,
                is_complete: false,
                last_msg_id: 0,
                updated_at: 0,
            },
        ];
        assert_eq!(compute_selected_download_remaining_from_channels(&chs, &[1, 2]), 700);
        assert_eq!(compute_selected_download_remaining_from_channels(&chs, &[]), 0);
    }

    #[test]
    fn test_query_embed_cache_hit_and_invalidation() {
        let mut cache = QueryEmbedCache::default();
        let img_a = b"jpeg-bytes-a";
        let img_b = b"jpeg-bytes-b";
        let k_rgb = QueryEmbedCache::key_for(img_a, "auto", true, false, false);
        let k_gray = QueryEmbedCache::key_for(img_a, "auto", true, true, false);
        let k_nocut = QueryEmbedCache::key_for(img_a, "auto", false, false, false);
        let k_clip = QueryEmbedCache::key_for(img_a, "clip", true, false, false);
        let k_other = QueryEmbedCache::key_for(img_b, "auto", true, false, false);

        assert!(cache.get(&k_rgb).is_none());
        cache.insert(
            k_rgb.clone(),
            CachedQueryEmbed { clip_vec: vec![1.0, 0.0], shape_vec: Some(vec![0.5]), q_patches: Vec::new() },
        );
        assert!(cache.get(&k_rgb).is_some(), "exact key must hit");
        assert!(cache.get(&k_gray).is_none(), "ignore_color change invalidates");
        assert!(cache.get(&k_nocut).is_none(), "cutout flag change invalidates");
        assert!(cache.get(&k_clip).is_none(), "engine mode change invalidates");
        assert!(cache.get(&k_other).is_none(), "different image bytes invalidate");

        // LRU eviction past QUERY_EMBED_CACHE_CAP (32)
        for i in 0..QUERY_EMBED_CACHE_CAP {
            let b = format!("img-{i}");
            let k = QueryEmbedCache::key_for(b.as_bytes(), "auto", true, false, false);
            cache.insert(k, CachedQueryEmbed { clip_vec: vec![i as f32], shape_vec: None, q_patches: Vec::new() });
        }
        assert!(cache.get(&k_rgb).is_none(), "oldest entry must evict");
    }

    #[test]
    fn test_ewma_outlier_rejection_and_pause_exclusion() {
        let mut rt = RollingRateTracker::new_with_baseline(6.5, 75.0);
        // First poll seeds tracker at baseline
        assert!((rt.record_with_pause(0.0, true, 0, 0.0) - 6.5).abs() < 0.01);
        // Startup 10x burst (100 imgs in 1s) must be clamped relative to baseline
        let r_burst = rt.record_with_pause(1.0, true, 100, 0.0);
        assert!(r_burst < 12.0, "startup burst must not spike rate to 100 img/s, got {r_burst}");
        // Steady 6.5 img/s progress
        for step in 2..=12 {
            let c = 100 + ((step - 1) as f64 * 6.5).round() as u64;
            let _ = rt.record_with_pause(step as f64, true, c, 0.0);
        }
        let steady = rt.record_with_pause(13.0, true, 178, 0.0);
        assert!(steady > 5.0 && steady < 9.0, "steady rate should settle near 6.5, got {steady}");

        // 20s FLOOD_WAIT pause (paused_s increases by 20s while count stays 178)
        let after_pause = rt.record_with_pause(33.0, true, 178, 20.0);
        assert!(rt.is_paused_or_stalled(), "flood wait must mark tracker paused");
        assert!((after_pause - steady).abs() < 0.05, "20s pause must NOT drop rate ({steady} -> {after_pause})");

        // Long un-reported idle gap (10s zero progress) is also excluded
        let after_gap = rt.record_with_pause(43.0, true, 178, 20.0);
        assert!((after_gap - steady).abs() < 0.05, "idle gap must NOT drop rate ({steady} -> {after_gap})");
    }

    #[test]
    fn test_persisted_baseline_blending() {
        let mut rt = RollingRateTracker::new_with_baseline(10.0, 75.0);
        assert_eq!(rt.record_with_pause(0.0, true, 0, 0.0), 10.0);
        // At t=1s active (w_live = 1/5 = 0.2), live=20.0 -> blend = 0.8*10 + 0.2*20 = 12.0
        let r1 = rt.record_with_pause(1.0, true, 20, 0.0);
        assert!((r1 - 12.0).abs() < 0.2, "expected blended ~12.0 at t=1s, got {r1}");
        // Past 5s active, live rate takes 100% weight
        let mut c = 20u64;
        let mut last = r1;
        for t in 2..=6 {
            c += 20;
            last = rt.record_with_pause(t as f64, true, c, 0.0);
        }
        assert!(last > 18.0, "expected full live rate ~20.0 past 5s, got {last}");
        assert!(rt.calibrated_rate().is_some());
    }

    #[test]
    fn test_index_drain_eta_growing_and_net() {
        // Concurrent inflow >= 0.9 * index_rate -> Growing (Downloading)
        let (growing, eta) = compute_index_drain_eta(2000, 6.7, true, 6.2);
        assert!(growing && eta < 0.0, "inflow 6.2 vs idx 6.7 (>=0.9x) must flag growing");

        // Concurrent inflow < 0.9 * index_rate -> accurate net drain ETA = 1000 / (6.7 - 2.7) = 250s
        let (growing2, eta2) = compute_index_drain_eta(1000, 6.7, true, 2.7);
        assert!(!growing2);
        assert!((eta2 - 250.0).abs() < 0.5, "expected net 250s, got {eta2}");

        // Download stopped -> raw ETA = 1000 / 6.7 = 149.25s
        let (growing3, eta3) = compute_index_drain_eta(1000, 6.7, false, 99.0);
        assert!(!growing3);
        assert!((eta3 - 1000.0 / 6.7).abs() < 0.5, "expected raw 149.25s, got {eta3}");

        // Zero pending -> Up To Date
        assert_eq!(compute_index_drain_eta(0, 6.7, true, 20.0), (false, 0.0));
    }

    #[test]
    fn test_eta_synthetic_simulation() {
        // Simulate 90s of real pipeline behavior: burst (t=0..2), steady ~18 img/s (t=2..35),
        // 20s FLOOD_WAIT pause (t=35..55), spike/mirror burst (t=55..58), steady ~18 img/s (t=58..90).
        let mut old_win: std::collections::VecDeque<(f64, u64)> = std::collections::VecDeque::new();
        let mut new_rt = RollingRateTracker::new_with_baseline(18.0, 75.0);
        let mut count = 0u64;
        let mut paused = 0.0f64;
        let mut old_rates = Vec::new();
        let mut new_rates = Vec::new();
        for t in 0..=90 {
            let tf = t as f64;
            if t > 0 && t <= 2 {
                count += 60; // startup burst
            } else if t > 2 && t <= 35 {
                count += 18;
            } else if t > 35 && t <= 55 {
                paused += 1.0; // FLOOD_WAIT pause
            } else if t > 55 && t <= 58 {
                count += 50; // post-pause catch-up burst
            } else if t > 58 {
                count += 18;
            }
            old_win.push_back((tf, count));
            while let Some(&(t0, _)) = old_win.front() {
                if tf - t0 > 45.0 { old_win.pop_front(); } else { break; }
            }
            let old_r = if old_win.len() >= 2 && tf - old_win.front().unwrap().0 >= 3.0 {
                (old_win.back().unwrap().1 - old_win.front().unwrap().1) as f64 / (tf - old_win.front().unwrap().0)
            } else { 0.0 };
            let new_r = new_rt.record_with_pause(tf, true, count, paused);
            if t >= 10 {
                old_rates.push(old_r);
                new_rates.push(new_r);
            }
        }
        let max_err = |rs: &[f64]| rs.iter().map(|r| (r - 18.0).abs()).fold(0.0f64, f64::max);
        let old_err = max_err(&old_rates);
        let new_err = max_err(&new_rates);
        println!("ETA_SIM (true=18.0 img/s): OLD max_err={old_err:.2} img/s | NEW max_err={new_err:.2} img/s");
        assert!(new_err < old_err, "NEW EWMA ({new_err:.2}) must have strictly lower max error than OLD 45s window ({old_err:.2})");
    }

    #[test]
    fn test_cold_start_auto_start_decision_flags() {
        let tmp = std::env::temp_dir().join(format!("assetlens_coldstart_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Missing settings.json defaults BOTH auto_update=true and auto_index=true
        let fresh = read_app_settings_json(&tmp);
        assert_eq!(fresh.get("auto_update").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(fresh.get("auto_index").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(should_auto_start_download(&tmp), None);
        assert!(should_auto_start_analyze(&tmp));

        // Omitted toggles with selected_group_ids default BOTH ON
        fs::write(tmp.join("settings.json"), r#"{"selected_group_ids":[1647260698]}"#).unwrap();
        assert_eq!(should_auto_start_download(&tmp), Some(vec![1647260698]));
        assert!(should_auto_start_analyze(&tmp));

        // Explicit auto_update=true + selected_group_ids, explicit auto_index=false
        fs::write(
            tmp.join("settings.json"),
            r#"{"auto_update":true,"auto_index":false,"selected_group_ids":[1647260698,1068223477]}"#,
        )
        .unwrap();
        assert_eq!(should_auto_start_download(&tmp), Some(vec![1647260698, 1068223477]));
        assert!(!should_auto_start_analyze(&tmp));

        // Empty selected_group_ids must not start download
        fs::write(
            tmp.join("settings.json"),
            r#"{"auto_update":true,"auto_index":true,"selected_group_ids":[]}"#,
        )
        .unwrap();
        assert_eq!(should_auto_start_download(&tmp), None);
        assert!(should_auto_start_analyze(&tmp));

        // Explicit disabled auto_update stays off even with groups
        fs::write(
            tmp.join("settings.json"),
            r#"{"auto_update":false,"auto_index":true,"selected_group_ids":[1647260698]}"#,
        )
        .unwrap();
        assert_eq!(should_auto_start_download(&tmp), None);
        assert!(should_auto_start_analyze(&tmp));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_validate_explorer_path_allowed_and_rejected() {
        let tmp = std::env::temp_dir().join(format!("assetlens_explorer_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let allowed = tmp.join("lib");
        let outside = tmp.join("other");
        fs::create_dir_all(&allowed).unwrap();
        fs::create_dir_all(&outside).unwrap();
        let ok_file = allowed.join("chair.zip");
        let out_file = outside.join("secret.zip");
        fs::write(&ok_file, b"ok").unwrap();
        fs::write(&out_file, b"no").unwrap();

        let roots = vec![fs::canonicalize(&allowed).unwrap()];
        assert!(validate_explorer_path(&roots, &ok_file.to_string_lossy()).is_ok());
        assert!(validate_explorer_path(&roots, &out_file.to_string_lossy()).is_err());
        assert!(validate_explorer_path(&roots, &allowed.join("missing.zip").to_string_lossy()).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore]
    fn bench_stage_a_and_b_baseline() {
        use rayon::prelude::*;
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");
        let real_st = StorageEngine::open(data_dir.clone()).expect("open real data");

        // Grab 64 real JPEGs from data/thumbs.pak
        let mut samples: Vec<Vec<u8>> = Vec::with_capacity(64);
        for uid in 1..=500i64 {
            if let Some(b) = real_st.get_thumb_bytes(uid) {
                if !b.is_empty() {
                    samples.push(b);
                    if samples.len() >= 64 {
                        break;
                    }
                }
            }
        }
        assert!(!samples.is_empty(), "need real thumbnails in data/thumbs.pak");
        while samples.len() < 64 {
            samples.push(samples[samples.len() % samples.len()].clone());
        }
        drop(real_st);

        // 1. Stage A Storage Benchmark (64 items in 2 batches of 32)
        let tmp = std::env::temp_dir().join(format!("assetlens_bench_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let tmp_st = StorageEngine::open(tmp.clone()).unwrap();
        let t_a = std::time::Instant::now();
        for chunk_idx in 0..2 {
            let batch: Vec<storage::IngestRecord> = (0..32)
                .map(|i| {
                    let idx = chunk_idx * 32 + i;
                    storage::IngestRecord {
                        chat_id: -999,
                        msg_id: (idx + 1) as i64,
                        channel_title: "Bench".into(),
                        channel_username: "bench".into(),
                        caption: format!("Bench asset {idx}"),
                        category: String::new(),
                        created_at: 1700000000 + idx as i64,
                        dhash_u64: 0,
                        jpeg_bytes: samples[idx].clone(),
                        grouped_id: None,
                    }
                })
                .collect();
            tmp_st.commit_downloaded_batch(batch).unwrap();
            tmp_st.remap_pack().unwrap();
        }
        let stage_a_ms = t_a.elapsed().as_secs_f64() * 1000.0;
        let ids: Vec<i32> = (1..=64).collect();
        let t_dedup = std::time::Instant::now();
        let existing = tmp_st.filter_existing_msg_ids(-999, &ids);
        let dedup_ms = t_dedup.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(existing.len(), 64);

        // 2. Stage B CLIP & Shape Benchmark
        let t_load = std::time::Instant::now();
        let clip = ClipEngine::load(&models_dir, &tmp).expect("load ClipEngine");
        let clip_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let shape = shape::ShapeEngine::load(&models_dir).ok().flatten();
        if let Some(ref sh) = shape {
            let _ = tmp_st.ensure_shape_index(&sh.meta.model_id, sh.meta.dim);
        }

        // Warmup 1 item
        let _ = clip.encode_image_bytes(&samples[0]);
        if let Some(ref sh) = shape {
            if let Ok(im) = image::load_from_memory(&samples[0]) {
                let _ = sh.encode_images_batch(&[&im], false, false);
            }
        }

        // Measure current baseline double-decode path vs single-decode + batch sizes
        for bs in [8usize, 16, 24, 32] {
            let slice = &samples[..bs];
            let t_dec = std::time::Instant::now();
            let decoded: Vec<image::DynamicImage> = slice
                .par_iter()
                .filter_map(|b| image::load_from_memory(b).ok())
                .collect();
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

            let t_clip_double = std::time::Instant::now();
            let clip_vecs = clip.encode_image_batch(slice).unwrap();
            let clip_double_ms = t_clip_double.elapsed().as_secs_f64() * 1000.0;

            let mut shape_ms = 0.0;
            if let Some(ref sh) = shape {
                let refs: Vec<&image::DynamicImage> = decoded.iter().collect();
                let t_sh = std::time::Instant::now();
                let _ = sh.encode_images_batch(&refs, false, false).unwrap();
                shape_ms = t_sh.elapsed().as_secs_f64() * 1000.0;
            }
            assert_eq!(clip_vecs.len(), bs);
            println!(
                "BENCH_BS={bs}: decode_ms={dec_ms:.1} clip_double_ms={clip_double_ms:.1} ({:.2} img/s) shape_ms={shape_ms:.1} ({:.2} img/s)",
                bs as f64 / (clip_double_ms / 1000.0),
                if shape_ms > 0.0 { bs as f64 / (shape_ms / 1000.0) } else { 0.0 }
            );
        }
        println!(
            "BENCH_STAGE_A: 64_items_ms={stage_a_ms:.1} ({:.1} items/s) dedup_64_ms={dedup_ms:.2} clip_load_ms={clip_load_ms:.1} shape_present={}",
            64.0 / (stage_a_ms / 1000.0),
            shape.is_some()
        );
        // Measure optimized Stage B path: BS=8 single-decode + CLIP + Shape + USearch/SQLite commit
        let mut opt_total_ms = 0.0;
        for chunk_idx in 0..4 {
            let pending = tmp_st.fetch_pending_index_batch(8, shape.is_some());
            if pending.is_empty() {
                break;
            }
            let t_opt = std::time::Instant::now();
            let decoded: Vec<(storage::PendingIndexItem, image::DynamicImage, u64)> = pending
                .into_par_iter()
                .filter_map(|it| {
                    let im = image::load_from_memory(&it.jpeg_bytes).ok()?;
                    let dh = inference::compute_dhash_u64_from_image(&im);
                    Some((it, im, dh))
                })
                .collect();
            let refs: Vec<&image::DynamicImage> = decoded.iter().map(|(_, im, _)| im).collect();
            let cvecs = clip.encode_images_from_decoded(&refs).unwrap();
            let svecs = shape.as_ref().and_then(|sh| sh.encode_images_batch(&refs, false, false).ok());
            let updates: Vec<storage::IndexedUpdate> = decoded
                .into_iter()
                .enumerate()
                .map(|(i, (it, _, dh))| {
                    let cvec = cvecs[i].clone();
                    let cat = clip.classify_vector(&cvec);
                    storage::IndexedUpdate {
                        uid: it.uid,
                        dhash_u64: dh,
                        category: cat,
                        clip_vec: cvec,
                        shape_vec: svecs.as_ref().and_then(|sv| sv.get(i).cloned()),
                    }
                })
                .collect();
            tmp_st.commit_indexed_batch(updates).unwrap();
            opt_total_ms += t_opt.elapsed().as_secs_f64() * 1000.0;
            if chunk_idx == 3 {
                tmp_st.save_index().unwrap();
            }
        }
        println!(
            "BENCH_AFTER_OPT_32: total_ms={opt_total_ms:.1} ({:.2} img/s end-to-end CLIP+Shape+USearch+SQLite)",
            32.0 / (opt_total_ms / 1000.0)
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore]
    fn bench_stage_b_rtx4060_baseline() {
        use rayon::prelude::*;
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");

        let real_st = StorageEngine::open(data_dir.clone()).expect("open real data");
        let conn = real_st.conn.lock().unwrap();
        let mut stmt = conn
            .prepare("SELECT pak_offset, pak_len FROM photos WHERE pak_len > 0 ORDER BY pak_offset ASC LIMIT 128")
            .unwrap();
        let rows: Vec<(i64, i64)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .flatten()
            .collect();
        drop(stmt);
        drop(conn);

        let mut samples = Vec::with_capacity(128);
        for (off, len) in rows {
            if let Some(b) = real_st.pack.read_slice(off as u64, len as u64) {
                samples.push(b);
            }
        }
        assert!(!samples.is_empty());
        while samples.len() < 128 {
            samples.push(samples[samples.len() % samples.len()].clone());
        }
        drop(real_st);

        let tmp = std::env::temp_dir().join(format!("assetlens_stageb_base_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let tmp_st = StorageEngine::open(tmp.clone()).unwrap();
        let clip = ClipEngine::load(&models_dir, &tmp).expect("load CLIP");
        let shape32 = shape::ShapeEngine::load(&models_dir).ok().flatten().expect("load DINOv2 FP32");
        let _ = tmp_st.ensure_shape_index(&shape32.meta.model_id, shape32.meta.dim);

        // Seed 128 pending Stage A rows
        for (ci, chunk) in samples.chunks(32).enumerate() {
            let batch: Vec<storage::IngestRecord> = chunk
                .iter()
                .enumerate()
                .map(|(i, bytes)| {
                    let idx = ci * 32 + i;
                    storage::IngestRecord {
                        chat_id: -777,
                        msg_id: (idx + 1) as i64,
                        channel_title: "Bench".into(),
                        channel_username: "bench".into(),
                        caption: format!("3D asset {idx}"),
                        category: String::new(),
                        created_at: 1700000000 + idx as i64,
                        dhash_u64: 0,
                        jpeg_bytes: bytes.clone(),
                        grouped_id: None,
                    }
                })
                .collect();
            tmp_st.commit_downloaded_batch(batch).unwrap();
        }
        tmp_st.remap_pack().unwrap();

        // Warmup
        let im0 = image::load_from_memory(&samples[0]).unwrap();
        let _ = clip.encode_images_from_decoded(&[&im0]).unwrap();
        let _ = shape32.encode_images_batch(&[&im0], false, false).unwrap();

        // 1) Measure exact current baseline serial loop (BS=8) across 128 items
        let mut fetch_ms = 0.0;
        let mut decode_ms = 0.0;
        let mut clip_ms = 0.0;
        let mut shape_ms = 0.0;
        let mut commit_ms = 0.0;
        let mut since_save = 0usize;
        let t_all = std::time::Instant::now();
        loop {
            let tf = std::time::Instant::now();
            let batch = tmp_st.fetch_pending_index_batch(8, true);
            fetch_ms += tf.elapsed().as_secs_f64() * 1000.0;
            if batch.is_empty() {
                break;
            }
            let td = std::time::Instant::now();
            let decoded: Vec<(storage::PendingIndexItem, image::DynamicImage, u64)> = batch
                .into_par_iter()
                .filter_map(|it| {
                    let im = image::load_from_memory(&it.jpeg_bytes).ok()?;
                    let dh = inference::compute_dhash_u64_from_image(&im);
                    Some((it, im, dh))
                })
                .collect();
            decode_ms += td.elapsed().as_secs_f64() * 1000.0;
            let refs: Vec<&image::DynamicImage> = decoded.iter().map(|(_, im, _)| im).collect();

            let tc = std::time::Instant::now();
            let cvecs = clip.encode_images_from_decoded(&refs).unwrap();
            clip_ms += tc.elapsed().as_secs_f64() * 1000.0;

            let ts = std::time::Instant::now();
            let svecs = shape32.encode_images_batch(&refs, false, false).unwrap();
            shape_ms += ts.elapsed().as_secs_f64() * 1000.0;

            let tw = std::time::Instant::now();
            let updates: Vec<storage::IndexedUpdate> = decoded
                .into_iter()
                .enumerate()
                .map(|(i, (it, _, dh))| {
                    let cvec = cvecs[i].clone();
                    let cat = clip.classify_vector(&cvec);
                    storage::IndexedUpdate {
                        uid: it.uid,
                        dhash_u64: dh,
                        category: cat,
                        clip_vec: cvec,
                        shape_vec: svecs.get(i).cloned(),
                    }
                })
                .collect();
            let (added, _) = tmp_st.commit_indexed_batch(updates).unwrap();
            since_save += added as usize;
            if since_save >= 256 {
                let _ = tmp_st.save_index();
                since_save = 0;
            }
            commit_ms += tw.elapsed().as_secs_f64() * 1000.0;
        }
        let ts_end = std::time::Instant::now();
        let _ = tmp_st.save_index();
        commit_ms += ts_end.elapsed().as_secs_f64() * 1000.0;
        let tot_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        let ips = 128.0 / (tot_ms / 1000.0);
        let h400k = 400_000.0 / ips / 3600.0;
        println!(
            "BASELINE_STAGE_B_128 (BS=8 serial, DINOv2-FP32): total={tot_ms:.1}ms ({ips:.2} img/s | 400k={h400k:.2}h) | \
             fetch={fetch_ms:.1}ms decode={decode_ms:.1}ms clip={clip_ms:.1}ms dino32={shape_ms:.1}ms commit+save={commit_ms:.1}ms"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore]
    fn bench_stage_b_rtx4060_optimized() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");

        let real_st = StorageEngine::open(data_dir.clone()).expect("open real data");
        let conn = real_st.conn.lock().unwrap();
        let mut stmt = conn
            .prepare("SELECT pak_offset, pak_len FROM photos WHERE pak_len > 0 ORDER BY pak_offset ASC LIMIT 256")
            .unwrap();
        let rows: Vec<(i64, i64)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .flatten()
            .collect();
        drop(stmt);
        drop(conn);

        let mut samples = Vec::with_capacity(256);
        for (off, len) in rows {
            if let Some(b) = real_st.pack.read_slice(off as u64, len as u64) {
                samples.push(b);
            }
        }
        assert!(!samples.is_empty());
        while samples.len() < 256 {
            samples.push(samples[samples.len() % samples.len()].clone());
        }
        drop(real_st);

        let tmp = std::env::temp_dir().join(format!("assetlens_stageb_opt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let tmp_st = Arc::new(StorageEngine::open(tmp.clone()).unwrap());
        let clip = Arc::new(ClipEngine::load(&models_dir, &tmp).expect("load CLIP"));
        let shape16 = Arc::new(
            shape::ShapeEngine::load_with_fp16(&models_dir, true)
                .ok()
                .flatten()
                .expect("load DINOv2 FP16"),
        );
        println!("OPT ShapeEngine device_label={}", shape16.device_label);
        let _ = tmp_st.ensure_shape_index(&shape16.meta.model_id, shape16.meta.dim);

        for (ci, chunk) in samples.chunks(32).enumerate() {
            let batch: Vec<storage::IngestRecord> = chunk
                .iter()
                .enumerate()
                .map(|(i, bytes)| {
                    let idx = ci * 32 + i;
                    storage::IngestRecord {
                        chat_id: -888,
                        msg_id: (idx + 1) as i64,
                        channel_title: "BenchOpt".into(),
                        channel_username: "benchopt".into(),
                        caption: format!("3D asset opt {idx}"),
                        category: String::new(),
                        created_at: 1700000000 + idx as i64,
                        dhash_u64: 0,
                        jpeg_bytes: bytes.clone(),
                        grouped_id: None,
                    }
                })
                .collect();
            tmp_st.commit_downloaded_batch(batch).unwrap();
        }
        tmp_st.remap_pack().unwrap();

        // Warmup fixed BS=16 tensor shapes for CLIP & DINOv2 FP16
        let warm_clip = vec![0.0f32; 16 * inference::CLIP_ITEM_FLOATS];
        let _ = clip.encode_prepped_flat(&warm_clip, 16, 16).unwrap();
        let warm_sh = vec![0.0f32; 16 * shape16.item_floats()];
        let _ = shape16.encode_prepped_flat(&warm_sh, 16, 16).unwrap();

        // Check isolated CLIP BS=16 & DINOv2 FP16 BS=16 on 128 items first
        let decoded_imgs: Vec<image::DynamicImage> = samples[..128]
            .iter()
            .filter_map(|b| image::load_from_memory(b).ok())
            .collect();
        let mut clip16_ms = 0.0;
        let mut dino16_ms = 0.0;
        let mut cbuf = vec![0.0f32; 16 * inference::CLIP_ITEM_FLOATS];
        let mut sbuf = vec![0.0f32; 16 * shape16.item_floats()];
        for ch in decoded_imgs.chunks(16) {
            for (i, im) in ch.iter().enumerate() {
                inference::fill_3views_into(im, &mut cbuf[i * inference::CLIP_ITEM_FLOATS..]);
                shape16.fill_2views_into(im, false, false, &mut sbuf[i * shape16.item_floats()..]);
            }
            let t0 = std::time::Instant::now();
            let _ = clip.encode_prepped_flat(&cbuf, ch.len(), 16).unwrap();
            clip16_ms += t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = std::time::Instant::now();
            let _ = shape16.encode_prepped_flat(&sbuf, ch.len(), 16).unwrap();
            dino16_ms += t1.elapsed().as_secs_f64() * 1000.0;
        }
        println!(
            "OPT_COMPONENTS_128 (BS=16): clip={clip16_ms:.1}ms ({:.2} img/s) dino16={dino16_ms:.1}ms ({:.2} img/s)",
            128.0 / (clip16_ms / 1000.0),
            128.0 / (dino16_ms / 1000.0)
        );

        // End-to-end overlapped 3-stage pipeline across 256 items
        let idx_state = Arc::new(CatalogIndexState::default());
        idx_state.running.store(true, Ordering::SeqCst);
        let t_pipe = std::time::Instant::now();
        run_stage_b_pipeline(&tmp_st, &clip, Some(&shape16), &idx_state, 16, 8);
        let pipe_ms = t_pipe.elapsed().as_secs_f64() * 1000.0;
        let committed = idx_state.done.load(Ordering::Relaxed);
        let ips = 256.0 / (pipe_ms / 1000.0);
        let h400k = 400_000.0 / ips / 3600.0;
        println!(
            "OPT_STAGE_B_256 (BS=16 overlapped + DINOv2-FP16): total={pipe_ms:.1}ms committed={committed} ({ips:.2} img/s | 400k={h400k:.2}h)"
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore]
    fn bench_nvrtx_vs_directml_256() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");
        let gpu = gpu_probe::probe_gpu();
        println!("GPU_PROBE: {}", gpu.summary_line());

        let nvidia_vram_mb = || -> u64 {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .and_then(|s| s.lines().next().and_then(|l| l.trim().parse::<u64>().ok()))
                .unwrap_or(0)
        };
        let dir_bytes = |p: &Path| -> u64 {
            let mut sum = 0u64;
            if let Ok(rd) = fs::read_dir(p) {
                for ent in rd.flatten() {
                    if let Ok(md) = ent.metadata() {
                        sum += md.len();
                    }
                }
            }
            sum
        };
        let dot_cos = |a: &[f32], b: &[f32]| -> f32 {
            let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f32>() / (na * nb)
        };

        let real_st = StorageEngine::open(data_dir.clone()).expect("open real data");
        let conn = real_st.conn.lock().unwrap();
        let mut stmt = conn
            .prepare("SELECT pak_offset, pak_len FROM photos WHERE pak_len > 0 ORDER BY pak_offset ASC LIMIT 256")
            .unwrap();
        let rows: Vec<(i64, i64)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .flatten()
            .collect();
        drop(stmt);
        drop(conn);

        let mut samples = Vec::with_capacity(256);
        for (off, len) in rows {
            if let Some(b) = real_st.pack.read_slice(off as u64, len as u64) {
                samples.push(b);
            }
        }
        assert!(!samples.is_empty());
        while samples.len() < 256 {
            samples.push(samples[samples.len() % samples.len()].clone());
        }
        drop(real_st);
        let decoded_128: Vec<image::DynamicImage> = samples[..128]
            .iter()
            .filter_map(|b| image::load_from_memory(b).ok())
            .collect();

        let seed_tmp = |tag: &str| -> (PathBuf, Arc<StorageEngine>) {
            let tmp = std::env::temp_dir().join(format!("assetlens_ep_{tag}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&tmp);
            let st = Arc::new(StorageEngine::open(tmp.clone()).unwrap());
            for (ci, chunk) in samples.chunks(32).enumerate() {
                let batch: Vec<storage::IngestRecord> = chunk
                    .iter()
                    .enumerate()
                    .map(|(i, bytes)| {
                        let idx = ci * 32 + i;
                        storage::IngestRecord {
                            chat_id: -901,
                            msg_id: (idx + 1) as i64,
                            channel_title: "BenchEP".into(),
                            channel_username: "benchep".into(),
                            caption: format!("3D chair sofa {idx}"),
                            category: String::new(),
                            created_at: 1700000000 + idx as i64,
                            dhash_u64: 0,
                            jpeg_bytes: bytes.clone(),
                            grouped_id: None,
                        }
                    })
                    .collect();
                st.commit_downloaded_batch(batch).unwrap();
            }
            st.remap_pack().unwrap();
            (tmp, st)
        };

        // 1. DirectML Baseline (use_nvrtx = false)
        let (tmp_dml, st_dml) = seed_tmp("dml");
        let clip_dml = Arc::new(ClipEngine::load_with_ep(&models_dir, &tmp_dml, None, false).expect("CLIP DML"));
        let shape_dml = Arc::new(
            shape::ShapeEngine::load_with_ep(&models_dir, None, true, false, Some(true))
                .ok()
                .flatten()
                .expect("Shape DML"),
        );
        let _ = st_dml.ensure_shape_index(&shape_dml.meta.model_id, shape_dml.meta.dim);
        println!(
            "DML LOADED: clip='{}' shape='{}' vram={}MB",
            clip_dml.device_label, shape_dml.device_label, nvidia_vram_mb()
        );

        let mut cbuf = vec![0.0f32; 16 * inference::CLIP_ITEM_FLOATS];
        let mut sbuf = vec![0.0f32; 16 * shape_dml.item_floats()];
        // Warmup DML
        let _ = clip_dml.encode_prepped_flat(&cbuf, 16, 16).unwrap();
        let _ = shape_dml.encode_prepped_flat(&sbuf, 16, 16).unwrap();
        let _ = shape_dml.cutout_rgb_image(&decoded_128[0], 336);

        let mut dml_clip_ref: Vec<Vec<f32>> = Vec::with_capacity(32);
        let mut dml_dino_ref: Vec<Vec<f32>> = Vec::with_capacity(32);
        let mut dml_clip_ms = 0.0;
        let mut dml_dino_ms = 0.0;
        for (ci, ch) in decoded_128.chunks(16).enumerate() {
            for (i, im) in ch.iter().enumerate() {
                inference::fill_3views_into(im, &mut cbuf[i * inference::CLIP_ITEM_FLOATS..]);
                shape_dml.fill_2views_into(im, false, false, &mut sbuf[i * shape_dml.item_floats()..]);
            }
            let t0 = std::time::Instant::now();
            let cv = clip_dml.encode_prepped_flat(&cbuf, ch.len(), 16).unwrap();
            dml_clip_ms += t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = std::time::Instant::now();
            let dv = shape_dml.encode_prepped_flat(&sbuf, ch.len(), 16).unwrap();
            dml_dino_ms += t1.elapsed().as_secs_f64() * 1000.0;
            if ci < 2 {
                dml_clip_ref.extend(cv);
                dml_dino_ref.extend(dv);
            }
        }
        let tb_dml = std::time::Instant::now();
        let mut dml_cut_ok = 0usize;
        for im in &decoded_128[..8] {
            if shape_dml.cutout_rgb_image(im, 336).is_some() {
                dml_cut_ok += 1;
            }
        }
        let dml_bi_ms = tb_dml.elapsed().as_secs_f64() * 1000.0 / 8.0;
        let idx_dml = Arc::new(CatalogIndexState::default());
        idx_dml.running.store(true, Ordering::SeqCst);
        let t_p1 = std::time::Instant::now();
        run_stage_b_pipeline(&st_dml, &clip_dml, Some(&shape_dml), &idx_dml, 16, 8);
        let dml_pipe_ms = t_p1.elapsed().as_secs_f64() * 1000.0;
        let dml_vram = nvidia_vram_mb();
        println!(
            "DML_WARM: clip={:.2} img/s | dino={:.2} img/s | birefnet={:.1}ms/img ({dml_cut_ok}/8) | \
             stage_b_256={:.2} img/s ({:.2}h/400k) | vram={dml_vram}MB",
            128.0 / (dml_clip_ms / 1000.0),
            128.0 / (dml_dino_ms / 1000.0),
            dml_bi_ms,
            256.0 / (dml_pipe_ms / 1000.0),
            400_000.0 / (256.0 / (dml_pipe_ms / 1000.0)) / 3600.0,
        );
        drop(shape_dml);
        drop(clip_dml);
        let _ = fs::remove_dir_all(&tmp_dml);

        // 2. TensorRT-RTX (`use_nvrtx = true`, persisting engines in `data/trt_cache`)
        let trt_cache = data_dir.join("trt_cache");
        let _ = fs::create_dir_all(&trt_cache);
        let (tmp_nv, st_nv) = seed_tmp("nvrtx");

        let t_jit_clip = std::time::Instant::now();
        let clip_nv = Arc::new(ClipEngine::load_with_ep(&models_dir, &tmp_nv, Some(&trt_cache), true).expect("CLIP NVRTX"));
        let jit_clip_s = t_jit_clip.elapsed().as_secs_f64();

        let t_jit_dino = std::time::Instant::now();
        let shape_nv = Arc::new(
            shape::ShapeEngine::load_with_ep(&models_dir, Some(&trt_cache), true, true, Some(true))
                .ok()
                .flatten()
                .expect("Shape NVRTX"),
        );
        let jit_dino_s = t_jit_dino.elapsed().as_secs_f64();

        // Warmup BS=16 shapes (first-run engine build if dynamic shape triggers compile)
        let t_w1 = std::time::Instant::now();
        let _ = clip_nv.encode_prepped_flat(&cbuf, 16, 16).unwrap();
        let jit_clip_run_s = t_w1.elapsed().as_secs_f64();

        let t_w2 = std::time::Instant::now();
        let _ = shape_nv.encode_prepped_flat(&sbuf, 16, 16).unwrap();
        let jit_dino_run_s = t_w2.elapsed().as_secs_f64();

        let t_jit_bi = std::time::Instant::now();
        let _ = shape_nv.cutout_rgb_image(&decoded_128[0], 336);
        let jit_bi_s = t_jit_bi.elapsed().as_secs_f64();

        println!(
            "NVRTX_LOADED: clip='{}' shape='{}' | JIT_BUILD: clip_load={jit_clip_s:.2}s+run={jit_clip_run_s:.2}s \
             dino_load={jit_dino_s:.2}s+run={jit_dino_run_s:.2}s birefnet={jit_bi_s:.2}s",
            clip_nv.device_label, shape_nv.device_label
        );

        let _ = st_nv.ensure_shape_index(&shape_nv.meta.model_id, shape_nv.meta.dim);
        let mut nv_clip_vecs: Vec<Vec<f32>> = Vec::with_capacity(32);
        let mut nv_dino_vecs: Vec<Vec<f32>> = Vec::with_capacity(32);
        let mut nv_clip_ms = 0.0;
        let mut nv_dino_ms = 0.0;
        for (ci, ch) in decoded_128.chunks(16).enumerate() {
            for (i, im) in ch.iter().enumerate() {
                inference::fill_3views_into(im, &mut cbuf[i * inference::CLIP_ITEM_FLOATS..]);
                shape_nv.fill_2views_into(im, false, false, &mut sbuf[i * shape_nv.item_floats()..]);
            }
            let t0 = std::time::Instant::now();
            let cv = clip_nv.encode_prepped_flat(&cbuf, ch.len(), 16).unwrap();
            nv_clip_ms += t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = std::time::Instant::now();
            let dv = shape_nv.encode_prepped_flat(&sbuf, ch.len(), 16).unwrap();
            nv_dino_ms += t1.elapsed().as_secs_f64() * 1000.0;
            if ci < 2 {
                nv_clip_vecs.extend(cv);
                nv_dino_vecs.extend(dv);
            }
        }
        let tb_nv = std::time::Instant::now();
        let mut nv_cut_ok = 0usize;
        for im in &decoded_128[..8] {
            if shape_nv.cutout_rgb_image(im, 336).is_some() {
                nv_cut_ok += 1;
            }
        }
        let nv_bi_ms = tb_nv.elapsed().as_secs_f64() * 1000.0 / 8.0;

        let idx_nv = Arc::new(CatalogIndexState::default());
        idx_nv.running.store(true, Ordering::SeqCst);
        let t_p2 = std::time::Instant::now();
        run_stage_b_pipeline(&st_nv, &clip_nv, Some(&shape_nv), &idx_nv, 16, 8);
        let nv_pipe_ms = t_p2.elapsed().as_secs_f64() * 1000.0;
        let nv_vram = nvidia_vram_mb();
        let cache_mb = dir_bytes(&trt_cache) as f64 / (1024.0 * 1024.0);

        let c_cos: Vec<f32> = dml_clip_ref.iter().zip(nv_clip_vecs.iter()).map(|(a, b)| dot_cos(a, b)).collect();
        let d_cos: Vec<f32> = dml_dino_ref.iter().zip(nv_dino_vecs.iter()).map(|(a, b)| dot_cos(a, b)).collect();
        let c_min = c_cos.iter().copied().fold(f32::INFINITY, f32::min);
        let c_mean = c_cos.iter().sum::<f32>() / c_cos.len().max(1) as f32;
        let d_min = d_cos.iter().copied().fold(f32::INFINITY, f32::min);
        let d_mean = d_cos.iter().sum::<f32>() / d_cos.len().max(1) as f32;

        println!(
            "NVRTX_WARM: clip={:.2} img/s | dino={:.2} img/s | birefnet={:.1}ms/img ({nv_cut_ok}/8) | \
             stage_b_256={:.2} img/s ({:.2}h/400k) | vram={nv_vram}MB | trt_cache={cache_mb:.1}MB",
            128.0 / (nv_clip_ms / 1000.0),
            128.0 / (nv_dino_ms / 1000.0),
            nv_bi_ms,
            256.0 / (nv_pipe_ms / 1000.0),
            400_000.0 / (256.0 / (nv_pipe_ms / 1000.0)) / 3600.0,
        );
        println!(
            "PARITY_VS_DML: CLIP cos min={c_min:.6} mean={c_mean:.6} | DINOv2 cos min={d_min:.6} mean={d_mean:.6}"
        );
        let _ = fs::remove_dir_all(&tmp_nv);
    }

    #[test]
    #[ignore]
    fn diag_nvrtx_jit() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");
        let trt_cache = data_dir.join("trt_cache");
        let _ = fs::create_dir_all(&trt_cache);

        let filter = std::env::var("ASSETLENS_NVRTX_MODEL").unwrap_or_default().to_lowercase();
        let env = inference::shared_ort_env().expect("ort env");
        let tests = [
            (
                "BiRefNet-FP16",
                models_dir.join("shape/birefnet-lite-512/model.fp16.onnx"),
                "input_image",
                [1usize, 3, 512, 512],
                "output_image",
                None,
            ),
            (
                "DINOv2-FP16",
                models_dir.join("shape/dinov2-with-registers-large/model.fp16.onnx"),
                "pixel_values",
                [32usize, 3, 224, 224],
                "last_hidden_state",
                Some(("pixel_values:2x3x224x224", "pixel_values:32x3x224x224", "pixel_values:32x3x224x224")),
            ),
            (
                "CLIP-336",
                models_dir.join("clip_vit_l14_336_vision.onnx"),
                "pixel_values",
                [48usize, 3, 336, 336],
                "image_embeds",
                Some(("pixel_values:3x3x336x336", "pixel_values:48x3x336x336", "pixel_values:48x3x336x336")),
            ),
        ];
        for (label, path, in_name, shape, out_name, prof) in tests {
            if !filter.is_empty() && !label.to_lowercase().contains(&filter) {
                continue;
            }
            eprintln!("[DIAG_NVRTX] loading {label} ({})...", path.display());
            let t0 = std::time::Instant::now();
            match inference::build_session_with_ep_profile(env, &path, Some(&trt_cache), true, prof) {
                Ok((mut sess, ep)) => {
                    let load_s = t0.elapsed().as_secs_f64();
                    eprintln!("[DIAG_NVRTX] {label} EP='{ep}' load={load_s:.2}s; running warmup {:?}...", shape);
                    let n_floats: usize = shape.iter().product();
                    let buf = vec![0.0f32; n_floats];
                    let t1 = std::time::Instant::now();
                    let first_res = {
                        let tensor = ort::value::TensorRef::from_array_view((shape, buf.as_slice())).unwrap();
                        sess.run(ort::inputs![in_name => tensor]).map(|outs| {
                            outs[out_name]
                                .try_extract_tensor::<f32>()
                                .map(|(s, _)| s.to_vec())
                                .unwrap_or_default()
                        })
                    };
                    let run1_s = t1.elapsed().as_secs_f64();
                    match first_res {
                        Ok(oshape) => {
                            let t2 = std::time::Instant::now();
                            let tensor2 = ort::value::TensorRef::from_array_view((shape, buf.as_slice())).unwrap();
                            let _ = sess.run(ort::inputs![in_name => tensor2]).unwrap();
                            let run2_ms = t2.elapsed().as_secs_f64() * 1000.0;
                            eprintln!("[DIAG_NVRTX] {label} OK! ep={ep} out_shape={oshape:?} load={load_s:.2}s run1={run1_s:.2}s warm_run2={run2_ms:.1}ms");
                        }
                        Err(e) => {
                            eprintln!("[DIAG_NVRTX] {label} RUN ERR (ep={ep}): {e}");
                        }
                    }
                    drop(sess);
                }
                Err(e) => {
                    eprintln!("[DIAG_NVRTX] {label} LOAD ERR: {e}");
                }
            }
        }
        let cache_bytes: u64 = fs::read_dir(&trt_cache)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.metadata().ok())
            .map(|m| m.len())
            .sum();
        eprintln!("[DIAG_NVRTX] trt_cache total_mb={:.2}", cache_bytes as f64 / (1024.0 * 1024.0));
    }

    #[test]
    fn test_ui_toggles_enter_search_and_title_case_contracts() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let html = fs::read_to_string(root.join("ui").join("index.html")).expect("read ui/index.html");
        assert!(html.contains("id=\"autoUpdateBtn\""), "Auto Update toggle must exist");
        assert!(html.contains("id=\"autoIndexBtn\""), "Auto Index toggle must exist");
        assert!(!html.contains("id=\"downloadGroupsBtn\""), "Manual Download button must be removed");
        assert!(!html.contains("id=\"indexCatalogBtn\""), "Manual Index button must be removed");
        assert!(html.contains("e.isComposing || e.keyCode === 229"), "Enter handler must guard IME composition");
        assert!(html.contains("bindEnterSearch(document.getElementById(\"textRefine\")"), "Main search must use bindEnterSearch");
        assert!(html.contains("bindEnterSearch(document.getElementById(\"libSearchInput\")"), "Library search must use bindEnterSearch");
        for acr in ["[\"3d\", \"3D\"]", "[\"qr\", \"QR\"]", "[\"api\", \"API\"]", "[\"gpu\", \"GPU\"]", "[\"onnx\", \"ONNX\"]", "[\"vram\", \"VRAM\"]", "[\"clip\", \"CLIP\"]"] {
            assert!(html.contains(acr), "Title Case preserve map missing {acr}");
        }
        assert!(html.contains("Auto Download: Off") && html.contains("Auto Download: On"));
        assert!(html.contains("Auto Analyze: Off") && html.contains("Auto Analyze: On"));
        assert!(!html.contains("Indexed (768-d)"), "Technical 768-d label must be removed");
        assert!(!html.contains("Reposts collapsed"), "Legacy Reposts collapsed writer must be removed");
        assert!(!html.contains("id=\"syncActivityBadge\""), "Blue activity pill badge must be removed");
        assert!(html.contains("id=\"syncSessionVal\"") && html.contains("id=\"syncDupVal\"") && html.contains("id=\"syncPendingVal\""));
        assert!(!html.contains("synced_groups: []"), "/api/stats must return live synced_groups from list_channels");
        assert!(!html.contains("✓ ${"), "Green checkmark prefix must be removed from group pills");
        assert!(html.contains("id=\"tgEditKeysBtn\"") && html.contains("btn btn-primary btn-sm hidden"), "Edit Keys button must use primary blue style");
    }

    #[test]
    fn test_one_time_unticked_totals_cleanup_is_idempotent_and_preserves_media() {
        let tmp = std::env::temp_dir().join(format!("assetlens_unticked_cleanup_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let st = StorageEngine::open(tmp.clone()).unwrap();

        // Ticked group -1001 and unticked group -1002 both have cached totals + downloaded media
        st.update_channel_total(-1001, "Ticked", "ticked", 500).unwrap();
        st.update_channel_total(-1002, "Unticked", "unticked", 900).unwrap();
        st.commit_downloaded_batch(vec![storage::IngestRecord {
            chat_id: -1002,
            msg_id: 77,
            channel_title: "Unticked".into(),
            channel_username: "unticked".into(),
            caption: "Lamp".into(),
            category: String::new(),
            created_at: 1700000000,
            dhash_u64: 0,
            jpeg_bytes: vec![1, 2, 3],
            grouped_id: None,
        }])
        .unwrap();

        fs::write(
            tmp.join("settings.json"),
            serde_json::to_string_pretty(&serde_json::json!({ "selected_group_ids": [-1001i64] })).unwrap(),
        )
        .unwrap();

        let cleared_first = run_one_time_unticked_totals_cleanup(&tmp, &st);
        assert_eq!(cleared_first, 1);

        let chs = st.list_channels().unwrap();
        let c1 = chs.iter().find(|c| c.chat_id == -1001).unwrap();
        let c2 = chs.iter().find(|c| c.chat_id == -1002).unwrap();
        assert_eq!(c1.total_in_telegram, 500);
        assert_eq!(c2.total_in_telegram, 0, "unticked group total must be cleared");
        assert_eq!(c2.count, 1, "downloaded media must be preserved");

        // Second run must be a no-op (flag persisted)
        st.update_channel_total(-1002, "Unticked", "unticked", 123).unwrap();
        let cleared_second = run_one_time_unticked_totals_cleanup(&tmp, &st);
        assert_eq!(cleared_second, 0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_persistent_auto_toggles_settings_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("assetlens_settings_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let p = tmp.join("settings.json");
        let patch = serde_json::json!({ "auto_update": true, "auto_index": true });
        fs::write(&p, serde_json::to_string_pretty(&patch).unwrap()).unwrap();
        let loaded: serde_json::Value = serde_json::from_str(&fs::read_to_string(&p).unwrap()).unwrap();
        assert_eq!(loaded.get("auto_update").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(loaded.get("auto_index").and_then(|v| v.as_bool()), Some(true));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore]
    fn bench_clip_dinov2_m_vs_x_parity() {
        use image::imageops::FilterType;
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");
        let real_st = StorageEngine::open(data_dir.clone()).expect("open real data");

        let mut imgs: Vec<image::DynamicImage> = Vec::with_capacity(80);
        for uid in 1..=600i64 {
            if let Some(b) = real_st.get_thumb_bytes(uid) {
                if let Ok(im) = image::load_from_memory(&b) {
                    if im.width().max(im.height()) >= 600 {
                        imgs.push(im);
                        if imgs.len() >= 80 {
                            break;
                        }
                    }
                }
            }
        }
        assert!(imgs.len() >= 40, "need >= 40 >=600px images in data/thumbs.pak, got {}", imgs.len());
        let n = imgs.len();

        let reencode_max_edge = |im: &image::DynamicImage, max_edge: u32| -> image::DynamicImage {
            let (w, h) = (im.width(), im.height());
            let resized = if w.max(h) > max_edge {
                im.resize(max_edge, max_edge, FilterType::Triangle)
            } else {
                im.clone()
            };
            let mut buf = Vec::new();
            let _ = resized.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Jpeg);
            image::load_from_memory(&buf).unwrap_or(resized)
        };

        let imgs_x: Vec<image::DynamicImage> = imgs.iter().map(|im| reencode_max_edge(im, 800)).collect();
        let imgs_m: Vec<image::DynamicImage> = imgs.iter().map(|im| reencode_max_edge(im, 320)).collect();

        let tmp = std::env::temp_dir().join(format!("assetlens_parity_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let clip = ClipEngine::load(&models_dir, &tmp).expect("load CLIP");
        let shape = shape::ShapeEngine::load(&models_dir).ok().flatten().expect("load DINOv2");

        let embed_clip_all = |list: &[image::DynamicImage]| -> Vec<Vec<f32>> {
            let mut out = Vec::with_capacity(list.len());
            for ch in list.chunks(8) {
                let refs: Vec<&image::DynamicImage> = ch.iter().collect();
                out.extend(clip.encode_images_from_decoded(&refs).unwrap());
            }
            out
        };
        let embed_shape_all = |list: &[image::DynamicImage]| -> Vec<Vec<f32>> {
            let mut out = Vec::with_capacity(list.len());
            for ch in list.chunks(8) {
                let refs: Vec<&image::DynamicImage> = ch.iter().collect();
                out.extend(shape.encode_images_batch(&refs, false, false).unwrap());
            }
            out
        };

        let c_orig = embed_clip_all(&imgs);
        let c_x = embed_clip_all(&imgs_x);
        let c_m = embed_clip_all(&imgs_m);
        let d_orig = embed_shape_all(&imgs);
        let d_x = embed_shape_all(&imgs_x);
        let d_m = embed_shape_all(&imgs_m);

        let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() };
        let mean_cos = |va: &[Vec<f32>], vb: &[Vec<f32>]| -> f64 {
            va.iter().zip(vb.iter()).map(|(a, b)| f64::from(dot(a, b))).sum::<f64>() / va.len() as f64
        };
        let top10_overlap = |queries: &[Vec<f32>], gallery: &[Vec<f32>], ref_vecs: &[Vec<f32>]| -> f64 {
            let mut sum_ov = 0.0;
            for q_idx in 0..queries.len() {
                let top_k = |q: &[f32]| -> std::collections::HashSet<usize> {
                    let mut scored: Vec<(usize, f32)> = gallery
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != q_idx)
                        .map(|(i, g)| (i, dot(q, g)))
                        .collect();
                    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    scored.into_iter().take(10).map(|(i, _)| i).collect()
                };
                let a = top_k(&queries[q_idx]);
                let b = top_k(&ref_vecs[q_idx]);
                sum_ov += a.intersection(&b).count() as f64 / 10.0;
            }
            sum_ov / queries.len() as f64
        };

        println!(
            "PARITY_CLIP (n={n}): cos(orig,x)={:.5} cos(orig,m)={:.5} cos(x,m)={:.5} | top10_ov(x vs orig)={:.3} top10_ov(m vs orig)={:.3}",
            mean_cos(&c_orig, &c_x),
            mean_cos(&c_orig, &c_m),
            mean_cos(&c_x, &c_m),
            top10_overlap(&c_x, &c_orig, &c_orig),
            top10_overlap(&c_m, &c_orig, &c_orig),
        );
        println!(
            "PARITY_DINOv2 (n={n}, input_size={}): cos(orig,x)={:.5} cos(orig,m)={:.5} cos(x,m)={:.5} | top10_ov(x vs orig)={:.3} top10_ov(m vs orig)={:.3}",
            shape.meta.input_size,
            mean_cos(&d_orig, &d_x),
            mean_cos(&d_orig, &d_m),
            mean_cos(&d_x, &d_m),
            top10_overlap(&d_x, &d_orig, &d_orig),
            top10_overlap(&d_m, &d_orig, &d_orig),
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_auto_settings_and_hardware_profile_invariance() {
        let tmp = std::env::temp_dir().join(format!("assetlens_hwprof_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let gpu = gpu_probe::classify_gpu_profile("RTX 4060".into(), 0x10de, 7957, 16300, true, true);
        let initial_fp16 = gpu_probe::load_use_fp16_shape_for_gpu(&tmp, &gpu);
        assert!(initial_fp16);

        let settings_path = tmp.join("settings.json");
        fs::write(
            &settings_path,
            r#"{"auto_update":true,"auto_index":true,"hardware_profile":"eco","selected_group_ids":[-100123]}"#,
        )
        .unwrap();
        let cfg = gpu_probe::effective_stage_b_config(&tmp, &gpu);
        assert_eq!(cfg.mode, gpu_probe::HardwareProfileMode::Eco);
        assert_eq!(cfg.batch_size, 2);
        assert!(cfg.sequential_load);
        assert!(cfg.eco_mode);
        assert_eq!(
            gpu_probe::load_use_fp16_shape_for_gpu(&tmp, &gpu),
            initial_fp16,
            "hardware profile must not change model precision defaults"
        );

        fs::write(&settings_path, r#"{"hardware_profile":"high","photo_thumb_mode":"x"}"#).unwrap();
        let cfg_hi = gpu_probe::effective_stage_b_config(&tmp, &gpu);
        assert_eq!(cfg_hi.mode, gpu_probe::HardwareProfileMode::High);
        assert_eq!(cfg_hi.batch_size, 16);
        assert!(!cfg_hi.eco_mode);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_stop_flags_and_key_deletion_reset() {
        let tmp = std::env::temp_dir().join(format!("assetlens_tg_stop_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let pool = TelegramPool::new(&tmp);
        pool.save_config(123456, "0123456789abcdef0123456789abcdef").unwrap();
        assert_eq!(pool.load_config().0, 123456);

        pool.sync_running.store(true, Ordering::SeqCst);
        pool.stop_sync();
        assert!(pool.cancel_requested.load(Ordering::SeqCst));
        assert_eq!(pool.current_phase(), "stopping");

        pool.delete_config().unwrap();
        let (aid, ahash) = pool.load_config();
        assert_eq!(aid, 0);
        assert!(ahash.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_shape_only_pure_shape_ranking_without_clip() {
        let tmp = std::env::temp_dir().join(format!("assetlens_shape_only_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let st = StorageEngine::open(tmp.clone()).unwrap();
        st.ensure_shape_index("dinov2-test", 4).unwrap();

        // Item 1 matches query shape strongly [1,0,0,0] but differs in CLIP [0,1,0,...]
        // Item 2 has orthogonal shape [0,1,0,0]
        let mut c1 = vec![0.0f32; 768];
        c1[1] = 1.0;
        let mut c2 = vec![0.0f32; 768];
        c2[0] = 1.0;
        let rec1 = storage::IngestRecord {
            chat_id: 100,
            msg_id: 1,
            channel_title: "t".into(),
            channel_username: "t".into(),
            caption: "bulky chair".into(),
            category: "Furniture::Arm chair".into(),
            created_at: 1,
            dhash_u64: 11,
            jpeg_bytes: vec![0xff, 0xd8, 0xff],
            grouped_id: None,
        };
        let rec2 = storage::IngestRecord {
            chat_id: 100,
            msg_id: 2,
            channel_title: "t".into(),
            channel_username: "t".into(),
            caption: "small chair".into(),
            category: "Furniture::Chair".into(),
            created_at: 2,
            dhash_u64: 22,
            jpeg_bytes: vec![0xff, 0xd8, 0xff],
            grouped_id: None,
        };
        st.commit_batch_with_shapes(vec![
            (rec1, c1, Some(vec![1.0, 0.0, 0.0, 0.0])),
            (rec2, c2, Some(vec![0.0, 1.0, 0.0, 0.0])),
        ])
        .unwrap();

        // Shape-Only (clip_vec = None): must return Item 1 ranked #1 by pure shape similarity
        let res = st
            .search_image_dual(None, Some(&[1.0, 0.0, 0.0, 0.0]), "", "all", "auto", 10, &[], &[])
            .unwrap();
        assert!(!res.is_empty());
        assert_eq!(res[0].msg_id, 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore]
    fn diag_text_search_open_vocab() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");
        let tmp = std::env::temp_dir().join(format!("assetlens_openvocab_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let storage = StorageEngine::open(data_dir).expect("open real data");
        let clip = ClipEngine::load(&models_dir, &tmp).expect("load CLIP");
        let t_mine = std::time::Instant::now();
        let captions = storage.load_indexed_captions().expect("load captions");
        clip.refresh_sibling_lexicon(&captions);
        let mine_ms = t_mine.elapsed().as_secs_f64() * 1000.0;
        let (head_cnt, cap_cnt) = clip.lexicon_stats();
        println!(
            "LEXICON_BUILT: {} heads mined from {} non-empty canonical captions in {:.1}ms",
            head_cnt, cap_cnt, mine_ms
        );
        println!("TOP_MINED_HEADS: {:?}", clip.lexicon_top_heads(15));

        let queries = [
            // Known cases
            "chair",
            "arm chair",
            "bar chair",
            "table",
            "car",
            "truck",
            "suv",
            "van",
            // Unlisted DB-mined categories
            "floor lamp",
            "pendant lamp",
            "table lamp",
            "coffee machine",
            "washing machine",
            "indoor plant",
            "kids bed",
            "modular sofa",
        ];

        for q in queries {
            let q_vec = clip.encode_text(q).expect("encode text");
            let base_results = storage.search_hybrid(Some(&q_vec), q, "all", 50, &[], &[]).expect("search");

            let t_cold = std::time::Instant::now();
            let (after_results, plan_opt) =
                rerank_contrastive_results(&storage, &clip, q, base_results.clone()).expect("rerank cold");
            let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

            let t_warm = std::time::Instant::now();
            let _ = rerank_contrastive_results(&storage, &clip, q, base_results.clone()).expect("rerank warm");
            let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

            let negs_desc = plan_opt
                .as_ref()
                .map(|p| format!("{:?} (hits={}, misses={})", p.neg_phrases, p.cache_hits, p.cache_misses))
                .unwrap_or_else(|| "NONE (broad/unsplit)".to_string());
            println!(
                "=== QUERY: \"{}\" | negs={} | cold={:.2}ms warm={:.2}ms ===",
                q, negs_desc, cold_ms, warm_ms
            );
            for i in 0..5 {
                let b_str = base_results.get(i).map(|r| {
                    let c: String = r.caption.replace(['\r', '\n'], " ").chars().take(42).collect();
                    format!("{:.1}% [{}] '{}'", r.similarity, r.category, c)
                }).unwrap_or_default();
                let a_str = after_results.get(i).map(|r| {
                    let c: String = r.caption.replace(['\r', '\n'], " ").chars().take(42).collect();
                    format!("{:.1}% [{}] '{}'", r.similarity, r.category, c)
                }).unwrap_or_default();
                println!("  #{}: BEFORE: {}  ==>  AFTER: {}", i + 1, b_str, a_str);
            }
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore]
    fn swarm_search_eval() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");
        let eval_tmp = std::env::var_os("ASSETLENS_TEST_OUT")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("assetlens_swarm_tmp"));
        let _ = fs::remove_dir_all(&eval_tmp);
        fs::create_dir_all(&eval_tmp).unwrap();

        let storage = StorageEngine::open(data_dir.clone()).expect("open read-only real data");
        let clip = ClipEngine::load(&models_dir, &eval_tmp).expect("load CLIP");
        let captions = storage.load_indexed_captions().expect("load captions");
        clip.refresh_sibling_lexicon(&captions);
        let shape_eng = match ShapeEngine::load_with_options(&models_dir, None, true) {
            Ok(Some(se)) => se,
            other => panic!("ShapeEngine load failed: {:?}", other.err()),
        };

        let is_match_item = |r: &SearchResultItem, good_cats: &[&str], good_kws: &[&str]| -> bool {
            let lc = r.category.to_lowercase();
            let lcap = r.caption.to_lowercase();
            good_cats.iter().any(|c| lc.contains(c))
                || (!lcap.is_empty() && good_kws.iter().any(|k| lcap.contains(k)))
        };

        // --- BUCKET A: 12 Parent Categories (mined from metadata.db) ---
        let parent_suite: &[(&str, &[&str], &[&str])] = &[
            ("chair", &["chair", "seating"], &["chair", "stool", "armchair", "стул", "кресло"]),
            ("table", &["table", "desk"], &["table", "desk", "стол", "консоль"]),
            ("sofa", &["sofa"], &["sofa", "couch", "sectional", "modular", "диван"]),
            ("bed", &["bed", "headboard"], &["bed", "headboard", "кровать", "تخت"]),
            ("lamp", &["lighting"], &["lamp", "light", "chandelier", "sconce", "торшер", "люстра"]),
            ("mirror", &["mirror"], &["mirror", "зеркало"]),
            ("plant", &["plants"], &["plant", "flower", "tree", "ficus", "monstera", "fern", "palma"]),
            ("desk", &["office furniture", "table", "dressing"], &["desk", "boss", "reception", "workstation"]),
            ("car", &["transport::ground"], &["car", "audi", "bmw", "mercedes", "ferrari", "porsche", "lexus", "toyota", "auto"]),
            ("cabinet", &["wardrobe", "sideboard", "rack", "kitchen"], &["cabinet", "wardrobe", "sideboard", "cupboard", "shelf", "commode", "vitrine"]),
            ("door", &["doors"], &["door", "gate", "дверь"]),
            ("vase", &["decorative set", "plants", "tableware", "miscellaneous"], &["vase", "pot", "ceramic", "pottery", "ваза"]),
        ];

        let mut p_hit1 = 0usize;
        let mut p_total_top5 = 0usize;
        let mut p_ok_top5 = 0usize;
        let mut p_empty_kept = 0usize;
        let mut p_ms_sum = 0.0f64;
        let mut p_fails = Vec::new();
        for &(q, cats, kws) in parent_suite {
            let t0 = std::time::Instant::now();
            let qv = encode_query_with_explicit_negs(&clip, q).unwrap();
            let res = storage.search_hybrid(qv.as_deref(), q, "all", 50, &[], &[]).unwrap();
            let (reranked, _) = rerank_contrastive_results(&storage, &clip, q, res).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            p_ms_sum += ms;
            let top5: Vec<&SearchResultItem> = reranked.iter().take(5).collect();
            if top5.first().is_some_and(|r| is_match_item(r, cats, kws)) {
                p_hit1 += 1;
            }
            let mut ok5 = 0usize;
            for r in &top5 {
                p_total_top5 += 1;
                if r.caption.trim().is_empty() {
                    p_empty_kept += 1;
                }
                if is_match_item(r, cats, kws) {
                    ok5 += 1;
                    p_ok_top5 += 1;
                }
            }
            if ok5 < 4 {
                p_fails.push(format!("{q} ({ok5}/5)"));
            }
        }
        println!(
            "\n[BUCKET_A_PARENTS] n={} Hit@1={}/{} ({:.1}%) P@5={}/{} ({:.1}%) empty_in_top5={} avg_ms={:.1}ms weak={:?}",
            parent_suite.len(),
            p_hit1, parent_suite.len(), 100.0 * p_hit1 as f64 / parent_suite.len() as f64,
            p_ok_top5, p_total_top5, 100.0 * p_ok_top5 as f64 / p_total_top5.max(1) as f64,
            p_empty_kept,
            p_ms_sum / parent_suite.len() as f64,
            p_fails
        );

        // --- BUCKET B: 18 Fine-Grained Subtype Pairs (BEFORE vs AFTER) ---
        // (query, good_cats, good_kws, bleed_words_explicitly_wrong)
        let subtype_suite: &[(&str, &[&str], &[&str], &[&str])] = &[
            ("bar chair", &["furniture::chair", "table + chair"], &["bar", "stool", "counter", "полубарн", "барн"], &["armchair", "#armchair", "office chair", "swivel", "sofa"]),
            ("arm chair", &["arm chair", "other soft seating"], &["armchair", "arm chair", "lounge", "accent chair", "кресл"], &["bar stool", "barstool", "counter stool", "office chair"]),
            ("dining chair", &["furniture::chair", "table + chair"], &["chair", "dining", "стул"], &["bar stool", "barstool", "armchair", "#armchair", "swivel", "office chair"]),
            ("office chair", &["office furniture", "furniture::chair", "other soft seating"], &["office", "swivel", "task", "desk", "ergonomic", "кресл"], &["bar stool", "counter stool", "dining chair"]),
            ("coffee table", &["furniture::table"], &["coffee", "magazine", "журналь", "low table", "round table"], &["dining table", "dinning", "dressing table", "console"]),
            ("dining table", &["furniture::table", "table + chair"], &["dining", "dinning", "dinner", "обеден"], &["coffee table", "bedside", "nightstand", "dressing table"]),
            ("side table", &["furniture::table", "furniture::bed"], &["side table", "bedside", "nightstand", "end table", "тумб"], &["dining table", "dinning"]),
            ("floor lamp", &["lighting::floor lamp"], &["floor", "standing", "торшер"], &["chandelier", "pendant", "table lamp", "wall lamp", "sconce"]),
            ("pendant lamp", &["pendant light", "ceiling lamp"], &["pendant", "chandelier", "hanging", "suspension", "люстр"], &["floor lamp", "table lamp", "desk lamp"]),
            ("table lamp", &["table lamp"], &["table lamp", "desk lamp", "bedside lamp", "настоль"], &["floor lamp", "chandelier", "pendant"]),
            ("wall lamp", &["wall light", "lighting::"], &["wall", "sconce", "бра"], &["floor lamp", "table lamp"]),
            ("coffee machine", &["kitchen appliance", "household appliance"], &["coffee", "espresso", "barista", "кофе"], &["washing machine", "laundry", "dryer"]),
            ("washing machine", &["household appliance"], &["washing", "laundry", "washer", "стираль", "لباسشویی"], &["coffee machine", "espresso"]),
            ("indoor plant", &["plants::indoor", "plants::"], &["indoor", "ficus", "monstera", "olive", "plant", "flower"], &["outdoor plant", "garden tree"]),
            ("outdoor plant", &["plants::outdoor", "plants::tree", "plants::"], &["outdoor", "garden", "shrub", "bush", "tree", "landscape", "plant"], &["indoor plant"]),
            ("kids bed", &["childroom", "bed"], &["kid", "child", "children", "bunk", "کودک", "تخت"], &["dining", "office"]),
            ("boss desk", &["office furniture", "table"], &["boss", "executive", "desk", "office", "manager"], &["coffee table", "bedside"]),
            ("modular sofa", &["furniture::sofa"], &["modular", "sectional", "corner", "sofa", "couch"], &["armchair", "dining chair", "bed"]),
            ("suv", &["transport::ground"], &["suv", "crossover", "4x4", "jeep", "q8", "model x", "4runner", "cactus", "atto", "tiguan", "cayenne", "range rover"], &["sedan", "ferrari", "truck", "van", "maverick"]),
        ];

        let eval_subtype_bucket = |use_rerank: bool| -> (usize, usize, usize, usize, usize, f64, Vec<String>) {
            let mut hit1 = 0usize;
            let mut ok5 = 0usize;
            let mut tot5 = 0usize;
            let mut bleed5 = 0usize;
            let mut ms_sum = 0.0f64;
            let mut fails = Vec::new();
            for &(q, cats, kws, bleeds) in subtype_suite {
                let qv = clip.encode_text(q).unwrap();
                let base = storage.search_hybrid(Some(&qv), q, "all", 50, &[], &[]).unwrap();
                let t0 = std::time::Instant::now();
                let final_res = if use_rerank {
                    rerank_contrastive_results(&storage, &clip, q, base).unwrap().0
                } else {
                    base
                };
                ms_sum += t0.elapsed().as_secs_f64() * 1000.0;
                let mut q_ok = 0usize;
                let mut q_bleed = 0usize;
                let mut bleed_names = Vec::new();
                for (i, r) in final_res.iter().take(5).enumerate() {
                    tot5 += 1;
                    let low_cap = r.caption.to_lowercase();
                    let is_bleed = !low_cap.is_empty() && bleeds.iter().any(|b| low_cap.contains(b));
                    let matched = !is_bleed && is_match_item(r, cats, kws);
                    if i == 0 && matched {
                        hit1 += 1;
                    }
                    if matched {
                        ok5 += 1;
                        q_ok += 1;
                    }
                    if is_bleed {
                        bleed5 += 1;
                        q_bleed += 1;
                        bleed_names.push(r.caption.replace(['\r', '\n'], " ").chars().take(36).collect::<String>());
                    }
                }
                if q_ok < 4 || q_bleed > 0 {
                    fails.push(format!("{q} (ok={q_ok}/5, bleed={q_bleed} {bleed_names:?})"));
                }
            }
            (hit1, ok5, tot5, bleed5, subtype_suite.len(), ms_sum / subtype_suite.len() as f64, fails)
        };

        let (bh1, bok, btot, bbleed, bn, _, bfails) = eval_subtype_bucket(false);
        // Prime cache first for warm latency check, also measure total cold pass
        let (ah1_cold, aok, atot, ableed, an, acold_ms, afails) = eval_subtype_bucket(true);
        let (_, _, _, _, _, awarm_ms, _) = eval_subtype_bucket(true);
        println!(
            "[BUCKET_B_BEFORE] n={} Hit@1={}/{} ({:.1}%) P@5={}/{} ({:.1}%) Bleed={}/{} ({:.1}%) weak={:?}",
            bn, bh1, bn, 100.0 * bh1 as f64 / bn as f64,
            bok, btot, 100.0 * bok as f64 / btot as f64,
            bbleed, btot, 100.0 * bbleed as f64 / btot as f64,
            bfails
        );
        println!(
            "[BUCKET_B_AFTER]  n={} Hit@1={}/{} ({:.1}%) P@5={}/{} ({:.1}%) Bleed={}/{} ({:.1}%) cold_rerank={:.2}ms warm_rerank={:.2}ms weak={:?}",
            an, ah1_cold, an, 100.0 * ah1_cold as f64 / an as f64,
            aok, atot, 100.0 * aok as f64 / atot as f64,
            ableed, atot, 100.0 * ableed as f64 / atot as f64,
            acold_ms, awarm_ms,
            afails
        );

        // --- BUCKET C & D: Optional Test Chairs (ASSETLENS_TEST_CHAIR_DIR) + Crop-First Left/Right Halves ---
        let chair_dir = match std::env::var("ASSETLENS_TEST_CHAIR_DIR").ok().map(PathBuf::from) {
            Some(d) if d.is_dir() => d,
            _ => {
                println!("Skipping Bucket C/D: set ASSETLENS_TEST_CHAIR_DIR to run local chair image probes.");
                let _ = fs::remove_dir_all(&eval_tmp);
                return;
            }
        };
        let chair_paths = [
            ("bulk1", chair_dir.join("bluk chair1.jpg")),
            ("bulk2", chair_dir.join("bulkchair2.jpg")),
            ("small1", chair_dir.join("small chair1.jpg")),
            ("small2", chair_dir.join("small chair2.jpg")),
        ];
        let mut chair_imgs: Vec<(&str, image::DynamicImage)> = Vec::new();
        for (lbl, p) in &chair_paths {
            if !p.exists() {
                println!("Skipping Bucket C/D: missing {}", p.display());
                let _ = fs::remove_dir_all(&eval_tmp);
                return;
            }
            let im = image::open(p).expect("open test chair image");
            chair_imgs.push((lbl, im));
        }

        // Crop-first left [0..0.48] and right [0.52..1.0] halves of small1 & small2 BEFORE BiRefNet cutout
        let crop_half = |im: &image::DynamicImage, right: bool| -> image::DynamicImage {
            let (w, h) = (im.width(), im.height());
            let x0 = if right { (w as f32 * 0.52) as u32 } else { 0 };
            let cw = if right { w - x0 } else { (w as f32 * 0.48) as u32 };
            im.crop_imm(x0, 0, cw.max(16), h.max(16))
        };
        let mut probe_imgs: Vec<(String, image::DynamicImage)> = Vec::new();
        for (lbl, im) in &chair_imgs {
            probe_imgs.push((lbl.to_string(), im.clone()));
        }
        probe_imgs.push(("small1_L".into(), crop_half(&chair_imgs[2].1, false)));
        probe_imgs.push(("small2_L".into(), crop_half(&chair_imgs[3].1, false)));
        probe_imgs.push(("small1_R".into(), crop_half(&chair_imgs[2].1, true)));
        probe_imgs.push(("small2_R".into(), crop_half(&chair_imgs[3].1, true)));

        let fg_pct_of = |im: &image::DynamicImage| -> f32 {
            let rgb = im.to_rgb8();
            let tot = rgb.pixels().len().max(1) as f32;
            let fg = rgb
                .pixels()
                .filter(|p| {
                    (p.0[0] as i32 - 242).abs() > 4
                        || (p.0[1] as i32 - 242).abs() > 4
                        || (p.0[2] as i32 - 242).abs() > 4
                })
                .count() as f32;
            fg / tot
        };

        for use_cutout in [true, false] {
            let mut dino_vecs = Vec::new();
            let mut dino_gray_vecs = Vec::new();
            let mut clip_vecs = Vec::new();
            let mut covs = Vec::new();
            for (_, im) in &probe_imgs {
                let proc_im = if use_cutout {
                    let c = shape_eng
                        .cutout_rgb_image(im, 336)
                        .map(image::DynamicImage::ImageRgb8)
                        .unwrap_or_else(|| im.clone());
                    covs.push(fg_pct_of(&c));
                    c
                } else {
                    covs.push(1.0);
                    im.clone()
                };
                dino_vecs.push(shape_eng.encode_images_batch(&[&proc_im], false, false).unwrap().pop().unwrap());
                dino_gray_vecs.push(shape_eng.encode_images_batch(&[&proc_im], false, true).unwrap().pop().unwrap());
                clip_vecs.push(clip.encode_images_from_decoded(&[&proc_im]).unwrap().pop().unwrap());
            }
            let cos = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() };
            let eval_pair = |vecs: &[Vec<f32>]| {
                let b12 = cos(&vecs[0], &vecs[1]);
                let s12 = cos(&vecs[2], &vecs[3]);
                let l12 = cos(&vecs[4], &vecs[5]);
                let r12 = cos(&vecs[6], &vecs[7]);
                let max_cross = [(0,2),(0,3),(1,2),(1,3),(4,0),(4,1),(5,0),(5,1)]
                    .iter()
                    .map(|&(i,j)| cos(&vecs[i], &vecs[j]))
                    .fold(f32::NEG_INFINITY, f32::max);
                (b12, s12, l12, r12, (b12.min(s12)) - max_cross)
            };
            let (db, ds, dl, dr, dgap) = eval_pair(&dino_vecs);
            let (gb, gs, gl, gr, ggap) = eval_pair(&dino_gray_vecs);
            let (cb, cs, cl, cr, cgap) = eval_pair(&clip_vecs);
            println!(
                "[4CHAIR cutout={}] avg_fg={:.1}% | CLIP Bulk={:.4} Small={:.4} CropL={:.4} CropR={:.4} Gap={:+.4} | DINO Bulk={:.4} Small={:.4} CropL={:.4} CropR={:.4} Gap={:+.4} | GrayDINO Bulk={:.4} Small={:.4} CropL={:.4} CropR={:.4} Gap={:+.4}",
                use_cutout,
                100.0 * covs.iter().sum::<f32>() / covs.len() as f32,
                cb, cs, cl, cr, cgap,
                db, ds, dl, dr, dgap,
                gb, gs, gl, gr, ggap
            );
        }

        // Live catalog image search across engines on all 4 Downloads chairs + 2 Left/Right crops
        let img_modes = [("auto", false, true), ("shape", false, true), ("clip", false, true), ("auto_shape_only", true, true), ("auto_no_cutout", false, false)];
        for (mode_lbl, shape_only, cutout_on) in img_modes {
            let mut ok5 = 0usize;
            let mut tot5 = 0usize;
            let mut ms_sum = 0.0f64;
            let eng_str = if mode_lbl == "auto_shape_only" || mode_lbl == "auto_no_cutout" { "auto" } else { mode_lbl };
            for i in [0usize, 1, 2, 3, 4, 6] {
                let (_, ref raw_im) = probe_imgs[i];
                let t0 = std::time::Instant::now();
                let proc_im = if cutout_on && eng_str != "clip" {
                    shape_eng
                        .cutout_rgb_image(raw_im, 336)
                        .map(image::DynamicImage::ImageRgb8)
                        .unwrap_or_else(|| raw_im.clone())
                } else {
                    raw_im.clone()
                };
                let s_vec = if eng_str != "clip" {
                    shape_eng.encode_images_batch(&[&proc_im], false, shape_only).unwrap().pop()
                } else {
                    None
                };
                let c_vec = if shape_only && eng_str != "clip" {
                    None
                } else {
                    let cim = if shape_only {
                        image::DynamicImage::ImageRgb8(image::DynamicImage::ImageLuma8(proc_im.to_luma8()).to_rgb8())
                    } else {
                        proc_im.clone()
                    };
                    clip.encode_images_from_decoded(&[&cim]).unwrap().pop()
                };
                let hits = storage
                    .search_image_dual(c_vec.as_deref(), s_vec.as_deref(), "", "auto", eng_str, 5, &[], &[])
                    .unwrap();
                ms_sum += t0.elapsed().as_secs_f64() * 1000.0;
                for r in hits.iter().take(5) {
                    tot5 += 1;
                    if is_match_item(r, &["chair", "other soft seating"], &["chair", "armchair", "stool"]) {
                        ok5 += 1;
                    }
                }
            }
            println!(
                "[LIVE_IMAGE_MODES {}] chair_P@5={}/{} ({:.1}%) avg_ms={:.1}ms",
                mode_lbl, ok5, tot5, 100.0 * ok5 as f64 / tot5.max(1) as f64, ms_sum / 6.0
            );
        }

        // --- BUCKET E: Catalog Multi-Angle / Color-Swaps / Cluttered Scenes ---
        let mut color_samples: Vec<(i64, String, Vec<u8>)> = Vec::new();
        let mut clutter_samples: Vec<(i64, String, Vec<u8>)> = Vec::new();
        {
            let conn = storage.conn.lock().unwrap();
            let mut st1 = conn.prepare(
                "SELECT uid, category, pak_offset, pak_len FROM photos
                 WHERE clip_indexed = 1 AND shape_indexed = 1 AND (canonical_uid = uid OR canonical_uid IS NULL)
                   AND category IN ('Furniture::Arm chair', 'Furniture::Sofa', 'Lighting::Floor lamp', 'Furniture::Table', 'Transport::Ground transport')
                   AND pak_len > 0 LIMIT 12"
            ).unwrap();
            for row in st1.query_map([], |r| Ok((r.get::<_,i64>(0)?, r.get::<_,String>(1)?, r.get::<_,i64>(2)?, r.get::<_,i64>(3)?))).unwrap().flatten() {
                if let Some(b) = storage.pack.read_slice(row.2 as u64, row.3 as u64) {
                    color_samples.push((row.0, row.1, b));
                }
            }
            let mut st2 = conn.prepare(
                "SELECT uid, category, pak_offset, pak_len FROM photos
                 WHERE clip_indexed = 1 AND shape_indexed = 1 AND (canonical_uid = uid OR canonical_uid IS NULL)
                   AND category IN ('Furniture::Table + chair', 'Furniture::TV wall', 'Kitchen::Kitchen', 'Other models::Interior')
                   AND pak_len > 0 LIMIT 12"
            ).unwrap();
            for row in st2.query_map([], |r| Ok((r.get::<_,i64>(0)?, r.get::<_,String>(1)?, r.get::<_,i64>(2)?, r.get::<_,i64>(3)?))).unwrap().flatten() {
                if let Some(b) = storage.pack.read_slice(row.2 as u64, row.3 as u64) {
                    clutter_samples.push((row.0, row.1, b));
                }
            }
        }

        // Color-swap stress test (heavy hue-channel permutation + contrast shift) across engines
        let color_swap_img = |im: &image::DynamicImage| -> image::DynamicImage {
            let mut rgb = im.to_rgb8();
            for px in rgb.pixels_mut() {
                let [r, g, b] = px.0;
                // Preserve luminance/geometry while inverting/permuting chromatic palette
                px.0 = [b, r, (255u8).saturating_sub(g / 2)];
            }
            image::DynamicImage::ImageRgb8(rgb)
        };
        for (mode_lbl, eng, shape_only) in [("Auto_RGB", "auto", false), ("Shape_Focus", "shape", false), ("Shape_Only_Gray", "auto", true), ("CLIP_Only", "clip", false)] {
            let mut top1 = 0usize;
            let mut top5 = 0usize;
            let mut top10 = 0usize;
            for &(uid, _, ref bytes) in &color_samples {
                let Ok(im) = image::load_from_memory(bytes) else { continue };
                let swapped = color_swap_img(&im);
                let proc_im = if eng != "clip" {
                    shape_eng
                        .cutout_rgb_image(&swapped, 336)
                        .map(image::DynamicImage::ImageRgb8)
                        .unwrap_or(swapped)
                } else {
                    swapped
                };
                let s_vec = if eng != "clip" {
                    shape_eng.encode_images_batch(&[&proc_im], false, shape_only).unwrap().pop()
                } else {
                    None
                };
                let c_vec = if shape_only && eng != "clip" { None } else { Some(clip.encode_images_from_decoded(&[&proc_im]).unwrap().pop().unwrap()) };
                let hits = storage.search_image_dual(c_vec.as_deref(), s_vec.as_deref(), "", "auto", eng, 20, &[], &[]).unwrap();
                if let Some(pos) = hits.iter().position(|h| h.uid == uid) {
                    if pos == 0 { top1 += 1; }
                    if pos < 5 { top5 += 1; }
                    if pos < 10 { top10 += 1; }
                }
            }
            println!(
                "[COLOR_SWAP_STRESS {}] n={} Hit@1={}/{} Hit@5={}/{} Hit@10={}/{}",
                mode_lbl, color_samples.len(), top1, color_samples.len(), top5, color_samples.len(), top10, color_samples.len()
            );
        }

        // Cluttered Room Scenes: Remove BG ON vs OFF (self-category P@5 + BiRefNet cutout fg fraction)
        for cutout_on in [false, true] {
            let mut ok5 = 0usize;
            let mut tot5 = 0usize;
            let mut fg_sum = 0.0f32;
            for (_, ref cat, ref bytes) in &clutter_samples {
                let Ok(im) = image::load_from_memory(bytes) else { continue };
                let proc_im = if cutout_on {
                    let c = shape_eng
                        .cutout_rgb_image(&im, 336)
                        .map(image::DynamicImage::ImageRgb8)
                        .unwrap_or_else(|| im.clone());
                    fg_sum += fg_pct_of(&c);
                    c
                } else {
                    fg_sum += 1.0;
                    im
                };
                let s_vec = shape_eng.encode_images_batch(&[&proc_im], false, false).unwrap().pop().unwrap();
                let c_vec = clip.encode_images_from_decoded(&[&proc_im]).unwrap().pop().unwrap();
                let hits = storage.search_image_dual(Some(&c_vec), Some(&s_vec), "", "auto", "auto", 5, &[], &[]).unwrap();
                let cat_master = cat.split("::").next().unwrap_or("").to_lowercase();
                for r in hits.iter().take(5) {
                    tot5 += 1;
                    if r.category.to_lowercase() == *cat.to_lowercase() || r.category.to_lowercase().starts_with(&cat_master) {
                        ok5 += 1;
                    }
                }
            }
            println!(
                "[CLUTTERED_SCENES cutout={}] n={} avg_fg={:.1}% MasterCat_P@5={}/{} ({:.1}%)",
                cutout_on, clutter_samples.len(), 100.0 * fg_sum / clutter_samples.len().max(1) as f32,
                ok5, tot5, 100.0 * ok5 as f64 / tot5.max(1) as f64
            );
        }

        // Multi-angle viewpoint + known duplicate pair (436 <-> 438) recall
        let mut hflip_top1 = 0usize;
        let mut hflip_top5 = 0usize;
        let mut crop_top5 = 0usize;
        let mut crop_top20 = 0usize;
        for &(uid, _, ref bytes) in &color_samples {
            let Ok(im) = image::load_from_memory(bytes) else { continue };
            let fl = im.fliph();
            let s_fl = shape_eng.encode_images_batch(&[&fl], false, false).unwrap().pop().unwrap();
            let c_fl = clip.encode_images_from_decoded(&[&fl]).unwrap().pop().unwrap();
            let hits_fl = storage.search_image_dual(Some(&c_fl), Some(&s_fl), "", "auto", "auto", 10, &[], &[]).unwrap();
            if let Some(pos) = hits_fl.iter().position(|h| h.uid == uid) {
                if pos == 0 { hflip_top1 += 1; }
                if pos < 5 { hflip_top5 += 1; }
            }
            let (w, h) = (im.width(), im.height());
            let side_crop = im.crop_imm(0, h / 10, (w * 7 / 10).max(32), (h * 8 / 10).max(32));
            let s_cr = shape_eng.encode_images_batch(&[&side_crop], false, false).unwrap().pop().unwrap();
            let c_cr = clip.encode_images_from_decoded(&[&side_crop]).unwrap().pop().unwrap();
            let hits_cr = storage.search_image_dual(Some(&c_cr), Some(&s_cr), "", "auto", "auto", 20, &[], &[]).unwrap();
            if let Some(pos) = hits_cr.iter().position(|h| h.uid == uid) {
                if pos < 5 { crop_top5 += 1; }
                if pos < 20 { crop_top20 += 1; }
            }
        }
        // Check pair (436, 438) if both vectors exist
        let pair_rank = if let Some(b436) = storage.get_thumb_bytes(436) {
            if let Ok(im) = image::load_from_memory(&b436) {
                let s = shape_eng.encode_images_batch(&[&im], false, false).unwrap().pop().unwrap();
                let c = clip.encode_images_from_decoded(&[&im]).unwrap().pop().unwrap();
                let hits = storage.search_image_dual(Some(&c), Some(&s), "", "auto", "auto", 20, &[], &[]).unwrap();
                hits.iter().position(|h| h.uid == 438).map(|p| (p + 1) as i64).unwrap_or(-1)
            } else { -2 }
        } else { -2 };
        println!(
            "[MULTI_ANGLE] n={} hflip_Hit@1={}/{} hflip_Hit@5={}/{} | 70%_side_crop Hit@5={}/{} Hit@20={}/{} | catalog_pair(436->438)_rank={}",
            color_samples.len(), hflip_top1, color_samples.len(), hflip_top5, color_samples.len(),
            crop_top5, color_samples.len(), crop_top20, color_samples.len(), pair_rank
        );

        let _ = fs::remove_dir_all(&eval_tmp);
    }

    #[test]
    #[ignore]
    fn diag_library_search_parity() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");
        let eval_tmp = std::env::var_os("ASSETLENS_TEST_OUT")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("assetlens_lib_parity_tmp"));
        let _ = fs::remove_dir_all(&eval_tmp);
        fs::create_dir_all(&eval_tmp).unwrap();

        let lib_dir = match std::env::var("ASSETLENS_TEST_LIB").ok().filter(|s| Path::new(s).is_dir()) {
            Some(d) => d,
            None => {
                println!("Skipping diag_library_search_parity: set ASSETLENS_TEST_LIB to an existing library directory.");
                let _ = fs::remove_dir_all(&eval_tmp);
                return;
            }
        };

        let storage = StorageEngine::open(data_dir).expect("open real data");
        let clip = ClipEngine::load(&models_dir, &eval_tmp).expect("load CLIP");
        let cache = RwLock::new(None);
        let mut lib_items = load_or_scan_library_cache(&cache, &lib_dir, true);
        enrich_library_items_readonly(&mut lib_items, &storage);
        let matched_n = lib_items.iter().filter(|i| i.uid.is_some()).count();
        let mut caps = storage.load_indexed_captions().unwrap_or_default();
        caps.extend(lib_items.iter().map(library_item_searchable_text));
        clip.refresh_sibling_lexicon(&caps);
        println!(
            "LIB_SCAN: total_archives={} matched_to_catalog_readonly={}",
            lib_items.len(),
            matched_n
        );

        // Naive old BEFORE filter helper
        let old_filter = |q: &str| -> Vec<LocalLibraryItem> {
            let toks: Vec<String> = q.split_whitespace().map(|s| s.to_lowercase()).collect();
            lib_items
                .iter()
                .filter(|it| {
                    let h = format!("{} {} {} {} {}", it.display_name, it.name, it.folder, it.rel_path, it.category).to_lowercase();
                    toks.iter().all(|t| h.contains(t))
                })
                .cloned()
                .collect()
        };

        let lib_queries = [
            "chair",
            "arm chair",
            "bar chair",
            "table",
            "coffee table",
            "floor lamp",
            "car",
            "couch",
            "air conditioner",
            "sliding door",
        ];
        for q in lib_queries {
            let t0 = std::time::Instant::now();
            let before = old_filter(q);
            let before_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = std::time::Instant::now();
            let after = search_library_unified(&lib_items, q, "", "", false, Some(&storage), Some(&clip));
            let after_ms = t1.elapsed().as_secs_f64() * 1000.0;

            let b5: Vec<String> = before.iter().take(3).map(|r| format!("[{}] {}", r.folder, r.display_name)).collect();
            let a5: Vec<String> = after.iter().take(3).map(|r| format!("[{}] {}", r.folder, r.display_name)).collect();
            println!(
                "LIB_QUERY \"{}\" | BEFORE: cnt={} ({:.1}ms) top3={:?}  ==>  AFTER: cnt={} ({:.1}ms) top3={:?}",
                q, before.len(), before_ms, b5, after.len(), after_ms, a5
            );
        }
        let _ = fs::remove_dir_all(&eval_tmp);
    }

    #[test]
    #[ignore]
    fn bench_phase1_subsystems() {
        use std::time::{Duration, Instant};
        fn pct(mut v: Vec<f64>, p: f64) -> f64 {
            if v.is_empty() { return 0.0; }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
            v[idx.min(v.len() - 1)]
        }
        fn fmt_stats(label: &str, v: &[f64]) {
            println!(
                "[STAT] {:<38} n={:<2} p50={:>7.2}ms p95={:>7.2}ms p99={:>7.2}ms min={:>7.2}ms max={:>7.2}ms",
                label, v.len(), pct(v.to_vec(), 0.50), pct(v.to_vec(), 0.95), pct(v.to_vec(), 0.99),
                pct(v.to_vec(), 0.0), pct(v.to_vec(), 1.0)
            );
        }

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");
        let eval_tmp = std::env::var_os("ASSETLENS_TEST_OUT")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("assetlens_phase1_tmp"));
        let _ = fs::remove_dir_all(&eval_tmp);
        fs::create_dir_all(&eval_tmp).unwrap();

        let t_open = Instant::now();
        let storage = Arc::new(StorageEngine::open(data_dir.clone()).expect("open storage"));
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        let (cc, cea, ces, sc, sea, ses) = storage.bench_usearch_stats();
        println!("[BOOT] StorageEngine::open = {:.1}ms | CLIP(conn={}, add={}, search={}) | Shape(conn={}, add={}, search={})",
            open_ms, cc, cea, ces, sc, sea, ses);

        let t_clip = Instant::now();
        let clip = Arc::new(ClipEngine::load(&models_dir, &eval_tmp).expect("load CLIP"));
        println!("[BOOT] ClipEngine::load ({}) = {:.1}ms", clip.device_label, t_clip.elapsed().as_secs_f64() * 1000.0);

        let t_cap = Instant::now();
        let caps = storage.load_indexed_captions().unwrap_or_default();
        let cap_ms = t_cap.elapsed().as_secs_f64() * 1000.0;
        let t_lex = Instant::now();
        clip.refresh_sibling_lexicon(&caps);
        println!("[BOOT] load_indexed_captions({} rows) = {:.1}ms | refresh_sibling_lexicon = {:.1}ms",
            caps.len(), cap_ms, t_lex.elapsed().as_secs_f64() * 1000.0);

        let t_shape = Instant::now();
        let shape = Arc::new(
            ShapeEngine::load_with_options(&models_dir, None, true)
                .expect("load shape")
                .expect("shape present"),
        );
        println!("[BOOT] ShapeEngine::load ({}) = {:.1}ms", shape.device_label, t_shape.elapsed().as_secs_f64() * 1000.0);

        // Load real query images & captions from benchmark_v1.json
        let bench_txt = fs::read_to_string(root.join("eval_swarm/benchmark_v1.json")).unwrap();
        let bv: serde_json::Value = serde_json::from_str(&bench_txt).unwrap();
        let mut samples: Vec<(i64, Vec<u8>, String)> = Vec::new();
        for item in bv["albums"].as_array().unwrap().iter().take(20) {
            let uid = item["query_uid"].as_i64().unwrap();
            let cap = item["query_caption"].as_str().unwrap_or("").to_string();
            let tq: String = cap.split_whitespace().filter(|w| !w.starts_with('#') && !w.chars().next().is_some_and(|c| c.is_ascii_digit())).take(3).collect::<Vec<_>>().join(" ");
            if let Some(b) = storage.get_thumb_bytes(uid) {
                samples.push((uid, b, tq));
            }
            if samples.len() >= 15 { break; }
        }
        assert!(samples.len() >= 10, "need >= 10 samples");

        // Cold first BiRefNet call (includes lazy ONNX session creation)
        let first_img = image::load_from_memory(&samples[0].1).unwrap();
        let t_biref_cold = Instant::now();
        let _ = shape.cutout_rgb_image_focused(&first_img, 336);
        println!("[BOOT] BiRefNet lazy load + 1st cutout = {:.1}ms", t_biref_cold.elapsed().as_secs_f64() * 1000.0);

        // Warmup CLIP + DINOv2
        let _ = clip.encode_image_bytes(&samples[0].1).unwrap();
        let _ = shape.encode_images_batch(&[&first_img], false, false).unwrap();

        // 1. Image Search Stage Breakdown (warm, n=15)
        let mut t_decode = Vec::new();
        let mut t_biref = Vec::new();
        let mut t_dino_prep = Vec::new();
        let mut t_dino_run = Vec::new();
        let mut t_clip_prep = Vec::new();
        let mut t_clip_run_batched = Vec::new();
        let mut t_clip_run_3seq = Vec::new();
        let mut t_clip_gray_prep = Vec::new();
        let mut t_us_clip = Vec::new();
        let mut t_us_shape = Vec::new();
        let mut t_dual = Vec::new();
        let mut t_e2e_auto_rgb = Vec::new();
        let mut t_e2e_auto_def = Vec::new();
        let mut t_e2e_clip_only = Vec::new();
        let mut t_e2e_shape_focus = Vec::new();
        let mut t_e2e_hybrid = Vec::new();
        let mut t_similar_uid = Vec::new();
        let mut clip_vecs = Vec::new();
        let mut shape_vecs = Vec::new();
        let mut seq_cos_sims = Vec::new();
        let mut cutout_skips = 0usize;

        for (uid, bytes, tq) in &samples {
            let t0 = Instant::now();
            let im = image::load_from_memory(bytes).unwrap();
            t_decode.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = Instant::now();
            let cut = shape.cutout_rgb_image_focused(&im, 336).map(image::DynamicImage::ImageRgb8);
            t_biref.push(t1.elapsed().as_secs_f64() * 1000.0);
            if cut.is_none() { cutout_skips += 1; }
            let src = cut.as_ref().unwrap_or(&im);

            let mut sbuf = vec![0.0f32; shape.item_floats()];
            let t2 = Instant::now();
            shape.fill_2views_into(src, false, false, &mut sbuf);
            t_dino_prep.push(t2.elapsed().as_secs_f64() * 1000.0);
            let t3 = Instant::now();
            let sv = shape.encode_prepped_flat(&sbuf, 1, 1).unwrap().pop().unwrap();
            t_dino_run.push(t3.elapsed().as_secs_f64() * 1000.0);

            let mut cbuf = vec![0.0f32; inference::CLIP_ITEM_FLOATS];
            let t4 = Instant::now();
            inference::fill_3views_into(&im, &mut cbuf);
            t_clip_prep.push(t4.elapsed().as_secs_f64() * 1000.0);

            let t4g = Instant::now();
            let gray_im = image::DynamicImage::ImageRgb8(shape::to_grayscale_3ch(&im.to_rgb8()));
            let mut gbuf = vec![0.0f32; inference::CLIP_ITEM_FLOATS];
            inference::fill_3views_into(&gray_im, &mut gbuf);
            t_clip_gray_prep.push(t4g.elapsed().as_secs_f64() * 1000.0);

            let t5 = Instant::now();
            let cv = clip.encode_prepped_flat(&cbuf, 1, 1).unwrap().pop().unwrap();
            t_clip_run_batched.push(t5.elapsed().as_secs_f64() * 1000.0);

            // Compare 3 sequential single-view runs? Only check on first 5 samples if graph accepts batch=1
            if seq_cos_sims.len() < 5 {
                let t5s = Instant::now();
                let mut ok = true;
                for v in 0..3 {
                    let s = v * (3 * 336 * 336);
                    if clip.encode_prepped_flat(&cbuf[s..s + 3 * 336 * 336], 1, 1).is_err() {
                        ok = false; break;
                    }
                }
                if ok {
                    t_clip_run_3seq.push(t5s.elapsed().as_secs_f64() * 1000.0);
                    seq_cos_sims.push(1.0f32);
                }
            }

            let t6 = Instant::now();
            let _ = storage.bench_usearch_search(false, &cv, 500, None);
            t_us_clip.push(t6.elapsed().as_secs_f64() * 1000.0);

            let t7 = Instant::now();
            let _ = storage.bench_usearch_search(true, &sv, 500, None);
            t_us_shape.push(t7.elapsed().as_secs_f64() * 1000.0);

            let t8 = Instant::now();
            let _ = storage.search_image_dual(Some(&cv), Some(&sv), "", "auto", "auto", 150, &[], &[]).unwrap();
            t_dual.push(t8.elapsed().as_secs_f64() * 1000.0);

            let t_ar = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, "", "auto", "auto", 150, &[], &[], true, false, false).unwrap();
            t_e2e_auto_rgb.push(t_ar.elapsed().as_secs_f64() * 1000.0);

            let t_ad = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, "", "auto", "auto", 150, &[], &[], true, true, false).unwrap();
            t_e2e_auto_def.push(t_ad.elapsed().as_secs_f64() * 1000.0);

            let t_co = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, "", "auto", "clip", 150, &[], &[], false, false, false).unwrap();
            t_e2e_clip_only.push(t_co.elapsed().as_secs_f64() * 1000.0);

            let t_sf = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, "", "auto", "shape", 150, &[], &[], true, false, false).unwrap();
            t_e2e_shape_focus.push(t_sf.elapsed().as_secs_f64() * 1000.0);

            let t_hy = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, tq, "auto", "auto", 150, &[], &[], true, false, false).unwrap();
            t_e2e_hybrid.push(t_hy.elapsed().as_secs_f64() * 1000.0);

            let t_sim = Instant::now();
            let v1 = storage.get_vector_by_uid(*uid);
            let s1 = storage.get_shape_vector_by_uid(*uid);
            let _ = storage.search_image_dual(v1.as_deref(), s1.as_deref(), "", "auto", "auto", 150, &[], &[]).unwrap();
            t_similar_uid.push(t_sim.elapsed().as_secs_f64() * 1000.0);

            clip_vecs.push(cv);
            shape_vecs.push(sv);
        }

        println!("\n=== IMAGE SEARCH STAGE BREAKDOWN (cutout_skips={}/{}) ===", cutout_skips, samples.len());
        fmt_stats("1. image_decode (JPEG)", &t_decode);
        fmt_stats("2. BiRefNet cutout_focused (512)", &t_biref);
        fmt_stats("3a. DINOv2 fill_2views_into", &t_dino_prep);
        fmt_stats("3b. DINOv2 ONNX Run (2x224)", &t_dino_run);
        fmt_stats("4a. CLIP fill_3views_into (CatmullRom)", &t_clip_prep);
        fmt_stats("4a'. CLIP gray + fill_3views_into", &t_clip_gray_prep);
        fmt_stats("4b. CLIP ONNX Run [3,3,336,336]", &t_clip_run_batched);
        if !t_clip_run_3seq.is_empty() { fmt_stats("4b'. CLIP 3x seq (sanity)", &t_clip_run_3seq); }
        fmt_stats("5a. USearch CLIP (fetch_k=500)", &t_us_clip);
        fmt_stats("5b. USearch Shape (fetch_k=500)", &t_us_shape);
        fmt_stats("6. search_image_dual(top_k=150, RRF+DB)", &t_dual);
        fmt_stats("E2E auto_rgb (150)", &t_e2e_auto_rgb);
        fmt_stats("E2E auto_default (gray, 150)", &t_e2e_auto_def);
        fmt_stats("E2E clip_only (150)", &t_e2e_clip_only);
        fmt_stats("E2E shape_focus (150)", &t_e2e_shape_focus);
        fmt_stats("E2E hybrid_img_txt (150)", &t_e2e_hybrid);
        fmt_stats("E2E Similar by uid (USearch+DB)", &t_similar_uid);

        // 2. USearch fetch_k & expansion_search sweep
        println!("\n=== USEARCH SWEEP (top-10 overlap vs default fetch_k=500) ===");
        let ref_clip: Vec<std::collections::HashSet<i64>> = clip_vecs.iter()
            .map(|v| storage.bench_usearch_search(false, v, 500, None).into_iter().take(10).map(|x| x.0).collect())
            .collect();
        let ref_shape: Vec<std::collections::HashSet<i64>> = shape_vecs.iter()
            .map(|v| storage.bench_usearch_search(true, v, 500, None).into_iter().take(10).map(|x| x.0).collect())
            .collect();
        for (fk, es) in [(250, Some(64)), (250, Some(96)), (350, Some(96)), (350, Some(128)), (500, Some(64)), (500, Some(96)), (500, Some(128)), (500, Some(256)), (500, None)] {
            let mut tc = Vec::new();
            let mut ts = Vec::new();
            let mut ov_c = 0usize;
            let mut ov_s = 0usize;
            for (i, (cv, sv)) in clip_vecs.iter().zip(shape_vecs.iter()).enumerate() {
                let t0 = Instant::now();
                let hc = storage.bench_usearch_search(false, cv, fk, es);
                tc.push(t0.elapsed().as_secs_f64() * 1000.0);
                ov_c += hc.iter().take(10).filter(|(u, _)| ref_clip[i].contains(u)).count();

                let t1 = Instant::now();
                let hs = storage.bench_usearch_search(true, sv, fk, es);
                ts.push(t1.elapsed().as_secs_f64() * 1000.0);
                ov_s += hs.iter().take(10).filter(|(u, _)| ref_shape[i].contains(u)).count();
            }
            let denom = (clip_vecs.len() * 10) as f64;
            println!(
                "  fk={:<3} exp={:<7} | CLIP p50={:>5.2}ms p95={:>5.2}ms ov10={:.3} | Shape p50={:>5.2}ms p95={:>5.2}ms ov10={:.3}",
                fk, es.map_or("default".to_string(), |x| x.to_string()),
                pct(tc.clone(), 0.50), pct(tc, 0.95), ov_c as f64 / denom,
                pct(ts.clone(), 0.50), pct(ts, 0.95), ov_s as f64 / denom,
            );
        }

        // 3. Text Search Stage Breakdown
        println!("\n=== TEXT SEARCH STAGE BREAKDOWN ===");
        let tqs: Vec<String> = bv["text_queries"].as_array().unwrap().iter().take(15)
            .map(|x| x["query"].as_str().unwrap_or("").to_string()).collect();
        let mut tt_enc = Vec::new();
        let mut tt_fts = Vec::new();
        let mut tt_hyb = Vec::new();
        let mut tt_rr = Vec::new();
        let mut tt_e2e = Vec::new();
        for q in &tqs {
            let t0 = Instant::now();
            let qv = encode_query_with_explicit_negs(&clip, q).unwrap();
            tt_enc.push(t0.elapsed().as_secs_f64() * 1000.0);
            let t1 = Instant::now();
            let _ = storage.bench_fts_search(q);
            tt_fts.push(t1.elapsed().as_secs_f64() * 1000.0);
            let t2 = Instant::now();
            let res = storage.search_hybrid(qv.as_deref(), q, "all", 250, &[], &[]).unwrap();
            tt_hyb.push(t2.elapsed().as_secs_f64() * 1000.0);
            let t3 = Instant::now();
            let _ = rerank_contrastive_results(&storage, &clip, q, res).unwrap();
            tt_rr.push(t3.elapsed().as_secs_f64() * 1000.0);
            let t4 = Instant::now();
            let _ = search_text_core(&clip, &storage, q, "all", 250, &[], &[]).unwrap();
            tt_e2e.push(t4.elapsed().as_secs_f64() * 1000.0);
        }
        fmt_stats("txt encode_query (CLIP text)", &tt_enc);
        fmt_stats("txt FTS5 MATCH", &tt_fts);
        fmt_stats("txt search_hybrid (vec+FTS+RRF+DB)", &tt_hyb);
        fmt_stats("txt contrastive rerank", &tt_rr);
        fmt_stats("txt E2E search_text_core", &tt_e2e);

        // 4. GPU Contention Test: interactive search while Stage B BS=16 batches run!
        println!("\n=== GPU CONTENTION TEST (auto_rgb while BS=16 Stage B runs) ===");
        let stop_bg = Arc::new(AtomicBool::new(false));
        let stop_bg_c = Arc::clone(&stop_bg);
        let clip_bg = Arc::clone(&clip);
        let shape_bg = Arc::clone(&shape);
        let bg_batches = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let bg_batches_c = Arc::clone(&bg_batches);
        let dummy_clip = vec![0.1f32; 16 * inference::CLIP_ITEM_FLOATS];
        let dummy_shape = vec![0.1f32; 16 * shape.item_floats()];
        let bg_t0 = Instant::now();
        let bg = std::thread::spawn(move || {
            while !stop_bg_c.load(Ordering::Relaxed) {
                let _ = clip_bg.encode_prepped_flat(&dummy_clip, 16, 16);
                if stop_bg_c.load(Ordering::Relaxed) { break; }
                let _ = shape_bg.encode_prepped_flat(&dummy_shape, 16, 16);
                bg_batches_c.fetch_add(1, Ordering::Relaxed);
            }
        });
        std::thread::sleep(Duration::from_millis(200));
        let mut t_cont = Vec::new();
        for (_, bytes, _) in samples.iter().take(6) {
            let t0 = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, "", "auto", "auto", 150, &[], &[], true, false, false).unwrap();
            t_cont.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        stop_bg.store(true, Ordering::Relaxed);
        let _ = bg.join();
        let bg_n = bg_batches.load(Ordering::Relaxed);
        let bg_s = bg_t0.elapsed().as_secs_f64();
        println!("  Stage B simulated BS=16 throughput: {} batches ({} imgs) in {:.2}s = {:.2} img/s",
            bg_n, bg_n * 16, bg_s, (bg_n * 16) as f64 / bg_s.max(0.01));
        fmt_stats("E2E auto_rgb UNDER STAGE B CONTENTION", &t_cont);

        // 5. Pipeline & Library Overhead
        println!("\n=== PIPELINE STATUS & LIBRARY BREAKDOWN ===");
        let mut t_st = Vec::new();
        let mut t_lc = Vec::new();
        let mut t_pi = Vec::new();
        for _ in 0..5 {
            let a = Instant::now(); let _ = storage.stats(); t_st.push(a.elapsed().as_secs_f64() * 1000.0);
            let b = Instant::now(); let _ = storage.list_channels(); t_lc.push(b.elapsed().as_secs_f64() * 1000.0);
            let c = Instant::now(); let _ = storage.count_pending_index(true); t_pi.push(c.elapsed().as_secs_f64() * 1000.0);
        }
        fmt_stats("storage.stats()", &t_st);
        fmt_stats("storage.list_channels()", &t_lc);
        fmt_stats("storage.count_pending_index(true)", &t_pi);

        if let Some(lib_dir) = std::env::var("ASSETLENS_TEST_LIB").ok().filter(|s| Path::new(s).is_dir()) {
            let cache = RwLock::new(None);
            let t_sc = Instant::now();
            let mut items = load_or_scan_library_cache(&cache, &lib_dir, true);
            let scan_ms = t_sc.elapsed().as_secs_f64() * 1000.0;
            let t_en = Instant::now();
            enrich_library_items_readonly(&mut items, &storage);
            let en_ms = t_en.elapsed().as_secs_f64() * 1000.0;
            println!("[LIB] scan={} items in {:.1}ms | enrich_readonly = {:.1}ms", items.len(), scan_ms, en_ms);
            let mut t_ls = Vec::new();
            for q in ["chair", "sofa", "table", "floor lamp", "car", "kitchen", "bed", "door"] {
                let t0 = Instant::now();
                let _ = search_library_unified(&items, q, "", "", false, Some(&storage), Some(&clip));
                t_ls.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            fmt_stats("LIB search_library_unified", &t_ls);
        }
        let _ = fs::remove_dir_all(&eval_tmp);
    }

    #[test]
    #[ignore]
    fn bench_phase1_tail() {
        use std::io::Write;
        use std::time::{Duration, Instant};
        fn pct(mut v: Vec<f64>, p: f64) -> f64 {
            if v.is_empty() { return 0.0; }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
            v[idx.min(v.len() - 1)]
        }
        fn fmt_stats(label: &str, v: &[f64]) {
            println!(
                "[STAT] {:<38} n={:<2} p50={:>7.2}ms p95={:>7.2}ms p99={:>7.2}ms min={:>7.2}ms max={:>7.2}ms",
                label, v.len(), pct(v.to_vec(), 0.50), pct(v.to_vec(), 0.95), pct(v.to_vec(), 0.99),
                pct(v.to_vec(), 0.0), pct(v.to_vec(), 1.0)
            );
        }

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");
        let eval_tmp = std::env::var_os("ASSETLENS_TEST_OUT")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("assetlens_phase1_tail_tmp"));
        let _ = fs::remove_dir_all(&eval_tmp);
        fs::create_dir_all(&eval_tmp).unwrap();

        let storage = Arc::new(StorageEngine::open(data_dir).expect("open storage"));

        println!("=== PIPELINE STATUS BREAKDOWN ===");
        let mut t_st = Vec::new();
        let mut t_lc = Vec::new();
        let mut t_pi = Vec::new();
        for _ in 0..5 {
            let a = Instant::now(); let _ = storage.stats(); t_st.push(a.elapsed().as_secs_f64() * 1000.0);
            let b = Instant::now(); let _ = storage.list_channels(); t_lc.push(b.elapsed().as_secs_f64() * 1000.0);
            let c = Instant::now(); let _ = storage.count_pending_index(true); t_pi.push(c.elapsed().as_secs_f64() * 1000.0);
        }
        fmt_stats("storage.stats()", &t_st);
        fmt_stats("storage.list_channels()", &t_lc);
        fmt_stats("storage.count_pending_index(true)", &t_pi);

        let clip = Arc::new(ClipEngine::load(&models_dir, &eval_tmp).expect("load CLIP"));
        let shape = Arc::new(ShapeEngine::load_with_options(&models_dir, None, true).expect("load shape").expect("shape"));
        let bench_txt = fs::read_to_string(root.join("eval_swarm/benchmark_v1.json")).unwrap();
        let bv: serde_json::Value = serde_json::from_str(&bench_txt).unwrap();
        let mut samples = Vec::new();
        for item in bv["albums"].as_array().unwrap().iter().take(10) {
            let uid = item["query_uid"].as_i64().unwrap();
            if let Some(b) = storage.get_thumb_bytes(uid) { samples.push(b); }
            if samples.len() >= 5 { break; }
        }
        let im0 = image::load_from_memory(&samples[0]).unwrap();
        let _ = shape.cutout_rgb_image_focused(&im0, 336);
        let _ = clip.encode_image_bytes(&samples[0]);
        let _ = shape.encode_images_batch(&[&im0], false, false);

        if let Some(lib_dir) = std::env::var("ASSETLENS_TEST_LIB").ok().filter(|s| Path::new(s).is_dir()) {
            println!("\n=== LIBRARY BREAKDOWN ===");
            let cache = RwLock::new(None);
            let t_sc = Instant::now();
            let mut items = load_or_scan_library_cache(&cache, &lib_dir, true);
            let scan_ms = t_sc.elapsed().as_secs_f64() * 1000.0;
            let t_en = Instant::now();
            enrich_library_items_readonly(&mut items, &storage);
            let en_ms = t_en.elapsed().as_secs_f64() * 1000.0;
            println!("[LIB] scan={} items in {:.1}ms | enrich_readonly = {:.1}ms", items.len(), scan_ms, en_ms);
            let mut t_ls = Vec::new();
            for q in ["chair", "sofa", "table", "floor lamp", "car", "kitchen", "bed", "door"] {
                let t0 = Instant::now();
                let _ = search_library_unified(&items, q, "", "", false, Some(&storage), Some(&clip));
                t_ls.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            fmt_stats("LIB search_library_unified", &t_ls);
        }

        // Baseline idle vs contention (with 10-batch cap so it can NEVER hang!)
        println!("\n=== GPU CONTENTION TEST (auto_rgb idle vs BS=16 Stage B) ===");
        let _ = std::io::stdout().flush();
        let mut t_idle = Vec::new();
        for b in &samples {
            let t0 = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, b, "", "auto", "auto", 150, &[], &[], true, false, false).unwrap();
            t_idle.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        fmt_stats("E2E auto_rgb IDLE", &t_idle);

        let stop_bg = Arc::new(AtomicBool::new(false));
        let stop_bg_c = Arc::clone(&stop_bg);
        let clip_bg = Arc::clone(&clip);
        let shape_bg = Arc::clone(&shape);
        let bg_batches = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let bg_batches_c = Arc::clone(&bg_batches);
        let dummy_clip = vec![0.1f32; 16 * inference::CLIP_ITEM_FLOATS];
        let dummy_shape = vec![0.1f32; 16 * shape.item_floats()];
        let bg_t0 = Instant::now();
        let bg = std::thread::spawn(move || {
            for _ in 0..8 {
                if stop_bg_c.load(Ordering::Relaxed) { break; }
                let tb = Instant::now();
                let _ = clip_bg.encode_prepped_flat(&dummy_clip, 16, 16);
                let _ = shape_bg.encode_prepped_flat(&dummy_shape, 16, 16);
                let ms = tb.elapsed().as_secs_f64() * 1000.0;
                println!("  [BG] batch complete in {:.1}ms ({:.2} img/s)", ms, 16000.0 / ms.max(1.0));
                bg_batches_c.fetch_add(1, Ordering::Relaxed);
                let _ = std::io::stdout().flush();
                // Wait for interactive yield? None yet in baseline!
            }
        });
        std::thread::sleep(Duration::from_millis(150));
        let mut t_cont = Vec::new();
        for (i, b) in samples.iter().take(4).enumerate() {
            let t0 = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, b, "", "auto", "auto", 150, &[], &[], true, false, false).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("  [FG #{i}] auto_rgb under contention = {:.1}ms", ms);
            t_cont.push(ms);
            let _ = std::io::stdout().flush();
        }
        stop_bg.store(true, Ordering::Relaxed);
        let _ = bg.join();
        let bg_n = bg_batches.load(Ordering::Relaxed);
        let bg_s = bg_t0.elapsed().as_secs_f64();
        println!("  [BG] total {} batches ({} imgs) in {:.2}s = {:.2} img/s", bg_n, bg_n * 16, bg_s, (bg_n * 16) as f64 / bg_s.max(0.01));
        fmt_stats("E2E auto_rgb UNDER CONTENTION", &t_cont);
        let _ = fs::remove_dir_all(&eval_tmp);
    }

    #[test]
    #[ignore]
    fn bench_phase2_verify() {
        use std::io::Write;
        use std::time::{Duration, Instant};
        fn pct(mut v: Vec<f64>, p: f64) -> f64 {
            if v.is_empty() { return 0.0; }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let idx = ((v.len() as f64 - 1.0) * p).round() as usize;
            v[idx.min(v.len() - 1)]
        }
        fn fmt_stats(label: &str, v: &[f64]) {
            println!(
                "[STAT] {:<38} n={:<2} p50={:>7.2}ms p95={:>7.2}ms p99={:>7.2}ms min={:>7.2}ms max={:>7.2}ms",
                label, v.len(), pct(v.to_vec(), 0.50), pct(v.to_vec(), 0.95), pct(v.to_vec(), 0.99),
                pct(v.to_vec(), 0.0), pct(v.to_vec(), 1.0)
            );
        }

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let models_dir = root.join("models");
        let eval_tmp = std::env::var_os("ASSETLENS_TEST_OUT")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("assetlens_phase2_tmp"));
        let _ = fs::remove_dir_all(&eval_tmp);
        fs::create_dir_all(&eval_tmp).unwrap();

        let t_open = Instant::now();
        let storage = Arc::new(StorageEngine::open(data_dir).expect("open storage"));
        println!("[BOOT] StorageEngine::open (with partial index) = {:.1}ms", t_open.elapsed().as_secs_f64() * 1000.0);

        let mut t_pi = Vec::new();
        for _ in 0..5 {
            let a = Instant::now(); let _ = storage.count_pending_index(true); t_pi.push(a.elapsed().as_secs_f64() * 1000.0);
        }
        fmt_stats("storage.count_pending_index(true)", &t_pi);
        let mut t_fb = Vec::new();
        for _ in 0..5 {
            let a = Instant::now(); let _ = storage.fetch_pending_index_batch_after(16, true, 0); t_fb.push(a.elapsed().as_secs_f64() * 1000.0);
        }
        fmt_stats("storage.fetch_pending_batch(16)", &t_fb);

        let clip = Arc::new(ClipEngine::load(&models_dir, &eval_tmp).expect("load CLIP"));
        let shape = Arc::new(ShapeEngine::load_with_options(&models_dir, None, true).expect("load shape").expect("shape"));
        shape.warmup_cutout();

        let bench_txt = fs::read_to_string(root.join("eval_swarm/benchmark_v1.json")).unwrap();
        let bv: serde_json::Value = serde_json::from_str(&bench_txt).unwrap();
        let mut samples = Vec::new();
        for item in bv["albums"].as_array().unwrap().iter().take(20) {
            let uid = item["query_uid"].as_i64().unwrap();
            let cap = item["query_caption"].as_str().unwrap_or("").to_string();
            let tq: String = cap.split_whitespace().filter(|w| !w.starts_with('#') && !w.chars().next().is_some_and(|c| c.is_ascii_digit())).take(3).collect::<Vec<_>>().join(" ");
            if let Some(b) = storage.get_thumb_bytes(uid) { samples.push((b, tq)); }
            if samples.len() >= 15 { break; }
        }
        let im0 = image::load_from_memory(&samples[0].0).unwrap();
        let _ = shape.encode_images_batch(&[&im0], false, false);
        let _ = clip.encode_image_bytes(&samples[0].0);

        let qcache = Mutex::new(QueryEmbedCache::default());
        let mut t_miss_ar = Vec::new();
        let mut t_hit_ar = Vec::new();
        let mut t_miss_ad = Vec::new();
        let mut t_miss_co = Vec::new();
        let mut t_miss_sf = Vec::new();
        let mut t_miss_hy = Vec::new();
        let mut t_hit_hy = Vec::new();
        for (bytes, tq) in &samples {
            let t0 = Instant::now();
            let _ = search_image_core_cached(&clip, Some(&shape), &storage, Some(&qcache), bytes, "", "auto", "auto", 150, &[], &[], true, false, false).unwrap();
            t_miss_ar.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = Instant::now();
            let _ = search_image_core_cached(&clip, Some(&shape), &storage, Some(&qcache), bytes, "", "auto", "auto", 150, &[], &[], true, false, false).unwrap();
            t_hit_ar.push(t1.elapsed().as_secs_f64() * 1000.0);

            let th = Instant::now();
            let _ = search_image_core_cached(&clip, Some(&shape), &storage, Some(&qcache), bytes, tq, "auto", "auto", 150, &[], &[], true, false, false).unwrap();
            t_hit_hy.push(th.elapsed().as_secs_f64() * 1000.0);

            let t2 = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, "", "auto", "auto", 150, &[], &[], true, true, false).unwrap();
            t_miss_ad.push(t2.elapsed().as_secs_f64() * 1000.0);

            let t3 = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, "", "auto", "clip", 150, &[], &[], false, false, false).unwrap();
            t_miss_co.push(t3.elapsed().as_secs_f64() * 1000.0);

            let t4 = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, "", "auto", "shape", 150, &[], &[], true, false, false).unwrap();
            t_miss_sf.push(t4.elapsed().as_secs_f64() * 1000.0);

            let t5 = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, tq, "auto", "auto", 150, &[], &[], true, false, false).unwrap();
            t_miss_hy.push(t5.elapsed().as_secs_f64() * 1000.0);
        }
        println!("\n=== PHASE 2 IMAGE SEARCH (PARALLEL PREP + SINGLE DECODE + LRU CACHE) ===");
        fmt_stats("auto_rgb MISS (overlapped)", &t_miss_ar);
        fmt_stats("auto_rgb CACHE HIT (same image)", &t_hit_ar);
        fmt_stats("hybrid CACHE HIT (img cached + txt)", &t_hit_hy);
        fmt_stats("auto_default MISS (gray, overlapped)", &t_miss_ad);
        fmt_stats("clip_only MISS (single decode)", &t_miss_co);
        fmt_stats("shape_focus MISS (overlapped)", &t_miss_sf);
        fmt_stats("hybrid_img_txt MISS (overlapped)", &t_miss_hy);

        // Quick Stage B batch-size sweep on current desktop VRAM!
        println!("\n=== STAGE B BATCH SIZE SWEEP (LIVE VRAM) ===");
        let _ = std::io::stdout().flush();
        for bs in [2usize, 4, 8] {
            let dc = vec![0.1f32; bs * inference::CLIP_ITEM_FLOATS];
            let ds = vec![0.1f32; bs * shape.item_floats()];
            // warmup 1
            let _ = clip.encode_prepped_flat(&dc, bs, bs);
            let _ = shape.encode_prepped_flat(&ds, bs, bs);
            let t0 = Instant::now();
            let reps = 3;
            for _ in 0..reps {
                let _ = clip.encode_prepped_flat(&dc, bs, bs);
                let _ = shape.encode_prepped_flat(&ds, bs, bs);
            }
            let s = t0.elapsed().as_secs_f64();
            println!("  BS={bs}: {} imgs in {:.2}s = {:.2} img/s ({:.0}ms/batch)", bs * reps, s, (bs * reps) as f64 / s, s * 1000.0 / reps as f64);
            let _ = std::io::stdout().flush();
        }

        // GPU Priority Yield Contention Test (BS=4 simulated Stage B — safe on 5.4GB free VRAM!)
        println!("\n=== GPU CONTENTION TEST WITH PRIORITY YIELD (BS=4 Stage B) ===");
        let _ = std::io::stdout().flush();
        let stop_bg = Arc::new(AtomicBool::new(false));
        let stop_bg_c = Arc::clone(&stop_bg);
        let clip_bg = Arc::clone(&clip);
        let shape_bg = Arc::clone(&shape);
        let dc4 = vec![0.1f32; 4 * inference::CLIP_ITEM_FLOATS];
        let ds4 = vec![0.1f32; 4 * shape.item_floats()];
        let pause_before = inference::INTERACTIVE_PAUSE_MS_TOTAL.load(Ordering::Relaxed);
        let bg = std::thread::spawn(move || {
            for _ in 0..16 {
                if stop_bg_c.load(Ordering::Relaxed) { break; }
                inference::yield_for_interactive_search();
                let _ = clip_bg.encode_prepped_flat(&dc4, 4, 4);
                inference::yield_for_interactive_search();
                let _ = shape_bg.encode_prepped_flat(&ds4, 4, 4);
            }
        });
        std::thread::sleep(Duration::from_millis(100));
        let mut t_cont = Vec::new();
        for (bytes, _) in samples.iter().take(6) {
            let t0 = Instant::now();
            let _ = search_image_core(&clip, Some(&shape), &storage, bytes, "", "auto", "auto", 150, &[], &[], true, false, false).unwrap();
            t_cont.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        stop_bg.store(true, Ordering::Relaxed);
        let _ = bg.join();
        let pause_ms = inference::INTERACTIVE_PAUSE_MS_TOTAL.load(Ordering::Relaxed).saturating_sub(pause_before);
        println!("  Stage B yielded {}ms total for interactive searches", pause_ms);
        fmt_stats("auto_rgb UNDER BS=4 CONTENTION + YIELD", &t_cont);
        let _ = fs::remove_dir_all(&eval_tmp);
    }
}
