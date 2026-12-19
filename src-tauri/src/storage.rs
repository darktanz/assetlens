use anyhow::{Context, Result};
use memmap2::Mmap;
use rusqlite::{params, params_from_iter, Connection};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::{Mutex, RwLock};
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use crate::inference::contains_phrase_boundary;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirrorEntry {
    pub chat_id: i64,
    pub msg_id: i64,
    pub channel_title: String,
    pub channel_username: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResultItem {
    pub uid: i64,
    pub chat_id: i64,
    pub msg_id: i64,
    pub group_title: String,
    pub username: String,
    pub caption: String,
    pub category: String,
    pub date: String,
    pub similarity: f32,
    pub thumb_url: String,
    pub deep_link: String,
    pub web_link: String,
    pub sources: Vec<MirrorEntry>,
    pub mirrors: Vec<MirrorEntry>,
    #[serde(default)]
    pub album_count: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlbumSibling {
    pub uid: i64,
    pub chat_id: i64,
    pub msg_id: i64,
    pub caption: String,
    pub thumb_url: String,
    pub deep_link: String,
    pub web_link: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelInfo {
    pub chat_id: i64,
    pub title: String,
    pub count: i64,
    pub clip_indexed_count: i64,
    pub last_msg_id: i64,
    pub total_in_telegram: i64,
    pub last_count_checked_at: i64,
    pub is_complete: bool,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStats {
    pub total_photos: i64,
    pub total_mirrors: i64,
    pub clip_indexed_count: i64,
    pub pending_index_count: i64,
    pub vectors_count: usize,
    pub shape_vectors_count: usize,
    pub shape_model_id: String,
    pub shape_dim: usize,
    pub pak_mb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShapeIndexMeta {
    pub model_id: String,
    pub dim: usize,
}

#[derive(Debug, Clone)]
pub struct ParsedFtsQuery {
    pub fts_expr: String,
    pub neg_terms: Vec<String>,
    pub pos_clean: String,
    pub is_code_like: bool,
}

#[derive(Debug, Clone, Copy)]
struct ItemMeta {
    chat_id: i64,
    cat_id: u16,
    canonical: bool,
    clip_indexed: bool,
}

pub struct PendingIndexItem {
    pub uid: i64,
    pub chat_id: i64,
    pub msg_id: i64,
    pub caption: String,
    pub category: String,
    pub clip_indexed: bool,
    pub jpeg_bytes: Vec<u8>,
}

pub struct IndexedUpdate {
    pub uid: i64,
    pub dhash_u64: u64,
    pub category: String,
    pub clip_vec: Vec<f32>,
    pub shape_vec: Option<Vec<f32>>,
}

pub fn hamming_distance_u64(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

pub fn parse_hex_dhash(h: &str) -> u64 {
    u64::from_str_radix(h.trim(), 16).unwrap_or(0)
}

pub fn format_unix_ts(ts: i64) -> String {
    let secs_per_day = 86400i64;
    let days = ts.div_euclid(secs_per_day);
    let rem = ts.rem_euclid(secs_per_day);
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = y + if m <= 2 { 1 } else { 0 };
    format!("{yr:04}-{m:02}-{d:02} {hour:02}:{min:02}")
}

pub fn build_links(chat_id: i64, username: &str, msg_id: i64) -> (String, String) {
    let clean_u = username.trim().trim_start_matches('@');
    if !clean_u.is_empty() {
        return (
            format!("tg://resolve?domain={clean_u}&post={msg_id}"),
            format!("https://t.me/{clean_u}/{msg_id}"),
        );
    }
    let s = chat_id.to_string();
    let cid = s.strip_prefix("-100").unwrap_or(s.trim_start_matches('-'));
    (
        format!("tg://privatepost?channel={cid}&post={msg_id}"),
        format!("https://t.me/c/{cid}/{msg_id}"),
    )
}

/// Sanitize raw user queries for SQLite FTS5:
/// - Extracts `-neg` exclusions
/// - Preserves `"quoted exact phrases"` safely (handles unbalanced quotes & `C++`)
/// - Prevents short prefix leaks like `"car"* -> carpet` (prefix `*` only for len >= 4 or explicit `*`)
pub fn sanitize_fts_query(raw: &str) -> ParsedFtsQuery {
    let mut neg_terms: Vec<String> = Vec::new();
    let mut pos_display: Vec<String> = Vec::new();
    let mut clauses: Vec<String> = Vec::new();
    let mut is_code_like = false;

    let chars: Vec<char> = raw.trim().chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        if chars[i] == '"' {
            // Check for matching closing quote; if unbalanced, fall back to sanitized tokens
            if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == '"') {
                let phrase: String = chars[i + 1..i + 1 + rel_end].iter().collect();
                let words: Vec<String> = phrase
                    .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .filter(|w| !w.is_empty())
                    .map(|w| w.to_string())
                    .collect();
                if !words.is_empty() {
                    let joined = words.join(" ");
                    pos_display.push(joined.clone());
                    clauses.push(format!("\"{joined}\""));
                    if words.len() > 1 {
                        is_code_like = true;
                    }
                }
                i += 2 + rel_end;
                continue;
            } else {
                i += 1;
                continue;
            }
        }
        let start = i;
        while i < chars.len() && !chars[i].is_whitespace() && chars[i] != '"' {
            i += 1;
        }
        let tok: String = chars[start..i].iter().collect();
        if let Some(neg_raw) = tok.strip_prefix('-') {
            let neg_clean: String = neg_raw
                .chars()
                .filter(|c| c.is_alphanumeric() || *c == '_' || *c == ' ')
                .collect::<String>()
                .to_lowercase();
            if !neg_clean.is_empty() {
                neg_terms.push(neg_clean);
            }
            continue;
        }
        let explicit_star = tok.ends_with('*');
        let core: String = tok
            .trim_end_matches('*')
            .chars()
            .map(|c| if c.is_alphanumeric() { c } else { ' ' })
            .collect();
        for part in core.split_whitespace() {
            if part.is_empty() {
                continue;
            }
            pos_display.push(part.to_string());
            let digits = part.chars().filter(|c| c.is_ascii_digit()).count();
            if digits >= 3 || (part.chars().any(|c| c.is_ascii_digit()) && part.len() >= 4) {
                is_code_like = true;
            }
            let char_len = part.chars().count();
            if (explicit_star && char_len >= 3) || char_len >= 4 {
                clauses.push(format!("\"{part}\"*"));
            } else if char_len == 3 && part.chars().all(|c| c.is_alphabetic()) && !part.to_ascii_lowercase().ends_with('s') {
                clauses.push(format!("(\"{part}\" OR \"{part}s\")"));
            } else {
                clauses.push(format!("\"{part}\""));
            }
        }
    }

    // For script/plugin intent queries, drop generic host-software tokens (e.g. #3dsmax)
    // that appear as hashtag spam on non-script 3D models, and OR the script clauses so
    // FTS5 retrieves actual script/plugin posts instead of falling back to pure visual search.
    let is_script_token = |s: &str| {
        matches!(s, "script" | "scripts" | "plugin" | "plugins" | "maxscript")
    };
    let is_generic_host = |s: &str| {
        matches!(
            s,
            "3ds" | "3dsmax" | "max" | "corona" | "vray" | "blender" | "autodesk" | "fstorm"
        )
    };
    let has_script_intent = pos_display
        .iter()
        .any(|t| is_script_token(&t.to_ascii_lowercase()));
    let fts_expr = if has_script_intent {
        let kept: Vec<String> = pos_display
            .iter()
            .filter_map(|t| {
                let low = t.to_ascii_lowercase();
                if is_generic_host(&low) {
                    None
                } else if t.chars().count() >= 4 {
                    Some(format!("\"{t}\"*"))
                } else {
                    Some(format!("\"{t}\""))
                }
            })
            .collect();
        if kept.len() > 1 {
            format!("({})", kept.join(" OR "))
        } else {
            kept.join(" ")
        }
    } else {
        clauses.join(" ")
    };

    ParsedFtsQuery {
        fts_expr,
        neg_terms,
        pos_clean: pos_display.join(" "),
        is_code_like,
    }
}

/// Reciprocal Rank Fusion (`k = 60`) over weighted ranked `(uid, score)` lists.
pub fn fuse_rrf_lists(lists: &[(&[(i64, f32)], f32)], k: f32) -> Vec<(i64, f32)> {
    let cap: usize = lists.iter().map(|(l, _)| l.len()).sum();
    let mut scores: HashMap<i64, f32> = HashMap::with_capacity(cap);
    for &(ranked, weight) in lists {
        if weight <= 0.0 {
            continue;
        }
        for (idx, &(uid, _sim)) in ranked.iter().enumerate() {
            let rank = (idx + 1) as f32;
            *scores.entry(uid).or_insert(0.0) += weight / (k + rank);
        }
    }
    let mut out: Vec<(i64, f32)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Reciprocal Rank Fusion (`k = 60`): fuses dense vector rank list `(uid, sim)` and BM25 FTS rank list.
pub fn fuse_rrf(
    vec_ranked: &[(i64, f32)],
    fts_ranked: &[i64],
    k: f32,
    w_vec: f32,
    w_fts: f32,
) -> Vec<(i64, f32)> {
    let mut scores: HashMap<i64, f32> = HashMap::with_capacity(vec_ranked.len() + fts_ranked.len());
    for (idx, &(uid, _sim)) in vec_ranked.iter().enumerate() {
        let rank = (idx + 1) as f32;
        *scores.entry(uid).or_insert(0.0) += w_vec / (k + rank);
    }
    for (idx, &uid) in fts_ranked.iter().enumerate() {
        let rank = (idx + 1) as f32;
        *scores.entry(uid).or_insert(0.0) += w_fts / (k + rank);
    }
    let mut out: Vec<(i64, f32)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

pub struct PackStore {
    pak_path: PathBuf,
    writer: Mutex<File>,
    mmap: RwLock<Option<Mmap>>,
}

impl PackStore {
    pub fn open(pak_path: PathBuf) -> Result<Self> {
        if let Some(parent) = pak_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let writer = OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(&pak_path)?;
        let len = writer.metadata()?.len();
        let mmap = if len > 0 {
            Some(unsafe { Mmap::map(&writer)? })
        } else {
            None
        };
        Ok(Self {
            pak_path,
            writer: Mutex::new(writer),
            mmap: RwLock::new(mmap),
        })
    }

    pub fn append_batch(&self, slices: &[&[u8]]) -> Result<Vec<(u64, u64)>> {
        if slices.is_empty() {
            return Ok(Vec::new());
        }
        let mut f = self.writer.lock().map_err(|_| anyhow::anyhow!("pack lock poisoned"))?;
        let mut offset = f.metadata()?.len();
        let mut out = Vec::with_capacity(slices.len());
        for bytes in slices {
            f.write_all(bytes)?;
            let len = bytes.len() as u64;
            out.push((offset, len));
            offset += len;
        }
        f.flush()?;
        Ok(out)
    }

    pub fn remap(&self) -> Result<()> {
        let f = self.writer.lock().map_err(|_| anyhow::anyhow!("pack lock poisoned"))?;
        let len = f.metadata()?.len();
        if len > 0 {
            let new_mmap = unsafe { Mmap::map(&*f)? };
            if let Ok(mut guard) = self.mmap.write() {
                *guard = Some(new_mmap);
            }
        }
        Ok(())
    }

    pub fn read_slice(&self, offset: u64, len: u64) -> Option<Vec<u8>> {
        if len == 0 {
            return None;
        }
        let start = offset as usize;
        let end = start.checked_add(len as usize)?;
        if let Ok(guard) = self.mmap.read() {
            if let Some(map) = guard.as_ref() {
                if end <= map.len() {
                    return Some(map[start..end].to_vec());
                }
            }
        }
        // Tail bytes appended since last checkpoint remap: read directly via file handle
        let mut f = File::open(&self.pak_path).ok()?;
        f.seek(SeekFrom::Start(offset)).ok()?;
        let mut buf = vec![0u8; len as usize];
        f.read_exact(&mut buf).ok()?;
        Some(buf)
    }

    pub fn size_mb(&self) -> f64 {
        fs::metadata(&self.pak_path)
            .map(|m| m.len() as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0)
    }
}

#[derive(Debug, Clone)]
pub struct IngestRecord {
    pub chat_id: i64,
    pub msg_id: i64,
    pub channel_title: String,
    pub channel_username: String,
    pub caption: String,
    pub category: String,
    pub created_at: i64,
    pub dhash_u64: u64,
    pub jpeg_bytes: Vec<u8>,
    pub grouped_id: Option<i64>,
}

pub struct ShapeIndexSlot {
    pub meta: ShapeIndexMeta,
    pub vec_path: PathBuf,
    pub base_index: RwLock<Index>,
    pub delta_index: RwLock<Index>,
    pub delta_vecs: RwLock<Vec<(u64, Vec<f32>)>>,
}

impl ShapeIndexSlot {
    fn open(vec_path: PathBuf, meta: ShapeIndexMeta) -> Result<Self> {
        let opts = new_usearch_opts_dim(meta.dim);
        let base_index = Index::new(&opts)?;
        if vec_path.exists() {
            let p_str = vec_path.to_string_lossy();
            if let Err(e) = base_index.view(&p_str) {
                eprintln!("[storage] shape_index view failed for {}: {e}", vec_path.display());
            }
        }
        let delta_index = Index::new(&opts)?;
        Ok(Self {
            meta,
            vec_path,
            base_index: RwLock::new(base_index),
            delta_index: RwLock::new(delta_index),
            delta_vecs: RwLock::new(Vec::new()),
        })
    }
}

#[derive(Default)]
struct DHashBuckets {
    indexed_len: usize,
    bands: [HashMap<u16, Vec<usize>>; 5],
}

impl DHashBuckets {
    #[inline]
    fn bands_of(dh: u64) -> [u16; 5] {
        [
            (dh & 0x1FFF) as u16,
            ((dh >> 13) & 0x1FFF) as u16,
            ((dh >> 26) & 0x1FFF) as u16,
            ((dh >> 39) & 0x1FFF) as u16,
            ((dh >> 52) & 0x0FFF) as u16,
        ]
    }

    fn from_entries(entries: &[(i64, u64)]) -> Self {
        let mut out = Self::default();
        out.extend_from(entries, 0);
        out
    }

    fn extend_from(&mut self, entries: &[(i64, u64)], start: usize) {
        for (idx, &(_, dh)) in entries.iter().enumerate().skip(start) {
            if dh == 0 {
                continue;
            }
            let bs = Self::bands_of(dh);
            for (b_idx, key) in bs.into_iter().enumerate() {
                self.bands[b_idx].entry(key).or_default().push(idx);
            }
        }
        self.indexed_len = entries.len();
    }

    fn find_match(&self, entries: &[(i64, u64)], dh: u64) -> Option<i64> {
        let bs = Self::bands_of(dh);
        for (b_idx, key) in bs.into_iter().enumerate() {
            if let Some(indices) = self.bands[b_idx].get(&key) {
                for &idx in indices {
                    if let Some(&(cuid, existing)) = entries.get(idx) {
                        if existing != 0 && hamming_distance_u64(dh, existing) <= 4 {
                            return Some(cuid);
                        }
                    }
                }
            }
        }
        // Fallback scan for any entries appended since last bucket extend
        for &(cuid, existing) in entries.iter().skip(self.indexed_len) {
            if existing != 0 && hamming_distance_u64(dh, existing) <= 4 {
                return Some(cuid);
            }
        }
        None
    }
}

/// Read-only memory-mapped `base_index` (`Index::view`) paired with a small mutable
/// in-RAM `delta_index` (`Index::new`) merged seamlessly at sync checkpoints.
pub struct StorageEngine {
    pub data_dir: PathBuf,
    pub db_path: PathBuf,
    pub vec_path: PathBuf,
    pub shape_vec_path: PathBuf,
    pub shape_meta_path: PathBuf,
    pub pack: PackStore,
    pub conn: Mutex<Connection>,
    pub base_index: RwLock<Index>,
    pub delta_index: RwLock<Index>,
    pub delta_vecs: RwLock<Vec<(u64, Vec<f32>)>>,
    pub shape_slot: RwLock<Option<ShapeIndexSlot>>,
    pub recent_dhashes: RwLock<Vec<(i64, u64)>>,
    dhash_buckets: RwLock<DHashBuckets>,
    meta_map: RwLock<HashMap<i64, ItemMeta>>,
    cat_intern: RwLock<(HashMap<String, u16>, Vec<String>)>,
}

fn new_usearch_opts_dim(dimensions: usize) -> IndexOptions {
    IndexOptions {
        dimensions,
        metric: MetricKind::Cos,
        quantization: ScalarKind::F16,
        ..Default::default()
    }
}

fn new_usearch_opts() -> IndexOptions {
    new_usearch_opts_dim(768)
}

fn save_index_pair(
    vec_path: &PathBuf,
    dim: usize,
    base_lock: &RwLock<Index>,
    delta_lock: &RwLock<Index>,
    delta_vecs_lock: &RwLock<Vec<(u64, Vec<f32>)>>,
) -> Result<()> {
    let snapshot: Vec<(u64, Vec<f32>)> = {
        let guard = delta_vecs_lock.read().map_err(|_| anyhow::anyhow!("delta vecs lock"))?;
        if guard.is_empty() {
            return Ok(());
        }
        guard.clone()
    };

    let opts = new_usearch_opts_dim(dim);
    let merged = Index::new(&opts)?;
    if vec_path.exists() {
        merged.load(&vec_path.to_string_lossy())?;
    }
    if merged.capacity() <= merged.size() + snapshot.len() + 16 {
        merged.reserve(merged.size() + snapshot.len() + 1024)?;
    }
    let mut add_errs = 0usize;
    for (k, v) in &snapshot {
        if let Err(e) = merged.add(*k, v) {
            add_errs += 1;
            if add_errs <= 3 {
                eprintln!("[storage] merged.add({k}) failed: {e}");
            }
        }
    }
    if add_errs > 3 {
        eprintln!("[storage] merged.add had {add_errs} total errors during save_index");
    }
    let tmp = vec_path.with_extension("tmp.usearch");
    merged.save(&tmp.to_string_lossy())?;
    drop(merged);

    {
        let base = base_lock.write().map_err(|_| anyhow::anyhow!("base index lock"))?;
        let delta = delta_lock.write().map_err(|_| anyhow::anyhow!("delta index lock"))?;
        base.reset()?; // Drops Windows file mapping before rename
        fs::rename(&tmp, vec_path)?;
        base.view(&vec_path.to_string_lossy())?;
        let _ = delta.reset();
        if let Ok(mut dv) = delta_vecs_lock.write() {
            dv.clear();
        }
    }
    Ok(())
}

/// True only when a channel has caught up to its Telegram counter, or completed a proven scan
/// down to msg `1` with at most a tiny deleted/inexact delta (`<= 25`). Never marks a large
/// un-scanned backlog (e.g., `1,204 / 5,826` with `scan_floor_id = 0`) complete.
pub fn is_channel_truly_complete(
    cnt: i64,
    total_tg: i64,
    db_is_complete: bool,
    scan_floor_id: i64,
) -> bool {
    if total_tg > 0 && cnt >= total_tg {
        return true;
    }
    if !db_is_complete {
        return false;
    }
    if total_tg > 0 && cnt > 0 {
        if (scan_floor_id == 0 || scan_floor_id > 1) && (total_tg - cnt) > 25 {
            return false;
        }
        return (total_tg - cnt) <= 25 || scan_floor_id == 1;
    }
    true
}

impl StorageEngine {
    pub fn open(data_dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&data_dir)?;
        let db_path = data_dir.join("metadata.db");
        let pak_path = data_dir.join("thumbs.pak");
        let vec_path = data_dir.join("vectors.usearch");
        let shape_vec_path = data_dir.join("shape_vectors.usearch");
        let shape_meta_path = data_dir.join("shape_index_meta.json");

        let conn = Connection::open(&db_path).context("open metadata.db")?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             PRAGMA busy_timeout=5000;
             PRAGMA mmap_size=268435456;
             PRAGMA cache_size=-65536;
             PRAGMA temp_store=MEMORY;
             CREATE TABLE IF NOT EXISTS photos (
                 uid INTEGER PRIMARY KEY AUTOINCREMENT,
                 chat_id INTEGER NOT NULL,
                 msg_id INTEGER NOT NULL,
                 canonical_uid INTEGER,
                 dhash TEXT NOT NULL DEFAULT '',
                 dhash_u64 INTEGER NOT NULL DEFAULT 0,
                 pak_offset INTEGER NOT NULL DEFAULT 0,
                 pak_len INTEGER NOT NULL DEFAULT 0,
                 caption TEXT NOT NULL DEFAULT '',
                 channel_title TEXT NOT NULL DEFAULT '',
                 channel_username TEXT NOT NULL DEFAULT '',
                 category TEXT NOT NULL DEFAULT '',
                 created_at INTEGER NOT NULL DEFAULT 0,
                 clip_indexed INTEGER NOT NULL DEFAULT 0,
                 shape_indexed INTEGER NOT NULL DEFAULT 0,
                 grouped_id INTEGER,
                 UNIQUE(chat_id, msg_id)
             );
             CREATE INDEX IF NOT EXISTS idx_photos_dhash ON photos(dhash);
             CREATE INDEX IF NOT EXISTS idx_photos_canonical ON photos(canonical_uid);
             CREATE INDEX IF NOT EXISTS idx_photos_chat ON photos(chat_id);
             CREATE INDEX IF NOT EXISTS idx_photos_category ON photos(category);
             CREATE TABLE IF NOT EXISTS post_mirrors (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 canonical_uid INTEGER NOT NULL,
                 chat_id INTEGER NOT NULL,
                 msg_id INTEGER NOT NULL,
                 channel_title TEXT NOT NULL DEFAULT '',
                 channel_username TEXT NOT NULL DEFAULT '',
                 caption TEXT NOT NULL DEFAULT '',
                 UNIQUE(chat_id, msg_id)
             );
             CREATE INDEX IF NOT EXISTS idx_mirrors_canonical ON post_mirrors(canonical_uid);
             CREATE TABLE IF NOT EXISTS sync_state (
                 chat_id INTEGER PRIMARY KEY,
                 channel_title TEXT NOT NULL DEFAULT '',
                 channel_username TEXT NOT NULL DEFAULT '',
                 last_msg_id INTEGER NOT NULL DEFAULT 0,
                 total_indexed INTEGER NOT NULL DEFAULT 0,
                 total_in_telegram INTEGER NOT NULL DEFAULT 0,
                 last_count_checked_at INTEGER NOT NULL DEFAULT 0,
                 is_complete INTEGER NOT NULL DEFAULT 0,
                 updated_at INTEGER NOT NULL DEFAULT 0,
                 scan_head_id INTEGER NOT NULL DEFAULT 0,
                 scan_floor_id INTEGER NOT NULL DEFAULT 0
             );",
        )?;

        // Open vector views before schema backfill so existing vectors mark clip_indexed / shape_indexed accurately
        let opts = new_usearch_opts();
        let base_index = Index::new(&opts)?;
        if vec_path.exists() {
            let p_str = vec_path.to_string_lossy();
            let _ = base_index.view(&p_str);
        }
        let delta_index = Index::new(&opts)?;

        let initial_shape_slot = fs::read_to_string(&shape_meta_path)
            .ok()
            .and_then(|s| serde_json::from_str::<ShapeIndexMeta>(&s).ok())
            .filter(|m| m.dim > 0 && !m.model_id.is_empty())
            .and_then(|m| ShapeIndexSlot::open(shape_vec_path.clone(), m).ok());

        // Backward-compatible schema migrations for existing DBs
        let has_col = |table: &str, col: &str| -> bool {
            let sql = format!("SELECT COUNT(*) FROM pragma_table_info('{table}') WHERE name=?1");
            conn.query_row(&sql, params![col], |r| r.get::<_, i64>(0))
                .unwrap_or(0)
                > 0
        };
        if !has_col("photos", "dhash_u64") {
            conn.execute("ALTER TABLE photos ADD COLUMN dhash_u64 INTEGER NOT NULL DEFAULT 0", [])?;
        }
        if !has_col("photos", "grouped_id") {
            conn.execute("ALTER TABLE photos ADD COLUMN grouped_id INTEGER", [])?;
        }
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_photos_chat_grouped ON photos(chat_id, grouped_id) WHERE grouped_id IS NOT NULL;",
        )?;
        if !has_col("photos", "clip_indexed") {
            conn.execute("ALTER TABLE photos ADD COLUMN clip_indexed INTEGER NOT NULL DEFAULT 0", [])?;
        }
        if !has_col("sync_state", "scan_head_id") {
            conn.execute("ALTER TABLE sync_state ADD COLUMN scan_head_id INTEGER NOT NULL DEFAULT 0", [])?;
        }
        if !has_col("sync_state", "scan_floor_id") {
            conn.execute("ALTER TABLE sync_state ADD COLUMN scan_floor_id INTEGER NOT NULL DEFAULT 0", [])?;
        }
        {
            let unindexed_uids: Vec<i64> = {
                let mut st = conn.prepare("SELECT uid FROM photos WHERE clip_indexed = 0")?;
                let rows = st.query_map([], |r| r.get::<_, i64>(0))?;
                rows.flatten().collect()
            };
            let indexed_uids: Vec<i64> = unindexed_uids
                .into_iter()
                .filter(|&u| base_index.contains(u as u64))
                .collect();
            if !indexed_uids.is_empty() {
                let tx = conn.unchecked_transaction()?;
                {
                    let mut st_u = tx.prepare_cached("UPDATE photos SET clip_indexed = 1 WHERE uid = ?1")?;
                    for u in indexed_uids {
                        st_u.execute(params![u])?;
                    }
                }
                tx.commit()?;
            }
        }
        if !has_col("photos", "shape_indexed") {
            conn.execute("ALTER TABLE photos ADD COLUMN shape_indexed INTEGER NOT NULL DEFAULT 0", [])?;
            if let Some(ref slot) = initial_shape_slot {
                if let Ok(sb) = slot.base_index.read() {
                    let existing_uids: Vec<i64> = {
                        let mut st = conn.prepare("SELECT uid FROM photos")?;
                        let rows = st.query_map([], |r| r.get::<_, i64>(0))?;
                        rows.flatten().collect()
                    };
                    let s_uids: Vec<i64> = existing_uids
                        .into_iter()
                        .filter(|&u| sb.contains(u as u64))
                        .collect();
                    if !s_uids.is_empty() {
                        let tx = conn.unchecked_transaction()?;
                        {
                            let mut st_u = tx.prepare_cached("UPDATE photos SET shape_indexed = 1 WHERE uid = ?1")?;
                            for u in s_uids {
                                st_u.execute(params![u])?;
                            }
                        }
                        tx.commit()?;
                    }
                }
            }
        }
        if !has_col("sync_state", "total_in_telegram") {
            conn.execute("ALTER TABLE sync_state ADD COLUMN total_in_telegram INTEGER NOT NULL DEFAULT 0", [])?;
        }
        if !has_col("sync_state", "last_count_checked_at") {
            conn.execute("ALTER TABLE sync_state ADD COLUMN last_count_checked_at INTEGER NOT NULL DEFAULT 0", [])?;
        }
        if !has_col("sync_state", "is_complete") {
            conn.execute("ALTER TABLE sync_state ADD COLUMN is_complete INTEGER NOT NULL DEFAULT 0", [])?;
        }
        conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_dhash_u64 ON photos(dhash_u64)", [])?;
        conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_clip_idx ON photos(clip_indexed)", [])?;
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_photos_pending_shape ON photos(uid)
             WHERE (canonical_uid = uid OR canonical_uid IS NULL) AND pak_len > 0 AND (clip_indexed = 0 OR shape_indexed = 0)",
            [],
        )?;

        // Upgrade FTS5 external content table to include category & triggers cleanly
        let fts_sql: String = conn
            .query_row(
                "SELECT COALESCE(sql, '') FROM sqlite_master WHERE type='table' AND name='photos_fts'",
                [],
                |r| r.get(0),
            )
            .unwrap_or_default();
        if !fts_sql.contains("category") {
            conn.execute_batch(
                "DROP TRIGGER IF EXISTS photos_ai;
                 DROP TRIGGER IF EXISTS photos_au;
                 DROP TRIGGER IF EXISTS photos_ad;
                 DROP TABLE IF EXISTS photos_fts;
                 CREATE VIRTUAL TABLE photos_fts USING fts5(
                     caption, channel_title, category,
                     content='photos', content_rowid='uid',
                     tokenize='unicode61 remove_diacritics 2'
                 );
                 CREATE TRIGGER photos_ai AFTER INSERT ON photos BEGIN
                     INSERT INTO photos_fts(rowid, caption, channel_title, category)
                     VALUES (new.uid, new.caption, new.channel_title, new.category);
                 END;
                 CREATE TRIGGER photos_ad AFTER DELETE ON photos BEGIN
                     INSERT INTO photos_fts(photos_fts, rowid, caption, channel_title, category)
                     VALUES ('delete', old.uid, old.caption, old.channel_title, old.category);
                 END;
                 CREATE TRIGGER photos_au AFTER UPDATE ON photos BEGIN
                     INSERT INTO photos_fts(photos_fts, rowid, caption, channel_title, category)
                     VALUES ('delete', old.uid, old.caption, old.channel_title, old.category);
                     INSERT INTO photos_fts(rowid, caption, channel_title, category)
                     VALUES (new.uid, new.caption, new.channel_title, new.category);
                 END;
                 INSERT INTO photos_fts(photos_fts) VALUES('rebuild');",
            )?;
        } else {
            let photos_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM photos", [], |r| r.get(0))
                .unwrap_or(0);
            let fts_docs: i64 = conn
                .query_row("SELECT COUNT(*) FROM photos_fts_docsize", [], |r| r.get(0))
                .unwrap_or(0);
            if photos_count > 0 && fts_docs != photos_count {
                conn.execute("INSERT INTO photos_fts(photos_fts) VALUES('rebuild')", [])?;
            }
        }

        // Load ALL canonical packed u64 dHashes into RAM (~16 B/entry; 500k rows ~= 8 MB)
        // so Stage A & Stage B collapse duplicates across the entire history without 50k rollover.
        let mut recent = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT COALESCE(canonical_uid, uid), dhash_u64, dhash FROM photos
                 WHERE (canonical_uid = uid OR canonical_uid IS NULL)
                   AND (dhash_u64 != 0 OR dhash != '')
                 ORDER BY uid DESC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            for row in rows.flatten() {
                let h = if row.1 != 0 {
                    row.1 as u64
                } else {
                    parse_hex_dhash(&row.2)
                };
                if h != 0 {
                    recent.push((row.0, h));
                }
            }
        }

        // Load compact RAM metadata map + category interner
        let mut meta_map = HashMap::new();
        let mut cat_to_id: HashMap<String, u16> = HashMap::new();
        let mut id_to_cat: Vec<String> = vec![String::new()];
        cat_to_id.insert(String::new(), 0);
        {
            let mut stmt = conn.prepare("SELECT uid, chat_id, canonical_uid, category, clip_indexed FROM photos")?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, Option<i64>>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, i64>(4).unwrap_or(0),
                ))
            })?;
            for row in rows.flatten() {
                let (uid, chat_id, cuid, cat, ci) = row;
                let low_cat = cat.to_lowercase();
                let cat_id = if let Some(&cid) = cat_to_id.get(&low_cat) {
                    cid
                } else if id_to_cat.len() < u16::MAX as usize {
                    let cid = id_to_cat.len() as u16;
                    id_to_cat.push(low_cat.clone());
                    cat_to_id.insert(low_cat, cid);
                    cid
                } else {
                    0
                };
                let canonical = cuid.map_or(true, |cu| cu == uid);
                meta_map.insert(uid, ItemMeta { chat_id, cat_id, canonical, clip_indexed: ci != 0 });
            }
        }

        let dhash_buckets = DHashBuckets::from_entries(&recent);
        let pack = PackStore::open(pak_path)?;
        Ok(Self {
            data_dir,
            db_path,
            vec_path,
            shape_vec_path,
            shape_meta_path,
            pack,
            conn: Mutex::new(conn),
            base_index: RwLock::new(base_index),
            delta_index: RwLock::new(delta_index),
            delta_vecs: RwLock::new(Vec::new()),
            shape_slot: RwLock::new(initial_shape_slot),
            recent_dhashes: RwLock::new(recent),
            dhash_buckets: RwLock::new(dhash_buckets),
            meta_map: RwLock::new(meta_map),
            cat_intern: RwLock::new((cat_to_id, id_to_cat)),
        })
    }

    fn intern_category(&self, cat: &str) -> u16 {
        let low = cat.to_lowercase();
        if low.is_empty() {
            return 0;
        }
        if let Ok(guard) = self.cat_intern.read() {
            if let Some(&id) = guard.0.get(&low) {
                return id;
            }
        }
        if let Ok(mut guard) = self.cat_intern.write() {
            if let Some(&id) = guard.0.get(&low) {
                return id;
            }
            if guard.1.len() < u16::MAX as usize {
                let id = guard.1.len() as u16;
                guard.1.push(low.clone());
                guard.0.insert(low, id);
                return id;
            }
        }
        0
    }

    fn append_recent_dhashes(&self, items: &[(i64, u64)]) {
        if items.is_empty() {
            return;
        }
        if let Ok(mut dhashes) = self.recent_dhashes.write() {
            let prev_len = dhashes.len();
            for &(uid, dh) in items {
                if dh != 0 {
                    dhashes.push((uid, dh));
                }
            }
            if let Ok(mut b) = self.dhash_buckets.write() {
                let cur_idx = b.indexed_len;
                if cur_idx > prev_len {
                    *b = DHashBuckets::from_entries(&dhashes);
                } else {
                    b.extend_from(&dhashes, cur_idx);
                }
            }
        }
    }

    pub fn find_dhash_match(&self, dh: u64) -> Option<i64> {
        if dh == 0 {
            return None;
        }
        let guard = self.recent_dhashes.read().ok()?;
        let need_sync = self
            .dhash_buckets
            .read()
            .map(|b| b.indexed_len != guard.len())
            .unwrap_or(false);
        if need_sync {
            if let Ok(mut b) = self.dhash_buckets.write() {
                let cur_idx = b.indexed_len;
                if cur_idx > guard.len() {
                    *b = DHashBuckets::from_entries(&guard);
                } else if cur_idx < guard.len() {
                    b.extend_from(&guard, cur_idx);
                }
            }
        }
        let buckets = self.dhash_buckets.read().ok()?;
        buckets.find_match(&guard, dh)
    }

    pub fn record_mirror(&self, canonical_uid: i64, rec: &IngestRecord) -> Result<()> {
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        conn.execute(
            "INSERT OR IGNORE INTO post_mirrors (canonical_uid, chat_id, msg_id, channel_title, channel_username, caption)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                canonical_uid,
                rec.chat_id,
                rec.msg_id,
                rec.channel_title,
                rec.channel_username,
                rec.caption
            ],
        )?;
        if let Some(gid) = rec.grouped_id {
            let _ = conn.execute(
                "UPDATE photos SET grouped_id = COALESCE(grouped_id, ?1) WHERE chat_id = ?2 AND msg_id = ?3 AND grouped_id IS NULL",
                params![gid, rec.chat_id, rec.msg_id],
            );
        }
        Ok(())
    }

    /// Inserts a mirror `photos` row reusing `canonical_uid`'s existing `(pak_offset, pak_len)` slice
    /// without appending duplicate bytes to `thumbs.pak` (falls back to appending only if canonical is missing/invalid).
    #[allow(dead_code)]
    pub fn insert_mirror_photo_reusing_slice(&self, canonical_uid: i64, rec: &IngestRecord) -> Result<i64> {
        let reused_slice: Option<(i64, i64)> = {
            let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
            conn.query_row(
                "SELECT pak_offset, pak_len FROM photos WHERE uid = ?1 AND pak_len > 0",
                params![canonical_uid],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok()
        };
        let (pak_off, pak_len) = match reused_slice {
            Some(pair) => pair,
            None => {
                let offs = self.pack.append_batch(&[rec.jpeg_bytes.as_slice()])?;
                let &(o, l) = offs.first().ok_or_else(|| anyhow::anyhow!("append_batch empty"))?;
                (o as i64, l as i64)
            }
        };
        let hex_dh = if rec.dhash_u64 != 0 {
            format!("{:016x}", rec.dhash_u64)
        } else {
            String::new()
        };
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        conn.execute(
            "INSERT OR IGNORE INTO photos
             (chat_id, msg_id, canonical_uid, dhash, dhash_u64, pak_offset, pak_len, caption, channel_title, channel_username, category, created_at, clip_indexed, shape_indexed, grouped_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, 1, 0, ?13)",
            params![
                rec.chat_id,
                rec.msg_id,
                canonical_uid,
                hex_dh,
                rec.dhash_u64 as i64,
                pak_off,
                pak_len,
                rec.caption,
                rec.channel_title,
                rec.channel_username,
                rec.category,
                rec.created_at,
                rec.grouped_id
            ],
        )?;
        let uid = conn.query_row(
            "SELECT uid FROM photos WHERE chat_id = ?1 AND msg_id = ?2",
            params![rec.chat_id, rec.msg_id],
            |r| r.get(0),
        )?;
        Ok(uid)
    }

    /// Touches mmap pages of CLIP & Shape USearch indexes off the UI thread to trim cold p95/p99 tails.
    pub fn warmup_mmap_background(self: &std::sync::Arc<Self>) {
        let st = std::sync::Arc::clone(self);
        std::thread::spawn(move || {
            let z768 = vec![0.0f32; 768];
            if let Ok(base) = st.base_index.read() {
                if base.size() > 0 {
                    let _ = base.search(&z768, 1);
                }
            }
            if let Ok(slot_g) = st.shape_slot.read() {
                if let Some(ref slot) = *slot_g {
                    let z = vec![0.0f32; slot.meta.dim];
                    if let Ok(sb) = slot.base_index.read() {
                        if sb.size() > 0 {
                            let _ = sb.search(&z, 1);
                        }
                    }
                }
            }
        });
    }

    /// Ensures `shape_vectors.usearch` matches `(model_id, dim)`.
    /// Returns `Ok(true)` if an incompatible prior shape index was cleared/rebuilt.
    pub fn ensure_shape_index(&self, model_id: &str, dim: usize) -> Result<bool> {
        if dim == 0 || model_id.is_empty() {
            anyhow::bail!("Invalid shape index config");
        }
        let mut guard = self.shape_slot.write().map_err(|_| anyhow::anyhow!("shape_slot lock"))?;
        let mut reset_prior = false;
        if let Some(ref slot) = *guard {
            if slot.meta.model_id == model_id && slot.meta.dim == dim {
                return Ok(false);
            }
            reset_prior = true;
        }
        // Drop existing slot before deleting mapped file on Windows
        *guard = None;
        if reset_prior && self.shape_vec_path.exists() {
            let _ = fs::remove_file(&self.shape_vec_path);
        }
        let meta = ShapeIndexMeta {
            model_id: model_id.to_string(),
            dim,
        };
        let slot = ShapeIndexSlot::open(self.shape_vec_path.clone(), meta.clone())?;
        let tmp = self.shape_meta_path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_string_pretty(&meta)?)?;
        fs::rename(tmp, &self.shape_meta_path)?;
        *guard = Some(slot);
        Ok(reset_prior)
    }

    pub fn add_shape_vectors_batch(&self, items: &[(i64, Vec<f32>)]) -> Result<usize> {
        if items.is_empty() {
            return Ok(0);
        }
        let guard = self.shape_slot.read().map_err(|_| anyhow::anyhow!("shape_slot lock"))?;
        let Some(ref slot) = *guard else {
            return Ok(0);
        };
        let base = slot.base_index.read().map_err(|_| anyhow::anyhow!("shape base lock"))?;
        let delta = slot.delta_index.write().map_err(|_| anyhow::anyhow!("shape delta lock"))?;
        let mut dvecs = slot.delta_vecs.write().map_err(|_| anyhow::anyhow!("shape dvecs lock"))?;
        let mut pending = Vec::with_capacity(items.len());
        for (uid, vec) in items {
            let k = *uid as u64;
            if vec.len() == slot.meta.dim && !base.contains(k) && !delta.contains(k) {
                pending.push((k, vec.clone()));
            }
        }
        if pending.is_empty() {
            return Ok(0);
        }
        if delta.capacity() <= delta.size() + pending.len() + 16 {
            delta.reserve(delta.size() + pending.len() + 1024)?;
        }
        let added = pending.len();
        for (k, vec) in pending {
            delta.add(k, &vec)?;
            dvecs.push((k, vec));
        }
        Ok(added)
    }

    pub fn list_uids_missing_shape(&self, limit: usize) -> Vec<i64> {
        let Ok(guard) = self.shape_slot.read() else { return Vec::new(); };
        let Ok(conn) = self.conn.lock() else { return Vec::new(); };
        let mut stmt = match conn.prepare(
            "SELECT uid FROM photos WHERE (canonical_uid = uid OR canonical_uid IS NULL) AND pak_len > 0 ORDER BY uid DESC",
        ) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let rows = match stmt.query_map([], |r| r.get::<_, i64>(0)) {
            Ok(r) => r,
            Err(_) => return Vec::new(),
        };
        let mut out = Vec::with_capacity(limit.min(1024));
        for uid in rows.flatten() {
            let present = match *guard {
                Some(ref s) => {
                    let k = uid as u64;
                    let in_b = s.base_index.read().map(|b| b.contains(k)).unwrap_or(false);
                    let in_d = !in_b && s.delta_index.read().map(|d| d.contains(k)).unwrap_or(false);
                    in_b || in_d
                }
                None => false,
            };
            if !present {
                out.push(uid);
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    pub fn remap_pack(&self) -> Result<()> {
        self.pack.remap()
    }

    /// Returns the subset of `msg_ids` already stored in `photos` or `post_mirrors` for `chat_id`.
    pub fn filter_existing_msg_ids(&self, chat_id: i64, msg_ids: &[i32]) -> HashSet<i32> {
        let mut existing = HashSet::new();
        if msg_ids.is_empty() {
            return existing;
        }
        let Ok(conn) = self.conn.lock() else { return existing; };
        for chunk in msg_ids.chunks(800) {
            let ph = vec!["?"; chunk.len()].join(",");
            let mut p: Vec<rusqlite::types::Value> = Vec::with_capacity(chunk.len() + 1);
            p.push(rusqlite::types::Value::Integer(chat_id));
            for &id in chunk {
                p.push(rusqlite::types::Value::Integer(i64::from(id)));
            }
            for tbl in ["photos", "post_mirrors"] {
                let sql = format!("SELECT msg_id FROM {tbl} WHERE chat_id = ?1 AND msg_id IN ({ph})");
                if let Ok(mut st) = conn.prepare(&sql) {
                    if let Ok(rows) = st.query_map(params_from_iter(p.iter().cloned()), |r| r.get::<_, i64>(0)) {
                        for mid in rows.flatten() {
                            existing.insert(mid as i32);
                        }
                    }
                }
            }
        }
        existing
    }

    /// Stage A (Download-Only): computes `dhash_u64` in memory, collapses exact/near duplicates
    /// (`Hamming <= 4`) against the full canonical table BEFORE writing `thumbs.pak` (preserving all
    /// source post links via `post_mirrors` with 0 duplicate JPEG bytes appended), and inserts unique rows.
    /// Zero ONNX/GPU work happens here.
    pub fn commit_downloaded_batch(&self, items: Vec<IngestRecord>) -> Result<u64> {
        use rayon::prelude::*;
        if items.is_empty() {
            return Ok(0);
        }
        let mut deduped: Vec<IngestRecord> = Vec::with_capacity(items.len());
        {
            let mut seen_local = HashSet::new();
            let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
            let mut st_chk = conn.prepare_cached(
                "SELECT 1 FROM photos WHERE chat_id = ?1 AND msg_id = ?2
                 UNION ALL
                 SELECT 1 FROM post_mirrors WHERE chat_id = ?1 AND msg_id = ?2
                 LIMIT 1",
            )?;
            for rec in items {
                if rec.jpeg_bytes.is_empty() || !seen_local.insert((rec.chat_id, rec.msg_id)) {
                    continue;
                }
                let exists = st_chk
                    .query_row(params![rec.chat_id, rec.msg_id], |_| Ok(true))
                    .unwrap_or(false);
                if !exists {
                    deduped.push(rec);
                } else if let Some(gid) = rec.grouped_id {
                    let _ = conn.execute(
                        "UPDATE photos SET grouped_id = COALESCE(grouped_id, ?1) WHERE chat_id = ?2 AND msg_id = ?3 AND grouped_id IS NULL",
                        params![gid, rec.chat_id, rec.msg_id],
                    );
                }
            }
        }
        if deduped.is_empty() {
            return Ok(0);
        }

        // Compute perceptual dHash (with deterministic FNV1a byte fallback on synthetic/corrupt bytes) in parallel
        let hashed: Vec<(IngestRecord, u64)> = deduped
            .into_par_iter()
            .map(|mut rec| {
                if rec.dhash_u64 == 0 {
                    rec.dhash_u64 = if let Ok(img) = image::load_from_memory(&rec.jpeg_bytes) {
                        crate::inference::compute_dhash_u64_from_image(&img)
                    } else {
                        let mut h: u64 = 0xcbf29ce484222325;
                        for &b in &rec.jpeg_bytes {
                            h ^= u64::from(b);
                            h = h.wrapping_mul(0x100000001b3);
                        }
                        if h == 0 { 1 } else { h }
                    };
                }
                let dh = rec.dhash_u64;
                (rec, dh)
            })
            .collect();

        // Separate duplicates against existing canonicals AND earlier items in this same batch
        let mut unique_recs: Vec<(IngestRecord, u64)> = Vec::with_capacity(hashed.len());
        let mut db_mirrors: Vec<(i64, IngestRecord)> = Vec::new();
        let mut batch_mirrors: Vec<(usize, IngestRecord)> = Vec::new();
        let mut batch_dhashes: Vec<(usize, u64)> = Vec::with_capacity(hashed.len());

        for (rec, dh) in hashed {
            if let Some(cuid) = self.find_dhash_match(dh) {
                db_mirrors.push((cuid, rec));
                continue;
            }
            if let Some((orig_pos, _)) = batch_dhashes
                .iter()
                .find(|&&(_, existing)| existing != 0 && hamming_distance_u64(dh, existing) <= 4)
            {
                batch_mirrors.push((*orig_pos, rec));
                continue;
            }
            let pos = unique_recs.len();
            if dh != 0 {
                batch_dhashes.push((pos, dh));
            }
            unique_recs.push((rec, dh));
        }

        for (cuid, mrec) in &db_mirrors {
            let _ = self.record_mirror(*cuid, mrec);
        }
        if unique_recs.is_empty() {
            return Ok(0);
        }

        let slices: Vec<&[u8]> = unique_recs.iter().map(|(r, _)| r.jpeg_bytes.as_slice()).collect();
        let offsets = self.pack.append_batch(&slices)?;
        let mut inserted_meta: Vec<(i64, ItemMeta, u64)> = Vec::with_capacity(unique_recs.len());
        let mut inserted_uids: Vec<Option<i64>> = vec![None; unique_recs.len()];

        {
            let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
            let tx = conn.unchecked_transaction()?;
            {
                let mut st_ins = tx.prepare_cached(
                    "INSERT OR IGNORE INTO photos
                     (chat_id, msg_id, dhash, dhash_u64, pak_offset, pak_len, caption, channel_title, channel_username, category, created_at, clip_indexed, shape_indexed, grouped_id)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, '', ?10, 0, 0, ?11)",
                )?;
                let mut st_gid_upd = tx.prepare_cached(
                    "UPDATE photos SET grouped_id = COALESCE(grouped_id, ?1) WHERE chat_id = ?2 AND msg_id = ?3 AND grouped_id IS NULL",
                )?;
                let mut st_upd = tx.prepare_cached("UPDATE photos SET canonical_uid = ?1 WHERE uid = ?1")?;
                for (idx, ((rec, dh), &(off, len))) in unique_recs.into_iter().zip(offsets.iter()).enumerate() {
                    let hex_dh = if dh != 0 { format!("{dh:016x}") } else { String::new() };
                    st_ins.execute(params![
                        rec.chat_id,
                        rec.msg_id,
                        hex_dh,
                        dh as i64,
                        off as i64,
                        len as i64,
                        rec.caption,
                        rec.channel_title,
                        rec.channel_username,
                        rec.created_at,
                        rec.grouped_id
                    ])?;
                    if tx.changes() > 0 {
                        let uid = tx.last_insert_rowid();
                        st_upd.execute(params![uid])?;
                        inserted_uids[idx] = Some(uid);
                        inserted_meta.push((
                            uid,
                            ItemMeta {
                                chat_id: rec.chat_id,
                                cat_id: 0,
                                canonical: true,
                                clip_indexed: false,
                            },
                            dh,
                        ));
                    } else if let Some(gid) = rec.grouped_id {
                        let _ = st_gid_upd.execute(params![gid, rec.chat_id, rec.msg_id]);
                    }
                }
                if !batch_mirrors.is_empty() {
                    let mut st_mir = tx.prepare_cached(
                        "INSERT OR IGNORE INTO post_mirrors (canonical_uid, chat_id, msg_id, channel_title, channel_username, caption)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    )?;
                    for (orig_idx, mrec) in &batch_mirrors {
                        if let Some(cuid) = inserted_uids[*orig_idx] {
                            st_mir.execute(params![
                                cuid,
                                mrec.chat_id,
                                mrec.msg_id,
                                mrec.channel_title,
                                mrec.channel_username,
                                mrec.caption
                            ])?;
                        }
                    }
                }
            }
            tx.commit()?;
        }

        let added = inserted_meta.len() as u64;
        let new_dh: Vec<(i64, u64)> = inserted_meta.iter().filter(|x| x.2 != 0).map(|&(uid, _, dh)| (uid, dh)).collect();
        self.append_recent_dhashes(&new_dh);
        if let Ok(mut mmap_meta) = self.meta_map.write() {
            for (uid, meta, _) in inserted_meta {
                mmap_meta.insert(uid, meta);
            }
        }
        Ok(added)
    }

    pub fn count_pending_index(&self, include_shape: bool) -> i64 {
        let Ok(conn) = self.conn.lock() else { return 0; };
        let sql = if include_shape {
            "SELECT COUNT(*) FROM photos WHERE (canonical_uid = uid OR canonical_uid IS NULL) AND pak_len > 0 AND (clip_indexed = 0 OR shape_indexed = 0)"
        } else {
            "SELECT COUNT(*) FROM photos WHERE (canonical_uid = uid OR canonical_uid IS NULL) AND pak_len > 0 AND clip_indexed = 0"
        };
        conn.query_row(sql, [], |r| r.get(0)).unwrap_or(0)
    }

    pub fn fetch_pending_index_batch(&self, limit: usize, include_shape: bool) -> Vec<PendingIndexItem> {
        self.fetch_pending_index_batch_after(limit, include_shape, 0)
    }

    pub fn fetch_pending_index_batch_after(&self, limit: usize, include_shape: bool, after_uid: i64) -> Vec<PendingIndexItem> {
        let mut raw_rows: Vec<(i64, i64, i64, String, String, i64, i64, bool)> = {
            let Ok(conn) = self.conn.lock() else { return Vec::new(); };
            let sql = if include_shape {
                "SELECT uid, chat_id, msg_id, caption, category, pak_offset, pak_len, clip_indexed
                 FROM photos
                 WHERE (canonical_uid = uid OR canonical_uid IS NULL) AND pak_len > 0 AND uid > ?2
                   AND (clip_indexed = 0 OR shape_indexed = 0)
                 ORDER BY uid ASC LIMIT ?1"
            } else {
                "SELECT uid, chat_id, msg_id, caption, category, pak_offset, pak_len, clip_indexed
                 FROM photos
                 WHERE (canonical_uid = uid OR canonical_uid IS NULL) AND pak_len > 0 AND uid > ?2 AND clip_indexed = 0
                 ORDER BY uid ASC LIMIT ?1"
            };
            let Ok(mut st) = conn.prepare(sql) else { return Vec::new(); };
            let Ok(rows) = st.query_map(params![limit as i64, after_uid], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, i64>(6)?,
                    r.get::<_, i64>(7)? != 0,
                ))
            }) else {
                return Vec::new();
            };
            rows.flatten().collect()
        };
        // Read thumbs.pak strictly sequentially by pak_offset (HDD friendly)
        raw_rows.sort_by_key(|r| r.5);
        let mut out = Vec::with_capacity(raw_rows.len());
        for (uid, chat_id, msg_id, caption, category, off, len, clip_indexed) in raw_rows {
            if let Some(jpeg_bytes) = self.pack.read_slice(off as u64, len as u64) {
                out.push(PendingIndexItem {
                    uid,
                    chat_id,
                    msg_id,
                    caption,
                    category,
                    clip_indexed,
                    jpeg_bytes,
                });
            }
        }
        out
    }

    /// Stage B (Offline GPU Index): deduplicates dHash/CLIP, indexes CLIP + optional Shape vectors,
    /// updates SQLite category/FTS5 and `clip_indexed = 1` / `shape_indexed = 1`.
    pub fn commit_indexed_batch(&self, items: Vec<IndexedUpdate>) -> Result<(u64, u64)> {
        if items.is_empty() {
            return Ok((0, 0));
        }
        let mut collapsed_rows: Vec<(i64, i64, u64)> = Vec::new();
        let mut active_rows: Vec<(i64, u64, String, Vec<f32>, Option<Vec<f32>>)> = Vec::with_capacity(items.len());

        {
            let base = self.base_index.read().map_err(|_| anyhow::anyhow!("base index lock"))?;
            let delta = self.delta_index.read().map_err(|_| anyhow::anyhow!("delta index lock"))?;
            for item in items {
                let mut dup_cuid = self.find_dhash_match(item.dhash_u64).filter(|&c| c != item.uid);
                if dup_cuid.is_none() && item.clip_vec.len() == 768 && !base.contains(item.uid as u64) && !delta.contains(item.uid as u64) {
                    if base.size() > 0 {
                        if let Ok(m) = base.search(&item.clip_vec, 1) {
                            if let (Some(&k), Some(&dist)) = (m.keys.first(), m.distances.first()) {
                                if (k as i64) != item.uid && (1.0 - dist) > 0.985 {
                                    dup_cuid = Some(k as i64);
                                }
                            }
                        }
                    }
                    if dup_cuid.is_none() && delta.size() > 0 {
                        if let Ok(m) = delta.search(&item.clip_vec, 1) {
                            if let (Some(&k), Some(&dist)) = (m.keys.first(), m.distances.first()) {
                                if (k as i64) != item.uid && (1.0 - dist) > 0.985 {
                                    dup_cuid = Some(k as i64);
                                }
                            }
                        }
                    }
                }
                if let Some(cuid) = dup_cuid {
                    collapsed_rows.push((item.uid, cuid, item.dhash_u64));
                } else {
                    active_rows.push((item.uid, item.dhash_u64, item.category, item.clip_vec, item.shape_vec));
                }
            }
        }

        let collapsed = collapsed_rows.len() as u64;
        let indexed_count = active_rows.len() as u64;

        {
            let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
            let tx = conn.unchecked_transaction()?;
            {
                let mut st_col = tx.prepare_cached(
                    "UPDATE photos
                     SET canonical_uid = ?1,
                         dhash_u64 = ?2,
                         dhash = ?3,
                         clip_indexed = 1,
                         pak_offset = COALESCE((SELECT p2.pak_offset FROM photos p2 WHERE p2.uid = ?1 AND p2.pak_len > 0), pak_offset),
                         pak_len = COALESCE((SELECT p2.pak_len FROM photos p2 WHERE p2.uid = ?1 AND p2.pak_len > 0), pak_len)
                     WHERE uid = ?4",
                )?;
                for &(uid, cuid, dh) in &collapsed_rows {
                    let hex_dh = if dh != 0 { format!("{dh:016x}") } else { String::new() };
                    st_col.execute(params![cuid, dh as i64, hex_dh, uid])?;
                }
                let mut st_upd = tx.prepare_cached(
                    "UPDATE photos
                     SET category = CASE WHEN ?1 != '' THEN ?1 ELSE category END,
                         dhash_u64 = ?2,
                         dhash = ?3,
                         clip_indexed = 1,
                         shape_indexed = CASE WHEN ?4 = 1 THEN 1 ELSE shape_indexed END
                     WHERE uid = ?5",
                )?;
                for (uid, dh, cat, _, svec) in &active_rows {
                    let hex_dh = if *dh != 0 { format!("{dh:016x}") } else { String::new() };
                    let has_s = i64::from(svec.is_some());
                    st_upd.execute(params![cat, *dh as i64, hex_dh, has_s, *uid])?;
                }
            }
            tx.commit()?;
        }

        let mut clip_updates: Vec<(i64, u16)> = Vec::with_capacity(active_rows.len());
        let mut shape_to_add: Vec<(i64, Vec<f32>)> = Vec::new();
        let mut new_dhashes: Vec<(i64, u64)> = Vec::new();

        {
            let _base_r = self.base_index.read().map_err(|_| anyhow::anyhow!("base index lock"))?;
            let base_ro = &*_base_r;
            let delta = self.delta_index.write().map_err(|_| anyhow::anyhow!("delta index lock"))?;
            let mut dvecs = self.delta_vecs.write().map_err(|_| anyhow::anyhow!("delta vecs lock"))?;
            let need = active_rows.len();
            if delta.capacity() <= delta.size() + need + 16 {
                delta.reserve(delta.size() + need + 1024)?;
            }
            for (uid, dh, cat, cvec, svec) in active_rows {
                let k = uid as u64;
                if cvec.len() == 768 && !base_ro.contains(k) && !delta.contains(k) {
                    delta.add(k, &cvec)?;
                    dvecs.push((k, cvec));
                }
                if let Some(sv) = svec {
                    shape_to_add.push((uid, sv));
                }
                if dh != 0 {
                    new_dhashes.push((uid, dh));
                }
                clip_updates.push((uid, self.intern_category(&cat)));
            }
        }

        if !shape_to_add.is_empty() {
            let _ = self.add_shape_vectors_batch(&shape_to_add);
        }
        if let Ok(mut mmap_meta) = self.meta_map.write() {
            for &(uid, _, _) in &collapsed_rows {
                if let Some(m) = mmap_meta.get_mut(&uid) {
                    m.canonical = false;
                    m.clip_indexed = true;
                }
            }
            for (uid, cat_id) in clip_updates {
                if let Some(m) = mmap_meta.get_mut(&uid) {
                    if cat_id != 0 {
                        m.cat_id = cat_id;
                    }
                    m.clip_indexed = true;
                }
            }
        }
        self.append_recent_dhashes(&new_dhashes);

        Ok((indexed_count, collapsed))
    }

    /// Transactional batch ingest: stage-2 cosine collapse + single pack append + single SQLite tx + delta USearch add.
    pub fn commit_batch(&self, items: Vec<(IngestRecord, Vec<f32>)>) -> Result<(u64, u64)> {
        let wrapped = items.into_iter().map(|(r, v)| (r, v, None)).collect();
        self.commit_batch_with_shapes(wrapped)
    }

    pub fn commit_batch_with_shapes(&self, items: Vec<(IngestRecord, Vec<f32>, Option<Vec<f32>>)>) -> Result<(u64, u64)> {
        if items.is_empty() {
            return Ok((0, 0));
        }
        let mut mirrors: Vec<(i64, IngestRecord)> = Vec::new();
        let mut unique: Vec<(IngestRecord, Vec<f32>, Option<Vec<f32>>)> = Vec::with_capacity(items.len());

        {
            let base = self.base_index.read().map_err(|_| anyhow::anyhow!("base index lock"))?;
            let delta = self.delta_index.read().map_err(|_| anyhow::anyhow!("delta index lock"))?;
            for (rec, vec, svec) in items {
                let mut dup_cuid: Option<i64> = None;
                if base.size() > 0 {
                    if let Ok(m) = base.search(&vec, 1) {
                        if let (Some(&k), Some(&dist)) = (m.keys.first(), m.distances.first()) {
                            if (1.0 - dist) > 0.985 {
                                dup_cuid = Some(k as i64);
                            }
                        }
                    }
                }
                if dup_cuid.is_none() && delta.size() > 0 {
                    if let Ok(m) = delta.search(&vec, 1) {
                        if let (Some(&k), Some(&dist)) = (m.keys.first(), m.distances.first()) {
                            if (1.0 - dist) > 0.985 {
                                dup_cuid = Some(k as i64);
                            }
                        }
                    }
                }
                if let Some(cuid) = dup_cuid {
                    mirrors.push((cuid, rec));
                } else {
                    unique.push((rec, vec, svec));
                }
            }
        }

        let jpeg_slices: Vec<&[u8]> = unique.iter().map(|(r, _, _)| r.jpeg_bytes.as_slice()).collect();
        let offsets = self.pack.append_batch(&jpeg_slices)?;

        let mut inserted_vecs: Vec<(i64, ItemMeta, u64, Vec<f32>, Option<Vec<f32>>)> = Vec::with_capacity(unique.len());
        let mut collapsed = mirrors.len() as u64;

        {
            let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
            let tx = conn.unchecked_transaction()?;
            {
                let mut st_mir = tx.prepare_cached(
                    "INSERT OR IGNORE INTO post_mirrors (canonical_uid, chat_id, msg_id, channel_title, channel_username, caption)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )?;
                let mut st_mir_gid = tx.prepare_cached(
                    "UPDATE photos SET grouped_id = COALESCE(grouped_id, ?1) WHERE chat_id = ?2 AND msg_id = ?3 AND grouped_id IS NULL",
                )?;
                for (cuid, rec) in &mirrors {
                    st_mir.execute(params![
                        cuid,
                        rec.chat_id,
                        rec.msg_id,
                        rec.channel_title,
                        rec.channel_username,
                        rec.caption
                    ])?;
                    if let Some(gid) = rec.grouped_id {
                        let _ = st_mir_gid.execute(params![gid, rec.chat_id, rec.msg_id]);
                    }
                }
                let mut st_ins = tx.prepare_cached(
                    "INSERT OR IGNORE INTO photos
                     (chat_id, msg_id, dhash, dhash_u64, pak_offset, pak_len, caption, channel_title, channel_username, category, created_at, grouped_id)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                )?;
                let mut st_upd = tx.prepare_cached("UPDATE photos SET canonical_uid = ?1 WHERE uid = ?1")?;
                for ((rec, vec, svec), &(pak_off, pak_len)) in unique.into_iter().zip(offsets.iter()) {
                    let hex_dh = if rec.dhash_u64 != 0 {
                        format!("{:016x}", rec.dhash_u64)
                    } else {
                        String::new()
                    };
                    st_ins.execute(params![
                        rec.chat_id,
                        rec.msg_id,
                        hex_dh,
                        rec.dhash_u64 as i64,
                        pak_off as i64,
                        pak_len as i64,
                        rec.caption,
                        rec.channel_title,
                        rec.channel_username,
                        rec.category,
                        rec.created_at,
                        rec.grouped_id
                    ])?;
                    if tx.changes() == 0 {
                        if let Some(gid) = rec.grouped_id {
                            let _ = st_mir_gid.execute(params![gid, rec.chat_id, rec.msg_id]);
                        }
                        collapsed += 1;
                        continue;
                    }
                    let uid = tx.last_insert_rowid();
                    st_upd.execute(params![uid])?;
                    let cat_id = self.intern_category(&rec.category);
                    let has_s = i64::from(svec.is_some());
                    tx.execute(
                        "UPDATE photos SET clip_indexed = 1, shape_indexed = ?1 WHERE uid = ?2",
                        params![has_s, uid],
                    )?;
                    inserted_vecs.push((
                        uid,
                        ItemMeta {
                            chat_id: rec.chat_id,
                            cat_id,
                            canonical: true,
                            clip_indexed: true,
                        },
                        rec.dhash_u64,
                        vec,
                        svec,
                    ));
                }
            }
            tx.commit()?;
        }

        let added = inserted_vecs.len() as u64;
        let mut shape_to_add: Vec<(i64, Vec<f32>)> = Vec::new();
        if !inserted_vecs.is_empty() {
            let _base_r = self.base_index.read().map_err(|_| anyhow::anyhow!("base index lock"))?;
            let delta = self.delta_index.write().map_err(|_| anyhow::anyhow!("delta index lock"))?;
            if delta.capacity() <= delta.size() + inserted_vecs.len() + 16 {
                delta.reserve(delta.size() + inserted_vecs.len() + 1024)?;
            }
            let mut dvecs = self.delta_vecs.write().map_err(|_| anyhow::anyhow!("delta vecs lock"))?;
            let mut mmap_meta = self.meta_map.write().map_err(|_| anyhow::anyhow!("meta_map lock"))?;
            let mut new_dh = Vec::new();
            for (uid, meta, dh, vec, svec) in inserted_vecs {
                delta.add(uid as u64, &vec)?;
                dvecs.push((uid as u64, vec));
                if let Some(sv) = svec {
                    shape_to_add.push((uid, sv));
                }
                mmap_meta.insert(uid, meta);
                if dh != 0 {
                    new_dh.push((uid, dh));
                }
            }
            self.append_recent_dhashes(&new_dh);
        }
        if !shape_to_add.is_empty() {
            let _ = self.add_shape_vectors_batch(&shape_to_add);
        }
        Ok((added, collapsed))
    }

    pub fn commit_item(&self, rec: IngestRecord, vec: Vec<f32>) -> Result<bool> {
        let (added, _) = self.commit_batch(vec![(rec, vec)])?;
        Ok(added > 0)
    }

    /// Atomically merges `delta_index` into `vectors.usearch` and `shape_vectors.usearch`, closes
    /// Windows mmap views first (`reset`), renames temp files, re-opens `view()`, and remaps `thumbs.pak`.
    pub fn save_index(&self) -> Result<()> {
        let _ = self.pack.remap();
        save_index_pair(
            &self.vec_path,
            768,
            &self.base_index,
            &self.delta_index,
            &self.delta_vecs,
        )?;
        if let Ok(guard) = self.shape_slot.read() {
            if let Some(ref slot) = *guard {
                save_index_pair(
                    &slot.vec_path,
                    slot.meta.dim,
                    &slot.base_index,
                    &slot.delta_index,
                    &slot.delta_vecs,
                )?;
            }
        }
        Ok(())
    }

    pub fn get_album_siblings(&self, uid: i64) -> Result<Vec<AlbumSibling>> {
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        let pair: Option<(i64, Option<i64>)> = conn
            .query_row(
                "SELECT chat_id, grouped_id FROM photos WHERE uid = ?1",
                params![uid],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok();
        let Some((chat_id, Some(grouped_id))) = pair else {
            return Ok(Vec::new());
        };
        let mut stmt = conn.prepare(
            "SELECT uid, chat_id, msg_id, caption, channel_username
             FROM photos
             WHERE chat_id = ?1 AND grouped_id = ?2
               AND (canonical_uid = uid OR canonical_uid IS NULL OR uid = ?3)
             ORDER BY msg_id ASC",
        )?;
        let rows = stmt.query_map(params![chat_id, grouped_id, uid], |r| {
            let suid: i64 = r.get(0)?;
            let cid: i64 = r.get(1)?;
            let mid: i64 = r.get(2)?;
            let cap: String = r.get(3)?;
            let cuser: String = r.get(4)?;
            let (deep_link, web_link) = build_links(cid, &cuser, mid);
            Ok(AlbumSibling {
                uid: suid,
                chat_id: cid,
                msg_id: mid,
                caption: cap,
                thumb_url: format!("http://thumb.localhost/{suid}"),
                deep_link,
                web_link,
            })
        })?;
        Ok(rows.flatten().collect())
    }

    pub fn fetch_null_grouped_id_targets(
        &self,
        chat_ids: Option<&[i64]>,
        limit: usize,
    ) -> Result<Vec<(i64, Vec<i32>)>> {
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        let cap = limit.max(1) as i64;
        let mut by_chat: HashMap<i64, Vec<i32>> = HashMap::new();
        if let Some(cids) = chat_ids.filter(|c| !c.is_empty()) {
            let ph = vec!["?"; cids.len()].join(",");
            let sql = format!(
                "SELECT chat_id, msg_id FROM photos
                 WHERE grouped_id IS NULL AND pak_len > 0 AND chat_id IN ({ph})
                 ORDER BY uid DESC LIMIT ?"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut args: Vec<rusqlite::types::Value> = cids
                .iter()
                .map(|&c| rusqlite::types::Value::Integer(c))
                .collect();
            args.push(rusqlite::types::Value::Integer(cap));
            let rows = stmt.query_map(rusqlite::params_from_iter(args.iter()), |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })?;
            for (cid, mid) in rows.flatten() {
                if let Ok(m32) = i32::try_from(mid) {
                    by_chat.entry(cid).or_default().push(m32);
                }
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT chat_id, msg_id FROM photos
                 WHERE grouped_id IS NULL AND pak_len > 0
                 ORDER BY uid DESC LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![cap], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })?;
            for (cid, mid) in rows.flatten() {
                if let Ok(m32) = i32::try_from(mid) {
                    by_chat.entry(cid).or_default().push(m32);
                }
            }
        }
        let mut out: Vec<(i64, Vec<i32>)> = by_chat.into_iter().collect();
        out.sort_by_key(|(cid, _)| *cid);
        Ok(out)
    }

    pub fn update_grouped_ids_batch(&self, updates: &[(i64, i64, i64)]) -> Result<usize> {
        if updates.is_empty() {
            return Ok(0);
        }
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        let tx = conn.unchecked_transaction()?;
        let mut updated = 0usize;
        {
            let mut st = tx.prepare_cached(
                "UPDATE photos SET grouped_id = COALESCE(grouped_id, ?1)
                 WHERE chat_id = ?2 AND msg_id = ?3 AND grouped_id IS NULL",
            )?;
            for &(chat_id, msg_id, gid) in updates {
                st.execute(params![gid, chat_id, msg_id])?;
                updated += tx.changes() as usize;
            }
        }
        tx.commit()?;
        Ok(updated)
    }

    pub fn load_indexed_captions(&self) -> Result<Vec<String>> {
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        let mut stmt = conn.prepare(
            "SELECT caption FROM photos
             WHERE clip_indexed = 1 AND (canonical_uid = uid OR canonical_uid IS NULL) AND caption != ''",
        )?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        Ok(rows.flatten().collect())
    }

    /// Read-only index of `(3dsky_id_token -> (uid, caption, category))` for local library matching.
    /// Zero writes to `metadata.db`, `thumbs.pak`, or `vectors.usearch`.
    pub fn read_catalog_id_lookup(&self) -> HashMap<String, (i64, String, String)> {
        let mut map = HashMap::new();
        let Ok(conn) = self.conn.lock() else { return map; };
        let Ok(mut stmt) = conn.prepare(
            "SELECT uid, caption, category FROM photos
             WHERE clip_indexed = 1 AND (canonical_uid = uid OR canonical_uid IS NULL) AND caption != ''",
        ) else {
            return map;
        };
        let Ok(rows) = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        }) else {
            return map;
        };
        for (uid, cap, cat) in rows.flatten() {
            let first = cap.split_whitespace().next().unwrap_or("");
            if let Some((a, b)) = first.split_once('.') {
                if a.len() >= 4
                    && a.bytes().all(|c| c.is_ascii_digit())
                    && b.len() >= 6
                    && b.bytes().all(|c| c.is_ascii_hexdigit())
                {
                    map.entry(first.to_ascii_lowercase()).or_insert((uid, cap, cat));
                }
            }
        }
        map
    }

    pub fn get_thumb_bytes(&self, uid: i64) -> Option<Vec<u8>> {
        let (off, len): (i64, i64) = {
            let conn = self.conn.lock().ok()?;
            conn.query_row(
                "SELECT pak_offset, pak_len FROM photos WHERE uid = ?1",
                params![uid],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok()?
        };
        if len <= 0 {
            return None;
        }
        self.pack.read_slice(off as u64, len as u64)
    }

    fn vector_search_candidates_pair(
        &self,
        base: &Index,
        delta: &Index,
        dim: usize,
        qv: &[f32],
        fetch_k: usize,
        category_filter: Option<&str>,
        inc_set: &HashSet<i64>,
        exc_set: &HashSet<i64>,
    ) -> Result<Vec<(i64, f32)>> {
        if qv.len() != dim {
            return Ok(Vec::new());
        }
        let has_filter = category_filter.is_some() || !inc_set.is_empty() || !exc_set.is_empty();
        let total_vecs = base.size() + delta.size();
        if total_vecs == 0 {
            return Ok(Vec::new());
        }

        let mut merged: HashMap<i64, f32> = HashMap::new();

        if !has_filter {
            if base.size() > 0 {
                let m = base.search(qv, fetch_k.min(base.size()))?;
                for (&k, &dist) in m.keys.iter().zip(m.distances.iter()) {
                    merged.insert(k as i64, (1.0 - dist).clamp(0.0, 1.0));
                }
            }
            if delta.size() > 0 {
                let m = delta.search(qv, fetch_k.min(delta.size()))?;
                for (&k, &dist) in m.keys.iter().zip(m.distances.iter()) {
                    merged.insert(k as i64, (1.0 - dist).clamp(0.0, 1.0));
                }
            }
        } else {
            let meta = self.meta_map.read().map_err(|_| anyhow::anyhow!("meta_map lock"))?;
            let cat_guard = self.cat_intern.read().map_err(|_| anyhow::anyhow!("cat_intern lock"))?;
            let allowed_cats: Option<HashSet<u16>> = category_filter.map(|cf| {
                cat_guard
                    .1
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.contains(cf))
                    .map(|(i, _)| i as u16)
                    .collect()
            });

            let matches_meta = |m: &ItemMeta| -> bool {
                if !m.canonical || !m.clip_indexed {
                    return false;
                }
                if !inc_set.is_empty() && !inc_set.contains(&m.chat_id) {
                    return false;
                }
                if exc_set.contains(&m.chat_id) {
                    return false;
                }
                if let Some(ref ac) = allowed_cats {
                    if !ac.contains(&m.cat_id) {
                        return false;
                    }
                }
                true
            };

            let matching_uids: Vec<i64> = meta
                .iter()
                .filter(|(_, m)| matches_meta(m))
                .map(|(&uid, _)| uid)
                .collect();

            if matching_uids.is_empty() {
                return Ok(Vec::new());
            }

            if matching_uids.len() >= 2_000 && matching_uids.len() * 20 >= total_vecs {
                if base.size() > 0 {
                    let pred = |k: u64| meta.get(&(k as i64)).is_some_and(matches_meta);
                    let m = base.filtered_search(qv, fetch_k.min(base.size()), pred)?;
                    for (&k, &dist) in m.keys.iter().zip(m.distances.iter()) {
                        merged.insert(k as i64, (1.0 - dist).clamp(0.0, 1.0));
                    }
                }
                if delta.size() > 0 {
                    let pred = |k: u64| meta.get(&(k as i64)).is_some_and(matches_meta);
                    let m = delta.filtered_search(qv, fetch_k.min(delta.size()), pred)?;
                    for (&k, &dist) in m.keys.iter().zip(m.distances.iter()) {
                        merged.insert(k as i64, (1.0 - dist).clamp(0.0, 1.0));
                    }
                }
            } else {
                // Selective subset (< 5% or < 2,000 rows): direct exact scan guarantees 100% recall
                let mut buf = vec![0.0f32; dim];
                for uid in matching_uids {
                    let found = if base.size() > 0 && base.get(uid as u64, &mut buf).unwrap_or(0) > 0 {
                        true
                    } else {
                        delta.size() > 0 && delta.get(uid as u64, &mut buf).unwrap_or(0) > 0
                    };
                    if found {
                        let sim: f32 = qv.iter().zip(buf.iter()).map(|(a, b)| a * b).sum::<f32>().clamp(0.0, 1.0);
                        merged.insert(uid, sim);
                    }
                }
            }
        }

        let mut ranked: Vec<(i64, f32)> = merged.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(fetch_k);
        Ok(ranked)
    }

    fn vector_search_candidates(
        &self,
        qv: &[f32],
        fetch_k: usize,
        category_filter: Option<&str>,
        inc_set: &HashSet<i64>,
        exc_set: &HashSet<i64>,
    ) -> Result<Vec<(i64, f32)>> {
        let base = self.base_index.read().map_err(|_| anyhow::anyhow!("base index lock"))?;
        let delta = self.delta_index.read().map_err(|_| anyhow::anyhow!("delta index lock"))?;
        self.vector_search_candidates_pair(&base, &delta, 768, qv, fetch_k, category_filter, inc_set, exc_set)
    }

    fn shape_vector_search_candidates(
        &self,
        qv: &[f32],
        fetch_k: usize,
        category_filter: Option<&str>,
        inc_set: &HashSet<i64>,
        exc_set: &HashSet<i64>,
    ) -> Result<Vec<(i64, f32)>> {
        let guard = self.shape_slot.read().map_err(|_| anyhow::anyhow!("shape_slot lock"))?;
        let Some(ref slot) = *guard else {
            return Ok(Vec::new());
        };
        let base = slot.base_index.read().map_err(|_| anyhow::anyhow!("shape base lock"))?;
        let delta = slot.delta_index.read().map_err(|_| anyhow::anyhow!("shape delta lock"))?;
        self.vector_search_candidates_pair(&base, &delta, slot.meta.dim, qv, fetch_k, category_filter, inc_set, exc_set)
    }

    fn run_fts_candidates(&self, fts_expr: &str) -> Result<Vec<i64>> {
        if fts_expr.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        let mut out = Vec::new();
        if let Ok(mut stmt) = conn.prepare(
            "SELECT rowid FROM photos_fts
             WHERE photos_fts MATCH ?1
             ORDER BY bm25(photos_fts, 2.0, 1.0, 1.5) ASC
             LIMIT 500",
        ) {
            if let Ok(rows) = stmt.query_map(params![fts_expr], |r| r.get::<_, i64>(0)) {
                for uid in rows.flatten() {
                    out.push(uid);
                }
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn hydrate_search_results(
        &self,
        ordered_scores: Vec<(i64, f32)>,
        sim_override: &HashMap<i64, f32>,
        top_k: usize,
        cat_filter: Option<&str>,
        inc_set: &HashSet<i64>,
        exc_set: &HashSet<i64>,
        neg_terms: &[String],
    ) -> Result<Vec<SearchResultItem>> {
        let max_rrf = ordered_scores.first().map(|x| x.1).unwrap_or(1.0).max(1e-6);
        let candidate_uids: Vec<i64> = ordered_scores.iter().map(|&(u, _)| u).collect();

        type PhotoRow = (i64, i64, i64, Option<i64>, String, String, String, String, i64, i64, Option<i64>);
        let mut photo_map: HashMap<i64, PhotoRow> = HashMap::with_capacity(candidate_uids.len());
        let mut mirror_map: HashMap<i64, Vec<MirrorEntry>> = HashMap::new();

        if !candidate_uids.is_empty() {
            let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
            for chunk in candidate_uids.chunks(900) {
                let ph = vec!["?"; chunk.len()].join(",");
                let sql_p = format!(
                    "SELECT uid, chat_id, msg_id, canonical_uid, caption, channel_title, channel_username, category, created_at, clip_indexed, grouped_id
                     FROM photos WHERE uid IN ({ph})"
                );
                let mut st_p = conn.prepare(&sql_p)?;
                let rows = st_p.query_map(params_from_iter(chunk.iter().copied()), |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, Option<i64>>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?,
                        r.get::<_, String>(7)?,
                        r.get::<_, i64>(8).unwrap_or(0),
                        r.get::<_, i64>(9).unwrap_or(0),
                        r.get::<_, Option<i64>>(10)?,
                    ))
                })?;
                for row in rows.flatten() {
                    photo_map.insert(row.0, row);
                }

                let sql_m = format!(
                    "SELECT canonical_uid, chat_id, msg_id, channel_title, channel_username
                     FROM post_mirrors WHERE canonical_uid IN ({ph})"
                );
                let mut st_m = conn.prepare(&sql_m)?;
                let mrows = st_m.query_map(params_from_iter(chunk.iter().copied()), |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        MirrorEntry {
                            chat_id: r.get(1)?,
                            msg_id: r.get(2)?,
                            channel_title: r.get(3)?,
                            channel_username: r.get(4)?,
                        },
                    ))
                })?;
                for mr in mrows.flatten() {
                    mirror_map.entry(mr.0).or_default().push(mr.1);
                }
            }
        }

        let mut results: Vec<SearchResultItem> = Vec::new();
        let mut result_gids: Vec<Option<i64>> = Vec::new();
        let mut unique_album_pairs: Vec<(i64, i64)> = Vec::new();
        let mut seen_album_pairs: HashSet<(i64, i64)> = HashSet::new();
        for (uid, rrf_score) in ordered_scores {
            if results.len() >= top_k {
                break;
            }
            let Some((u, cid, mid, cuid, cap, ctitle, cuser, cat, created_at, clip_idx, gid_opt)) = photo_map.remove(&uid) else {
                continue;
            };
            if clip_idx == 0 {
                continue;
            }
            if let Some(cu) = cuid {
                if cu != u {
                    continue;
                }
            }
            if !inc_set.is_empty() && !inc_set.contains(&cid) {
                continue;
            }
            if exc_set.contains(&cid) {
                continue;
            }
            if let Some(cf) = cat_filter {
                if !cat.to_lowercase().contains(cf) {
                    continue;
                }
            }
            if !neg_terms.is_empty() {
                let low_cap = cap.to_lowercase();
                if neg_terms.iter().any(|nt| contains_phrase_boundary(&low_cap, nt)) {
                    continue;
                }
            }

            let mut mirrors = vec![MirrorEntry {
                chat_id: cid,
                msg_id: mid,
                channel_title: ctitle.clone(),
                channel_username: cuser.clone(),
            }];
            if let Some(extra) = mirror_map.remove(&u) {
                for mr in extra {
                    if !(mr.chat_id == cid && mr.msg_id == mid) {
                        mirrors.push(mr);
                    }
                }
            }

            let (deep_link, web_link) = build_links(cid, &cuser, mid);
            let display_sim = sim_override
                .get(&u)
                .copied()
                .unwrap_or_else(|| (rrf_score / max_rrf).clamp(0.0, 1.0));
            let sim_pct = (display_sim * 1000.0).round() / 10.0;
            let date_str = if created_at > 0 {
                format_unix_ts(created_at)
            } else {
                String::new()
            };
            if let Some(gid) = gid_opt {
                if seen_album_pairs.insert((cid, gid)) {
                    unique_album_pairs.push((cid, gid));
                }
            }
            result_gids.push(gid_opt);
            results.push(SearchResultItem {
                uid: u,
                chat_id: cid,
                msg_id: mid,
                group_title: ctitle,
                username: cuser,
                caption: cap,
                category: cat,
                date: date_str,
                similarity: sim_pct,
                thumb_url: format!("http://thumb.localhost/{u}"),
                deep_link,
                web_link,
                sources: mirrors.clone(),
                mirrors,
                album_count: 0,
            });
        }

        if !unique_album_pairs.is_empty() {
            let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
            let mut album_counts: HashMap<(i64, i64), i64> = HashMap::with_capacity(unique_album_pairs.len());
            for chunk in unique_album_pairs.chunks(200) {
                let predicates = vec!["(chat_id = ? AND grouped_id = ?)"; chunk.len()].join(" OR ");
                let sql = format!(
                    "SELECT chat_id, grouped_id, COUNT(*)
                     FROM photos
                     WHERE (canonical_uid = uid OR canonical_uid IS NULL)
                       AND grouped_id IS NOT NULL
                       AND ({predicates})
                     GROUP BY chat_id, grouped_id"
                );
                let mut stmt = conn.prepare(&sql)?;
                let mut args: Vec<i64> = Vec::with_capacity(chunk.len() * 2);
                for &(cid, gid) in chunk {
                    args.push(cid);
                    args.push(gid);
                }
                let rows = stmt.query_map(params_from_iter(args.iter().copied()), |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?))
                })?;
                for (cid, gid, cnt) in rows.flatten() {
                    if cnt > 1 {
                        album_counts.insert((cid, gid), cnt);
                    }
                }
            }
            for (item, gid_opt) in results.iter_mut().zip(result_gids.into_iter()) {
                if let Some(gid) = gid_opt {
                    item.album_count = album_counts.get(&(item.chat_id, gid)).copied().unwrap_or(0);
                }
            }
        }
        Ok(results)
    }

    pub fn search_hybrid(
        &self,
        query_vec: Option<&[f32]>,
        text_query: &str,
        category: &str,
        top_k: usize,
        include_chats: &[i64],
        exclude_chats: &[i64],
    ) -> Result<Vec<SearchResultItem>> {
        let parsed = sanitize_fts_query(text_query);
        let inc_set: HashSet<i64> = include_chats.iter().copied().collect();
        let exc_set: HashSet<i64> = exclude_chats.iter().copied().collect();
        let cat_filter = if category.is_empty()
            || category.eq_ignore_ascii_case("all")
            || category.eq_ignore_ascii_case("auto")
        {
            None
        } else {
            Some(category.to_lowercase())
        };

        let fetch_k = (top_k * 6).max(300);
        let vec_ranked = if let Some(qv) = query_vec {
            self.vector_search_candidates(qv, fetch_k, cat_filter.as_deref(), &inc_set, &exc_set)?
        } else {
            Vec::new()
        };
        let vec_sim_map: HashMap<i64, f32> = vec_ranked.iter().copied().collect();
        let fts_ranked = self.run_fts_candidates(&parsed.fts_expr)?;

        let ordered_scores: Vec<(i64, f32)> = if vec_ranked.is_empty() && fts_ranked.is_empty() && parsed.pos_clean.is_empty() {
            let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
            let mut stmt = conn.prepare(
                "SELECT uid FROM photos WHERE canonical_uid = uid OR canonical_uid IS NULL ORDER BY uid DESC LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![top_k as i64], |r| r.get::<_, i64>(0))?;
            rows.flatten().map(|u| (u, 1.0f32)).collect()
        } else if fts_ranked.is_empty() {
            vec_ranked
        } else if vec_ranked.is_empty() {
            fts_ranked
                .iter()
                .enumerate()
                .map(|(i, &u)| (u, 1.0 / (60.0 + (i + 1) as f32)))
                .collect()
        } else {
            let has_script_intent = parsed.pos_clean.split_whitespace().any(|t| {
                matches!(
                    t.to_ascii_lowercase().as_str(),
                    "script" | "scripts" | "plugin" | "plugins" | "maxscript"
                )
            });
            let w_fts = if has_script_intent {
                2.2
            } else if parsed.is_code_like {
                1.35
            } else {
                1.0
            };
            fuse_rrf(&vec_ranked, &fts_ranked, 60.0, 1.0, w_fts)
        };

        self.hydrate_search_results(
            ordered_scores,
            &vec_sim_map,
            top_k,
            cat_filter.as_deref(),
            &inc_set,
            &exc_set,
            &parsed.neg_terms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search_image_dual(
        &self,
        clip_vec: Option<&[f32]>,
        shape_vec: Option<&[f32]>,
        text_query: &str,
        category: &str,
        engine_mode: &str,
        top_k: usize,
        include_chats: &[i64],
        exclude_chats: &[i64],
    ) -> Result<Vec<SearchResultItem>> {
        let parsed = sanitize_fts_query(text_query);
        let inc_set: HashSet<i64> = include_chats.iter().copied().collect();
        let exc_set: HashSet<i64> = exclude_chats.iter().copied().collect();
        let cat_filter = if category.is_empty()
            || category.eq_ignore_ascii_case("all")
            || category.eq_ignore_ascii_case("auto")
        {
            None
        } else {
            Some(category.to_lowercase())
        };
        let fetch_k = (top_k * 10).max(500);

        let clip_ranked = if let Some(cv) = clip_vec {
            self.vector_search_candidates(cv, fetch_k, cat_filter.as_deref(), &inc_set, &exc_set)?
        } else {
            Vec::new()
        };
        let shape_ranked = if engine_mode != "clip" {
            if let Some(sv) = shape_vec {
                self.shape_vector_search_candidates(sv, fetch_k, cat_filter.as_deref(), &inc_set, &exc_set)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let fts_ranked = self.run_fts_candidates(&parsed.fts_expr)?;

        let clip_cos_map: HashMap<i64, f32> = clip_ranked.iter().copied().collect();
        let shape_cos_map: HashMap<i64, f32> = shape_ranked.iter().copied().collect();
        let mut sim_map: HashMap<i64, f32> = clip_cos_map.clone();
        for &(u, s) in &shape_ranked {
            sim_map
                .entry(u)
                .and_modify(|prev| {
                    *prev = if engine_mode == "shape" {
                        s.max(*prev * 0.25 + s * 0.75)
                    } else {
                        (0.45 * s + 0.55 * *prev).clamp(0.0, 1.0)
                    };
                })
                .or_insert(s);
        }

        let mut ordered_scores: Vec<(i64, f32)> = if !shape_ranked.is_empty() {
            let (w_shape, w_clip) = if engine_mode == "shape" {
                (1.6f32, 0.35f32)
            } else {
                (0.85f32, 1.25f32)
            };
            let fts_pairs: Vec<(i64, f32)> = fts_ranked.iter().map(|&u| (u, 1.0)).collect();
            let mut fused = fuse_rrf_lists(
                &[
                    (&shape_ranked, w_shape),
                    (&clip_ranked, w_clip),
                    (&fts_pairs, if fts_pairs.is_empty() { 0.0 } else { 0.85 }),
                ],
                25.0,
            );
            let w_sum = (w_shape + w_clip).max(1e-6);
            for (u, sc) in &mut fused {
                let c_cos = clip_cos_map.get(u).copied().unwrap_or(0.0);
                let s_cos = shape_cos_map.get(u).copied().unwrap_or(0.0);
                *sc += 0.020 * ((w_clip * c_cos + w_shape * s_cos) / w_sum);
            }
            fused.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            fused
        } else if !clip_ranked.is_empty() {
            if fts_ranked.is_empty() {
                clip_ranked
            } else {
                fuse_rrf(&clip_ranked, &fts_ranked, 25.0, 1.0, 0.85)
            }
        } else {
            Vec::new()
        };
        ordered_scores.truncate((top_k * 4).max(200));

        self.hydrate_search_results(
            ordered_scores,
            &sim_map,
            top_k,
            cat_filter.as_deref(),
            &inc_set,
            &exc_set,
            &parsed.neg_terms,
        )
    }

    pub fn get_vector_by_uid(&self, uid: i64) -> Option<Vec<f32>> {
        let mut buf = vec![0.0f32; 768];
        if let Ok(base) = self.base_index.read() {
            if base.size() > 0 && base.get(uid as u64, &mut buf).unwrap_or(0) > 0 {
                return Some(buf);
            }
        }
        if let Ok(delta) = self.delta_index.read() {
            if delta.size() > 0 && delta.get(uid as u64, &mut buf).unwrap_or(0) > 0 {
                return Some(buf);
            }
        }
        None
    }

    pub fn get_shape_vector_by_uid(&self, uid: i64) -> Option<Vec<f32>> {
        let guard = self.shape_slot.read().ok()?;
        let slot = guard.as_ref()?;
        let mut buf = vec![0.0f32; slot.meta.dim];
        if let Ok(base) = slot.base_index.read() {
            if base.size() > 0 && base.get(uid as u64, &mut buf).unwrap_or(0) > 0 {
                return Some(buf);
            }
        }
        if let Ok(delta) = slot.delta_index.read() {
            if delta.size() > 0 && delta.get(uid as u64, &mut buf).unwrap_or(0) > 0 {
                return Some(buf);
            }
        }
        None
    }

    pub fn resolve_uid_by_chat_msg(&self, chat_id: i64, msg_id: i64) -> Option<i64> {
        let conn = self.conn.lock().ok()?;
        conn.query_row(
            "SELECT uid FROM photos WHERE chat_id = ?1 AND msg_id = ?2 LIMIT 1",
            params![chat_id, msg_id],
            |r| r.get(0),
        )
        .ok()
    }

    pub fn get_sync_last_msg_id(&self, chat_id: i64) -> i64 {
        let Ok(conn) = self.conn.lock() else { return 0; };
        conn.query_row(
            "SELECT last_msg_id FROM sync_state WHERE chat_id = ?1",
            params![chat_id],
            |r| r.get(0),
        )
        .unwrap_or(0)
    }

    /// Returns `(last_msg_id, scan_head_id, scan_floor_id, db_min_msg_id, db_max_msg_id)` for gap-safe cold-start resume.
    pub fn get_sync_cursor(&self, chat_id: i64) -> (i64, i64, i64, i64, i64) {
        let Ok(conn) = self.conn.lock() else {
            return (0, 0, 0, 0, 0);
        };
        let (last_id, head_id, floor_id): (i64, i64, i64) = conn
            .query_row(
                "SELECT COALESCE(last_msg_id, 0), COALESCE(scan_head_id, 0), COALESCE(scan_floor_id, 0)
                 FROM sync_state WHERE chat_id = ?1",
                params![chat_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap_or((0, 0, 0));
        let (db_min, db_max): (i64, i64) = conn
            .query_row(
                "SELECT COALESCE(MIN(mid), 0), COALESCE(MAX(mid), 0) FROM (
                    SELECT msg_id AS mid FROM photos WHERE chat_id = ?1
                    UNION ALL
                    SELECT msg_id AS mid FROM post_mirrors WHERE chat_id = ?1
                 )",
                params![chat_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap_or((0, 0));
        (last_id, head_id, floor_id, db_min, db_max)
    }

    /// Persists a verified contiguous scanned range `[floor_id ..= head_id]` (when a window completes with 0 failed chunks).
    pub fn update_sync_scan_span(
        &self,
        chat_id: i64,
        channel_title: &str,
        channel_username: &str,
        head_id: i64,
        floor_id: i64,
    ) -> Result<()> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        conn.execute(
            "INSERT INTO sync_state (chat_id, channel_title, channel_username, scan_head_id, scan_floor_id, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(chat_id) DO UPDATE SET
               channel_title = CASE WHEN excluded.channel_title != '' THEN excluded.channel_title ELSE sync_state.channel_title END,
               channel_username = CASE WHEN excluded.channel_username != '' THEN excluded.channel_username ELSE sync_state.channel_username END,
               scan_head_id = MAX(sync_state.scan_head_id, excluded.scan_head_id),
               scan_floor_id = CASE
                 WHEN excluded.scan_floor_id > 0 AND sync_state.scan_floor_id > 0
                   THEN MIN(sync_state.scan_floor_id, excluded.scan_floor_id)
                 WHEN excluded.scan_floor_id > 0 THEN excluded.scan_floor_id
                 ELSE sync_state.scan_floor_id
               END,
               updated_at = excluded.updated_at",
            params![chat_id, channel_title, channel_username, head_id, floor_id, now],
        )?;
        Ok(())
    }

    pub fn update_channel_total(
        &self,
        chat_id: i64,
        channel_title: &str,
        channel_username: &str,
        total_in_telegram: i64,
    ) -> Result<()> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        conn.execute(
            "INSERT INTO sync_state (chat_id, channel_title, channel_username, total_in_telegram, last_count_checked_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?5)
             ON CONFLICT(chat_id) DO UPDATE SET
               channel_title = CASE WHEN excluded.channel_title != '' THEN excluded.channel_title ELSE sync_state.channel_title END,
               channel_username = CASE WHEN excluded.channel_username != '' THEN excluded.channel_username ELSE sync_state.channel_username END,
               total_in_telegram = CASE WHEN excluded.total_in_telegram > 0 THEN excluded.total_in_telegram ELSE sync_state.total_in_telegram END,
               last_count_checked_at = excluded.last_count_checked_at",
            params![chat_id, channel_title, channel_username, total_in_telegram, now],
        )?;
        Ok(())
    }

    /// Clear cached total-count metadata for any group not in `ticked_chat_ids`.
    /// Preserves downloaded media/pack rows (`photos`, `post_mirrors`, `thumbs.pak`).
    pub fn clear_unticked_channel_totals(&self, ticked_chat_ids: &[i64]) -> Result<usize> {
        let ticked: HashSet<i64> = ticked_chat_ids.iter().copied().collect();
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        let candidates: Vec<i64> = {
            let mut st = conn.prepare(
                "SELECT chat_id FROM sync_state WHERE total_in_telegram > 0 OR last_count_checked_at > 0",
            )?;
            let rows = st.query_map([], |r| r.get::<_, i64>(0))?;
            rows.flatten().collect()
        };
        let mut cleared = 0usize;
        let tx = conn.unchecked_transaction()?;
        {
            let mut upd = tx.prepare_cached(
                "UPDATE sync_state SET total_in_telegram = 0, last_count_checked_at = 0, is_complete = 0 WHERE chat_id = ?1",
            )?;
            for cid in candidates {
                if !ticked.contains(&cid) {
                    cleared += upd.execute(params![cid])?;
                }
            }
        }
        tx.commit()?;
        Ok(cleared)
    }

    pub fn update_sync_state(
        &self,
        chat_id: i64,
        channel_title: &str,
        channel_username: &str,
        last_msg_id: i64,
        delta_indexed: i64,
    ) -> Result<()> {
        self.update_sync_state_ex(chat_id, channel_title, channel_username, last_msg_id, delta_indexed, false)
    }

    pub fn update_sync_state_ex(
        &self,
        chat_id: i64,
        channel_title: &str,
        channel_username: &str,
        last_msg_id: i64,
        delta_indexed: i64,
        is_complete: bool,
    ) -> Result<()> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let comp = i64::from(is_complete);
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        conn.execute(
            "INSERT INTO sync_state (chat_id, channel_title, channel_username, last_msg_id, total_indexed, is_complete, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(chat_id) DO UPDATE SET
               channel_title = CASE WHEN excluded.channel_title != '' THEN excluded.channel_title ELSE sync_state.channel_title END,
               channel_username = CASE WHEN excluded.channel_username != '' THEN excluded.channel_username ELSE sync_state.channel_username END,
               last_msg_id = MAX(sync_state.last_msg_id, excluded.last_msg_id),
               total_indexed = sync_state.total_indexed + excluded.total_indexed,
               total_in_telegram = CASE
                 WHEN sync_state.total_in_telegram > 0 THEN MAX(
                   sync_state.total_in_telegram,
                   (SELECT COUNT(*) FROM photos p WHERE p.chat_id = ?1)
                   + (SELECT COUNT(*) FROM post_mirrors pm WHERE pm.chat_id = ?1)
                 )
                 ELSE sync_state.total_in_telegram
               END,
               is_complete = MAX(sync_state.is_complete, excluded.is_complete),
               updated_at = excluded.updated_at",
            params![chat_id, channel_title, channel_username, last_msg_id, delta_indexed, comp, now],
        )?;
        Ok(())
    }

    pub fn list_channels(&self) -> Result<Vec<ChannelInfo>> {
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        let mut stmt = conn.prepare(
            "SELECT p.chat_id,
                    MAX(p.channel_title),
                    COUNT(*) + COALESCE((
                        SELECT COUNT(*) FROM post_mirrors pm
                        WHERE pm.chat_id = p.chat_id
                          AND NOT EXISTS (
                              SELECT 1 FROM photos p2
                              WHERE p2.chat_id = pm.chat_id AND p2.msg_id = pm.msg_id
                          )
                    ), 0),
                    SUM(CASE WHEN p.clip_indexed = 1 THEN 1 ELSE 0 END) + COALESCE((
                        SELECT COUNT(*) FROM post_mirrors pm
                        WHERE pm.chat_id = p.chat_id
                          AND NOT EXISTS (
                              SELECT 1 FROM photos p2
                              WHERE p2.chat_id = pm.chat_id AND p2.msg_id = pm.msg_id
                          )
                    ), 0),
                    COALESCE(s.last_msg_id, 0),
                    COALESCE(s.total_in_telegram, 0),
                    COALESCE(s.last_count_checked_at, 0),
                    COALESCE(s.is_complete, 0),
                    COALESCE(s.updated_at, 0),
                    COALESCE(s.scan_floor_id, 0)
             FROM photos p
             LEFT JOIN sync_state s ON s.chat_id = p.chat_id
             GROUP BY p.chat_id
             UNION ALL
             SELECT s.chat_id, s.channel_title, 0, 0, s.last_msg_id, s.total_in_telegram, s.last_count_checked_at, s.is_complete, s.updated_at, COALESCE(s.scan_floor_id, 0)
             FROM sync_state s
             WHERE NOT EXISTS (SELECT 1 FROM photos p WHERE p.chat_id = s.chat_id)
             ORDER BY 3 DESC",
        )?;
        let rows = stmt.query_map([], |r| {
            let cnt: i64 = r.get(2)?;
            let total_tg: i64 = r.get(5)?;
            let last_chk: i64 = r.get(6)?;
            let comp: i64 = r.get(7)?;
            let floor_id: i64 = r.get(9)?;
            Ok(ChannelInfo {
                chat_id: r.get(0)?,
                title: r.get(1)?,
                count: cnt,
                clip_indexed_count: r.get(3)?,
                last_msg_id: r.get(4)?,
                total_in_telegram: total_tg,
                last_count_checked_at: last_chk,
                is_complete: is_channel_truly_complete(cnt, total_tg, comp != 0, floor_id),
                updated_at: r.get(8)?,
            })
        })?;
        Ok(rows.flatten().collect())
    }

    pub fn stats(&self) -> Result<IndexStats> {
        let conn = self.conn.lock().map_err(|_| anyhow::anyhow!("db lock poisoned"))?;
        let total_photos: i64 = conn
            .query_row("SELECT COUNT(*) FROM photos", [], |r| r.get(0))
            .unwrap_or(0);
        let total_mirrors: i64 = conn
            .query_row("SELECT COUNT(*) FROM post_mirrors", [], |r| r.get(0))
            .unwrap_or(0);
        let clip_indexed_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM photos WHERE clip_indexed = 1", [], |r| r.get(0))
            .unwrap_or(0);
        let pending_index_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM photos WHERE (canonical_uid = uid OR canonical_uid IS NULL) AND pak_len > 0 AND clip_indexed = 0",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let base_sz = self.base_index.read().map(|i| i.size()).unwrap_or(0);
        let delta_sz = self.delta_index.read().map(|i| i.size()).unwrap_or(0);
        let (shape_vectors_count, shape_model_id, shape_dim) = self
            .shape_slot
            .read()
            .ok()
            .and_then(|g| {
                g.as_ref().map(|s| {
                    let sb = s.base_index.read().map(|i| i.size()).unwrap_or(0);
                    let sd = s.delta_index.read().map(|i| i.size()).unwrap_or(0);
                    (sb + sd, s.meta.model_id.clone(), s.meta.dim)
                })
            })
            .unwrap_or_else(|| (0, String::new(), 0));
        Ok(IndexStats {
            total_photos,
            total_mirrors,
            clip_indexed_count,
            pending_index_count,
            vectors_count: base_sz + delta_sz,
            shape_vectors_count,
            shape_model_id,
            shape_dim,
            pak_mb: (self.pack.size_mb() * 100.0).round() / 100.0,
        })
    }
}

#[cfg(test)]
impl StorageEngine {
    pub fn bench_usearch_stats(&self) -> (usize, usize, usize, usize, usize, usize) {
        let b = self.base_index.read().unwrap();
        let (sc, sea, ses) = if let Some(ref slot) = *self.shape_slot.read().unwrap() {
            let sb = slot.base_index.read().unwrap();
            (sb.connectivity(), sb.expansion_add(), sb.expansion_search())
        } else {
            (0, 0, 0)
        };
        (b.connectivity(), b.expansion_add(), b.expansion_search(), sc, sea, ses)
    }

    pub fn bench_usearch_search(&self, is_shape: bool, qv: &[f32], fetch_k: usize, exp_search: Option<usize>) -> Vec<(i64, f32)> {
        let run = |base: &Index| -> Vec<(i64, f32)> {
            let orig = base.expansion_search();
            if let Some(es) = exp_search {
                base.change_expansion_search(es);
            }
            let res = base.search(qv, fetch_k.min(base.size())).ok();
            if exp_search.is_some() {
                base.change_expansion_search(orig);
            }
            res.map(|m| m.keys.iter().zip(m.distances.iter()).map(|(&k, &d)| (k as i64, (1.0 - d).clamp(0.0, 1.0))).collect()).unwrap_or_default()
        };
        if is_shape {
            let g = self.shape_slot.read().unwrap();
            let Some(ref slot) = *g else { return Vec::new(); };
            let b = slot.base_index.read().unwrap();
            run(&b)
        } else {
            let b = self.base_index.read().unwrap();
            run(&b)
        }
    }

    pub fn bench_fts_search(&self, text_query: &str) -> Vec<i64> {
        let parsed = sanitize_fts_query(text_query);
        self.run_fts_candidates(&parsed.fts_expr).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_vec(idx: usize, val: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; 768];
        v[idx] = val;
        v
    }

    #[test]
    fn test_fts5_sanitizer_handles_quotes_cpp_and_no_car_wildcard() {
        let p = sanitize_fts_query("car");
        assert_eq!(p.fts_expr, "(\"car\" OR \"cars\")");
        assert!(!p.fts_expr.contains('*'), "short token 'car' must not use prefix '*'");

        let p2 = sanitize_fts_query("C++ \"boucle sofa\" -bar -stool");
        assert_eq!(p2.neg_terms, vec!["bar", "stool"]);
        assert!(p2.fts_expr.contains("\"boucle sofa\""));
        assert!(!p2.fts_expr.contains("C++"));
        assert!(p2.is_code_like);

        let p3 = sanitize_fts_query("\"unbalanced armchair");
        assert_eq!(p3.fts_expr, "\"unbalanced\"* \"armchair\"*");

        let p4 = sanitize_fts_query("3274465");
        assert!(p4.is_code_like);
        assert_eq!(p4.fts_expr, "\"3274465\"*");
    }

    #[test]
    fn test_scripts_query_strips_3dsmax_noise_and_ors_script_terms() {
        let p = sanitize_fts_query("3ds max script plugin");
        let low = p.fts_expr.to_ascii_lowercase();
        assert!(!low.contains("3ds"), "generic host '3ds' must be stripped: {}", p.fts_expr);
        assert!(!low.contains("\"max\""), "generic host 'max' must be stripped: {}", p.fts_expr);
        assert!(low.contains("\"script\"*"), "must keep script clause: {}", p.fts_expr);
        assert!(low.contains("\"plugin\"*"), "must keep plugin clause: {}", p.fts_expr);
        assert!(low.contains(" or "), "must OR script/plugin terms: {}", p.fts_expr);

        // Non-script categories remain completely unchanged
        let chair = sanitize_fts_query("dining chair");
        assert_eq!(chair.fts_expr, "\"dining\"* \"chair\"*");
    }

    #[test]
    fn test_rrf_k60_fusion_and_bm25_order() {
        let vec_ranked = vec![(10, 0.90), (20, 0.85), (30, 0.80)];
        let fts_ranked = vec![20, 40, 10]; // rank 1 = uid 20 (most negative bm25)
        let fused = fuse_rrf(&vec_ranked, &fts_ranked, 60.0, 1.0, 1.0);
        // uid 20 = 1/62 + 1/61, uid 10 = 1/61 + 1/63 -> uid 20 > uid 10 > uid 40 > uid 30
        assert_eq!(fused[0].0, 20);
        assert_eq!(fused[1].0, 10);
    }

    #[test]
    fn test_view_delta_checkpoint_and_batched_search_parity() {
        let tmp = std::env::temp_dir().join(format!("assetlens_storage_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let st = StorageEngine::open(tmp.clone()).unwrap();

        let rec1 = IngestRecord {
            chat_id: -1001,
            msg_id: 10,
            channel_title: "Sky".into(),
            channel_username: "sky".into(),
            caption: "Red sports car model".into(),
            category: "Transport::Ground transport".into(),
            created_at: 1700000000,
            dhash_u64: 0x0F0F_0F0F_0F0F_0F0F,
            jpeg_bytes: vec![1, 2, 3, 4],
            grouped_id: None,
        };
        let rec2 = IngestRecord {
            chat_id: -1002,
            msg_id: 11,
            channel_title: "RugHub".into(),
            channel_username: "rughub".into(),
            caption: "Wool beige carpet rug".into(),
            category: "Decoration::Carpets".into(),
            created_at: 1700000010,
            dhash_u64: 0xF0F0_F0F0_F0F0_F0F0,
            jpeg_bytes: vec![5, 6, 7, 8],
            grouped_id: None,
        };

        let (added, _) = st
            .commit_batch(vec![(rec1, unit_vec(0, 1.0)), (rec2, unit_vec(1, 1.0))])
            .unwrap();
        assert_eq!(added, 2);

        // Pack tail read works before checkpoint remap
        assert_eq!(st.get_thumb_bytes(1), Some(vec![1, 2, 3, 4]));

        // Search "car" must find rec1 and NEVER leak "carpet" (rec2)
        let hits = st.search_hybrid(None, "car", "all", 10, &[], &[]).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].uid, 1);

        // Checkpoint merges delta into vectors.usearch and re-opens view() cleanly
        st.save_index().unwrap();
        assert!(st.vec_path.exists());
        assert_eq!(st.stats().unwrap().vectors_count, 2);
        assert!(st.get_vector_by_uid(1).is_some());

        // Filtered search works across selective subset after view() reopen
        let f_hits = st
            .search_hybrid(Some(&unit_vec(1, 1.0)), "", "Decoration", 10, &[-1002], &[])
            .unwrap();
        assert_eq!(f_hits.len(), 1);
        assert_eq!(f_hits[0].uid, 2);

        // Batched IN lookup preserves vector similarity ordering when queried unfiltered
        let ord_hits = st
            .search_hybrid(Some(&unit_vec(1, 1.0)), "", "all", 10, &[], &[])
            .unwrap();
        assert_eq!(ord_hits.len(), 2);
        assert_eq!(ord_hits[0].uid, 2);
        assert_eq!(ord_hits[1].uid, 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_fts_migration_rebuild_and_sync_state_persistence() {
        let tmp = std::env::temp_dir().join(format!("assetlens_fts_mig_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let db_path = tmp.join("metadata.db");
        {
            let legacy = Connection::open(&db_path).unwrap();
            legacy
                .execute_batch(
                    "CREATE TABLE photos (
                        uid INTEGER PRIMARY KEY AUTOINCREMENT,
                        chat_id INTEGER NOT NULL,
                        msg_id INTEGER NOT NULL,
                        canonical_uid INTEGER,
                        dhash TEXT NOT NULL DEFAULT '',
                        pak_offset INTEGER NOT NULL DEFAULT 0,
                        pak_len INTEGER NOT NULL DEFAULT 0,
                        caption TEXT NOT NULL DEFAULT '',
                        channel_title TEXT NOT NULL DEFAULT '',
                        channel_username TEXT NOT NULL DEFAULT '',
                        category TEXT NOT NULL DEFAULT '',
                        created_at INTEGER NOT NULL DEFAULT 0,
                        UNIQUE(chat_id, msg_id)
                    );
                    INSERT INTO photos (chat_id, msg_id, canonical_uid, caption, channel_title, category)
                    VALUES (-1001, 42, 1, 'Vintage walnut lounge armchair', 'Sky', 'Furniture::Arm chair');",
                )
                .unwrap();
        }
        let st = StorageEngine::open(tmp.clone()).unwrap();
        {
            let conn = st.conn.lock().unwrap();
            conn.execute("UPDATE photos SET clip_indexed = 1 WHERE uid = 1", []).unwrap();
        }
        let hits = st.search_hybrid(None, "walnut armchair", "all", 10, &[], &[]).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].uid, 1);

        assert_eq!(st.get_sync_last_msg_id(-1001), 0);
        st.update_sync_state(-1001, "Sky", "sky", 500, 12).unwrap();
        st.update_sync_state(-1001, "Sky", "sky", 450, 3).unwrap();
        assert_eq!(st.get_sync_last_msg_id(-1001), 500);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_shape_dual_index_checkpoint_mismatch_and_rrf_fusion() {
        let tmp = std::env::temp_dir().join(format!("assetlens_shape_idx_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let st = StorageEngine::open(tmp.clone()).unwrap();

        // No shape index configured yet -> clean stats
        assert_eq!(st.stats().unwrap().shape_vectors_count, 0);
        assert!(!st.ensure_shape_index("dinov2-with-registers-large", 16).unwrap());

        let rec1 = IngestRecord {
            chat_id: -1001,
            msg_id: 1,
            channel_title: "C1".into(),
            channel_username: "c1".into(),
            caption: "Curved boucle armchair".into(),
            category: "Furniture::Arm chair".into(),
            created_at: 1700000000,
            dhash_u64: 1111,
            jpeg_bytes: vec![1, 2, 3],
            grouped_id: None,
        };
        let rec2 = IngestRecord {
            chat_id: -1001,
            msg_id: 2,
            channel_title: "C1".into(),
            channel_username: "c1".into(),
            caption: "Square wood stool".into(),
            category: "Furniture::Chair".into(),
            created_at: 1700000001,
            dhash_u64: 2222,
            jpeg_bytes: vec![4, 5, 6],
            grouped_id: None,
        };

        let mut sv1 = vec![0.0f32; 16];
        sv1[0] = 1.0;
        let mut sv2 = vec![0.0f32; 16];
        sv2[1] = 1.0;

        let (added, _) = st
            .commit_batch_with_shapes(vec![
                (rec1, unit_vec(0, 1.0), Some(sv1.clone())),
                (rec2, unit_vec(0, 1.0), Some(sv2.clone())),
            ])
            .unwrap();
        assert_eq!(added, 2);
        assert_eq!(st.stats().unwrap().shape_vectors_count, 2);

        // Save checkpoint and verify view() persists across reopen
        st.save_index().unwrap();
        assert!(st.shape_vec_path.exists());
        assert!(st.get_shape_vector_by_uid(1).is_some());

        // Dual RRF search in shape mode ranks sv2 match (uid 2) first even when CLIP ties on unit_vec(0)
        let hits = st
            .search_image_dual(Some(&unit_vec(0, 1.0)), Some(&sv2), "", "auto", "shape", 10, &[], &[])
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].uid, 2);

        // Reopen detects compatible shape_index_meta.json
        drop(st);
        let st2 = StorageEngine::open(tmp.clone()).unwrap();
        assert_eq!(st2.stats().unwrap().shape_vectors_count, 2);
        assert_eq!(st2.stats().unwrap().shape_dim, 16);

        // Switching to a different model/dim resets incompatible shape index cleanly
        assert!(st2.ensure_shape_index("dinov3-vitl16", 32).unwrap());
        assert_eq!(st2.stats().unwrap().shape_vectors_count, 0);
        assert_eq!(st2.stats().unwrap().shape_dim, 32);

        let _ = fs::remove_dir_all(&tmp);
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "assetlens_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::create_dir_all(&p);
        p
    }

    #[test]
    fn test_migration_preserves_existing_vectors_as_clip_indexed() {
        let tmp = temp_test_dir("mig_clip_idx");
        let st = StorageEngine::open(tmp.clone()).unwrap();
        let rec = IngestRecord {
            chat_id: -1001,
            msg_id: 10,
            channel_title: "Chan".into(),
            channel_username: "chan".into(),
            caption: "Modern sofa".into(),
            category: "Furniture::Sofa".into(),
            created_at: 1700000010,
            dhash_u64: 99,
            jpeg_bytes: vec![1, 2, 3, 4],
            grouped_id: None,
        };
        let (added, _) = st
            .commit_batch_with_shapes(vec![(rec, unit_vec(0, 1.0), None)])
            .unwrap();
        assert_eq!(added, 1);
        st.save_index().unwrap();
        drop(st);

        // Simulate pre-migration DB by resetting clip_indexed = 0
        {
            let conn = Connection::open(tmp.join("metadata.db")).unwrap();
            conn.execute("UPDATE photos SET clip_indexed = 0", []).unwrap();
        }

        let st2 = StorageEngine::open(tmp.clone()).unwrap();
        assert_eq!(st2.count_pending_index(false), 0);
        let stats = st2.stats().unwrap();
        assert_eq!(stats.clip_indexed_count, 1);
        assert_eq!(stats.pending_index_count, 0);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_stage_a_and_stage_b_decoupled_pipeline_and_search_safety() {
        let tmp = temp_test_dir("stage_ab");
        let st = StorageEngine::open(tmp.clone()).unwrap();
        let rec = IngestRecord {
            chat_id: -1002,
            msg_id: 21,
            channel_title: "Chan2".into(),
            channel_username: "chan2".into(),
            caption: "Oak dining table".into(),
            category: String::new(),
            created_at: 1700000020,
            dhash_u64: 0,
            jpeg_bytes: vec![9, 8, 7, 6],
            grouped_id: None,
        };
        let committed = st.commit_downloaded_batch(vec![rec]).unwrap();
        assert_eq!(committed, 1);
        st.remap_pack().unwrap();

        // Pending index = 1, clip_indexed = 0, and search must not return unindexed item
        assert_eq!(st.count_pending_index(false), 1);
        let stats_a = st.stats().unwrap();
        assert_eq!(stats_a.total_photos, 1);
        assert_eq!(stats_a.clip_indexed_count, 0);
        assert_eq!(stats_a.pending_index_count, 1);

        let hits_before = st
            .search_hybrid(Some(&unit_vec(0, 1.0)), "Oak dining table", "all", 10, &[], &[])
            .unwrap();
        assert!(hits_before.is_empty(), "unindexed Stage A item must not appear in search");

        let pending = st.fetch_pending_index_batch(10, false);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].jpeg_bytes, vec![9, 8, 7, 6]);

        let (indexed_n, _) = st
            .commit_indexed_batch(vec![IndexedUpdate {
                uid: pending[0].uid,
                dhash_u64: 4242,
                category: "Furniture::Table".into(),
                clip_vec: unit_vec(0, 1.0),
                shape_vec: None,
            }])
            .unwrap();
        assert_eq!(indexed_n, 1);
        assert_eq!(st.count_pending_index(false), 0);

        let hits_after = st
            .search_hybrid(Some(&unit_vec(0, 1.0)), "Oak dining table", "all", 10, &[], &[])
            .unwrap();
        assert_eq!(hits_after.len(), 1);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_sync_state_total_in_telegram_and_is_complete_transitions() {
        let tmp = temp_test_dir("sync_totals");
        let st = StorageEngine::open(tmp.clone()).unwrap();

        st.update_channel_total(-1003, "Studio3D", "studio3d", 500).unwrap();
        let chs1 = st.list_channels().unwrap();
        assert_eq!(chs1.len(), 1);
        assert_eq!(chs1[0].total_in_telegram, 500);
        assert!(!chs1[0].is_complete);

        st.update_sync_state_ex(-1003, "Studio3D", "studio3d", 120, 50, false)
            .unwrap();
        let chs2 = st.list_channels().unwrap();
        assert_eq!(chs2[0].last_msg_id, 120);
        assert!(!chs2[0].is_complete);

        st.update_sync_state_ex(-1003, "Studio3D", "studio3d", 250, 450, true)
            .unwrap();
        let chs3 = st.list_channels().unwrap();
        assert_eq!(chs3[0].last_msg_id, 250);
        assert_eq!(chs3[0].total_in_telegram, 500);
        assert!(chs3[0].is_complete);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_filter_existing_msg_ids_resume_dedup() {
        let tmp = temp_test_dir("resume_dedup");
        let st = StorageEngine::open(tmp.clone()).unwrap();
        let recs = vec![
            IngestRecord {
                chat_id: -1004,
                msg_id: 101,
                channel_title: "C4".into(),
                channel_username: "c4".into(),
                caption: "Chair A".into(),
                category: String::new(),
                created_at: 1700000030,
                dhash_u64: 0,
                jpeg_bytes: vec![1, 1],
                grouped_id: None,
            },
            IngestRecord {
                chat_id: -1004,
                msg_id: 102,
                channel_title: "C4".into(),
                channel_username: "c4".into(),
                caption: "Chair B".into(),
                category: String::new(),
                created_at: 1700000031,
                dhash_u64: 0,
                jpeg_bytes: vec![2, 2],
                grouped_id: None,
            },
        ];
        assert_eq!(st.commit_downloaded_batch(recs).unwrap(), 2);

        let existing = st.filter_existing_msg_ids(-1004, &[100, 101, 102, 103]);
        assert!(existing.contains(&101));
        assert!(existing.contains(&102));
        assert!(!existing.contains(&100));
        assert!(!existing.contains(&103));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_grouped_id_scoping_coalesce_ordering_and_album_count() {
        let tmp = temp_test_dir("grouped_id_album");
        let st = StorageEngine::open(tmp.clone()).unwrap();

        // Confirm partial (chat_id, grouped_id) index was created
        {
            let conn = st.conn.lock().unwrap();
            let idx_exists: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name='idx_photos_chat_grouped'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(idx_exists, 1);
        }

        let mk = |cid: i64, mid: i64, cap: &str, gid: Option<i64>, dh: u64| IngestRecord {
            chat_id: cid,
            msg_id: mid,
            channel_title: format!("Chan{cid}"),
            channel_username: format!("chan{}", cid.abs()),
            caption: cap.into(),
            category: "Furniture::Chair".into(),
            created_at: 1700000000 + mid,
            dhash_u64: dh,
            jpeg_bytes: vec![mid as u8, 2, 3],
            grouped_id: gid,
        };

        // Two different chats share identical grouped_id = 77777; chat -1001 inserted out of msg_id order
        let (added, _) = st
            .commit_batch(vec![
                (mk(-1001, 30, "Side view chair album", Some(77777), 101), unit_vec(0, 1.0)),
                (mk(-1001, 10, "Front view chair album", Some(77777), 102), unit_vec(0, 0.99)),
                (mk(-1001, 20, "Back view chair album", Some(77777), 103), unit_vec(0, 0.98)),
                (mk(-1001, 40, "Solo standalone chair", None, 104), unit_vec(1, 1.0)),
                (mk(-1002, 5, "Other chat shared gid", Some(77777), 201), unit_vec(2, 1.0)),
                (mk(-1002, 6, "Other chat second angle", Some(77777), 202), unit_vec(2, 0.99)),
            ])
            .unwrap();
        assert_eq!(added, 6);

        // 1. Batched album_count in search results (strictly per (chat_id, grouped_id))
        let hits = st.search_hybrid(Some(&unit_vec(0, 1.0)), "chair", "all", 10, &[], &[]).unwrap();
        let solo = hits.iter().find(|r| r.chat_id == -1001 && r.msg_id == 40).unwrap();
        assert_eq!(solo.album_count, 0);
        let a_1001 = hits.iter().find(|r| r.chat_id == -1001 && r.msg_id == 10).unwrap();
        assert_eq!(a_1001.album_count, 3);
        let a_1002 = hits.iter().find(|r| r.chat_id == -1002 && r.msg_id == 5).unwrap();
        assert_eq!(a_1002.album_count, 2);

        // 2. Sibling lookup strictly scoped by chat_id AND ordered by msg_id ASC
        let sibs_1001 = st.get_album_siblings(a_1001.uid).unwrap();
        assert_eq!(sibs_1001.len(), 3);
        let mids_1001: Vec<i64> = sibs_1001.iter().map(|s| s.msg_id).collect();
        assert_eq!(mids_1001, vec![10, 20, 30]);
        assert!(sibs_1001.iter().all(|s| s.chat_id == -1001));
        assert!(st.get_album_siblings(solo.uid).unwrap().is_empty());

        // 3. Re-ingesting with grouped_id=None MUST NEVER overwrite non-null grouped_id=77777
        st.commit_downloaded_batch(vec![mk(-1001, 10, "Front", None, 0)]).unwrap();
        st.commit_downloaded_batch(vec![mk(-1001, 40, "Solo backfilled", Some(88888), 0)]).unwrap();
        let sibs_after = st.get_album_siblings(a_1001.uid).unwrap();
        assert_eq!(sibs_after.len(), 3, "non-null grouped_id must remain intact when None arrives");

        // 4. Explicit NULL -> non-null backfill helper updates solo msg 40 without overwriting msg 10
        assert_eq!(st.update_grouped_ids_batch(&[(-1001, 10, 12345)]).unwrap(), 0);
        let targets = st.fetch_null_grouped_id_targets(Some(&[-1001]), 50).unwrap();
        assert!(targets.is_empty(), "solo msg 40 already coalesced on re-insert");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_ten_group_dedup_single_pak_and_unbounded_dhash() {
        let tmp = temp_test_dir("ten_group_dedup");
        let st = StorageEngine::open(tmp.clone()).unwrap();

        // Seed 50,050 distinct non-zero dHashes to verify capacity well beyond 50,000
        {
            let mut dh = st.recent_dhashes.write().unwrap();
            for i in 1..=50_050i64 {
                dh.push((10_000_000 + i, (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1)));
            }
        }
        assert!(st.recent_dhashes.read().unwrap().len() >= 50_050);

        // Encode a valid 32x32 synthetic JPEG for 10 different Telegram groups
        let img = image::RgbImage::from_fn(32, 32, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 7) as u8, 180])
        });
        let mut jpeg = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut jpeg), image::ImageFormat::Jpeg)
            .unwrap();

        let mut records = Vec::new();
        for g in 0..10i64 {
            records.push(IngestRecord {
                chat_id: -2000 - g,
                msg_id: 100 + g,
                channel_title: format!("Channel {g}"),
                channel_username: format!("chan{g}"),
                caption: "Curved oak armchair 3dsky".into(),
                category: "Furniture::Arm chair".into(),
                created_at: 1700000100 + g,
                dhash_u64: 0,
                jpeg_bytes: jpeg.clone(),
                grouped_id: None,
            });
        }

        // Commit 10 duplicates across 10 different chats in Stage A -> 1 pak slice & 1 canonical row
        let added = st.commit_downloaded_batch(records).unwrap();
        assert_eq!(added, 1, "10 duplicates must produce only 1 canonical row in Stage A");
        let stats = st.stats().unwrap();
        assert_eq!(stats.total_photos, 1);
        assert_eq!(stats.total_mirrors, 9, "All 9 mirror posts stored in post_mirrors");

        // Index the single canonical pending item -> 1 CLIP vector + 1 Shape vector
        st.ensure_shape_index("test_shape", 8).unwrap();
        let pending = st.fetch_pending_index_batch(10, false);
        assert_eq!(pending.len(), 1);
        let dh_val = st.recent_dhashes.read().unwrap().last().map(|x| x.1).unwrap_or(1);
        let (ix_n, _) = st
            .commit_indexed_batch(vec![IndexedUpdate {
                uid: pending[0].uid,
                dhash_u64: dh_val,
                category: "Furniture::Arm chair".into(),
                clip_vec: unit_vec(0, 1.0),
                shape_vec: Some(vec![1.0; 8]),
            }])
            .unwrap();
        assert_eq!(ix_n, 1);
        let stats_after = st.stats().unwrap();
        assert_eq!(stats_after.vectors_count, 1, "Expected exactly 1 CLIP vector");
        assert_eq!(stats_after.shape_vectors_count, 1, "Expected exactly 1 Shape vector");

        let hits = st.search_hybrid(Some(&unit_vec(0, 1.0)), "armchair", "all", 10, &[], &[]).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].sources.len(), 10, "All 10 channel links must stay reachable");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_list_channels_excludes_overlapping_post_mirrors() {
        let tmp = temp_test_dir("list_channels_overlap");
        let st = StorageEngine::open(tmp.clone()).unwrap();
        let rec = IngestRecord {
            chat_id: -3001,
            msg_id: 50,
            channel_title: "Scenes".into(),
            channel_username: "scenes3d".into(),
            caption: "Chair".into(),
            category: String::new(),
            created_at: 1700000050,
            dhash_u64: 123,
            jpeg_bytes: vec![1, 2, 3],
            grouped_id: None,
        };
        st.commit_downloaded_batch(vec![rec]).unwrap();
        st.update_channel_total(-3001, "Scenes", "scenes3d", 2).unwrap();

        // Insert 1 overlapping mirror (same chat_id, msg_id=50) and 1 non-overlapping mirror (msg_id=51)
        {
            let conn = st.conn.lock().unwrap();
            conn.execute(
                "INSERT INTO post_mirrors (canonical_uid, chat_id, msg_id, channel_title, channel_username, caption)
                 VALUES (1, -3001, 50, 'Scenes', 'scenes3d', 'dup-overlap'),
                        (1, -3001, 51, 'Scenes', 'scenes3d', 'dedup-only')",
                [],
            )
            .unwrap();
        }
        let chs = st.list_channels().unwrap();
        let ch = chs.iter().find(|c| c.chat_id == -3001).unwrap();
        assert_eq!(ch.count, 2, "must count 1 photo + 1 non-overlapping mirror = 2 (never double-count overlapping msg_id 50)");
        assert!(ch.is_complete);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_dhash_pigeonhole_parity_and_sync_cursor() {
        let tmp = temp_test_dir("dhash_pigeonhole_cursor");
        let st = StorageEngine::open(tmp.clone()).unwrap();

        // Seed 50k hashes directly (bypassing append_recent_dhashes to verify lazy bucket catch-up)
        let target_dh: u64 = 0x1234_5678_9ABC_DEF1;
        {
            let mut dh = st.recent_dhashes.write().unwrap();
            for i in 1..=2000i64 {
                dh.push((i, (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1)));
            }
            dh.push((9999, target_dh));
        }

        // Flip 4 bits in DIFFERENT 13/12-bit bands (worst case for 5-band pigeonhole!) -> MUST still match!
        let four_flips = target_dh ^ (1u64 << 2) ^ (1u64 << 15) ^ (1u64 << 28) ^ (1u64 << 55);
        assert_eq!(hamming_distance_u64(target_dh, four_flips), 4);
        assert_eq!(st.find_dhash_match(four_flips), Some(9999));

        // 5 flips across bands -> should NOT match
        let five_flips = four_flips ^ (1u64 << 41);
        assert_eq!(st.find_dhash_match(five_flips), None);

        // Gap-safe sync cursor test
        st.update_sync_scan_span(-4001, "Free3D", "free3dsky", 68000, 32000).unwrap();
        let (last_id, head_id, floor_id, db_min, db_max) = st.get_sync_cursor(-4001);
        assert_eq!((last_id, head_id, floor_id, db_min, db_max), (0, 68000, 32000, 0, 0));
        st.update_sync_scan_span(-4001, "Free3D", "free3dsky", 68500, 29000).unwrap();
        let (_, head2, floor2, _, _) = st.get_sync_cursor(-4001);
        assert_eq!((head2, floor2), (68500, 29000));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_mirror_reuses_canonical_slice_zero_growth() {
        let tmp = std::env::temp_dir().join(format!("assetlens_mirror_reuse_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let st = StorageEngine::open(tmp.clone()).expect("open storage");

        let jpeg_a = b"\xFF\xD8\xFF\xE0canonical-jpeg-payload-0123456789".to_vec();
        let rec_a = IngestRecord {
            chat_id: -1001,
            msg_id: 10,
            caption: "Chair A".into(),
            channel_title: "Chan 1".into(),
            channel_username: "chan1".into(),
            category: "Furniture::Chair".into(),
            created_at: 1000,
            dhash_u64: 0x1122_3344_5566_7788,
            jpeg_bytes: jpeg_a.clone(),
            grouped_id: None,
        };
        let added = st.commit_downloaded_batch(vec![rec_a]).expect("append canonical");
        assert_eq!(added, 1);
        let canon_uid = st.resolve_uid_by_chat_msg(-1001, 10).unwrap();
        let size_before = fs::metadata(tmp.join("thumbs.pak")).unwrap().len();

        let rec_b = IngestRecord {
            chat_id: -1002,
            msg_id: 20,
            caption: "Chair A Repost".into(),
            channel_title: "Chan 2".into(),
            channel_username: "chan2".into(),
            category: "Furniture::Chair".into(),
            created_at: 1001,
            dhash_u64: 0x1122_3344_5566_7788,
            jpeg_bytes: b"\xFF\xD8\xFF\xE0duplicate-bytes-must-not-be-written".to_vec(),
            grouped_id: None,
        };
        let mir_uid = st.insert_mirror_photo_reusing_slice(canon_uid, &rec_b).expect("insert mirror");
        let size_after = fs::metadata(tmp.join("thumbs.pak")).unwrap().len();
        assert_eq!(size_after, size_before, "mirror row must NOT grow thumbs.pak");
        assert_eq!(st.get_thumb_bytes(mir_uid).unwrap(), jpeg_a, "mirror must read canonical JPEG bytes");

        let conn = st.conn.lock().unwrap();
        let (c_off, c_len): (i64, i64) = conn
            .query_row("SELECT pak_offset, pak_len FROM photos WHERE uid = ?1", params![canon_uid], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap();
        conn.execute(
            "INSERT INTO photos (chat_id, msg_id, dhash, dhash_u64, pak_offset, pak_len, caption, channel_title, channel_username, category, created_at, clip_indexed, shape_indexed)
             VALUES (-1003, 30, '', ?1, 99999, 19, 'Chair A Stage B', 'Chan 3', 'chan3', '', 1002, 0, 0)",
            params![0xDEAD_BEEF_CAFE_BABEu64 as i64],
        ).unwrap();
        let uid_c = conn.last_insert_rowid();
        drop(conn);

        let (_committed, collapsed) = st.commit_indexed_batch(vec![IndexedUpdate {
            uid: uid_c,
            dhash_u64: 0x1122_3344_5566_7788,
            category: "Furniture::Chair".into(),
            clip_vec: Vec::new(),
            shape_vec: None,
        }]).unwrap();
        assert_eq!(collapsed, 1);
        let conn = st.conn.lock().unwrap();
        let (new_off, new_len, new_cuid): (i64, i64, i64) = conn
            .query_row("SELECT pak_offset, pak_len, canonical_uid FROM photos WHERE uid = ?1", params![uid_c], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap();
        drop(conn);
        assert_eq!((new_off, new_len, new_cuid), (c_off, c_len, canon_uid));
        assert_eq!(st.get_thumb_bytes(uid_c).unwrap(), jpeg_a);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_stage_a_commit_downloaded_batch_skips_dup_bytes() {
        let tmp = std::env::temp_dir().join(format!("assetlens_stage_a_dedup_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let st = StorageEngine::open(tmp.clone()).expect("open storage");

        let jpeg_a = b"\xFF\xD8\xFF\xE0stage-a-canonical-bytes-0123456789".to_vec();
        let rec_a = IngestRecord {
            chat_id: -2001,
            msg_id: 1,
            caption: "Sofa A".into(),
            channel_title: "Group 1".into(),
            channel_username: "grp1".into(),
            category: String::new(),
            created_at: 1000,
            dhash_u64: 0x0F0F_0F0F_0F0F_0F0F,
            jpeg_bytes: jpeg_a.clone(),
            grouped_id: None,
        };
        assert_eq!(st.commit_downloaded_batch(vec![rec_a]).unwrap(), 1);
        let size_after_first = fs::metadata(tmp.join("thumbs.pak")).unwrap().len();

        // Duplicate from another channel (same dHash) + intra-batch duplicate must append 0 bytes.
        let dup_existing = IngestRecord {
            chat_id: -2002,
            msg_id: 2,
            caption: "Sofa A Repost".into(),
            channel_title: "Group 2".into(),
            channel_username: "grp2".into(),
            category: String::new(),
            created_at: 1001,
            dhash_u64: 0x0F0F_0F0F_0F0F_0F0F,
            jpeg_bytes: b"\xFF\xD8\xFF\xE0must-not-append-dup-1".to_vec(),
            grouped_id: None,
        };
        let unique_b = IngestRecord {
            chat_id: -2003,
            msg_id: 3,
            caption: "Table B".into(),
            channel_title: "Group 3".into(),
            channel_username: "grp3".into(),
            category: String::new(),
            created_at: 1002,
            dhash_u64: 0xF0F0_F0F0_F0F0_F0F0,
            jpeg_bytes: b"\xFF\xD8\xFF\xE0unique-b-bytes".to_vec(),
            grouped_id: None,
        };
        let dup_same_batch = IngestRecord {
            chat_id: -2004,
            msg_id: 4,
            caption: "Table B Repost".into(),
            channel_title: "Group 4".into(),
            channel_username: "grp4".into(),
            category: String::new(),
            created_at: 1003,
            dhash_u64: 0xF0F0_F0F0_F0F0_F0F0,
            jpeg_bytes: b"\xFF\xD8\xFF\xE0must-not-append-dup-2".to_vec(),
            grouped_id: None,
        };
        assert_eq!(st.commit_downloaded_batch(vec![dup_existing, unique_b, dup_same_batch]).unwrap(), 1);
        let size_after_second = fs::metadata(tmp.join("thumbs.pak")).unwrap().len();
        assert_eq!(
            size_after_second - size_after_first,
            b"\xFF\xD8\xFF\xE0unique-b-bytes".len() as u64,
            "Stage-A must append ONLY unique_b bytes, 0 bytes for mirrors"
        );
        let mirror_cnt: i64 = st.conn.lock().unwrap()
            .query_row("SELECT COUNT(*) FROM post_mirrors", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mirror_cnt, 2, "Both duplicate posts must be recorded in post_mirrors");
        let _ = fs::remove_dir_all(&tmp);
    }
}
