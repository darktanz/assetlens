use anyhow::{Context, Result};
use base64::engine::general_purpose::{STANDARD as B64_STD, URL_SAFE_NO_PAD};
use base64::Engine;
use grammers_client::client::{LoginToken, PasswordToken};
use grammers_client::media::{Downloadable, Media, Photo, PhotoSize};
use grammers_client::tl;
use grammers_client::{Client, InvocationError, SenderPool, SignInError};
use grammers_session::storages::{MemorySession, MemorySessionError};
use grammers_session::types::{ChannelKind, DcOption, PeerAuth, PeerId, PeerInfo, PeerRef, UpdateState, UpdatesState};
use grammers_session::{BoxFuture, Session, SessionData};
use qrcode::{Color as QrColor, QrCode};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter};
use tokio::sync::{mpsc, Semaphore};
use tokio::task::JoinHandle;

use crate::inference::{build_3views_from_image, compute_dhash_u64_from_image, ClipEngine};
use crate::media_pool::{load_use_media_only_pool, MediaLanePool};
use crate::shape::ShapeLoadState;
use crate::storage::{IngestRecord, StorageEngine};
use rayon::prelude::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelegramAccountInfo {
    pub slot: u8,
    pub role: String,
    pub connected: bool,
    pub name: String,
    pub username: String,
    pub phone_masked: String,
    pub status: String,
    pub cooldown_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct AccountMeta {
    #[serde(default)]
    user_id: i64,
    name: String,
    username: String,
    phone_masked: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelegramConfigJson {
    pub api_id: i32,
    pub api_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelegramStatusResp {
    pub configured: bool,
    pub api_id: serde_json::Value,
    pub has_api_hash: bool,
    pub connected: bool,
    pub user: String,
    pub qr_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QrStartResp {
    pub status: String,
    pub qr_data_url: String,
    pub qr_image: String,
    pub qr_url: String,
    pub needs_password: bool,
    pub slot: u8,
    pub account: Option<TelegramAccountInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QrStatusResp {
    pub status: String,
    pub error: String,
    pub qr_data_url: String,
    pub qr_image: String,
    pub qr_url: String,
    pub needs_password: bool,
    pub slot: u8,
    pub account: Option<TelegramAccountInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelegramDialog {
    pub chat_id: i64,
    pub title: String,
    pub username: String,
    pub is_public: bool,
    #[serde(default)]
    pub peer_kind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncProgress {
    pub running: bool,
    pub phase: String,
    pub downloaded: u64,
    pub indexed: u64,
    pub collapsed: u64,
    pub message: String,
    pub active_chat_ids: Vec<i64>,
    pub accounts: Vec<TelegramAccountInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchiveInfo {
    pub msg_id: i32,
    pub name: String,
    pub size_mb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DownloadProgress {
    pub received: u64,
    pub total: u64,
    pub pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadArchiveResp {
    pub ok: bool,
    pub archive_path: String,
    pub image_path: String,
    pub local_path: String,
    pub category_rel: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SendCodeResp {
    pub ok: bool,
    pub slot: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyCodeResp {
    pub ok: bool,
    pub needs_2fa: bool,
    pub slot: u8,
}

pub struct PendingAuth {
    pub slot: u8,
    pub session_path: PathBuf,
    pub client: Client,
    pub runner_handle: JoinHandle<()>,
    pub token: Option<LoginToken>,
    pub password_token: Option<PasswordToken>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredDcOption {
    id: i32,
    ipv4: String,
    ipv6: String,
    auth_key_b64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum StoredPeerInfo {
    User {
        id: i64,
        auth_hash: Option<i64>,
        bot: Option<bool>,
        is_self: Option<bool>,
    },
    Chat {
        id: i64,
    },
    Channel {
        id: i64,
        auth_hash: Option<i64>,
        channel_kind: Option<String>,
    },
}

impl StoredPeerInfo {
    fn from_peer_info(peer: &PeerInfo) -> Self {
        match peer {
            PeerInfo::User { id, auth, bot, is_self } => Self::User {
                id: *id,
                auth_hash: auth.map(PeerAuth::hash),
                bot: *bot,
                is_self: *is_self,
            },
            PeerInfo::Chat { id } => Self::Chat { id: *id },
            PeerInfo::Channel { id, auth, kind } => Self::Channel {
                id: *id,
                auth_hash: auth.map(PeerAuth::hash),
                channel_kind: kind.map(|k| {
                    match k {
                        ChannelKind::Broadcast => "broadcast",
                        ChannelKind::Megagroup => "megagroup",
                        ChannelKind::Gigagroup => "gigagroup",
                        ChannelKind::Community => "community",
                    }
                    .to_string()
                }),
            },
        }
    }

    fn to_peer_info(&self) -> PeerInfo {
        match self {
            Self::User { id, auth_hash, bot, is_self } => PeerInfo::User {
                id: *id,
                auth: auth_hash.map(PeerAuth::from_hash),
                bot: *bot,
                is_self: *is_self,
            },
            Self::Chat { id } => PeerInfo::Chat { id: *id },
            Self::Channel { id, auth_hash, channel_kind } => PeerInfo::Channel {
                id: *id,
                auth: auth_hash.map(PeerAuth::from_hash),
                kind: channel_kind.as_deref().and_then(|s| match s {
                    "broadcast" => Some(ChannelKind::Broadcast),
                    "megagroup" => Some(ChannelKind::Megagroup),
                    "gigagroup" => Some(ChannelKind::Gigagroup),
                    "community" => Some(ChannelKind::Community),
                    _ => None,
                }),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct StoredSessionFile {
    home_dc: i32,
    dc_options: Vec<StoredDcOption>,
    #[serde(default)]
    peers: Vec<StoredPeerInfo>,
}

pub struct FileSession {
    path: PathBuf,
    inner: MemorySession,
    snapshot: Mutex<StoredSessionFile>,
}

impl FileSession {
    pub async fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut sdata = SessionData::default();
        let mut snap = StoredSessionFile {
            home_dc: sdata.home_dc,
            dc_options: Vec::new(),
            peers: Vec::new(),
        };
        if let Ok(txt) = fs::read_to_string(&path) {
            if let Ok(parsed) = serde_json::from_str::<StoredSessionFile>(&txt) {
                if parsed.home_dc > 0 {
                    sdata.home_dc = parsed.home_dc;
                }
                for opt in &parsed.dc_options {
                    if let (Ok(v4), Ok(v6)) = (opt.ipv4.parse(), opt.ipv6.parse()) {
                        let auth_key = opt.auth_key_b64.as_deref().and_then(|b| {
                            let bytes = B64_STD.decode(b).ok()?;
                            bytes.try_into().ok()
                        });
                        sdata.dc_options.insert(
                            opt.id,
                            DcOption {
                                id: opt.id,
                                ipv4: v4,
                                ipv6: v6,
                                auth_key,
                            },
                        );
                    }
                }
                for sp in &parsed.peers {
                    let pi = sp.to_peer_info();
                    sdata.peer_infos.insert(pi.id(), pi);
                }
                snap = parsed;
            }
        }
        Ok(Self {
            path,
            inner: MemorySession::from(sdata),
            snapshot: Mutex::new(snap),
        })
    }

    pub async fn cached_peer_ref(&self, chat_id: i64) -> Option<PeerRef> {
        for pid in [
            PeerId::channel(chat_id),
            PeerId::chat(chat_id),
            PeerId::user(chat_id),
        ]
        .into_iter()
        .flatten()
        {
            if let Ok(Some(pref)) = self.peer_ref(pid).await {
                return Some(pref);
            }
        }
        None
    }

    fn persist_dc(&self, dc: &DcOption) {
        if let Ok(mut snap) = self.snapshot.lock() {
            let auth_key_b64 = dc.auth_key.as_ref().map(|k| B64_STD.encode(k));
            snap.dc_options.retain(|d| d.id != dc.id);
            snap.dc_options.push(StoredDcOption {
                id: dc.id,
                ipv4: dc.ipv4.to_string(),
                ipv6: dc.ipv6.to_string(),
                auth_key_b64,
            });
            self.write_snapshot(&snap);
        }
    }

    fn persist_home(&self, dc_id: i32) {
        if let Ok(mut snap) = self.snapshot.lock() {
            snap.home_dc = dc_id;
            self.write_snapshot(&snap);
        }
    }

    fn persist_peer(&self, peer: &PeerInfo) {
        if let Ok(mut snap) = self.snapshot.lock() {
            let pid = peer.id();
            if let Some(pos) = snap.peers.iter().position(|p| p.to_peer_info().id() == pid) {
                let mut merged = snap.peers[pos].to_peer_info();
                if merged.extend_info(peer) {
                    let next = StoredPeerInfo::from_peer_info(&merged);
                    if snap.peers[pos] == next {
                        return;
                    }
                    snap.peers[pos] = next;
                } else {
                    let next = StoredPeerInfo::from_peer_info(peer);
                    if snap.peers[pos] == next {
                        return;
                    }
                    snap.peers[pos] = next;
                }
            } else {
                snap.peers.push(StoredPeerInfo::from_peer_info(peer));
            }
            self.write_snapshot(&snap);
        }
    }

    fn write_snapshot(&self, snap: &StoredSessionFile) {
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(txt) = serde_json::to_string_pretty(snap) {
            let tmp = self.path.with_extension("session.tmp");
            if fs::write(&tmp, txt).is_ok() {
                let _ = fs::rename(&tmp, &self.path);
            }
        }
    }
}

impl Session for FileSession {
    type Error = MemorySessionError;

    fn home_dc_id(&self) -> std::result::Result<i32, MemorySessionError> {
        self.inner.home_dc_id()
    }

    fn set_home_dc_id(&self, dc_id: i32) -> BoxFuture<'_, std::result::Result<(), MemorySessionError>> {
        self.persist_home(dc_id);
        self.inner.set_home_dc_id(dc_id)
    }

    fn dc_option(&self, dc_id: i32) -> std::result::Result<Option<DcOption>, MemorySessionError> {
        self.inner.dc_option(dc_id)
    }

    fn set_dc_option(&self, dc_option: &DcOption) -> BoxFuture<'_, std::result::Result<(), MemorySessionError>> {
        self.persist_dc(dc_option);
        self.inner.set_dc_option(dc_option)
    }

    fn peer(&self, peer: PeerId) -> BoxFuture<'_, std::result::Result<Option<PeerInfo>, MemorySessionError>> {
        self.inner.peer(peer)
    }

    fn cache_peer(&self, peer: PeerInfo) -> BoxFuture<'_, std::result::Result<(), MemorySessionError>> {
        self.persist_peer(&peer);
        self.inner.cache_peer(peer)
    }

    fn updates_state(&self) -> BoxFuture<'_, std::result::Result<UpdatesState, MemorySessionError>> {
        self.inner.updates_state()
    }

    fn set_update_state(&self, update: UpdateState) -> BoxFuture<'_, std::result::Result<(), MemorySessionError>> {
        self.inner.set_update_state(update)
    }
}

pub struct PendingQr {
    pub slot: u8,
    pub session_path: PathBuf,
    pub existed_before: bool,
    pub session: Arc<FileSession>,
    pub client: Client,
    pub runner_handle: JoinHandle<()>,
    pub password_token: Option<PasswordToken>,
}

#[derive(Clone, Default)]
pub struct QrState {
    pub status: String,
    pub error: String,
    pub qr_data_url: String,
    pub qr_url: String,
    pub needs_password: bool,
    pub slot: u8,
    pub account: Option<TelegramAccountInfo>,
}

pub struct SharedSlotClient {
    pub api_id: i32,
    pub session: Arc<FileSession>,
    pub client: Client,
    pub runner_handle: JoinHandle<()>,
}

pub struct TelegramPool {
    pub data_dir: PathBuf,
    pub sessions_dir: PathBuf,
    pub auto_join_helpers: AtomicBool,
    pub sync_running: AtomicBool,
    pub cancel_requested: AtomicBool,
    pub phase: Mutex<String>,
    pub downloaded: AtomicU64,
    pub indexed: AtomicU64,
    pub collapsed: AtomicU64,
    pub paused_ms_total: AtomicU64,
    pub status_msg: Mutex<String>,
    pub pending: tokio::sync::Mutex<Option<PendingAuth>>,
    pub pending_qr: tokio::sync::Mutex<Option<PendingQr>>,
    pub qr_inflight: tokio::sync::Mutex<Option<(u8, tokio::sync::watch::Receiver<Option<std::result::Result<QrStartResp, String>>>)>>,
    pub qr_task: Mutex<Option<JoinHandle<()>>>,
    pub qr_state: Mutex<QrState>,
    pub slot_clients: Mutex<HashMap<u8, SharedSlotClient>>,
    pub slot_connect_lock: tokio::sync::Mutex<()>,
    pub worker_status: Mutex<HashMap<u8, (String, i64)>>,
    pub active_chats: Mutex<HashMap<i64, usize>>,
    pub download_progress: Mutex<HashMap<(i64, i64), DownloadProgress>>,
    pub download_cancels: Mutex<HashMap<(i64, i64), Arc<AtomicBool>>>,
    pub auto_index_wake: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

pub fn trace_enabled() -> bool {
    cfg!(debug_assertions) || std::env::var_os("ASSETLENS_TRACE").is_some_and(|v| v == "1")
}

pub fn append_trace_log(data_dir: &Path, tag: &str, msg: &str) {
    if tag.starts_with("UI:") && !trace_enabled() {
        return;
    }
    let ms_total = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let secs = (ms_total / 1000) % 86400;
    let ms = ms_total % 1000;
    let hh = secs / 3600;
    let mm = (secs % 3600) / 60;
    let ss = secs % 60;
    let line = format!("[{hh:02}:{mm:02}:{ss:02}.{ms:03}] [{tag}] {msg}");
    eprintln!("{line}");
    let _ = fs::create_dir_all(data_dir);
    let log_path = data_dir.join("debug_trace.log");
    if fs::metadata(&log_path).map(|m| m.len() >= 10 * 1024 * 1024).unwrap_or(false) {
        let _ = fs::rename(&log_path, data_dir.join("debug_trace.log.1"));
    }
    if let Ok(mut f) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
    {
        use std::io::Write;
        let _ = writeln!(f, "{line}");
    }
}

fn mask_phone(phone: &str) -> String {
    let s = phone.trim();
    if s.len() <= 4 {
        return "••••".to_string();
    }
    let prefix: String = s.chars().take(if s.starts_with('+') { 3 } else { 2 }).collect();
    let suffix: String = s.chars().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect();
    format!("{prefix}••••{suffix}")
}

fn render_qr_png_data_url(url: &str) -> Result<String> {
    let code = QrCode::new(url.as_bytes())?;
    let w = code.width() as u32;
    let quiet: u32 = 2;
    let mod_px: u32 = (240 / (w + quiet * 2)).max(4);
    let dim = (w + quiet * 2) * mod_px;
    let colors = code.to_colors();
    let img = image::ImageBuffer::from_fn(dim, dim, |x, y| {
        let mx = x / mod_px;
        let my = y / mod_px;
        if mx < quiet || my < quiet || mx >= w + quiet || my >= w + quiet {
            image::Luma([255u8])
        } else {
            let idx = ((my - quiet) * w + (mx - quiet)) as usize;
            if colors.get(idx) == Some(&QrColor::Dark) {
                image::Luma([17u8])
            } else {
                image::Luma([255u8])
            }
        }
    });
    let mut png_bytes = Vec::new();
    image::DynamicImage::ImageLuma8(img)
        .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)?;
    let b64 = B64_STD.encode(&png_bytes);
    Ok(format!("data:image/png;base64,{b64}"))
}

fn flood_wait_seconds(err: &InvocationError) -> Option<u64> {
    if let InvocationError::Rpc(rpc) = err {
        if rpc.name == "FLOOD_WAIT" || rpc.name == "FLOOD_PREMIUM_WAIT" {
            return Some(u64::from(rpc.value.unwrap_or(30)));
        }
    }
    None
}

fn extract_primary_username_from_raw<'a>(
    singular: Option<&'a str>,
    extra: Option<&'a [tl::enums::Username]>,
) -> Option<&'a str> {
    if let Some(u) = singular {
        let t = u.trim();
        if !t.is_empty() {
            return Some(t);
        }
    }
    if let Some(list) = extra {
        for item in list {
            let tl::enums::Username::Username(u) = item;
            if u.active && !u.expired {
                let t = u.username.trim();
                if !t.is_empty() {
                    return Some(t);
                }
            }
        }
    }
    None
}

fn extract_primary_username(peer: &grammers_client::peer::Peer) -> Option<&str> {
    match peer {
        grammers_client::peer::Peer::User(u) => match &u.raw {
            tl::enums::User::User(raw) => {
                extract_primary_username_from_raw(raw.username.as_deref(), raw.usernames.as_deref())
            }
            tl::enums::User::Empty(_) => None,
        },
        grammers_client::peer::Peer::Group(g) => match &g.raw {
            tl::enums::Chat::Channel(ch) => {
                extract_primary_username_from_raw(ch.username.as_deref(), ch.usernames.as_deref())
            }
            _ => None,
        },
        grammers_client::peer::Peer::Channel(ch) => {
            extract_primary_username_from_raw(ch.raw.username.as_deref(), ch.raw.usernames.as_deref())
        }
        grammers_client::peer::Peer::Community(_) => None,
    }
}

fn should_include_dialog(
    is_user_or_bot: bool,
    is_group: bool,
    is_supergroup: bool,
    has_public_username: bool,
) -> (bool, &'static str) {
    if is_user_or_bot {
        return (false, "user_or_bot");
    }
    if is_group {
        return (true, if is_supergroup { "supergroup" } else { "group" });
    }
    if has_public_username {
        return (true, "channel");
    }
    (false, "private_channel")
}

fn classify_dialog_peer(peer: &grammers_client::peer::Peer) -> (bool, &'static str) {
    let has_pub = extract_primary_username(peer).is_some();
    match peer {
        grammers_client::peer::Peer::User(_) => should_include_dialog(true, false, false, false),
        grammers_client::peer::Peer::Group(g) => {
            let is_sg = matches!(
                g.raw,
                tl::enums::Chat::Channel(_) | tl::enums::Chat::ChannelForbidden(_)
            );
            should_include_dialog(false, true, is_sg, has_pub)
        }
        grammers_client::peer::Peer::Channel(_) => {
            should_include_dialog(false, false, false, has_pub)
        }
        grammers_client::peer::Peer::Community(_) => (false, "community"),
    }
}

fn is_rpc_name(err: &InvocationError, name: &str) -> bool {
    matches!(err, InvocationError::Rpc(rpc) if rpc.name == name)
}

fn is_file_ref_expired(err: &InvocationError) -> bool {
    matches!(err, InvocationError::Rpc(rpc) if rpc.name.starts_with("FILE_REFERENCE_"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotoThumbMode {
    Medium320,
    Large800,
    FullRes,
}

impl PhotoThumbMode {
    pub fn from_setting(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "m" | "320" | "medium" => Self::Medium320,
            "full" | "orig" | "original" => Self::FullRes,
            _ => Self::Large800,
        }
    }

    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::Medium320 => "m",
            Self::Large800 => "x",
            Self::FullRes => "full",
        }
    }
}

pub fn load_photo_thumb_mode(data_dir: &Path) -> PhotoThumbMode {
    let p = data_dir.join("settings.json");
    fs::read_to_string(p)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("photo_thumb_mode").and_then(|x| x.as_str()).map(PhotoThumbMode::from_setting))
        .unwrap_or(PhotoThumbMode::Large800)
}

pub fn pick_photo_thumb_type_from_list<'a>(
    candidates: &[(&'a str, usize)],
    mode: PhotoThumbMode,
) -> Option<&'a str> {
    if candidates.is_empty() {
        return None;
    }
    let order: &[&str] = match mode {
        PhotoThumbMode::Medium320 => &["m", "x", "s", "y"],
        PhotoThumbMode::Large800 => &["x", "m", "y", "s"],
        PhotoThumbMode::FullRes => &[],
    };
    for &wanted in order {
        if let Some((t, _)) = candidates.iter().find(|(t, sz)| *t == wanted && *sz > 0) {
            return Some(*t);
        }
    }
    candidates
        .iter()
        .max_by_key(|(_, sz)| *sz)
        .map(|(t, _)| *t)
}

fn pick_photo_thumb(photo: &Photo, mode: PhotoThumbMode) -> Option<PhotoSize> {
    let thumbs = photo.thumbs();
    let downloadable: Vec<PhotoSize> = thumbs
        .into_iter()
        .filter(|ps| !matches!(ps, PhotoSize::Empty(_) | PhotoSize::Stripped(_) | PhotoSize::Path(_)))
        .collect();
    if downloadable.is_empty() {
        return None;
    }
    let types: Vec<(String, usize)> = downloadable
        .iter()
        .map(|ps| (ps.photo_type(), ps.size()))
        .collect();
    let borrowed: Vec<(&str, usize)> = types.iter().map(|(t, sz)| (t.as_str(), *sz)).collect();
    let chosen_type = pick_photo_thumb_type_from_list(&borrowed, mode)?;
    downloadable.into_iter().find(|ps| ps.photo_type() == chosen_type)
}

struct SelectedPhotoSize<'a> {
    photo: &'a Photo,
    thumb: PhotoSize,
}

impl<'a> Downloadable for SelectedPhotoSize<'a> {
    fn to_raw_input_location(&self) -> Option<tl::enums::InputFileLocation> {
        self.thumb.to_raw_input_location()
    }

    fn to_data(&self) -> Option<Vec<u8>> {
        self.thumb.to_data()
    }

    fn size(&self) -> Option<usize> {
        let s = self.thumb.size();
        if s > 0 { Some(s) } else { None }
    }

    fn dc_id(&self) -> Option<i32> {
        self.photo.dc_id()
    }
}

struct DlOutcome {
    bytes: Vec<u8>,
    #[allow(dead_code)]
    rpcs: usize,
    #[allow(dead_code)]
    flood_waits: usize,
    #[allow(dead_code)]
    reconnects: usize,
    #[allow(dead_code)]
    file_ref_refreshes: usize,
    hit_err: bool,
}

async fn download_photo_via_media_or_regular(
    client: &Client,
    media_pool: Option<&MediaLanePool>,
    pref: Option<PeerRef>,
    mid: i32,
    photo: &Photo,
    mode: PhotoThumbMode,
    pool: Option<&Arc<TelegramPool>>,
    app: Option<&AppHandle>,
    slot: u8,
) -> DlOutcome {
    if let Some(mp) = media_pool {
        let mut active_photo = photo.clone();
        let mut ref_refreshed = false;
        let mut ref_refreshes = 0usize;
        let mut tot_rpcs = 0usize;
        let mut tot_fw = 0usize;
        let mut tot_rc = 0usize;
        loop {
            let maybe_selected = pick_photo_thumb(&active_photo, mode);
            if let Some(ref thumb) = maybe_selected {
                if let Some(inline_bytes) = thumb.to_data() {
                    return DlOutcome {
                        bytes: inline_bytes,
                        rpcs: tot_rpcs,
                        flood_waits: tot_fw,
                        reconnects: tot_rc,
                        file_ref_refreshes: ref_refreshes,
                        hit_err: false,
                    };
                }
                if let (Some(loc), Some(dc_id)) = (thumb.to_raw_input_location(), active_photo.dc_id()) {
                    let known_sz = {
                        let s = thumb.size();
                        if s > 0 { Some(s) } else { None }
                    };
                    let out = mp.download_location(dc_id, loc, known_sz).await;
                    tot_rpcs += out.rpcs;
                    tot_fw += out.flood_waits;
                    tot_rc += out.reconnects;
                    if out.file_ref_expired && !ref_refreshed {
                        if let Some(p) = pref {
                            tot_rpcs += 1;
                            if let Ok(mut list) = client.get_messages_by_id(p, &[mid]).await {
                                if let Some(Some(m)) = list.pop() {
                                    if let Some(Media::Photo(fresh)) = m.media() {
                                        active_photo = fresh;
                                        ref_refreshed = true;
                                        ref_refreshes += 1;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    return DlOutcome {
                        bytes: out.bytes,
                        rpcs: tot_rpcs,
                        flood_waits: tot_fw,
                        reconnects: tot_rc,
                        file_ref_refreshes: ref_refreshes,
                        hit_err: out.hit_err,
                    };
                }
            }
            break;
        }
    }
    download_photo_with_mode(client, pref, mid, photo, mode, pool, app, slot).await
}

async fn download_photo_with_mode(
    client: &Client,
    pref: Option<PeerRef>,
    mid: i32,
    photo: &Photo,
    mode: PhotoThumbMode,
    pool: Option<&Arc<TelegramPool>>,
    app: Option<&AppHandle>,
    slot: u8,
) -> DlOutcome {
    let mut active_photo = photo.clone();
    let mut ref_refreshed = false;
    let mut rpcs = 0usize;
    let mut flood_waits = 0usize;

    loop {
        let mut buf = Vec::new();
        let mut hit_err = false;
        let mut need_ref_refresh = false;

        let maybe_selected = pick_photo_thumb(&active_photo, mode);
        let mut dl = match maybe_selected {
            Some(ref thumb) if mode != PhotoThumbMode::FullRes => {
                let wrapper = SelectedPhotoSize {
                    photo: &active_photo,
                    thumb: thumb.clone(),
                };
                client.iter_download(&wrapper)
            }
            _ => client.iter_download(&active_photo),
        };

        loop {
            rpcs += 1;
            match dl.next().await {
                Ok(Some(chunk_bytes)) => {
                    buf.extend_from_slice(&chunk_bytes);
                }
                Ok(None) => {
                    // Compensate final EOF poll if chunks were read? No, iter_download stops on reached_known_size without an extra RPC when bytes >= size; EOF only fires on empty/single final call.
                    if !buf.is_empty() {
                        rpcs = rpcs.saturating_sub(1).max(1);
                    }
                    break;
                }
                Err(e) => {
                    hit_err = true;
                    if !ref_refreshed && is_file_ref_expired(&e) {
                        if let Some(p) = pref {
                            rpcs += 1;
                            if let Ok(mut list) = client.get_messages_by_id(p, &[mid]).await {
                                if let Some(Some(m)) = list.pop() {
                                    if let Some(Media::Photo(fresh)) = m.media() {
                                        active_photo = fresh;
                                        ref_refreshed = true;
                                        need_ref_refresh = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(wait_s) = flood_wait_seconds(&e) {
                        flood_waits += 1;
                        if let Some(p) = pool {
                            p.trace(&format!("slot={slot} download FLOOD_WAIT {wait_s}s"));
                            p.set_worker_status(slot, "waiting", wait_s + 1);
                            if let Ok(mut msg) = p.status_msg.lock() {
                                *msg = format!("Waiting Flood Cooldown ({wait_s}s)...");
                            }
                            if let Some(a) = app {
                                p.emit_progress(a);
                            }
                        }
                        let sleep_ms = (wait_s + 1).saturating_mul(1000);
                        tokio::time::sleep(std::time::Duration::from_millis(sleep_ms)).await;
                        if let Some(p) = pool {
                            p.paused_ms_total.fetch_add(sleep_ms, Ordering::Relaxed);
                            p.set_worker_status(slot, "downloading", 0);
                        }
                    } else if is_rpc_name(&e, "PEER_FLOOD") {
                        if let Some(p) = pool {
                            p.trace(&format!("slot={slot} download PEER_FLOOD"));
                            p.set_worker_status(slot, "waiting", 900);
                            if let Some(a) = app {
                                p.emit_progress(a);
                            }
                        }
                    }
                    break;
                }
            }
        }

        if need_ref_refresh {
            continue;
        }
        return DlOutcome {
            bytes: buf,
            rpcs,
            flood_waits,
            reconnects: 0,
            file_ref_refreshes: usize::from(ref_refreshed),
            hit_err,
        };
    }
}

async fn save_slot_meta(sessions_dir: &Path, slot: u8, client: &Client) -> Option<i64> {
    if let Ok(me) = client.get_me().await {
        let user_id = me.id().bare_id_unchecked();
        let name = me.full_name();
        let username = me.username().map(|u| format!("@{u}")).unwrap_or_default();
        let phone_masked = me.phone().map(mask_phone).unwrap_or_default();
        let meta = AccountMeta {
            user_id,
            name: if name.is_empty() { format!("Account {slot}") } else { name },
            username,
            phone_masked,
        };
        if let Ok(txt) = serde_json::to_string_pretty(&meta) {
            let _ = fs::write(sessions_dir.join(format!("acc{slot}.meta.json")), txt);
        }
        return Some(user_id);
    }
    None
}

impl TelegramPool {
    pub fn new(data_dir: &PathBuf) -> Self {
        let sessions_dir = data_dir.join("sessions");
        let _ = fs::create_dir_all(&sessions_dir);
        Self {
            data_dir: data_dir.clone(),
            sessions_dir,
            auto_join_helpers: AtomicBool::new(true),
            sync_running: AtomicBool::new(false),
            cancel_requested: AtomicBool::new(false),
            phase: Mutex::new("idle".to_string()),
            downloaded: AtomicU64::new(0),
            indexed: AtomicU64::new(0),
            collapsed: AtomicU64::new(0),
            paused_ms_total: AtomicU64::new(0),
            status_msg: Mutex::new("Idle".to_string()),
            pending: tokio::sync::Mutex::new(None),
            pending_qr: tokio::sync::Mutex::new(None),
            qr_inflight: tokio::sync::Mutex::new(None),
            qr_task: Mutex::new(None),
            qr_state: Mutex::new(QrState {
                status: "idle".to_string(),
                error: String::new(),
                qr_data_url: String::new(),
                qr_url: String::new(),
                needs_password: false,
                slot: 0,
                account: None,
            }),
            slot_clients: Mutex::new(HashMap::new()),
            slot_connect_lock: tokio::sync::Mutex::new(()),
            worker_status: Mutex::new(HashMap::new()),
            active_chats: Mutex::new(HashMap::new()),
            download_progress: Mutex::new(HashMap::new()),
            download_cancels: Mutex::new(HashMap::new()),
            auto_index_wake: Mutex::new(None),
        }
    }

    pub fn set_auto_index_wake(&self, cb: Arc<dyn Fn() + Send + Sync>) {
        if let Ok(mut g) = self.auto_index_wake.lock() {
            *g = Some(cb);
        }
    }

    fn trigger_auto_index_wake(&self) {
        let cb = self.auto_index_wake.lock().ok().and_then(|g| g.clone());
        if let Some(f) = cb {
            f();
        }
    }

    fn trace(&self, msg: &str) {
        append_trace_log(&self.data_dir, "TG", msg);
    }

    pub fn load_config(&self) -> (i32, String) {
        let cfg_path = self.data_dir.join("telegram_config.json");
        if let Ok(txt) = fs::read_to_string(&cfg_path) {
            if let Ok(cfg) = serde_json::from_str::<TelegramConfigJson>(&txt) {
                if cfg.api_id > 0 && !cfg.api_hash.trim().is_empty() {
                    self.trace(&format!("load_config: json ok api_id_set=true hash_len={}", cfg.api_hash.trim().len()));
                    return (cfg.api_id, cfg.api_hash.trim().to_string());
                }
            }
        }
        let mut aid = 0i32;
        let mut ahash = String::new();
        if let Some(parent) = self.data_dir.parent() {
            let env_path = parent.join(".env");
            if let Ok(iter) = dotenvy::from_path_iter(&env_path) {
                for item in iter.flatten() {
                    if item.0 == "API_ID" {
                        aid = item.1.trim().parse::<i32>().unwrap_or(0);
                    } else if item.0 == "API_HASH" {
                        ahash = item.1.trim().to_string();
                    }
                }
            }
        }
        if aid <= 0 || ahash.is_empty() {
            if aid <= 0 {
                aid = std::env::var("API_ID").ok().and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(0);
            }
            if ahash.is_empty() {
                ahash = std::env::var("API_HASH").unwrap_or_default().trim().to_string();
            }
        }
        self.trace(&format!("load_config: env api_id_set={} hash_len={}", aid > 0, ahash.len()));
        (aid, ahash)
    }

    pub fn save_config(&self, api_id: i32, api_hash: &str) -> Result<()> {
        let mut hash_clean = api_hash.trim().to_string();
        if hash_clean.is_empty() {
            let (_, existing_hash) = self.load_config();
            if existing_hash.len() >= 16 {
                hash_clean = existing_hash;
            }
        }
        if api_id <= 0 || hash_clean.len() < 16 {
            anyhow::bail!("Enter a valid numeric API_ID and API_HASH.");
        }
        fs::create_dir_all(&self.data_dir)?;
        let cfg = TelegramConfigJson {
            api_id,
            api_hash: hash_clean.clone(),
        };
        let cfg_path = self.data_dir.join("telegram_config.json");
        let tmp = self.data_dir.join("telegram_config.json.tmp");
        fs::write(&tmp, serde_json::to_string_pretty(&cfg)?)?;
        fs::rename(tmp, cfg_path)?;

        if let Some(parent) = self.data_dir.parent() {
            let env_path = parent.join(".env");
            let existing = fs::read_to_string(&env_path).unwrap_or_default();
            let mut lines: Vec<String> = existing
                .lines()
                .filter(|l| {
                    let t = l.trim_start();
                    !t.starts_with("API_ID=") && !t.starts_with("API_HASH=")
                })
                .map(|l| l.to_string())
                .collect();
            lines.push(format!("API_ID={api_id}"));
            lines.push(format!("API_HASH={hash_clean}"));
            let _ = fs::write(&env_path, lines.join("\n") + "\n");
        }
        std::env::set_var("API_ID", api_id.to_string());
        std::env::set_var("API_HASH", &hash_clean);
        Ok(())
    }

    pub fn drop_slot_client_sync(&self, slot: u8) {
        if let Ok(mut map) = self.slot_clients.lock() {
            if let Some(old) = map.remove(&slot) {
                old.runner_handle.abort();
                self.trace(&format!("drop_slot_client: slot={slot}"));
            }
        }
    }

    pub fn drop_all_slot_clients_sync(&self) {
        if let Ok(mut map) = self.slot_clients.lock() {
            for (slot, old) in map.drain() {
                old.runner_handle.abort();
                self.trace(&format!("drop_all_slot_clients: aborted slot={slot}"));
            }
        }
    }

    pub async fn drop_all_slot_clients(&self) {
        self.drop_all_slot_clients_sync();
    }

    pub async fn get_or_connect_slot(&self, slot: u8) -> Result<(Client, Arc<FileSession>)> {
        let (api_id, _) = self.api_creds()?;
        let sp = self.slot_path(slot);
        if !sp.exists() {
            anyhow::bail!("Telegram slot {slot} not connected.");
        }
        if let Ok(map) = self.slot_clients.lock() {
            if let Some(existing) = map.get(&slot) {
                if existing.api_id == api_id && !existing.runner_handle.is_finished() {
                    return Ok((existing.client.clone(), Arc::clone(&existing.session)));
                }
            }
        }

        let _connect_guard = self.slot_connect_lock.lock().await;
        if let Ok(map) = self.slot_clients.lock() {
            if let Some(existing) = map.get(&slot) {
                if existing.api_id == api_id && !existing.runner_handle.is_finished() {
                    return Ok((existing.client.clone(), Arc::clone(&existing.session)));
                }
            }
        }

        let session = Arc::new(FileSession::open(&sp).await?);
        let SenderPool { runner, handle, .. } = SenderPool::new(Arc::clone(&session), api_id);
        let client = Client::new(handle);
        let trace_dir = self.data_dir.clone();
        let runner_handle = tokio::spawn(async move {
            let res = runner.run().await;
            append_trace_log(&trace_dir, "TG", &format!("slot={slot} SenderPool runner exited: {res:?}"));
        });

        if let Ok(mut map) = self.slot_clients.lock() {
            if let Some(old) = map.insert(
                slot,
                SharedSlotClient {
                    api_id,
                    session: Arc::clone(&session),
                    client: client.clone(),
                    runner_handle,
                },
            ) {
                old.runner_handle.abort();
            }
        }
        self.trace(&format!("get_or_connect_slot: connected shared client slot={slot}"));
        Ok((client, session))
    }

    pub fn delete_config(&self) -> Result<()> {
        if self.sync_running.load(Ordering::Relaxed) {
            self.stop_sync();
        }
        self.drop_all_slot_clients_sync();
        let cfg_path = self.data_dir.join("telegram_config.json");
        if cfg_path.exists() {
            let _ = fs::remove_file(&cfg_path);
        }
        if let Some(parent) = self.data_dir.parent() {
            let env_path = parent.join(".env");
            if env_path.exists() {
                let existing = fs::read_to_string(&env_path).unwrap_or_default();
                let lines: Vec<String> = existing
                    .lines()
                    .filter(|l| {
                        let t = l.trim_start();
                        !t.starts_with("API_ID=") && !t.starts_with("API_HASH=")
                    })
                    .map(|l| l.to_string())
                    .collect();
                let out = if lines.is_empty() { String::new() } else { lines.join("\n") + "\n" };
                let _ = fs::write(&env_path, out);
            }
        }
        std::env::remove_var("API_ID");
        std::env::remove_var("API_HASH");
        self.trace("delete_config: cleared API_ID and API_HASH");
        Ok(())
    }

    pub fn api_creds(&self) -> Result<(i32, String)> {
        let (aid, ahash) = self.load_config();
        if aid <= 0 || ahash.is_empty() {
            anyhow::bail!("Save your API_ID and API_HASH first.");
        }
        Ok((aid, ahash))
    }

    pub fn slot_path(&self, slot: u8) -> PathBuf {
        self.sessions_dir.join(format!("acc{slot}.session"))
    }

    fn read_slot_meta(&self, slot: u8) -> AccountMeta {
        let p = self.sessions_dir.join(format!("acc{slot}.meta.json"));
        fs::read_to_string(p)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    pub fn next_open_slot(&self) -> Option<u8> {
        (1..=5).find(|&s| !self.slot_path(s).exists())
    }

    pub fn list_accounts(&self) -> Vec<TelegramAccountInfo> {
        let st_map = self.worker_status.lock().ok();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let mut out = Vec::new();
        for slot in 1..=5u8 {
            let connected = self.slot_path(slot).exists();
            let (st, until) = st_map
                .as_ref()
                .and_then(|m| m.get(&slot).cloned())
                .unwrap_or_else(|| (if connected { "ready" } else { "empty" }.to_string(), 0));
            let cd = if until > now { (until - now) as u64 } else { 0 };
            if connected {
                let meta = self.read_slot_meta(slot);
                out.push(TelegramAccountInfo {
                    slot,
                    role: if slot == 1 { "Primary".into() } else { "Helper".into() },
                    connected,
                    name: if meta.name.is_empty() { format!("Account {slot}") } else { meta.name },
                    username: meta.username,
                    phone_masked: meta.phone_masked,
                    status: if cd > 0 { format!("waiting_{cd}s") } else { st },
                    cooldown_s: cd,
                });
            }
        }
        out
    }

    pub async fn get_telegram_status(&self) -> TelegramStatusResp {
        let (aid, ahash) = self.load_config();
        let configured = aid > 0 && !ahash.is_empty();
        let mut connected = false;
        let mut user = String::new();
        let sp1 = self.slot_path(1);
        if configured && sp1.exists() {
            let meta = self.read_slot_meta(1);
            if let Ok((cl, _)) = self.get_or_connect_slot(1).await {
                connected = cl.is_authorized().await.unwrap_or(false);
                if connected {
                    save_slot_meta(&self.sessions_dir, 1, &cl).await;
                    let m2 = self.read_slot_meta(1);
                    user = if !m2.username.is_empty() { m2.username } else { m2.name };
                }
            } else if !meta.name.is_empty() {
                connected = true;
                user = if !meta.username.is_empty() { meta.username } else { meta.name };
            }
        }
        let qr_status = self.qr_state.lock().map(|g| g.status.clone()).unwrap_or_else(|_| "idle".into());
        self.trace(&format!("get_telegram_status: configured={configured} connected={connected} qr_status={qr_status}"));
        TelegramStatusResp {
            configured,
            api_id: if aid > 0 { serde_json::json!(aid) } else { serde_json::json!("") },
            has_api_hash: !ahash.is_empty(),
            connected,
            user,
            qr_status,
        }
    }

    fn connected_user_ids(&self, exclude_slot: Option<u8>) -> Vec<i64> {
        let mut ids = Vec::new();
        for s in 1..=5u8 {
            if Some(s) == exclude_slot || !self.slot_path(s).exists() {
                continue;
            }
            let m = self.read_slot_meta(s);
            if m.user_id > 0 {
                ids.push(m.user_id);
            }
        }
        ids
    }

    async fn finalize_slot_auth(
        &self,
        slot: u8,
        existed_before: bool,
        client: &Client,
    ) -> Result<TelegramAccountInfo> {
        let uid = save_slot_meta(&self.sessions_dir, slot, client).await.unwrap_or(0);
        if uid > 0 && self.connected_user_ids(Some(slot)).contains(&uid) {
            self.drop_slot_client_sync(slot);
            let meta_p = self.sessions_dir.join(format!("acc{slot}.meta.json"));
            let _ = fs::remove_file(meta_p);
            if !existed_before {
                let sp = self.slot_path(slot);
                if sp.exists() {
                    let _ = fs::remove_file(sp);
                }
            }
            anyhow::bail!("This Telegram account is already connected in another slot.");
        }
        self.drop_slot_client_sync(slot);
        Ok(self.set_qr_connected(slot))
    }

    fn set_qr_error(&self, slot: u8, err: &str) {
        if let Ok(mut q) = self.qr_state.lock() {
            *q = QrState {
                status: "error".into(),
                error: err.to_string(),
                qr_data_url: String::new(),
                qr_url: String::new(),
                needs_password: false,
                slot,
                account: None,
            };
        }
    }

    fn build_account_info(&self, slot: u8) -> TelegramAccountInfo {
        let meta = self.read_slot_meta(slot);
        TelegramAccountInfo {
            slot,
            role: if slot == 1 { "Primary".into() } else { "Helper".into() },
            connected: true,
            name: if meta.name.is_empty() { format!("Account {slot}") } else { meta.name },
            username: meta.username,
            phone_masked: meta.phone_masked,
            status: "ready".into(),
            cooldown_s: 0,
        }
    }

    fn set_qr_connected(&self, slot: u8) -> TelegramAccountInfo {
        let acc = self.build_account_info(slot);
        if let Ok(mut q) = self.qr_state.lock() {
            *q = QrState {
                status: "connected".into(),
                error: String::new(),
                qr_data_url: String::new(),
                qr_url: String::new(),
                needs_password: false,
                slot,
                account: Some(acc.clone()),
            };
        }
        acc
    }

    async fn drop_pending_qr(&self, remove_unauth_file: bool) {
        if let Ok(mut t) = self.qr_task.lock() {
            if let Some(old) = t.take() {
                old.abort();
            }
        }
        let mut pq = self.pending_qr.lock().await;
        if let Some(old) = pq.take() {
            old.runner_handle.abort();
            let sp = old.session_path.clone();
            let existed = old.existed_before;
            drop(old);
            if remove_unauth_file && !existed && sp.exists() {
                let _ = fs::remove_file(sp);
            }
        }
    }

    pub async fn cancel_qr_login(&self) {
        self.drop_pending_qr(true).await;
        if let Ok(mut q) = self.qr_state.lock() {
            *q = QrState {
                status: "idle".into(),
                error: String::new(),
                qr_data_url: String::new(),
                qr_url: String::new(),
                needs_password: false,
                slot: 0,
                account: None,
            };
        }
    }

    pub async fn start_qr_login(self: &Arc<Self>, requested_slot: Option<u8>) -> Result<QrStartResp> {
        let target_slot = requested_slot.map(|s| s.clamp(1, 5)).unwrap_or(1);
        let mut rx = {
            let mut guard = self.qr_inflight.lock().await;
            if let Some((s, existing_rx)) = guard.as_ref() {
                if *s == target_slot {
                    self.trace(&format!("start_qr_login: joining inflight QR start slot={target_slot}"));
                    existing_rx.clone()
                } else {
                    let (tx, rx) = tokio::sync::watch::channel(None);
                    *guard = Some((target_slot, rx.clone()));
                    let pool = Arc::clone(self);
                    tokio::spawn(async move {
                        let pool_inner = Arc::clone(&pool);
                        let jh = tokio::spawn(async move {
                            pool_inner.run_qr_login_inner(requested_slot).await.map_err(|e| e.to_string())
                        });
                        let res = match jh.await {
                            Ok(r) => r,
                            Err(e) => Err(format!("QR task panicked: {e}")),
                        };
                        let _ = tx.send(Some(res));
                        let mut g = pool.qr_inflight.lock().await;
                        *g = None;
                    });
                    rx
                }
            } else {
                let (tx, rx) = tokio::sync::watch::channel(None);
                *guard = Some((target_slot, rx.clone()));
                let pool = Arc::clone(self);
                tokio::spawn(async move {
                    let pool_inner = Arc::clone(&pool);
                    let jh = tokio::spawn(async move {
                        pool_inner.run_qr_login_inner(requested_slot).await.map_err(|e| e.to_string())
                    });
                    let res = match jh.await {
                        Ok(r) => r,
                        Err(e) => Err(format!("QR task panicked: {e}")),
                    };
                    let _ = tx.send(Some(res));
                    let mut g = pool.qr_inflight.lock().await;
                    *g = None;
                });
                rx
            }
        };

        loop {
            if let Some(res) = rx.borrow().clone() {
                return res.map_err(|e| anyhow::anyhow!(e));
            }
            if rx.changed().await.is_err() {
                anyhow::bail!("QR login task ended unexpectedly");
            }
        }
    }

    async fn run_qr_login_inner(self: &Arc<Self>, requested_slot: Option<u8>) -> Result<QrStartResp> {
        let (api_id, api_hash) = self.api_creds()?;

        if let Some(req_slot) = requested_slot {
            if let Ok(q) = self.qr_state.lock() {
                if q.status == "waiting" && q.slot == req_slot.clamp(1, 5) && !q.qr_data_url.is_empty() {
                    self.trace(&format!("start_qr_login: reusing active QR for slot={}", q.slot));
                    return Ok(QrStartResp {
                        status: q.status.clone(),
                        qr_data_url: q.qr_data_url.clone(),
                        qr_image: q.qr_data_url.clone(),
                        qr_url: q.qr_url.clone(),
                        needs_password: false,
                        slot: q.slot,
                        account: None,
                    });
                }
            }
        }

        self.drop_pending_qr(true).await;

        let slot = match requested_slot {
            Some(s) => s.clamp(1, 5),
            None => {
                if !self.slot_path(1).exists() {
                    1
                } else {
                    let sp1 = self.slot_path(1);
                    let mut p1_auth = false;
                    if let Ok(sess) = FileSession::open(&sp1).await {
                        let SenderPool { runner, handle, .. } = SenderPool::new(Arc::new(sess), api_id);
                        let cl = Client::new(handle);
                        let rt = tokio::spawn(async move { let _ = runner.run().await; });
                        p1_auth = cl.is_authorized().await.unwrap_or(false);
                        rt.abort();
                    }
                    if !p1_auth {
                        1
                    } else {
                        self.next_open_slot().unwrap_or(1)
                    }
                }
            }
        };

        let sp = self.slot_path(slot);
        let existed_before = sp.exists();
        self.trace(&format!("start_qr_login: opening_session slot={slot} path={} api_id_set={} existed_before={existed_before}", sp.display(), api_id > 0));
        let sess_res = tokio::time::timeout(
            std::time::Duration::from_secs(8),
            FileSession::open(&sp),
        )
        .await;
        let session = match sess_res {
            Ok(Ok(s)) => Arc::new(s),
            Ok(Err(e)) => {
                self.trace(&format!("start_qr_login: FileSession::open ERR: {e}"));
                return Err(anyhow::anyhow!("Session open failed: {e}"));
            }
            Err(_) => {
                self.trace("start_qr_login: FileSession::open TIMEOUT (8s)");
                return Err(anyhow::anyhow!("Session open timed out (8s)"));
            }
        };
        self.trace(&format!("start_qr_login: connecting_dc slot={slot}"));
        let SenderPool { runner, handle, .. } = SenderPool::new(Arc::clone(&session), api_id);
        let client = Client::new(handle);
        let runner_handle = tokio::spawn(async move {
            let _ = runner.run().await;
        });
        self.trace(&format!("start_qr_login: connected_dc slot={slot}"));

        if client.is_authorized().await.unwrap_or(false) {
            save_slot_meta(&self.sessions_dir, slot, &client).await;
            runner_handle.abort();
            let acc = self.set_qr_connected(slot);
            self.trace(&format!("start_qr_login: already_authorized slot={slot}"));
            return Ok(QrStartResp {
                status: "connected".into(),
                qr_data_url: String::new(),
                qr_image: String::new(),
                qr_url: String::new(),
                needs_password: false,
                slot,
                account: Some(acc),
            });
        }

        let except_ids = self.connected_user_ids(Some(slot));
        self.trace(&format!("start_qr_login: export_token_sent slot={slot} except_ids={}", except_ids.len()));
        let res = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            client.invoke(&tl::functions::auth::ExportLoginToken {
                api_id,
                api_hash: api_hash.clone(),
                except_ids: except_ids.clone(),
            }),
        )
        .await
        .map_err(|_| {
            self.trace(&format!("start_qr_login: export_token_result=timeout slot={slot}"));
            runner_handle.abort();
            if !existed_before && sp.exists() {
                let _ = fs::remove_file(&sp);
            }
            anyhow::anyhow!("Timed out connecting to Telegram for QR login.")
        })?
        .map_err(|e| {
            self.trace(&format!("start_qr_login: export_token_result=err({e}) slot={slot}"));
            runner_handle.abort();
            if !existed_before && sp.exists() {
                let _ = fs::remove_file(&sp);
            }
            anyhow::anyhow!("ExportLoginToken failed: {e}")
        })?;

        let (expires_at, qr_url) = match res {
            tl::enums::auth::LoginToken::Token(tok) => {
                self.trace(&format!("start_qr_login: export_token_result=LoginToken slot={slot} expires={}", tok.expires));
                let enc = URL_SAFE_NO_PAD.encode(&tok.token);
                (tok.expires, format!("tg://login?token={enc}"))
            }
            tl::enums::auth::LoginToken::Success(_) => {
                self.trace(&format!("start_qr_login: export_token_result=LoginTokenSuccess slot={slot}"));
                runner_handle.abort();
                let acc = self.finalize_slot_auth(slot, existed_before, &client).await?;
                return Ok(QrStartResp {
                    status: "connected".into(),
                    qr_data_url: String::new(),
                    qr_image: String::new(),
                    qr_url: String::new(),
                    needs_password: false,
                    slot,
                    account: Some(acc),
                });
            }
            tl::enums::auth::LoginToken::MigrateTo(mig) => {
                self.trace(&format!("start_qr_login: export_token_result=LoginTokenMigrateTo(dc_id={}) slot={slot}", mig.dc_id));
                let _ = session.set_home_dc_id(mig.dc_id).await;
                let imp = client
                    .invoke_in_dc(mig.dc_id, &tl::functions::auth::ImportLoginToken { token: mig.token })
                    .await;
                match imp {
                    Ok(_) => {
                        runner_handle.abort();
                        let acc = self.finalize_slot_auth(slot, existed_before, &client).await?;
                        return Ok(QrStartResp {
                            status: "connected".into(),
                            qr_data_url: String::new(),
                            qr_image: String::new(),
                            qr_url: String::new(),
                            needs_password: false,
                            slot,
                            account: Some(acc),
                        });
                    }
                    Err(e) if is_rpc_name(&e, "SESSION_PASSWORD_NEEDED") => {
                        let pwd: tl::types::account::Password =
                            client.invoke(&tl::functions::account::GetPassword {}).await?.into();
                        let mut pq = self.pending_qr.lock().await;
                        *pq = Some(PendingQr {
                            slot,
                            session_path: sp,
                            existed_before,
                            session,
                            client,
                            runner_handle,
                            password_token: Some(PasswordToken::new(pwd)),
                        });
                        if let Ok(mut q) = self.qr_state.lock() {
                            *q = QrState {
                                status: "needs_2fa".into(),
                                error: String::new(),
                                qr_data_url: String::new(),
                                qr_url: String::new(),
                                needs_password: true,
                                slot,
                                account: None,
                            };
                        }
                        return Ok(QrStartResp {
                            status: "needs_2fa".into(),
                            qr_data_url: String::new(),
                            qr_image: String::new(),
                            qr_url: String::new(),
                            needs_password: true,
                            slot,
                            account: None,
                        });
                    }
                    Err(e) => {
                        runner_handle.abort();
                        if !existed_before && sp.exists() {
                            let _ = fs::remove_file(&sp);
                        }
                        return Err(anyhow::anyhow!("QR migration failed: {e}"));
                    }
                }
            }
        };

        let qr_data_url = render_qr_png_data_url(&qr_url)?;
        self.trace(&format!("start_qr_login: qr_png_ready(len={}) slot={slot}", qr_data_url.len()));
        if let Ok(mut q) = self.qr_state.lock() {
            *q = QrState {
                status: "waiting".into(),
                error: String::new(),
                qr_data_url: qr_data_url.clone(),
                qr_url: qr_url.clone(),
                needs_password: false,
                slot,
                account: None,
            };
        }

        let pq_client = client.clone();
        let pq_session = Arc::clone(&session);
        {
            let mut pq = self.pending_qr.lock().await;
            *pq = Some(PendingQr {
                slot,
                session_path: sp,
                existed_before,
                session,
                client,
                runner_handle,
                password_token: None,
            });
        }

        let pool_ref = Arc::clone(self);
        let handle_task = tokio::spawn(async move {
            let mut cur_expires = expires_at;
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(120);
            while tokio::time::Instant::now() < deadline {
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                let now_s = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs() as i32)
                    .unwrap_or(0);
                let resp = pq_client
                    .invoke(&tl::functions::auth::ExportLoginToken {
                        api_id,
                        api_hash: api_hash.clone(),
                        except_ids: except_ids.clone(),
                    })
                    .await;
                match resp {
                    Ok(tl::enums::auth::LoginToken::Success(_)) => {
                        let res = pool_ref.finalize_slot_auth(slot, existed_before, &pq_client).await;
                        let mut pq = pool_ref.pending_qr.lock().await;
                        if let Some(p) = pq.take() {
                            p.runner_handle.abort();
                        }
                        if let Err(e) = res {
                            pool_ref.set_qr_error(slot, &e.to_string());
                        }
                        return;
                    }
                    Ok(tl::enums::auth::LoginToken::MigrateTo(mig)) => {
                        let _ = pq_session.set_home_dc_id(mig.dc_id).await;
                        let imp = pq_client
                            .invoke_in_dc(mig.dc_id, &tl::functions::auth::ImportLoginToken { token: mig.token })
                            .await;
                        match imp {
                            Ok(_) => {
                                let res = pool_ref.finalize_slot_auth(slot, existed_before, &pq_client).await;
                                let mut pq = pool_ref.pending_qr.lock().await;
                                if let Some(p) = pq.take() {
                                    p.runner_handle.abort();
                                }
                                if let Err(e) = res {
                                    pool_ref.set_qr_error(slot, &e.to_string());
                                }
                                return;
                            }
                            Err(e) if is_rpc_name(&e, "SESSION_PASSWORD_NEEDED") => {
                                if let Ok(pwd_raw) = pq_client.invoke(&tl::functions::account::GetPassword {}).await {
                                    let pwd: tl::types::account::Password = pwd_raw.into();
                                    let mut pq = pool_ref.pending_qr.lock().await;
                                    if let Some(p) = pq.as_mut() {
                                        p.password_token = Some(PasswordToken::new(pwd));
                                    }
                                    if let Ok(mut q) = pool_ref.qr_state.lock() {
                                        *q = QrState {
                                            status: "needs_2fa".into(),
                                            error: String::new(),
                                            qr_data_url: String::new(),
                                            qr_url: String::new(),
                                            needs_password: true,
                                            slot,
                                            account: None,
                                        };
                                    }
                                    return;
                                }
                            }
                            Err(e) => {
                                let mut pq = pool_ref.pending_qr.lock().await;
                                if let Some(p) = pq.take() {
                                    p.runner_handle.abort();
                                    let sp_rm = p.session_path.clone();
                                    let existed = p.existed_before;
                                    drop(p);
                                    if !existed && sp_rm.exists() {
                                        let _ = fs::remove_file(sp_rm);
                                    }
                                }
                                if let Ok(mut q) = pool_ref.qr_state.lock() {
                                    *q = QrState {
                                        status: "error".into(),
                                        error: e.to_string(),
                                        qr_data_url: String::new(),
                                        qr_url: String::new(),
                                        needs_password: false,
                                        slot,
                                        account: None,
                                    };
                                }
                                return;
                            }
                        }
                    }
                    Ok(tl::enums::auth::LoginToken::Token(tok)) => {
                        if tok.expires != cur_expires || now_s >= cur_expires - 2 {
                            cur_expires = tok.expires;
                            let url = format!("tg://login?token={}", URL_SAFE_NO_PAD.encode(&tok.token));
                            if let Ok(png_url) = render_qr_png_data_url(&url) {
                                if let Ok(mut q) = pool_ref.qr_state.lock() {
                                    q.qr_data_url = png_url;
                                    q.qr_url = url;
                                }
                            }
                        }
                    }
                    Err(e) if is_rpc_name(&e, "SESSION_PASSWORD_NEEDED") => {
                        if let Ok(pwd_raw) = pq_client.invoke(&tl::functions::account::GetPassword {}).await {
                            let pwd: tl::types::account::Password = pwd_raw.into();
                            let mut pq = pool_ref.pending_qr.lock().await;
                            if let Some(p) = pq.as_mut() {
                                p.password_token = Some(PasswordToken::new(pwd));
                            }
                            if let Ok(mut q) = pool_ref.qr_state.lock() {
                                *q = QrState {
                                    status: "needs_2fa".into(),
                                    error: String::new(),
                                    qr_data_url: String::new(),
                                    qr_url: String::new(),
                                    needs_password: true,
                                    slot,
                                    account: None,
                                };
                            }
                            return;
                        }
                    }
                    Err(_) => {}
                }
            }
            let mut pq = pool_ref.pending_qr.lock().await;
            if let Some(p) = pq.take() {
                p.runner_handle.abort();
                let sp_rm = p.session_path.clone();
                let existed = p.existed_before;
                drop(p);
                if !existed && sp_rm.exists() {
                    let _ = fs::remove_file(sp_rm);
                }
            }
            if let Ok(mut q) = pool_ref.qr_state.lock() {
                *q = QrState {
                    status: "expired".into(),
                    error: "QR code expired. Click Connect Via QR Code again.".into(),
                    qr_data_url: String::new(),
                    qr_url: String::new(),
                    needs_password: false,
                    slot,
                    account: None,
                };
            }
        });
        if let Ok(mut t) = self.qr_task.lock() {
            *t = Some(handle_task);
        }

        Ok(QrStartResp {
            status: "waiting".into(),
            qr_data_url: qr_data_url.clone(),
            qr_image: qr_data_url,
            qr_url,
            needs_password: false,
            slot,
            account: None,
        })
    }

    pub fn get_qr_status(&self) -> QrStatusResp {
        let q = self.qr_state.lock().map(|g| g.clone()).unwrap_or_default();
        self.trace(&format!("get_qr_status: status={} slot={} img_len={} err={}", q.status, q.slot, q.qr_data_url.len(), q.error));
        QrStatusResp {
            status: q.status,
            error: q.error,
            qr_data_url: q.qr_data_url.clone(),
            qr_image: q.qr_data_url,
            qr_url: q.qr_url,
            needs_password: q.needs_password,
            slot: q.slot,
            account: q.account,
        }
    }

    pub async fn verify_qr_2fa(&self, password: &str) -> Result<TelegramAccountInfo> {
        let mut pq = self.pending_qr.lock().await;
        let p = pq.as_mut().context("No pending QR 2FA login.")?;
        let ptok = p.password_token.take().context("Missing 2FA token.")?;
        let slot = p.slot;
        let existed = p.existed_before;
        p.client.check_password(ptok, password.trim()).await?;
        let res = self.finalize_slot_auth(slot, existed, &p.client).await;
        if let Some(done) = pq.take() {
            done.runner_handle.abort();
        }
        if let Err(ref e) = res {
            self.set_qr_error(slot, &e.to_string());
        }
        res
    }

    pub async fn logout_primary(&self) -> Result<()> {
        if self.sync_running.load(Ordering::Relaxed) {
            self.stop_sync();
        }
        self.drop_pending_qr(true).await;
        self.drop_slot_client_sync(1);
        for ext in ["session", "meta.json"] {
            let p = self.sessions_dir.join(format!("acc1.{ext}"));
            if p.exists() {
                let _ = fs::remove_file(p);
            }
        }
        if let Ok(mut q) = self.qr_state.lock() {
            *q = QrState {
                status: "idle".into(),
                error: String::new(),
                qr_data_url: String::new(),
                qr_url: String::new(),
                needs_password: false,
                slot: 0,
                account: None,
            };
        }
        Ok(())
    }

    fn set_worker_status(&self, slot: u8, status: &str, cooldown_s: u64) {
        let until = if cooldown_s > 0 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64 + cooldown_s as i64)
                .unwrap_or(0)
        } else {
            0
        };
        if let Ok(mut map) = self.worker_status.lock() {
            map.insert(slot, (status.to_string(), until));
        }
    }

    pub fn set_phase(&self, phase: &str) {
        if let Ok(mut p) = self.phase.lock() {
            *p = phase.to_string();
        }
    }

    pub fn current_phase(&self) -> String {
        self.phase
            .lock()
            .map(|p| p.clone())
            .unwrap_or_else(|_| "idle".to_string())
    }

    pub fn active_chat_ids(&self) -> Vec<i64> {
        self.active_chats
            .lock()
            .map(|m| m.iter().filter(|(_, &c)| c > 0).map(|(&cid, _)| cid).collect())
            .unwrap_or_default()
    }

    fn inc_active_chat(&self, chat_id: i64) {
        if let Ok(mut m) = self.active_chats.lock() {
            *m.entry(chat_id).or_insert(0) += 1;
        }
    }

    fn dec_active_chat(&self, chat_id: i64) {
        if let Ok(mut m) = self.active_chats.lock() {
            if let Some(c) = m.get_mut(&chat_id) {
                if *c <= 1 {
                    m.remove(&chat_id);
                } else {
                    *c -= 1;
                }
            }
        }
    }

    fn clear_active_chats(&self) {
        if let Ok(mut m) = self.active_chats.lock() {
            m.clear();
        }
    }

    fn emit_progress(&self, app: &AppHandle) {
        let msg = self.status_msg.lock().map(|s| s.clone()).unwrap_or_default();
        let _ = app.emit(
            "sync-progress",
            SyncProgress {
                running: self.sync_running.load(Ordering::Relaxed),
                phase: self.current_phase(),
                downloaded: self.downloaded.load(Ordering::Relaxed),
                indexed: self.indexed.load(Ordering::Relaxed),
                collapsed: self.collapsed.load(Ordering::Relaxed),
                message: msg,
                active_chat_ids: self.active_chat_ids(),
                accounts: self.list_accounts(),
            },
        );
    }

    pub async fn send_code(&self, phone: &str, requested_slot: Option<u8>) -> Result<SendCodeResp> {
        let (api_id, api_hash) = self.api_creds()?;
        let slot = match requested_slot {
            Some(s) => s.clamp(1, 5),
            None => self
                .next_open_slot()
                .context("Maximum 5 Telegram accounts already connected")?,
        };
        let sp = self.slot_path(slot);
        let existed_before = sp.exists();
        let session = Arc::new(FileSession::open(&sp).await?);
        let SenderPool { runner, handle, .. } = SenderPool::new(Arc::clone(&session), api_id);
        let client = Client::new(handle);
        let runner_handle = tokio::spawn(async move {
            let _ = runner.run().await;
        });
        let token = match client.request_login_code(phone.trim(), &api_hash).await {
            Ok(t) => t,
            Err(e) => {
                runner_handle.abort();
                if !existed_before && sp.exists() {
                    let _ = fs::remove_file(&sp);
                }
                return Err(e.into());
            }
        };
        let mut guard = self.pending.lock().await;
        if let Some(old) = guard.take() {
            old.runner_handle.abort();
        }
        *guard = Some(PendingAuth {
            slot,
            session_path: sp,
            client,
            runner_handle,
            token: Some(token),
            password_token: None,
        });
        Ok(SendCodeResp { ok: true, slot })
    }

    pub async fn verify_code(&self, slot: Option<u8>, code: &str, password: &str) -> Result<VerifyCodeResp> {
        let mut guard = self.pending.lock().await;
        let pend = guard
            .as_mut()
            .filter(|p| slot.map_or(true, |s| p.slot == s))
            .context("No pending login for this slot")?;
        let target_slot = pend.slot;

        if let Some(pt) = pend.password_token.take() {
            pend.client.check_password(pt, password.trim()).await?;
            let res = self.finalize_slot_auth(target_slot, false, &pend.client).await;
            if let Some(p) = guard.take() {
                p.runner_handle.abort();
            }
            res?;
            return Ok(VerifyCodeResp { ok: true, needs_2fa: false, slot: target_slot });
        }

        let token = pend.token.take().context("Missing login token")?;
        match pend.client.sign_in(&token, code.trim()).await {
            Ok(_) => {
                let res = self.finalize_slot_auth(target_slot, false, &pend.client).await;
                if let Some(p) = guard.take() {
                    p.runner_handle.abort();
                }
                res?;
                Ok(VerifyCodeResp { ok: true, needs_2fa: false, slot: target_slot })
            }
            Err(SignInError::PasswordRequired(pt)) => {
                if !password.trim().is_empty() {
                    pend.client.check_password(pt, password.trim()).await?;
                    let res = self.finalize_slot_auth(target_slot, false, &pend.client).await;
                    if let Some(p) = guard.take() {
                        p.runner_handle.abort();
                    }
                    res?;
                    Ok(VerifyCodeResp { ok: true, needs_2fa: false, slot: target_slot })
                } else {
                    pend.password_token = Some(pt);
                    Ok(VerifyCodeResp { ok: false, needs_2fa: true, slot: target_slot })
                }
            }
            Err(e) => Err(anyhow::anyhow!("Sign-in failed: {e}")),
        }
    }

    pub fn remove_account(&self, slot: u8) -> Result<()> {
        if !(2..=5).contains(&slot) {
            anyhow::bail!("Only helper slots 2-5 can be removed");
        }
        self.drop_slot_client_sync(slot);
        for ext in ["session", "meta.json"] {
            let p = self.sessions_dir.join(format!("acc{slot}.{ext}"));
            if p.exists() {
                fs::remove_file(p)?;
            }
        }
        Ok(())
    }

    pub async fn list_dialogs(&self) -> Result<Vec<TelegramDialog>> {
        let sp = self.slot_path(1);
        if !sp.exists() {
            self.trace("list_dialogs: acc1.session missing, returning 0");
            return Ok(Vec::new());
        }
        let (client, _) = self.get_or_connect_slot(1).await?;

        let mut out = Vec::new();
        let mut dialogs = client.iter_dialogs();
        while let Ok(Some(d)) = dialogs.next().await {
            let peer = d.peer();
            let (keep, peer_kind) = classify_dialog_peer(peer);
            if !keep {
                continue;
            }
            let cid = peer.id().bare_id().unwrap_or(0);
            let title = peer.name().unwrap_or("").to_string();
            let username = extract_primary_username(peer).unwrap_or("").to_string();
            if !title.is_empty() {
                out.push(TelegramDialog {
                    chat_id: cid,
                    title,
                    is_public: !username.is_empty(),
                    username,
                    peer_kind: peer_kind.to_string(),
                });
            }
        }
        Ok(out)
    }

    pub fn stop_sync(&self) {
        self.trace("CMD stop_telegram_sync requested");
        self.cancel_requested.store(true, Ordering::SeqCst);
        if self.sync_running.load(Ordering::Relaxed) {
            self.set_phase("stopping");
        }
        if let Ok(mut msg) = self.status_msg.lock() {
            *msg = "Stopping Sync...".to_string();
        }
    }

    async fn fetch_group_photo_count(client: &Client, pref: PeerRef) -> Option<i64> {
        let input_peer = tl::enums::InputPeer::from(pref);
        let req = tl::functions::messages::GetSearchCounters {
            peer: input_peer.clone(),
            saved_peer_id: None,
            top_msg_id: None,
            filters: vec![tl::enums::MessagesFilter::InputMessagesFilterPhotos],
        };
        if let Ok(counters) = client.invoke(&req).await {
            for c in counters {
                let tl::types::messages::SearchCounter { count, .. } = c.into();
                if count >= 0 {
                    return Some(i64::from(count));
                }
            }
        }
        let search_req = tl::functions::messages::Search {
            peer: input_peer,
            q: String::new(),
            from_id: None,
            saved_peer_id: None,
            saved_reaction: None,
            top_msg_id: None,
            filter: tl::enums::MessagesFilter::InputMessagesFilterPhotos,
            min_date: 0,
            max_date: 0,
            offset_id: 0,
            add_offset: 0,
            limit: 0,
            max_id: 0,
            min_id: 0,
            hash: 0,
        };
        if let Ok(res) = client.invoke(&search_req).await {
            let total = match res {
                tl::enums::messages::Messages::Messages(m) => m.messages.len() as i64,
                tl::enums::messages::Messages::Slice(s) => i64::from(s.count),
                tl::enums::messages::Messages::ChannelMessages(c) => i64::from(c.count),
                tl::enums::messages::Messages::NotModified(n) => i64::from(n.count),
            };
            if total >= 0 {
                return Some(total);
            }
        }
        None
    }

    fn spawn_download_pipeline(
        self: &Arc<Self>,
        app: Option<AppHandle>,
        storage: Arc<StorageEngine>,
    ) -> (mpsc::Sender<IngestRecord>, JoinHandle<()>) {
        let (tx, mut rx) = mpsc::channel::<IngestRecord>(256);
        let pool = Arc::clone(self);
        let first_saved_logged = Arc::new(AtomicBool::new(false));
        let handle = tokio::spawn(async move {
            let mut batch: Vec<IngestRecord> = Vec::with_capacity(32);
            loop {
                let next_item = if batch.is_empty() {
                    rx.recv().await
                } else {
                    match tokio::time::timeout(std::time::Duration::from_millis(1500), rx.recv()).await {
                        Ok(item) => item,
                        Err(_) => {
                            let to_flush = std::mem::take(&mut batch);
                            Self::flush_download_batch(&pool, app.as_ref(), &storage, to_flush, &first_saved_logged).await;
                            continue;
                        }
                    }
                };
                match next_item {
                    Some(rec) => {
                        batch.push(rec);
                        if batch.len() >= 32 {
                            let to_flush = std::mem::take(&mut batch);
                            Self::flush_download_batch(&pool, app.as_ref(), &storage, to_flush, &first_saved_logged).await;
                        }
                    }
                    None => {
                        if !batch.is_empty() {
                            let to_flush = std::mem::take(&mut batch);
                            Self::flush_download_batch(&pool, app.as_ref(), &storage, to_flush, &first_saved_logged).await;
                        }
                        break;
                    }
                }
            }
        });
        (tx, handle)
    }

    async fn flush_download_batch(
        pool: &Arc<Self>,
        app: Option<&AppHandle>,
        storage: &Arc<StorageEngine>,
        batch: Vec<IngestRecord>,
        first_saved_logged: &AtomicBool,
    ) {
        if batch.is_empty() {
            return;
        }
        let st = Arc::clone(storage);
        let res = tokio::task::spawn_blocking(move || -> Result<u64> {
            let n = st.commit_downloaded_batch(batch)?;
            if n > 0 {
                st.remap_pack()?;
            }
            Ok(n)
        })
        .await;
        match res {
            Ok(Ok(committed)) => {
                if committed > 0 {
                    if !first_saved_logged.swap(true, Ordering::Relaxed) {
                        append_trace_log(
                            &pool.data_dir,
                            "STAGE_A",
                            &format!(
                                "first_photo_saved batch_committed={committed} total_session_dl={}",
                                pool.downloaded.load(Ordering::Relaxed)
                            ),
                        );
                    }
                    if let Some(a) = app {
                        pool.emit_progress(a);
                    }
                    pool.trigger_auto_index_wake();
                }
            }
            Ok(Err(e)) => {
                append_trace_log(&pool.data_dir, "STAGE_A", &format!("flush_download_batch ERR: {e}"));
            }
            Err(e) => {
                append_trace_log(&pool.data_dir, "STAGE_A", &format!("flush_download_batch join ERR: {e}"));
            }
        }
    }

    pub fn spawn_live_pipeline(
        self: &Arc<Self>,
        app: Option<AppHandle>,
        storage: Arc<StorageEngine>,
        clip: Arc<ClipEngine>,
        shape: Option<Arc<std::sync::OnceLock<ShapeLoadState>>>,
    ) -> mpsc::Sender<IngestRecord> {
        let (tx, mut rx) = mpsc::channel::<IngestRecord>(256);
        let pool_ref = Arc::clone(self);
        tokio::spawn(async move {
            let mut batch: Vec<IngestRecord> = Vec::with_capacity(32);
            let mut unsaved = 0usize;
            let mut first_flush = true;
            loop {
                let maybe_item = if batch.is_empty() {
                    rx.recv().await
                } else {
                    match tokio::time::timeout(std::time::Duration::from_millis(1200), rx.recv()).await {
                        Ok(v) => v,
                        Err(_) => {
                            Self::flush_batch(&pool_ref, app.as_ref(), &storage, &clip, shape.as_ref(), &mut batch, &mut unsaved).await;
                            first_flush = false;
                            continue;
                        }
                    }
                };
                match maybe_item {
                    Some(rec) => {
                        batch.push(rec);
                        let thresh = if first_flush { 16 } else { 32 };
                        if batch.len() >= thresh {
                            Self::flush_batch(&pool_ref, app.as_ref(), &storage, &clip, shape.as_ref(), &mut batch, &mut unsaved).await;
                            first_flush = false;
                        }
                    }
                    None => {
                        if !batch.is_empty() {
                            Self::flush_batch(&pool_ref, app.as_ref(), &storage, &clip, shape.as_ref(), &mut batch, &mut unsaved).await;
                        }
                        if unsaved > 0 {
                            let st = Arc::clone(&storage);
                            let _ = tokio::task::spawn_blocking(move || st.save_index()).await;
                        }
                        break;
                    }
                }
            }
        });
        tx
    }

    async fn flush_batch(
        pool: &Arc<Self>,
        app: Option<&AppHandle>,
        storage: &Arc<StorageEngine>,
        clip: &Arc<ClipEngine>,
        shape: Option<&Arc<std::sync::OnceLock<ShapeLoadState>>>,
        batch: &mut Vec<IngestRecord>,
        unsaved: &mut usize,
    ) {
        let items = std::mem::take(batch);
        let st = Arc::clone(storage);
        let cl = Arc::clone(clip);
        let sh = shape.cloned();
        let data_dir = pool.data_dir.clone();
        let res = tokio::task::spawn_blocking(move || {
            let decoded: Vec<(IngestRecord, Option<image::DynamicImage>)> = items
                .into_par_iter()
                .map(|mut rec| {
                    let img_opt = image::load_from_memory(&rec.jpeg_bytes).ok();
                    if rec.dhash_u64 == 0 {
                        if let Some(ref img) = img_opt {
                            rec.dhash_u64 = compute_dhash_u64_from_image(img);
                        }
                    }
                    (rec, img_opt)
                })
                .collect();

            let mut unique: Vec<(IngestRecord, image::DynamicImage, Vec<f32>)> = Vec::new();
            let mut collapsed = 0u64;
            for (rec, img_opt) in decoded {
                if let Some(cuid) = st.find_dhash_match(rec.dhash_u64) {
                    let _ = st.record_mirror(cuid, &rec);
                    collapsed += 1;
                } else if let Some(img) = img_opt {
                    let views = build_3views_from_image(&img);
                    unique.push((rec, img, views));
                }
            }
            if unique.is_empty() {
                return (0u64, collapsed);
            }

            let mut recs_unique: Vec<IngestRecord> = Vec::with_capacity(unique.len());
            let mut imgs_unique: Vec<image::DynamicImage> = Vec::with_capacity(unique.len());
            let mut views_batch: Vec<Vec<f32>> = Vec::with_capacity(unique.len());
            for (r, im, v) in unique {
                recs_unique.push(r);
                imgs_unique.push(im);
                views_batch.push(v);
            }
            let embs = match cl.encode_prepped_views(&views_batch) {
                Ok(e) => e,
                Err(err) => {
                    append_trace_log(&data_dir, "TG", &format!("flush_batch CLIP encode failed: {err}"));
                    return (0u64, collapsed);
                }
            };
            drop(views_batch);

            let shape_embs: Vec<Option<Vec<f32>>> = if let Some(ShapeLoadState::Ready(se)) = sh.as_ref().and_then(|s| s.get()) {
                let refs: Vec<&image::DynamicImage> = imgs_unique.iter().collect();
                match se.encode_images_batch(&refs, false, false) {
                    Ok(v) if v.len() == recs_unique.len() => v.into_iter().map(Some).collect(),
                    Ok(_) => vec![None; recs_unique.len()],
                    Err(err) => {
                        append_trace_log(&data_dir, "TG", &format!("flush_batch ShapeEngine encode skipped: {err}"));
                        vec![None; recs_unique.len()]
                    }
                }
            } else {
                vec![None; recs_unique.len()]
            };

            let mut batch_to_commit: Vec<(IngestRecord, Vec<f32>, Option<Vec<f32>>)> = Vec::with_capacity(recs_unique.len());
            for ((mut rec, emb), semb) in recs_unique.into_iter().zip(embs.into_iter()).zip(shape_embs.into_iter()) {
                if rec.category.is_empty() {
                    rec.category = cl.classify_vector(&emb);
                }
                batch_to_commit.push((rec, emb, semb));
            }
            match st.commit_batch_with_shapes(batch_to_commit) {
                Ok((added, stage2_coll)) => (added, collapsed + stage2_coll),
                Err(err) => {
                    append_trace_log(&data_dir, "TG", &format!("flush_batch commit failed: {err}"));
                    (0, collapsed)
                }
            }
        })
        .await;

        if let Ok((added, coll)) = res {
            pool.indexed.fetch_add(added, Ordering::Relaxed);
            pool.collapsed.fetch_add(coll, Ordering::Relaxed);
            *unsaved += added as usize;
            if *unsaved >= 500 {
                let st2 = Arc::clone(storage);
                let _ = tokio::task::spawn_blocking(move || st2.save_index()).await;
                *unsaved = 0;
            }
            if let Some(ah) = app {
                pool.emit_progress(ah);
            }
        }
    }

    pub(crate) fn should_persist_sync_checkpoint(
        cancelled: bool,
        max_posts: Option<usize>,
        max_seen_id: i32,
        prev_last_id: i32,
        chat_dl_count: i64,
    ) -> bool {
        if cancelled || max_posts.is_some() {
            return false;
        }
        max_seen_id > prev_last_id || chat_dl_count > 0
    }

    pub fn should_refresh_channel_total(
        total_in_telegram: i64,
        last_checked_at: i64,
        now_secs: i64,
        force_refresh: bool,
    ) -> bool {
        const COUNT_TTL_SECS: i64 = 21_600; // 6 hours
        if force_refresh || total_in_telegram <= 0 {
            return true;
        }
        now_secs.saturating_sub(last_checked_at) >= COUNT_TTL_SECS
    }

    pub async fn refresh_all_group_totals(
        self: &Arc<Self>,
        storage: &StorageEngine,
        chat_ids: &[i64],
    ) -> Result<usize> {
        if chat_ids.is_empty() || !self.slot_path(1).exists() {
            return Ok(0);
        }
        let target_set: HashSet<i64> = chat_ids.iter().copied().collect();
        let (client, _) = self.get_or_connect_slot(1).await?;
        let mut targets: Vec<(i64, String, String, PeerRef)> = Vec::new();
        let mut dialogs = client.iter_dialogs();
        while let Ok(Some(d)) = dialogs.next().await {
            let peer = d.peer();
            let cid = peer.id().bare_id().unwrap_or(0);
            if !target_set.contains(&cid) {
                continue;
            }
            let title = peer.name().unwrap_or("").to_string();
            let username = peer.username().unwrap_or("").to_string();
            if !title.is_empty() {
                if let Ok(Some(pref)) = peer.to_ref().await {
                    targets.push((cid, title, username, pref));
                }
            }
        }
        let mut updated = 0usize;
        let sem = Arc::new(Semaphore::new(4));
        let mut fset = tokio::task::JoinSet::new();
        for (cid, title, username, pref) in targets {
            let cl = client.clone();
            let sem_c = Arc::clone(&sem);
            fset.spawn(async move {
                let _p = sem_c.acquire_owned().await.ok();
                let count = Self::fetch_group_photo_count(&cl, pref).await;
                (cid, title, username, count)
            });
        }
        while let Some(res) = fset.join_next().await {
            if let Ok((cid, title, username, Some(total))) = res {
                if storage.update_channel_total(cid, &title, &username, total).is_ok() {
                    updated += 1;
                }
            }
        }
        Ok(updated)
    }

    pub async fn start_download_workers(
        self: &Arc<Self>,
        app: AppHandle,
        chat_ids: Vec<i64>,
        auto_join_helpers: bool,
        storage: Arc<StorageEngine>,
        max_posts: Option<usize>,
        force_refresh_totals: bool,
    ) -> Result<()> {
        self.start_workers_inner(
            app,
            chat_ids,
            auto_join_helpers,
            storage,
            None,
            None,
            max_posts,
            force_refresh_totals,
        )
        .await
    }

    pub async fn start_isolated_workers(
        self: &Arc<Self>,
        app: AppHandle,
        chat_ids: Vec<i64>,
        auto_join_helpers: bool,
        storage: Arc<StorageEngine>,
        clip: Arc<ClipEngine>,
        shape: Option<Arc<std::sync::OnceLock<ShapeLoadState>>>,
        max_posts: Option<usize>,
    ) -> Result<()> {
        self.start_workers_inner(
            app,
            chat_ids,
            auto_join_helpers,
            storage,
            Some(clip),
            shape,
            max_posts,
            false,
        )
        .await
    }

    async fn start_workers_inner(
        self: &Arc<Self>,
        app: AppHandle,
        chat_ids: Vec<i64>,
        auto_join_helpers: bool,
        storage: Arc<StorageEngine>,
        clip: Option<Arc<ClipEngine>>,
        shape: Option<Arc<std::sync::OnceLock<ShapeLoadState>>>,
        max_posts: Option<usize>,
        force_refresh_totals: bool,
    ) -> Result<()> {
        if self.sync_running.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        let is_download_only = clip.is_none();
        self.cancel_requested.store(false, Ordering::SeqCst);
        self.auto_join_helpers.store(auto_join_helpers, Ordering::Relaxed);
        self.downloaded.store(0, Ordering::Relaxed);
        self.indexed.store(0, Ordering::Relaxed);
        self.collapsed.store(0, Ordering::Relaxed);
        self.set_phase(if is_download_only { "downloading" } else { "syncing" });
        if let Ok(mut msg) = self.status_msg.lock() {
            *msg = "Starting Up...".to_string();
        }
        self.emit_progress(&app);

        if let Err(e) = self.api_creds() {
            self.sync_running.store(false, Ordering::SeqCst);
            self.set_phase("idle");
            if let Ok(mut msg) = self.status_msg.lock() {
                *msg = "Idle".to_string();
            }
            self.emit_progress(&app);
            return Err(e);
        }

        let resolved_chat_ids = if !chat_ids.is_empty() {
            chat_ids
        } else {
            fs::read_to_string(self.data_dir.join("settings.json"))
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .and_then(|v| {
                    v.get("selected_group_ids")
                        .and_then(|a| a.as_array())
                        .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect::<Vec<i64>>())
                })
                .unwrap_or_default()
        };
        if resolved_chat_ids.is_empty() {
            self.sync_running.store(false, Ordering::SeqCst);
            self.set_phase("idle");
            if let Ok(mut msg) = self.status_msg.lock() {
                *msg = "Idle".to_string();
            }
            self.emit_progress(&app);
            anyhow::bail!("Select at least one channel first.");
        }

        let pool_bg = Arc::clone(self);
        tokio::spawn(async move {
            pool_bg
                .run_workers_bg(
                    app,
                    resolved_chat_ids,
                    auto_join_helpers,
                    storage,
                    clip,
                    shape,
                    max_posts,
                    force_refresh_totals,
                    is_download_only,
                )
                .await;
        });
        Ok(())
    }

    async fn run_workers_bg(
        self: &Arc<Self>,
        app: AppHandle,
        chat_ids: Vec<i64>,
        auto_join_helpers: bool,
        storage: Arc<StorageEngine>,
        clip: Option<Arc<ClipEngine>>,
        shape: Option<Arc<std::sync::OnceLock<ShapeLoadState>>>,
        max_posts: Option<usize>,
        force_refresh_totals: bool,
        is_download_only: bool,
    ) {
        let target_set: HashSet<i64> = chat_ids.into_iter().collect();

        let (tx, pipeline_handle) = if let Some(c) = clip {
            (
                self.spawn_live_pipeline(Some(app.clone()), Arc::clone(&storage), c, shape),
                None,
            )
        } else {
            let (t, h) = self.spawn_download_pipeline(Some(app.clone()), Arc::clone(&storage));
            (t, Some(h))
        };
        let active_slots: Vec<u8> = (1..=5u8).filter(|s| self.slot_path(*s).exists()).collect();
        let sample_posts_processed = Arc::new(AtomicU64::new(0));
        let sample_limit_hit = Arc::new(AtomicBool::new(false));
        let api_id_cfg = self.load_config().0;
        let use_media_pool = load_use_media_only_pool(&self.data_dir);
        let thumb_mode = load_photo_thumb_mode(&self.data_dir);

        if active_slots.is_empty() {
            drop(tx);
            if let Some(ph) = pipeline_handle { let _ = ph.await; }
            self.sync_running.store(false, Ordering::SeqCst);
            self.set_phase("idle");
            self.emit_progress(&app);
            return;
        }

        // 1. Connect ONLY the first slot (usually Slot 1) up front so downloads start in ~1s
        //    without blocking on helper slots 2..N; helpers connect concurrently in the background.
        let primary_slot = active_slots[0];
        let helper_slots: Vec<u8> = active_slots.into_iter().skip(1).collect();
        if let Ok(mut msg) = self.status_msg.lock() {
            *msg = "Connecting...".to_string();
        }
        self.emit_progress(&app);
        append_trace_log(&self.data_dir, "STAGE_A", &format!("slot1_connect_start slot={primary_slot} targets={}", target_set.len()));

        let mut primary_conn = None;
        for attempt in 0..4u8 {
            if self.cancel_requested.load(Ordering::Relaxed) {
                break;
            }
            match self.get_or_connect_slot(primary_slot).await {
                Ok(pair) => {
                    primary_conn = Some(pair);
                    break;
                }
                Err(e) => {
                    append_trace_log(&self.data_dir, "STAGE_A", &format!("slot1_connect_err attempt={} err={e}", attempt + 1));
                    if attempt < 3 && !self.cancel_requested.load(Ordering::Relaxed) {
                        tokio::time::sleep(std::time::Duration::from_secs(1 << attempt)).await;
                    }
                }
            }
        }
        let Some((primary_client, primary_sess)) = primary_conn else {
            self.set_worker_status(primary_slot, "error", 0);
            drop(tx);
            if let Some(ph) = pipeline_handle { let _ = ph.await; }
            self.sync_running.store(false, Ordering::SeqCst);
            self.set_phase("idle");
            if let Ok(mut msg) = self.status_msg.lock() {
                *msg = if self.cancel_requested.load(Ordering::Relaxed) {
                    "Download Stopped".to_string()
                } else {
                    "Telegram Connect Failed".to_string()
                };
            }
            self.emit_progress(&app);
            return;
        };
        append_trace_log(&self.data_dir, "STAGE_A", &format!("slot1_connect_done slot={primary_slot}"));
        let primary_media_pool = if use_media_pool && api_id_cfg > 0 {
            MediaLanePool::connect_for_client(api_id_cfg, primary_client.clone(), Arc::clone(&primary_sess), 6)
                .await
                .ok()
                .map(Arc::new)
        } else {
            None
        };
        self.set_worker_status(primary_slot, "ready", 0);

        // Single iter_dialogs() pass on primary slot collects BOTH usernames (for helper auto-join) AND PeerRefs
        let mut primary_usernames: HashMap<i64, String> = HashMap::new();
        let mut primary_peers: HashMap<i64, (String, String, PeerRef)> = HashMap::new();
        for dlg_attempt in 0..3u8 {
            if self.cancel_requested.load(Ordering::Relaxed) {
                break;
            }
            let mut dialogs = primary_client.iter_dialogs();
            let mut total_dlgs = 0usize;
            let mut dlg_err: Option<String> = None;
            loop {
                match dialogs.next().await {
                    Ok(Some(d)) => {
                        total_dlgs += 1;
                        let peer = d.peer();
                        let cid = peer.id().bare_id().unwrap_or(0);
                        let uname = extract_primary_username(peer).unwrap_or("").to_string();
                        if target_set.is_empty() || target_set.contains(&cid) {
                            if !uname.is_empty() {
                                primary_usernames.insert(cid, uname.clone());
                            }
                            if let Ok(Some(pref)) = peer.to_ref().await {
                                primary_peers.insert(
                                    cid,
                                    (
                                        peer.name().unwrap_or("").to_string(),
                                        uname,
                                        pref,
                                    ),
                                );
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        dlg_err = Some(e.to_string());
                        break;
                    }
                }
            }
            append_trace_log(
                &self.data_dir,
                "STAGE_A",
                &format!(
                    "iter_dialogs_done attempt={} total={} matched_peers={} err={}",
                    dlg_attempt + 1,
                    total_dlgs,
                    primary_peers.len(),
                    dlg_err.as_deref().unwrap_or("none")
                ),
            );
            if dlg_err.is_none() || (!primary_peers.is_empty() && target_set.len() <= primary_peers.len()) {
                break;
            }
            if dlg_attempt < 2 && !self.cancel_requested.load(Ordering::Relaxed) {
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            }
        }

        // 2. Reuse TTL-cached totals (15 min) and fetch stale/missing totals using primary slot
        #[derive(Clone)]
        struct ChannelCheckpointMeta {
            title: String,
            username: String,
            prev_last_id: i32,
            max_seen_id: i32,
            total_chunks: usize,
            enum_finished: bool,
            reached_bottom: bool,
            eff_count: i64,
            total_tg: i64,
            scan_floor_id: i64,
        }
        let mut target_cids: Vec<i64> = if target_set.is_empty() {
            Vec::new()
        } else {
            let mut seen = HashSet::new();
            target_set
                .iter()
                .copied()
                .filter(|cid| seen.insert(*cid))
                .collect()
        };
        target_cids.sort_unstable();

        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let cached_totals: HashMap<i64, (i64, i64)> = storage
            .list_channels()
            .unwrap_or_default()
            .into_iter()
            .map(|c| (c.chat_id, (c.total_in_telegram, c.last_count_checked_at)))
            .collect();

        let mut total_tasks: Vec<(i64, Client, String, String, PeerRef)> = Vec::new();
        for &cid in &target_cids {
            let (tot, ts) = cached_totals.get(&cid).copied().unwrap_or((0, 0));
            if !Self::should_refresh_channel_total(tot, ts, now_secs, force_refresh_totals) {
                continue;
            }
            if let Some((t, u, p)) = primary_peers.get(&cid) {
                total_tasks.push((cid, primary_client.clone(), t.clone(), u.clone(), *p));
            }
        }

        if !total_tasks.is_empty() && !self.cancel_requested.load(Ordering::Relaxed) {
            if let Ok(mut msg) = self.status_msg.lock() {
                *msg = format!("Fetching Totals (0/{})...", total_tasks.len());
            }
            self.emit_progress(&app);
            let total_n = total_tasks.len();
            let mut fset = tokio::task::JoinSet::new();
            let sem_tot = Arc::new(Semaphore::new(4));
            for (cid, cl, ctitle, cuser, pref) in total_tasks {
                let sem_c = Arc::clone(&sem_tot);
                fset.spawn(async move {
                    let _p = sem_c.acquire_owned().await.ok();
                    let count = Self::fetch_group_photo_count(&cl, pref).await;
                    (cid, ctitle, cuser, count)
                });
            }
            let mut fetched_n = 0usize;
            while let Some(res) = fset.join_next().await {
                if self.cancel_requested.load(Ordering::Relaxed) {
                    break;
                }
                if let Ok((cid, ctitle, cuser, Some(total))) = res {
                    fetched_n += 1;
                    let _ = storage.update_channel_total(cid, &ctitle, &cuser, total);
                    if let Ok(mut msg) = self.status_msg.lock() {
                        *msg = format!("Fetching Totals ({fetched_n}/{total_n})...");
                    }
                    self.emit_progress(&app);
                }
            }
        }

        if let Ok(mut msg) = self.status_msg.lock() {
            *msg = "Scanning...".to_string();
        }
        self.emit_progress(&app);

        // 3. Stream channel enumeration concurrently (up to 3 channels at once) with gap-safe resume windows
        let shared_queue: Arc<tokio::sync::Mutex<VecDeque<MsgChunk>>> =
            Arc::new(tokio::sync::Mutex::new(VecDeque::new()));
        let queue_notify = Arc::new(tokio::sync::Notify::new());
        let enum_done = Arc::new(AtomicBool::new(false));
        let channel_meta: Arc<Mutex<HashMap<i64, ChannelCheckpointMeta>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let completed_chunks: Arc<Mutex<HashMap<i64, HashSet<usize>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let downloaded_per_chat: Arc<Mutex<HashMap<i64, i64>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let connected_workers_n = Arc::new(std::sync::atomic::AtomicUsize::new(1));

        let eff_counts: HashMap<i64, (i64, i64)> = storage
            .list_channels()
            .unwrap_or_default()
            .into_iter()
            .map(|c| (c.chat_id, (c.count, c.total_in_telegram)))
            .collect();
        let mut enum_peers: Vec<(i64, Client, String, String, PeerRef, bool)> = target_cids
            .iter()
            .filter_map(|&cid| {
                primary_peers.get(&cid).map(|(t, u, p)| {
                    let (last_id_raw, _head, floor_id, _dmin, _dmax) = storage.get_sync_cursor(cid);
                    let (eff_cnt, tot_tg) = eff_counts.get(&cid).copied().unwrap_or((0, 0));
                    let is_partial = last_id_raw == 0
                        || needs_history_backfill(last_id_raw, floor_id, eff_cnt, tot_tg);
                    (cid, primary_client.clone(), t.clone(), u.clone(), *p, is_partial)
                })
            })
            .collect();
        // Enumerate quick incremental channels alongside partial backlogs cleanly (partial channels start immediately via 3 concurrent scanners)
        enum_peers.sort_by_key(|x| (!x.5, x.0));

        let enum_pool = Arc::clone(self);
        let enum_app = app.clone();
        let enum_storage = Arc::clone(&storage);
        let enum_queue = Arc::clone(&shared_queue);
        let enum_notify = Arc::clone(&queue_notify);
        let enum_done_flag = Arc::clone(&enum_done);
        let enum_meta = Arc::clone(&channel_meta);
        let enum_completed = Arc::clone(&completed_chunks);
        let enum_dl_chat = Arc::clone(&downloaded_per_chat);
        let enum_sample_cnt = Arc::clone(&sample_posts_processed);
        let enum_sample_hit = Arc::clone(&sample_limit_hit);

        let first_scan_logged = Arc::new(AtomicBool::new(false));
        let first_unseen_logged = Arc::new(AtomicBool::new(false));
        let enum_handle = tokio::spawn(async move {
            let enum_sem = Arc::new(Semaphore::new(3));
            let mut chat_set = tokio::task::JoinSet::new();
            for (cid, enum_client, ctitle, cuser, pref, _) in enum_peers {
                let sem_c = Arc::clone(&enum_sem);
                let enum_pool = Arc::clone(&enum_pool);
                let enum_app = enum_app.clone();
                let enum_storage = Arc::clone(&enum_storage);
                let enum_queue = Arc::clone(&enum_queue);
                let enum_notify = Arc::clone(&enum_notify);
                let enum_meta = Arc::clone(&enum_meta);
                let enum_completed = Arc::clone(&enum_completed);
                let enum_dl_chat = Arc::clone(&enum_dl_chat);
                let enum_sample_cnt = Arc::clone(&enum_sample_cnt);
                let enum_sample_hit = Arc::clone(&enum_sample_hit);
                let first_scan_c = Arc::clone(&first_scan_logged);
                let first_unseen_c = Arc::clone(&first_unseen_logged);

                chat_set.spawn(async move {
                    let Ok(_permit) = sem_c.acquire_owned().await else {
                        return;
                    };
                    if enum_pool.cancel_requested.load(Ordering::Relaxed) {
                        return;
                    }
                    let (last_id_raw, scan_head_id, scan_floor_id, db_min_id, db_max_id) =
                        enum_storage.get_sync_cursor(cid);
                    let (eff_cnt, tot_tg) = enum_storage
                        .list_channels()
                        .unwrap_or_default()
                        .into_iter()
                        .find(|c| c.chat_id == cid)
                        .map(|c| (c.count, c.total_in_telegram))
                        .unwrap_or((0, 0));
                    let backfill_needed =
                        needs_history_backfill(last_id_raw, scan_floor_id, eff_cnt, tot_tg);
                    let effective_prev_last = if backfill_needed { 0 } else { last_id_raw };
                    let prev_last_id = effective_prev_last as i32;
                    let windows = if max_posts.is_some() {
                        vec![ScanWindow { offset_id: 0, stop_at_id: 0, is_gap_verify: false }]
                    } else {
                        build_scan_windows(
                            effective_prev_last,
                            if backfill_needed { 0 } else { scan_head_id },
                            if backfill_needed { 0 } else { scan_floor_id },
                            db_min_id,
                            db_max_id,
                        )
                    };
                    if backfill_needed {
                        append_trace_log(
                            &enum_pool.data_dir,
                            "STAGE_A",
                            &format!(
                                "history_backfill_triggered cid={cid} eff={eff_cnt} total={tot_tg} prev_last={last_id_raw} floor={scan_floor_id} db_min={db_min_id} db_max={db_max_id}"
                            ),
                        );
                    }

                    let mut max_seen_id = last_id_raw.max(scan_head_id).max(db_max_id) as i32;
                    let mut processed_msgs: usize = 0;
                    let mut total_chunks_for_chat: usize = 0;
                    let mut pending_photo_ids: Vec<i32> = Vec::with_capacity(64);
                    let mut hit_err = false;
                    let mut reached_bottom = false;
                    let chan_label = if !cuser.is_empty() {
                        format!("@{}", cuser.trim_start_matches('@'))
                    } else {
                        ctitle.clone()
                    };
                    if enum_pool.downloaded.load(Ordering::Relaxed) == 0 {
                        if let Ok(mut msg) = enum_pool.status_msg.lock() {
                            *msg = "Scanning...".to_string();
                        }
                        enum_pool.emit_progress(&enum_app);
                    }
                    if !first_scan_c.swap(true, Ordering::Relaxed) {
                        append_trace_log(&enum_pool.data_dir, "STAGE_A", &format!("first_channel_scan_start cid={cid} label={chan_label}"));
                    }

                    let flush_stream_batch = |batch: &mut Vec<i32>, next_idx: &mut usize| {
                        if batch.is_empty() {
                            return Vec::new();
                        }
                        let existing = enum_storage.filter_existing_msg_ids(cid, batch);
                        batch.retain(|id| !existing.contains(id));
                        let raw_chunks = split_msg_id_chunks(cid, &ctitle, &cuser, batch, 50);
                        batch.clear();
                        raw_chunks
                            .into_iter()
                            .map(|mut ch| {
                                ch.chunk_idx = *next_idx;
                                *next_idx += 1;
                                ch
                            })
                            .collect::<Vec<_>>()
                    };

                    for w in windows {
                        if enum_pool.cancel_requested.load(Ordering::Relaxed) {
                            break;
                        }
                        if max_posts.is_some_and(|lim| processed_msgs >= lim) {
                            break;
                        }
                        let mut msgs = if w.offset_id > 0 {
                            enum_client.iter_messages(pref).offset_id(w.offset_id)
                        } else {
                            enum_client.iter_messages(pref)
                        };
                        let mut win_lowest_id = i32::MAX;
                        let mut win_highest_id = 0i32;

                        loop {
                            match msgs.next().await {
                                Ok(Some(msg)) => {
                                    if enum_pool.cancel_requested.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    if let Some(limit) = max_posts {
                                        if processed_msgs >= limit {
                                            enum_sample_hit.store(true, Ordering::Relaxed);
                                            break;
                                        }
                                    }
                                    processed_msgs += 1;
                                    if max_posts.is_some() {
                                        enum_sample_cnt.fetch_add(1, Ordering::Relaxed);
                                    }
                                    let mid = msg.id();
                                    if w.stop_at_id > 0 && mid <= w.stop_at_id {
                                        break;
                                    }
                                    if mid > max_seen_id {
                                        max_seen_id = mid;
                                    }
                                    if mid > win_highest_id {
                                        win_highest_id = mid;
                                    }
                                    if mid < win_lowest_id {
                                        win_lowest_id = mid;
                                    }
                                    if matches!(msg.media(), Some(Media::Photo(_))) {
                                        pending_photo_ids.push(mid);
                                    }
                                    if pending_photo_ids.len() >= 50 {
                                        let new_chunks = flush_stream_batch(&mut pending_photo_ids, &mut total_chunks_for_chat);
                                        if !new_chunks.is_empty() {
                                            if !first_unseen_c.swap(true, Ordering::Relaxed) {
                                                append_trace_log(&enum_pool.data_dir, "STAGE_A", &format!("first_unseen_batch_found cid={cid} chunks={}", new_chunks.len()));
                                            }
                                            if let Ok(mut gm) = enum_meta.lock() {
                                                gm.insert(
                                                    cid,
                                                    ChannelCheckpointMeta {
                                                        title: ctitle.clone(),
                                                        username: cuser.clone(),
                                                        prev_last_id,
                                                        max_seen_id,
                                                        total_chunks: total_chunks_for_chat,
                                                        enum_finished: false,
                                                        reached_bottom,
                                                        eff_count: eff_cnt,
                                                        total_tg: tot_tg,
                                                        scan_floor_id,
                                                    },
                                                );
                                            }
                                            {
                                                let mut q = enum_queue.lock().await;
                                                q.extend(new_chunks);
                                            }
                                            enum_notify.notify_waiters();
                                        }
                                    } else if processed_msgs % 200 == 0 && enum_pool.downloaded.load(Ordering::Relaxed) == 0 {
                                        if let Ok(mut msg) = enum_pool.status_msg.lock() {
                                            *msg = "Scanning...".to_string();
                                        }
                                        enum_pool.emit_progress(&enum_app);
                                    }
                                }
                                Ok(None) => {
                                    if w.stop_at_id == 0 && !w.is_gap_verify {
                                        reached_bottom = true;
                                    }
                                    break;
                                }
                                Err(_) => {
                                    hit_err = true;
                                    break;
                                }
                            }
                        }

                        // Flush tail after each window so tail unseen photos queue without waiting for GapVerify!
                        let tail_chunks = flush_stream_batch(&mut pending_photo_ids, &mut total_chunks_for_chat);
                        if !tail_chunks.is_empty() {
                            if !first_unseen_c.swap(true, Ordering::Relaxed) {
                                append_trace_log(&enum_pool.data_dir, "STAGE_A", &format!("first_unseen_batch_found(tail) cid={cid} chunks={}", tail_chunks.len()));
                            }
                            if let Ok(mut gm) = enum_meta.lock() {
                                gm.insert(
                                    cid,
                                    ChannelCheckpointMeta {
                                        title: ctitle.clone(),
                                        username: cuser.clone(),
                                        prev_last_id,
                                        max_seen_id,
                                        total_chunks: total_chunks_for_chat,
                                        enum_finished: false,
                                        reached_bottom,
                                        eff_count: eff_cnt,
                                        total_tg: tot_tg,
                                        scan_floor_id,
                                    },
                                );
                            }
                            {
                                let mut q = enum_queue.lock().await;
                                q.extend(tail_chunks);
                            }
                            enum_notify.notify_waiters();
                        }

                        // Persist verified contiguous head window span if clean & zero chunks pending for that head
                        if !w.is_gap_verify
                            && w.offset_id == 0
                            && !hit_err
                            && !enum_pool.cancel_requested.load(Ordering::Relaxed)
                            && max_posts.is_none()
                            && win_highest_id > 0
                            && total_chunks_for_chat == 0
                        {
                            let floor_val = if w.stop_at_id > 0 { w.stop_at_id } else { win_lowest_id };
                            let _ = enum_storage.update_sync_scan_span(
                                cid,
                                &ctitle,
                                &cuser,
                                i64::from(win_highest_id),
                                i64::from(floor_val),
                            );
                        }
                    }

                    if hit_err {
                        return;
                    }
                    if total_chunks_for_chat == 0
                        && Self::should_persist_sync_checkpoint(
                            enum_pool.cancel_requested.load(Ordering::Relaxed),
                            max_posts,
                            max_seen_id,
                            prev_last_id,
                            0,
                        )
                    {
                        if reached_bottom && max_posts.is_none() {
                            let _ = enum_storage.update_sync_scan_span(
                                cid,
                                &ctitle,
                                &cuser,
                                i64::from(max_seen_id),
                                1,
                            );
                        }
                        let mark_complete = max_posts.is_none() && (reached_bottom || !backfill_needed);
                        let _ = enum_storage.update_sync_state_ex(
                            cid,
                            &ctitle,
                            &cuser,
                            i64::from(max_seen_id),
                            0,
                            mark_complete,
                        );
                    } else if total_chunks_for_chat > 0 {
                        let mut final_meta: Option<ChannelCheckpointMeta> = None;
                        if let Ok(mut gm) = enum_meta.lock() {
                            let m = gm.entry(cid).or_insert_with(|| ChannelCheckpointMeta {
                                title: ctitle.clone(),
                                username: cuser.clone(),
                                prev_last_id,
                                max_seen_id,
                                total_chunks: total_chunks_for_chat,
                                enum_finished: true,
                                reached_bottom,
                                eff_count: eff_cnt,
                                total_tg: tot_tg,
                                scan_floor_id,
                            });
                            m.max_seen_id = max_seen_id;
                            m.total_chunks = total_chunks_for_chat;
                            m.enum_finished = true;
                            m.reached_bottom = reached_bottom;
                            final_meta = Some(m.clone());
                        }
                        let done_len = enum_completed
                            .lock()
                            .ok()
                            .and_then(|map| map.get(&cid).map(|s| s.len()))
                            .unwrap_or(0);
                        if let Some(m) = final_meta {
                            if done_len >= m.total_chunks {
                                let chat_dl = enum_dl_chat
                                    .lock()
                                    .ok()
                                    .and_then(|g| g.get(&cid).copied())
                                    .unwrap_or(0);
                                if Self::should_persist_sync_checkpoint(
                                    enum_pool.cancel_requested.load(Ordering::Relaxed),
                                    max_posts,
                                    m.max_seen_id,
                                    m.prev_last_id,
                                    chat_dl,
                                ) {
                                    if m.reached_bottom && max_posts.is_none() {
                                        let _ = enum_storage.update_sync_scan_span(
                                            cid,
                                            &m.title,
                                            &m.username,
                                            i64::from(m.max_seen_id),
                                            1,
                                        );
                                    }
                                    let mark_complete = max_posts.is_none()
                                        && (m.reached_bottom
                                            || !needs_history_backfill(
                                                i64::from(m.max_seen_id),
                                                m.scan_floor_id,
                                                m.eff_count + chat_dl,
                                                m.total_tg,
                                            ));
                                    let _ = enum_storage.update_sync_state_ex(
                                        cid,
                                        &m.title,
                                        &m.username,
                                        i64::from(m.max_seen_id),
                                        chat_dl,
                                        mark_complete,
                                    );
                                }
                            }
                        }
                    }
                });
            }
            while chat_set.join_next().await.is_some() {}
            enum_done_flag.store(true, Ordering::Release);
            enum_notify.notify_waiters();
        });

        // 4. Shared worker loop closure + immediate launch for Primary Slot + async background join for Helpers 2..5
        let run_slot_loop = |slot: u8,
                             client: Client,
                             media_pool_w: Option<Arc<MediaLanePool>>,
                             slot_peers: HashMap<i64, (String, String, PeerRef)>,
                             pool_ref: Arc<Self>,
                             tx_w: mpsc::Sender<IngestRecord>,
                             app_w: AppHandle,
                             queue_w: Arc<tokio::sync::Mutex<VecDeque<MsgChunk>>>,
                             notify_w: Arc<tokio::sync::Notify>,
                             enum_done_w: Arc<AtomicBool>,
                             done_w: Arc<Mutex<HashMap<i64, HashSet<usize>>>>,
                             dl_chat_w: Arc<Mutex<HashMap<i64, i64>>>,
                             meta_w: Arc<Mutex<HashMap<i64, ChannelCheckpointMeta>>>,
                             st_w: Arc<StorageEngine>,
                             _workers_n_w: Arc<std::sync::atomic::AtomicUsize>,
                             thumb_mode,
                             max_posts| async move {
            let dl_sem = Arc::new(Semaphore::new(8));
            loop {
                if pool_ref.cancel_requested.load(Ordering::Relaxed) {
                    break;
                }
                let maybe_chunk = loop {
                    let notified = notify_w.notified();
                    {
                        let mut q = queue_w.lock().await;
                        if let Some(pos) = q.iter().position(|c| slot_peers.contains_key(&c.chat_id)) {
                            break q.remove(pos);
                        }
                        if enum_done_w.load(Ordering::Acquire) {
                            break None;
                        }
                    }
                    if pool_ref.cancel_requested.load(Ordering::Relaxed) {
                        break None;
                    }
                    notified.await;
                };
                let Some(chunk) = maybe_chunk else {
                    break;
                };
                let Some(pref) = slot_peers.get(&chunk.chat_id).map(|(_, _, p)| *p) else {
                    continue;
                };

                pool_ref.inc_active_chat(chunk.chat_id);
                pool_ref.set_worker_status(slot, "downloading", 0);
                if let Ok(mut msg) = pool_ref.status_msg.lock() {
                    *msg = "Downloading...".to_string();
                }
                pool_ref.emit_progress(&app_w);

                let msgs = match client.get_messages_by_id(pref, &chunk.msg_ids).await {
                    Ok(m) => m,
                    Err(e) => {
                        pool_ref.dec_active_chat(chunk.chat_id);
                        requeue_chunk(&queue_w, chunk).await;
                        notify_w.notify_waiters();
                        if let Some(wait_s) = flood_wait_seconds(&e) {
                            pool_ref.trace(&format!("slot={slot} get_messages_by_id FLOOD_WAIT {wait_s}s"));
                            pool_ref.set_worker_status(slot, "waiting", wait_s + 1);
                            if let Ok(mut msg) = pool_ref.status_msg.lock() {
                                *msg = format!("Waiting Flood Cooldown ({wait_s}s)...");
                            }
                            pool_ref.emit_progress(&app_w);
                            if wait_s > 60 {
                                break;
                            }
                            let sleep_ms = (wait_s + 1).saturating_mul(1000);
                            tokio::time::sleep(std::time::Duration::from_millis(sleep_ms)).await;
                            pool_ref.paused_ms_total.fetch_add(sleep_ms, Ordering::Relaxed);
                            continue;
                        }
                        if is_rpc_name(&e, "PEER_FLOOD") {
                            pool_ref.trace(&format!("slot={slot} get_messages_by_id PEER_FLOOD"));
                            pool_ref.set_worker_status(slot, "waiting", 900);
                            pool_ref.emit_progress(&app_w);
                            break;
                        }
                        pool_ref.trace(&format!("slot={slot} get_messages_by_id err: {e}"));
                        break;
                    }
                };

                let mut dl_set: tokio::task::JoinSet<(i32, bool)> = tokio::task::JoinSet::new();
                let mut failed_ids = Vec::new();
                let mut chunk_ok_count = 0i64;
                for msg in msgs.into_iter().flatten() {
                    if pool_ref.cancel_requested.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Some(Media::Photo(photo)) = msg.media() {
                        let Ok(permit) = (loop {
                            if let Ok(p) = Arc::clone(&dl_sem).try_acquire_owned() {
                                break Ok(p);
                            }
                            tokio::select! {
                                res = Arc::clone(&dl_sem).acquire_owned() => break res,
                                Some(done) = dl_set.join_next(), if !dl_set.is_empty() => {
                                    if let Ok((dmid, ok)) = done {
                                        if ok {
                                            chunk_ok_count += 1;
                                        } else {
                                            failed_ids.push(dmid);
                                        }
                                    }
                                }
                            }
                        }) else {
                            break;
                        };
                        let cl_dl = client.clone();
                        let mp_dl = media_pool_w.clone();
                        let pool_dl = Arc::clone(&pool_ref);
                        let tx_dl = tx_w.clone();
                        let app_dl = app_w.clone();
                        let ctitle_dl = chunk.channel_title.clone();
                        let cuser_dl = chunk.channel_username.clone();
                        let cid = chunk.chat_id;
                        let mid = msg.id();
                        let grouped_id = msg.grouped_id();
                        let caption = msg.text().to_string();
                        let created_at = msg.date().as_second();

                        dl_set.spawn(async move {
                            let _permit = permit;
                            let out = download_photo_via_media_or_regular(
                                &cl_dl,
                                mp_dl.as_deref(),
                                Some(pref),
                                mid,
                                &photo,
                                thumb_mode,
                                Some(&pool_dl),
                                Some(&app_dl),
                                slot,
                            )
                            .await;
                            if out.hit_err || out.bytes.is_empty() {
                                return (mid, false);
                            }
                            pool_dl.downloaded.fetch_add(1, Ordering::Relaxed);
                            let _ = tx_dl
                                .send(IngestRecord {
                                    chat_id: cid,
                                    msg_id: i64::from(mid),
                                    channel_title: ctitle_dl,
                                    channel_username: cuser_dl,
                                    caption,
                                    category: String::new(),
                                    created_at,
                                    dhash_u64: 0,
                                    jpeg_bytes: out.bytes,
                                    grouped_id,
                                })
                                .await;
                            (mid, true)
                        });
                    }
                }

                while let Some(res) = dl_set.join_next().await {
                    if let Ok((mid, ok)) = res {
                        if ok {
                            chunk_ok_count += 1;
                        } else {
                            failed_ids.push(mid);
                        }
                    }
                }
                if chunk_ok_count > 0 {
                    if let Ok(mut dc) = dl_chat_w.lock() {
                        *dc.entry(chunk.chat_id).or_insert(0) += chunk_ok_count;
                    }
                }

                pool_ref.dec_active_chat(chunk.chat_id);

                if !failed_ids.is_empty() && !pool_ref.cancel_requested.load(Ordering::Relaxed) {
                    requeue_chunk(
                        &queue_w,
                        MsgChunk {
                            chat_id: chunk.chat_id,
                            channel_title: chunk.channel_title.clone(),
                            channel_username: chunk.channel_username.clone(),
                            msg_ids: failed_ids,
                            chunk_idx: chunk.chunk_idx,
                        },
                    )
                    .await;
                    notify_w.notify_waiters();
                } else if failed_ids.is_empty() {
                    let meta_snap = meta_w.lock().ok().and_then(|gm| gm.get(&chunk.chat_id).cloned());
                    let all_done_for_chat = done_w
                        .lock()
                        .map(|mut map| {
                            let set = map.entry(chunk.chat_id).or_default();
                            set.insert(chunk.chunk_idx);
                            meta_snap
                                .as_ref()
                                .is_some_and(|m| m.enum_finished && set.len() >= m.total_chunks)
                        })
                        .unwrap_or(false);

                    if all_done_for_chat {
                        if let Some(m) = meta_snap {
                            let chat_dl = dl_chat_w
                                .lock()
                                .ok()
                                .and_then(|g| g.get(&chunk.chat_id).copied())
                                .unwrap_or(0);
                            let cancelled = pool_ref.cancel_requested.load(Ordering::Relaxed);
                            if Self::should_persist_sync_checkpoint(
                                cancelled,
                                max_posts,
                                m.max_seen_id,
                                m.prev_last_id,
                                chat_dl,
                            ) {
                                if m.reached_bottom && max_posts.is_none() {
                                    let _ = st_w.update_sync_scan_span(
                                        chunk.chat_id,
                                        &m.title,
                                        &m.username,
                                        i64::from(m.max_seen_id),
                                        1,
                                    );
                                }
                                let mark_complete = max_posts.is_none()
                                    && (m.reached_bottom
                                        || !needs_history_backfill(
                                            i64::from(m.max_seen_id),
                                            m.scan_floor_id,
                                            m.eff_count + chat_dl,
                                            m.total_tg,
                                        ));
                                let _ = st_w.update_sync_state_ex(
                                    chunk.chat_id,
                                    &m.title,
                                    &m.username,
                                    i64::from(m.max_seen_id),
                                    chat_dl,
                                    mark_complete,
                                );
                            }
                        }
                    }
                }
            }

            pool_ref.set_worker_status(slot, "ready", 0);
            pool_ref.emit_progress(&app_w);
        };

        let mut worker_set = tokio::task::JoinSet::new();
        worker_set.spawn(run_slot_loop(
            primary_slot,
            primary_client,
            primary_media_pool,
            primary_peers,
            Arc::clone(self),
            tx.clone(),
            app.clone(),
            Arc::clone(&shared_queue),
            Arc::clone(&queue_notify),
            Arc::clone(&enum_done),
            Arc::clone(&completed_chunks),
            Arc::clone(&downloaded_per_chat),
            Arc::clone(&channel_meta),
            Arc::clone(&storage),
            Arc::clone(&connected_workers_n),
            thumb_mode,
            max_posts,
        ));

        for hslot in helper_slots {
            let pool_h = Arc::clone(self);
            let tx_h = tx.clone();
            let app_h = app.clone();
            let queue_h = Arc::clone(&shared_queue);
            let notify_h = Arc::clone(&queue_notify);
            let enum_done_h = Arc::clone(&enum_done);
            let done_h = Arc::clone(&completed_chunks);
            let dl_chat_h = Arc::clone(&downloaded_per_chat);
            let meta_h = Arc::clone(&channel_meta);
            let st_h = Arc::clone(&storage);
            let workers_n_h = Arc::clone(&connected_workers_n);
            let prim_names = primary_usernames.clone();
            let tset = target_set.clone();

            worker_set.spawn(async move {
                let Ok((client, session)) = pool_h.get_or_connect_slot(hslot).await else {
                    pool_h.set_worker_status(hslot, "error", 0);
                    return;
                };
                let media_pool = if use_media_pool && api_id_cfg > 0 {
                    MediaLanePool::connect_for_client(api_id_cfg, client.clone(), Arc::clone(&session), 6)
                        .await
                        .ok()
                        .map(Arc::new)
                } else {
                    None
                };
                pool_h.set_worker_status(hslot, "ready", 0);

                let mut peers: HashMap<i64, (String, String, PeerRef)> = HashMap::new();
                let mut have_ids = HashSet::new();
                {
                    let mut dialogs = client.iter_dialogs();
                    while let Ok(Some(d)) = dialogs.next().await {
                        let peer = d.peer();
                        let cid = peer.id().bare_id().unwrap_or(0);
                        have_ids.insert(cid);
                        if !tset.is_empty() && !tset.contains(&cid) {
                            continue;
                        }
                        if let Ok(Some(pref)) = peer.to_ref().await {
                            let uname = extract_primary_username(peer).unwrap_or("").to_string();
                            peers.insert(cid, (peer.name().unwrap_or("").to_string(), uname, pref));
                        }
                    }
                }

                if auto_join_helpers && !prim_names.is_empty() {
                    for (&cid, uname) in &prim_names {
                        if pool_h.cancel_requested.load(Ordering::Relaxed) || have_ids.contains(&cid) {
                            continue;
                        }
                        if let Ok(Some(peer)) = client.resolve_username(uname).await {
                            if let Ok(Some(pref)) = peer.to_ref().await {
                                if let tl::enums::InputPeer::Channel(ic) = tl::enums::InputPeer::from(pref) {
                                    match client
                                        .invoke(&tl::functions::channels::JoinChannel {
                                            channel: tl::enums::InputChannel::Channel(tl::types::InputChannel {
                                                channel_id: ic.channel_id,
                                                access_hash: ic.access_hash,
                                            }),
                                        })
                                        .await
                                    {
                                        Ok(_) => {
                                            peers.insert(
                                                cid,
                                                (
                                                    peer.name().unwrap_or("").to_string(),
                                                    extract_primary_username(&peer).unwrap_or("").to_string(),
                                                    pref,
                                                ),
                                            );
                                            tokio::time::sleep(std::time::Duration::from_secs(6)).await;
                                        }
                                        Err(e) => {
                                            if let Some(wait_s) = flood_wait_seconds(&e) {
                                                pool_h.trace(&format!("slot={hslot} JoinChannel FLOOD_WAIT {wait_s}s"));
                                                pool_h.set_worker_status(hslot, "waiting", wait_s + 1);
                                                pool_h.emit_progress(&app_h);
                                                break;
                                            }
                                            if is_rpc_name(&e, "PEER_FLOOD") {
                                                pool_h.trace(&format!("slot={hslot} JoinChannel PEER_FLOOD"));
                                                pool_h.set_worker_status(hslot, "waiting", 900);
                                                pool_h.emit_progress(&app_h);
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                workers_n_h.fetch_add(1, Ordering::Relaxed);
                run_slot_loop(
                    hslot,
                    client,
                    media_pool,
                    peers,
                    pool_h,
                    tx_h,
                    app_h,
                    queue_h,
                    notify_h,
                    enum_done_h,
                    done_h,
                    dl_chat_h,
                    meta_h,
                    st_h,
                    workers_n_h,
                    thumb_mode,
                    max_posts,
                )
                .await;
            });
        }

        drop(tx);
        let _ = enum_handle.await;
        while worker_set.join_next().await.is_some() {}
        if let Some(ph) = pipeline_handle {
            if let Ok(mut msg) = self.status_msg.lock() {
                *msg = "Saving Checkpoint...".to_string();
            }
            self.emit_progress(&app);
            let _ = ph.await;
        }
        self.clear_active_chats();
        let cancelled = self.cancel_requested.load(Ordering::Relaxed);
        self.sync_running.store(false, Ordering::SeqCst);
        self.set_phase("idle");
        let done_msg = if cancelled {
            if is_download_only {
                "Download Stopped".to_string()
            } else {
                "Sync Stopped".to_string()
            }
        } else if max_posts.is_some() || sample_limit_hit.load(Ordering::Relaxed) {
            let n = sample_posts_processed.load(Ordering::Relaxed);
            format!("Sample Complete ({n} Posts)")
        } else if is_download_only {
            let dl = self.downloaded.load(Ordering::Relaxed);
            let target_set_end: HashSet<i64> = target_cids.iter().copied().collect();
            let remaining_after: i64 = storage
                .list_channels()
                .unwrap_or_default()
                .into_iter()
                .filter(|c| target_set_end.contains(&c.chat_id) && !c.is_complete && c.total_in_telegram > c.count)
                .map(|c| c.total_in_telegram - c.count)
                .sum();
            if remaining_after > 0 {
                format!("Download Incomplete ({remaining_after} Remaining)")
            } else if dl == 0 {
                "Up To Date".to_string()
            } else {
                "Download Complete".to_string()
            }
        } else {
            "Up To Date".to_string()
        };
        self.trace(&done_msg);
        if let Ok(mut msg) = self.status_msg.lock() {
            *msg = done_msg;
        }
        self.emit_progress(&app);
    }

    async fn resolve_peer_ref(
        client: &Client,
        session: &FileSession,
        chat_id: i64,
    ) -> Option<PeerRef> {
        if let Some(pref) = session.cached_peer_ref(chat_id).await {
            return Some(pref);
        }
        let mut dialogs = client.iter_dialogs();
        while let Ok(Some(d)) = dialogs.next().await {
            if d.peer().id().bare_id() == Some(chat_id) {
                return d.peer().to_ref().await.ok().flatten();
            }
        }
        None
    }

    fn is_archive_name(name: &str) -> bool {
        let low = name.to_ascii_lowercase();
        [".rar", ".zip", ".7z", ".max", ".fbx", ".obj", ".blend", ".c4d", ".skp"]
            .iter()
            .any(|ext| low.ends_with(ext))
    }

    /// Optional, FloodWait-safe batched backfill of `photos.grouped_id` for existing NULL rows.
    /// Fetches message headers via `get_messages_by_id` without downloading media or touching vectors.
    pub async fn backfill_grouped_ids(
        &self,
        storage: &Arc<StorageEngine>,
        chat_ids: Option<Vec<i64>>,
        limit: usize,
    ) -> Result<serde_json::Value> {
        let cap = limit.clamp(1, 2000);
        let targets = storage.fetch_null_grouped_id_targets(chat_ids.as_deref(), cap)?;
        if targets.is_empty() {
            return Ok(serde_json::json!({
                "ok": true,
                "scanned_messages": 0,
                "updated_rows": 0,
                "stopped_flood_wait": false
            }));
        }
        let (client, session) = self.get_or_connect_slot(1).await?;
        let mut scanned_messages = 0usize;
        let mut updated_rows = 0usize;
        let mut stopped_flood_wait = false;

        'outer: for (chat_id, msg_ids) in targets {
            let Some(peer) = Self::resolve_peer_ref(&client, &session, chat_id).await else {
                continue;
            };
            for chunk in msg_ids.chunks(100) {
                scanned_messages += chunk.len();
                let msgs = match client.get_messages_by_id(peer, chunk).await {
                    Ok(m) => m,
                    Err(e) => {
                        if let Some(wait_s) = flood_wait_seconds(&e) {
                            if wait_s <= 60 {
                                tokio::time::sleep(std::time::Duration::from_secs(wait_s + 1)).await;
                                match client.get_messages_by_id(peer, chunk).await {
                                    Ok(m) => m,
                                    Err(_) => {
                                        stopped_flood_wait = true;
                                        break 'outer;
                                    }
                                }
                            } else {
                                stopped_flood_wait = true;
                                break 'outer;
                            }
                        } else {
                            continue;
                        }
                    }
                };
                let updates: Vec<(i64, i64, i64)> = msgs
                    .into_iter()
                    .flatten()
                    .filter_map(|m| m.grouped_id().map(|gid| (chat_id, i64::from(m.id()), gid)))
                    .collect();
                if !updates.is_empty() {
                    updated_rows += storage.update_grouped_ids_batch(&updates).unwrap_or(0);
                }
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
        }
        Ok(serde_json::json!({
            "ok": true,
            "scanned_messages": scanned_messages,
            "updated_rows": updated_rows,
            "stopped_flood_wait": stopped_flood_wait,
        }))
    }

    pub async fn get_adjacent_archives(&self, chat_id: i64, msg_id: i32) -> Result<Vec<ArchiveInfo>> {
        let (client, session) = self.get_or_connect_slot(1).await?;
        let peer = Self::resolve_peer_ref(&client, &session, chat_id)
            .await
            .context("Channel/group not found in dialogs")?;
        let start = (msg_id - 2).max(1);
        let ids: Vec<i32> = (start..=msg_id + 2).collect();
        let msgs = client.get_messages_by_id(peer, &ids).await?;
        let mut by_id = HashMap::new();
        for m in msgs.into_iter().flatten() {
            by_id.insert(m.id(), m);
        }
        let img_ts = by_id.get(&msg_id).map(|m| m.date().as_second());
        let extract = |cid: i32| -> Option<ArchiveInfo> {
            let m = by_id.get(&cid)?;
            if let Some(t0) = img_ts {
                if (m.date().as_second() - t0).abs() > 180 {
                    return None;
                }
            }
            let Media::Document(doc) = m.media()? else { return None };
            let name = doc.name()?.to_string();
            if !Self::is_archive_name(&name) {
                return None;
            }
            let size_mb = doc.size().unwrap_or(0) as f64 / (1024.0 * 1024.0);
            Some(ArchiveInfo {
                msg_id: m.id(),
                name,
                size_mb: (size_mb * 10.0).round() / 10.0,
            })
        };
        for cid in [msg_id + 1, msg_id + 2, msg_id - 1, msg_id - 2] {
            if cid >= 1 {
                if let Some(found) = extract(cid) {
                    return Ok(vec![found]);
                }
            }
        }
        Ok(Vec::new())
    }

    pub fn get_download_progress(&self, chat_id: i64, msg_id: i64) -> DownloadProgress {
        self.download_progress
            .lock()
            .ok()
            .and_then(|m| m.get(&(chat_id, msg_id)).cloned())
            .unwrap_or_default()
    }

    pub fn cancel_download(&self, chat_id: i64, msg_id: i64) -> bool {
        if let Ok(m) = self.download_cancels.lock() {
            if let Some(flag) = m.get(&(chat_id, msg_id)) {
                flag.store(true, Ordering::SeqCst);
                return true;
            }
        }
        false
    }

    pub async fn download_archive(
        &self,
        chat_id: i64,
        msg_id: i32,
        dest_dir: &Path,
        category_rel: &str,
        preview_bytes: Option<&[u8]>,
    ) -> Result<DownloadArchiveResp> {
        let archives = self.get_adjacent_archives(chat_id, msg_id).await?;
        let arch = archives
            .into_iter()
            .next()
            .context("No 3D archive attachment found for this post.")?;
        let safe_name = Path::new(&arch.name)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("archive.rar")
            .to_string();

        fs::create_dir_all(dest_dir)?;
        let arch_path = dest_dir.join(&safe_name);
        let part_path = dest_dir.join(format!(".{safe_name}.part"));
        if part_path.exists() {
            let _ = fs::remove_file(&part_path);
        }

        let key = (chat_id, i64::from(msg_id));
        let cancel_flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut m) = self.download_cancels.lock() {
            m.insert(key, Arc::clone(&cancel_flag));
        }
        if let Ok(mut p) = self.download_progress.lock() {
            p.insert(key, DownloadProgress::default());
        }

        let (client, session) = self.get_or_connect_slot(1).await?;
        let dl_res: Result<()> = async {
            let peer = Self::resolve_peer_ref(&client, &session, chat_id)
                .await
                .context("Channel/group not found in dialogs")?;
            let msgs = client.get_messages_by_id(peer, &[arch.msg_id]).await?;
            let m = msgs
                .into_iter()
                .flatten()
                .next()
                .context("Archive message unavailable in Telegram.")?;
            let Media::Document(doc) = m.media().context("Missing archive document")? else {
                anyhow::bail!("Message has no document attachment");
            };
            let total = doc.size().unwrap_or(0) as u64;
            let mut file = fs::File::create(&part_path)?;
            let mut dl = client.iter_download(&Media::Document(doc));
            let mut received: u64 = 0;
            use std::io::Write;
            while let Some(chunk) = dl.next().await? {
                if cancel_flag.load(Ordering::SeqCst) {
                    anyhow::bail!("Download cancelled");
                }
                file.write_all(&chunk)?;
                received += chunk.len() as u64;
                let pct = if total > 0 {
                    ((received * 100) / total).min(100) as u8
                } else {
                    0
                };
                if let Ok(mut p) = self.download_progress.lock() {
                    p.insert(key, DownloadProgress { received, total, pct });
                }
            }
            file.flush()?;
            Ok(())
        }
        .await;

        if let Ok(mut m) = self.download_cancels.lock() {
            m.remove(&key);
        }
        if let Ok(mut p) = self.download_progress.lock() {
            p.remove(&key);
        }

        if let Err(e) = dl_res {
            let _ = fs::remove_file(&part_path);
            return Err(e);
        }
        fs::rename(&part_path, &arch_path)?;

        let mut img_path_str = String::new();
        if let Some(bytes) = preview_bytes {
            if !bytes.is_empty() {
                let stem = arch_path.file_stem().and_then(|s| s.to_str()).unwrap_or("preview");
                let ip = dest_dir.join(format!("{stem}.jpg"));
                if fs::write(&ip, bytes).is_ok() {
                    img_path_str = ip.to_string_lossy().to_string();
                }
            }
        }

        Ok(DownloadArchiveResp {
            ok: true,
            archive_path: arch_path.to_string_lossy().to_string(),
            image_path: img_path_str,
            local_path: arch_path.to_string_lossy().to_string(),
            category_rel: category_rel.to_string(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MsgChunk {
    pub chat_id: i64,
    pub channel_title: String,
    pub channel_username: String,
    pub msg_ids: Vec<i32>,
    pub chunk_idx: usize,
}

pub(crate) fn split_msg_id_chunks(
    chat_id: i64,
    channel_title: &str,
    channel_username: &str,
    msg_ids: &[i32],
    chunk_size: usize,
) -> Vec<MsgChunk> {
    if msg_ids.is_empty() || chunk_size == 0 {
        return Vec::new();
    }
    msg_ids
        .chunks(chunk_size)
        .enumerate()
        .map(|(idx, slice)| MsgChunk {
            chat_id,
            channel_title: channel_title.to_string(),
            channel_username: channel_username.to_string(),
            msg_ids: slice.to_vec(),
            chunk_idx: idx,
        })
        .collect()
}

pub(crate) async fn requeue_chunk(queue: &tokio::sync::Mutex<VecDeque<MsgChunk>>, chunk: MsgChunk) {
    if !chunk.msg_ids.is_empty() {
        let mut q = queue.lock().await;
        q.push_back(chunk);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScanWindow {
    pub offset_id: i32,
    pub stop_at_id: i32,
    pub is_gap_verify: bool,
}

/// Detects stranded channels where `last_msg_id > 0` (e.g., old `is_complete=1` cursor)
/// still have missing older history relative to `total_in_telegram` without a proven scan to msg `1`.
pub(crate) fn needs_history_backfill(
    prev_last_id: i64,
    scan_floor_id: i64,
    eff_count: i64,
    total_in_telegram: i64,
) -> bool {
    if prev_last_id <= 0 || total_in_telegram <= 0 || eff_count >= total_in_telegram {
        return false;
    }
    let gap = total_in_telegram - eff_count;
    (scan_floor_id == 0 || scan_floor_id > 1) || gap > 25
}

/// Plans gap-safe enumeration windows for cold-start resume:
/// - Complete channel (`prev_last_id > 0`): scan only new posts (`> prev_last_id`).
/// - Verified contiguous top block (`scan_head_id`, `scan_floor_id`): scan `> scan_head_id`, then resume below `scan_floor_id`.
/// - Legacy partial DB slice without proven floor (`db_min_id..db_max_id`): scan `> db_max_id` and jump immediately `< db_min_id` first so downloads start in <1s, then run gap verification across `[db_min_id..db_max_id]`.
/// - Brand new channel: scan full history from newest down to 1.
pub(crate) fn build_scan_windows(
    prev_last_id: i64,
    scan_head_id: i64,
    scan_floor_id: i64,
    db_min_id: i64,
    db_max_id: i64,
) -> Vec<ScanWindow> {
    if prev_last_id > 0 {
        return vec![ScanWindow {
            offset_id: 0,
            stop_at_id: prev_last_id as i32,
            is_gap_verify: false,
        }];
    }
    if scan_head_id > 0 && scan_floor_id > 0 {
        let mut out = vec![ScanWindow {
            offset_id: 0,
            stop_at_id: scan_head_id as i32,
            is_gap_verify: false,
        }];
        if scan_floor_id > 1 {
            out.push(ScanWindow {
                offset_id: scan_floor_id as i32,
                stop_at_id: 0,
                is_gap_verify: false,
            });
        }
        return out;
    }
    if db_min_id > 0 && db_max_id >= db_min_id {
        let mut out = vec![ScanWindow {
            offset_id: 0,
            stop_at_id: db_max_id as i32,
            is_gap_verify: false,
        }];
        if db_min_id > 1 {
            out.push(ScanWindow {
                offset_id: db_min_id as i32,
                stop_at_id: 0,
                is_gap_verify: false,
            });
        }
        out.push(ScanWindow {
            offset_id: (db_max_id as i32).saturating_add(1),
            stop_at_id: (db_min_id as i32).saturating_sub(1),
            is_gap_verify: true,
        });
        return out;
    }
    vec![ScanWindow {
        offset_id: 0,
        stop_at_id: 0,
        is_gap_verify: false,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_needs_history_backfill_and_truly_complete() {
        // @Voxel3DVray regression case: 1,204 / 5,826 with last_msg_id=19130 and unproven floor=0
        assert!(needs_history_backfill(19130, 0, 1204, 5826));
        assert!(!crate::storage::is_channel_truly_complete(1204, 5826, true, 0));

        // After proven bottom scan (floor=1), tiny deleted/inexact delta (<=25) stops looping & is complete
        assert!(!needs_history_backfill(6609, 1, 4399, 4402));
        assert!(crate::storage::is_channel_truly_complete(4399, 4402, true, 1));

        // Unproven small gap (floor=0, 24 missing) triggers one gap verification pass
        assert!(needs_history_backfill(10523, 0, 6333, 6357));

        // Fully caught up channel skips backfill and is complete
        assert!(!needs_history_backfill(2325, 0, 1117, 1117));
        assert!(crate::storage::is_channel_truly_complete(1117, 1117, true, 0));
    }

    #[ignore]
    #[test]
    fn diag_cold_start_and_dialogs() {
        let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
            let t0 = std::time::Instant::now();
            let st = crate::storage::StorageEngine::open(root.join("data")).expect("open storage");
            let dh_len = st.recent_dhashes.read().unwrap().len();
            println!("TIMING StorageEngine::open={}ms recent_dhashes={dh_len}", t0.elapsed().as_millis());

            let pool = TelegramPool::new(&root.join("data"));
            for slot in [1u8, 2, 3] {
                if !pool.slot_path(slot).exists() { continue; }
                let tc = std::time::Instant::now();
                match pool.get_or_connect_slot(slot).await {
                    Ok((client, session)) => {
                        let c_ms = tc.elapsed().as_millis();
                        let tp = std::time::Instant::now();
                        let api_id_cfg = pool.load_config().0;
                        let mp_ok = if api_id_cfg > 0 {
                            crate::media_pool::MediaLanePool::connect_for_client(api_id_cfg, client.clone(), std::sync::Arc::clone(&session), 6).await.is_ok()
                        } else { false };
                        let mp_ms = tp.elapsed().as_millis();
                        println!("TIMING slot={slot} connect={c_ms}ms media_pool={mp_ms}ms ok={mp_ok}");

                        if slot == 1 {
                            let td = std::time::Instant::now();
                            let mut dialogs = client.iter_dialogs();
                            let mut basic_groups = Vec::new();
                            let mut pub_megagroups = Vec::new();
                            let mut priv_megagroups = Vec::new();
                            let mut pub_broadcast = 0usize;
                            let mut priv_broadcast = 0usize;
                            let mut bots = 0usize;
                            let mut dms = 0usize;
                            let mut communities = 0usize;
                            let mut archived_groups = 0usize;
                            while let Ok(Some(d)) = dialogs.next().await {
                                let folder_id = match &d.raw {
                                    tl::enums::Dialog::Dialog(dl) => dl.folder_id.unwrap_or(0),
                                    tl::enums::Dialog::Folder(_) => 1,
                                    tl::enums::Dialog::Community(_) => 0,
                                };
                                let peer = d.peer();
                                let cid = peer.id().bare_id().unwrap_or(0);
                                let title = peer.name().unwrap_or("").to_string();
                                let uname = extract_primary_username(peer).map(|s| s.to_string());
                                match peer {
                                    grammers_client::peer::Peer::User(u) => {
                                        if matches!(&u.raw, tl::enums::User::User(raw) if raw.bot) {
                                            bots += 1;
                                        } else {
                                            dms += 1;
                                        }
                                    }
                                    grammers_client::peer::Peer::Group(g) => {
                                        if folder_id != 0 { archived_groups += 1; }
                                        let is_sg = matches!(g.raw, tl::enums::Chat::Channel(_) | tl::enums::Chat::ChannelForbidden(_));
                                        let (keep, pk) = classify_dialog_peer(peer);
                                        if !is_sg {
                                            basic_groups.push((cid, title, uname, keep, pk, folder_id));
                                        } else if uname.is_some() {
                                            pub_megagroups.push((cid, title, uname, keep, pk, folder_id));
                                        } else {
                                            priv_megagroups.push((cid, title, uname, keep, pk, folder_id));
                                        }
                                    }
                                    grammers_client::peer::Peer::Channel(_) => {
                                        if uname.is_some() { pub_broadcast += 1; } else { priv_broadcast += 1; }
                                    }
                                    grammers_client::peer::Peer::Community(_) => {
                                        communities += 1;
                                    }
                                }
                            }
                            println!("TIMING slot=1 iter_dialogs={}ms", td.elapsed().as_millis());
                            // Read-only BEFORE vs AFTER time-to-first-50-unseen-photos on Free 3DSky (1647260698)
                            let (l_id, sh_id, sf_id, dmin, dmax) = st.get_sync_cursor(1647260698);
                            println!("CURSOR_FREE3DSKY last={l_id} head={sh_id} floor={sf_id} db_min={dmin} db_max={dmax}");
                            if let Some(pref_f3d) = {
                                let mut d2 = client.iter_dialogs();
                                let mut found = None;
                                while let Ok(Some(dd)) = d2.next().await {
                                    if dd.peer().id().bare_id() == Some(1647260698) {
                                        found = dd.peer().to_ref().await.ok().flatten();
                                        break;
                                    }
                                }
                                found
                            } {
                                let t_old = std::time::Instant::now();
                                let mut old_it = client.iter_messages(pref_f3d);
                                let mut old_scanned = 0usize;
                                let mut old_unseen = 0usize;
                                while let Ok(Some(m)) = old_it.next().await {
                                    old_scanned += 1;
                                    if matches!(m.media(), Some(Media::Photo(_))) {
                                        let ex = st.filter_existing_msg_ids(1647260698, &[m.id()]);
                                        if ex.is_empty() { old_unseen += 1; }
                                    }
                                    if old_unseen >= 50 || old_scanned >= 2500 { break; }
                                }
                                println!("BEFORE_NO_OFFSET scanned={old_scanned} unseen={old_unseen} elapsed={}ms", t_old.elapsed().as_millis());

                                let t_new = std::time::Instant::now();
                                let mut new_it = client.iter_messages(pref_f3d).offset_id(dmin as i32);
                                let mut new_scanned = 0usize;
                                let mut new_unseen = 0usize;
                                while let Ok(Some(m)) = new_it.next().await {
                                    new_scanned += 1;
                                    if matches!(m.media(), Some(Media::Photo(_))) {
                                        let ex = st.filter_existing_msg_ids(1647260698, &[m.id()]);
                                        if ex.is_empty() { new_unseen += 1; }
                                    }
                                    if new_unseen >= 50 || new_scanned >= 500 { break; }
                                }
                                println!("AFTER_OFFSET_JUMP scanned={new_scanned} unseen={new_unseen} elapsed={}ms", t_new.elapsed().as_millis());
                            }
                            println!("DIALOGS basic_groups={} pub_megagroups={} priv_megagroups={} archived_groups={archived_groups} pub_broadcast={pub_broadcast} priv_broadcast={priv_broadcast} communities={communities} bots={bots} dms={dms}",
                                basic_groups.len(), pub_megagroups.len(), priv_megagroups.len());
                            for g in &basic_groups { println!("  BASIC_GROUP {:?}", g); }
                            for g in &pub_megagroups { println!("  PUB_MEGAGROUP {:?}", g); }
                            for g in &priv_megagroups { println!("  PRIV_MEGAGROUP {:?}", g); }
                        }
                    }
                    Err(e) => println!("TIMING slot={slot} connect_err={e}"),
                }
            }
        });
    }

    #[test]
    fn test_render_qr_png() {
        let out = render_qr_png_data_url("tg://login?token=AQKPKSJr2SgUb6fseefl1ceNA5VpXxJC7oB1ThbKVkL3FQ").unwrap();
        assert!(out.starts_with("data:image/png;base64,"));
        let raw = B64_STD.decode(out.trim_start_matches("data:image/png;base64,")).unwrap();
        assert_eq!(&raw[0..8], b"\x89PNG\r\n\x1a\n");
    }

    #[tokio::test]
    async fn test_file_session_peer_info_persistence_and_o1_lookup() {
        let tmp = std::env::temp_dir().join(format!(
            "assetlens_sess_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::create_dir_all(&tmp);
        let sess_path = tmp.join("acc1.session");

        let ch = PeerInfo::Channel {
            id: 123456789,
            auth: Some(PeerAuth::from_hash(987654321)),
            kind: Some(ChannelKind::Broadcast),
        };
        let usr = PeerInfo::User {
            id: 424242,
            auth: Some(PeerAuth::from_hash(-555)),
            bot: Some(false),
            is_self: Some(true),
        };
        let grp = PeerInfo::Chat { id: 77777 };

        {
            let sess = FileSession::open(&sess_path).await.unwrap();
            sess.cache_peer(ch.clone()).await.unwrap();
            sess.cache_peer(usr.clone()).await.unwrap();
            sess.cache_peer(grp.clone()).await.unwrap();
        }

        let reloaded = FileSession::open(&sess_path).await.unwrap();
        assert_eq!(reloaded.peer(ch.id()).await.unwrap(), Some(ch.clone()));
        assert_eq!(reloaded.peer(usr.id()).await.unwrap(), Some(usr.clone()));
        assert_eq!(reloaded.peer(grp.id()).await.unwrap(), Some(grp.clone()));

        let pref = reloaded.cached_peer_ref(123456789).await.expect("cached channel ref");
        assert_eq!(pref.auth.hash(), 987654321);
        assert!(reloaded.cached_peer_ref(424242).await.is_some());
        assert!(reloaded.cached_peer_ref(77777).await.is_some());
        assert!(reloaded.cached_peer_ref(999999999).await.is_none());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_dialog_filter_excludes_bots_dms_and_private_channels() {
        // 1. 1-on-1 DM
        assert_eq!(should_include_dialog(true, false, false, false), (false, "user_or_bot"));
        // 2. Bot (has username)
        assert_eq!(should_include_dialog(true, false, false, true), (false, "user_or_bot"));
        // 3. Basic legacy group (private)
        assert_eq!(should_include_dialog(false, true, false, false), (true, "group"));
        // 4. Private no-username megagroup (supergroup) — MUST be included
        assert_eq!(should_include_dialog(false, true, true, false), (true, "supergroup"));
        // 5. Public megagroup (supergroup) — MUST be included
        assert_eq!(should_include_dialog(false, true, true, true), (true, "supergroup"));
        // 6. Private no-username broadcast channel — MUST be excluded
        assert_eq!(should_include_dialog(false, false, false, false), (false, "private_channel"));
        // 7. Public broadcast channel — MUST be included when Groups Only is OFF
        assert_eq!(should_include_dialog(false, false, false, true), (true, "channel"));
    }

    #[test]
    fn test_multi_username_and_inactive_username_detection() {
        let active_multi = vec![
            tl::enums::Username::Username(tl::types::Username {
                editable: false,
                active: true,
                deletable: false,
                expired: false,
                username: "free3dsky".into(),
            }),
            tl::enums::Username::Username(tl::types::Username {
                editable: false,
                active: true,
                deletable: false,
                expired: false,
                username: "free3ddd".into(),
            }),
        ];
        let primary = extract_primary_username_from_raw(None, Some(&active_multi));
        assert_eq!(primary, Some("free3dsky"));
        assert_eq!(should_include_dialog(false, false, false, primary.is_some()), (true, "channel"));

        let inactive_only = vec![tl::enums::Username::Username(tl::types::Username {
            editable: false,
            active: false,
            deletable: false,
            expired: false,
            username: "inactive_handle".into(),
        })];
        let primary_inact = extract_primary_username_from_raw(None, Some(&inactive_only));
        assert_eq!(primary_inact, None);
        assert_eq!(should_include_dialog(false, false, false, primary_inact.is_some()), (false, "private_channel"));

        let mixed = vec![
            tl::enums::Username::Username(tl::types::Username {
                editable: false,
                active: false,
                deletable: false,
                expired: false,
                username: "old_dead".into(),
            }),
            tl::enums::Username::Username(tl::types::Username {
                editable: true,
                active: true,
                deletable: false,
                expired: false,
                username: "live_active".into(),
            }),
        ];
        assert_eq!(extract_primary_username_from_raw(None, Some(&mixed)), Some("live_active"));
    }

    #[ignore]
    #[test]
    fn diag_audit_broadcast_usernames() {
        let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
            let pool = TelegramPool::new(&root.join("data"));
            let (client, _) = pool.get_or_connect_slot(1).await.expect("connect slot 1");
            let mut dialogs = client.iter_dialogs();
            let mut single_cnt = 0usize;
            let mut multi_only = Vec::new();
            let mut truly_private = Vec::new();
            while let Ok(Some(d)) = dialogs.next().await {
                if let grammers_client::peer::Peer::Channel(ch) = d.peer() {
                    let cid = ch.id().bare_id().unwrap_or(0);
                    let title = ch.title().to_string();
                    let s_un = ch.raw.username.as_deref().unwrap_or("").trim().to_string();
                    let active_extra: Vec<String> = ch
                        .raw
                        .usernames
                        .as_deref()
                        .unwrap_or(&[])
                        .iter()
                        .filter_map(|u| {
                            let tl::enums::Username::Username(inner) = u;
                            if inner.active && !inner.expired && !inner.username.trim().is_empty() {
                                Some(inner.username.clone())
                            } else {
                                None
                            }
                        })
                        .collect();
                    if !s_un.is_empty() {
                        single_cnt += 1;
                    } else if !active_extra.is_empty() {
                        multi_only.push((cid, title, active_extra));
                    } else {
                        truly_private.push((cid, title));
                    }
                }
            }
            println!("BROADCAST_SINGLE_USERNAME={single_cnt}");
            println!("BROADCAST_MULTI_ONLY_COUNT={}", multi_only.len());
            for (cid, title, uns) in &multi_only {
                println!("  MULTI_PUBLIC cid={cid} title={title:?} active_usernames={uns:?}");
            }
            println!("BROADCAST_TRULY_PRIVATE_COUNT={}", truly_private.len());
            for (cid, title) in &truly_private {
                println!("  PRIVATE cid={cid} title={title:?}");
            }
        });
    }

    #[test]
    fn test_sample_sync_skips_sync_state_checkpoint() {
        // Sample mode (max_posts = Some(_)) must NEVER advance sync_state
        assert!(!TelegramPool::should_persist_sync_checkpoint(false, Some(500), 900, 0, 50));
        assert!(!TelegramPool::should_persist_sync_checkpoint(true, None, 900, 0, 50));
        assert!(TelegramPool::should_persist_sync_checkpoint(false, None, 900, 0, 50));

        let tmp = std::env::temp_dir().join(format!("assetlens_sample_sync_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let st = StorageEngine::open(tmp.clone()).unwrap();

        // Simulate sample run finishing cleanly with max_posts = Some(500): sync_state remains untouched (0)
        if TelegramPool::should_persist_sync_checkpoint(false, Some(500), 1200, 0, 200) {
            st.update_sync_state(-1001, "Mixed", "mixed", 1200, 200).unwrap();
        }
        assert_eq!(st.get_sync_last_msg_id(-1001), 0, "sample sync must leave checkpoint unchanged");

        // Simulate full run finishing cleanly: checkpoint advances
        if TelegramPool::should_persist_sync_checkpoint(false, None, 1200, 0, 200) {
            st.update_sync_state(-1001, "Mixed", "mixed", 1200, 200).unwrap();
        }
        assert_eq!(st.get_sync_last_msg_id(-1001), 1200);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_build_scan_windows_gap_safe_resume() {
        // 1. Complete channel -> scan only > prev_last_id
        assert_eq!(
            build_scan_windows(5000, 0, 0, 10, 5000),
            vec![ScanWindow { offset_id: 0, stop_at_id: 5000, is_gap_verify: false }]
        );
        // 2. Verified contiguous span -> head above + immediate jump below scan_floor_id
        assert_eq!(
            build_scan_windows(0, 68000, 32000, 32000, 68000),
            vec![
                ScanWindow { offset_id: 0, stop_at_id: 68000, is_gap_verify: false },
                ScanWindow { offset_id: 32000, stop_at_id: 0, is_gap_verify: false },
            ]
        );
        // 3. Legacy partial DB slice (Free 3DSky) -> head + immediate unseen tail (<31791) + mandatory gap verify
        assert_eq!(
            build_scan_windows(0, 0, 0, 31791, 67918),
            vec![
                ScanWindow { offset_id: 0, stop_at_id: 67918, is_gap_verify: false },
                ScanWindow { offset_id: 31791, stop_at_id: 0, is_gap_verify: false },
                ScanWindow { offset_id: 67919, stop_at_id: 31790, is_gap_verify: true },
            ]
        );
        // 4. Fresh channel -> full scan
        assert_eq!(
            build_scan_windows(0, 0, 0, 0, 0),
            vec![ScanWindow { offset_id: 0, stop_at_id: 0, is_gap_verify: false }]
        );
    }

    #[tokio::test]
    async fn test_msg_chunk_splitter_and_requeue() {
        let ids: Vec<i32> = (1..=125).rev().collect();
        let chunks = split_msg_id_chunks(-1007, "Mixed3D", "mixed3d", &ids, 50);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].msg_ids.len(), 50);
        assert_eq!(chunks[1].msg_ids.len(), 50);
        assert_eq!(chunks[2].msg_ids.len(), 25);
        assert_eq!((chunks[0].chunk_idx, chunks[1].chunk_idx, chunks[2].chunk_idx), (0, 1, 2));

        let mut seen = HashSet::new();
        for c in &chunks {
            for &id in &c.msg_ids {
                assert!(seen.insert(id), "duplicate msg_id {id} across chunks");
            }
        }
        assert_eq!(seen.len(), 125);

        let q = tokio::sync::Mutex::new(VecDeque::from(chunks));
        let popped = { q.lock().await.pop_front().unwrap() };
        requeue_chunk(&q, popped).await;
        assert_eq!(q.lock().await.len(), 3);
    }

    #[test]
    fn test_smart_total_fetch_ttl_and_force_refresh() {
        let now = 1_700_100_000i64;
        // Missing total -> must fetch
        assert!(TelegramPool::should_refresh_channel_total(0, now - 10, now, false));
        // Fresh total (10s old < 6h TTL) -> reuse cache
        assert!(!TelegramPool::should_refresh_channel_total(1200, now - 10, now, false));
        // Fresh total with force_refresh (Refresh button) -> must fetch
        assert!(TelegramPool::should_refresh_channel_total(1200, now - 10, now, true));
        // Stale total (> 6h = 21600s) -> must fetch
        assert!(TelegramPool::should_refresh_channel_total(1200, now - 21_601, now, false));
    }

    #[test]
    fn test_photo_thumb_selection_m_x_and_full() {
        let sizes = [("s", 2_500usize), ("m", 18_000), ("x", 72_000), ("y", 185_000)];
        assert_eq!(pick_photo_thumb_type_from_list(&sizes, PhotoThumbMode::Medium320), Some("m"));
        assert_eq!(pick_photo_thumb_type_from_list(&sizes, PhotoThumbMode::Large800), Some("x"));
        assert_eq!(pick_photo_thumb_type_from_list(&sizes, PhotoThumbMode::FullRes), Some("y"));

        // Fallback when "x" missing: Large800 falls back to "m"
        let no_x = [("s", 2_500usize), ("m", 18_000), ("y", 185_000)];
        assert_eq!(pick_photo_thumb_type_from_list(&no_x, PhotoThumbMode::Large800), Some("m"));
        assert_eq!(PhotoThumbMode::from_setting("m"), PhotoThumbMode::Medium320);
        assert_eq!(PhotoThumbMode::from_setting("x"), PhotoThumbMode::Large800);
        assert_eq!(PhotoThumbMode::from_setting("full"), PhotoThumbMode::FullRes);
    }

    #[tokio::test]
    #[ignore]
    async fn bench_telegram_download_modes() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let pool = Arc::new(TelegramPool::new(&data_dir));
        let _ = pool.api_creds().expect("API creds required");

        // Find a ticked public channel joined across slots 1..=3
        let settings_txt = fs::read_to_string(data_dir.join("settings.json")).unwrap();
        let settings: serde_json::Value = serde_json::from_str(&settings_txt).unwrap();
        let ticked: HashSet<i64> = settings["selected_group_ids"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_i64())
            .collect();

        let (c1, _) = pool.get_or_connect_slot(1).await.expect("slot 1");
        let mut target_cid = 0i64;
        let mut target_title = String::new();
        let mut target_uname = String::new();
        let mut pref1 = None;
        let mut d_it = c1.iter_dialogs();
        while let Ok(Some(d)) = d_it.next().await {
            let p = d.peer();
            let cid = p.id().bare_id().unwrap_or(0);
            let uname = p.username().unwrap_or("").to_string();
            if ticked.contains(&cid) && !uname.is_empty() {
                if let Ok(Some(pr)) = p.to_ref().await {
                    target_cid = cid;
                    target_title = p.name().unwrap_or("").to_string();
                    target_uname = uname;
                    pref1 = Some(pr);
                    break;
                }
            }
        }
        let pref1 = pref1.expect("at least one ticked public channel on slot 1");

        // Fetch 24 recent photo messages
        let mut msgs_list = Vec::new();
        let mut it = c1.iter_messages(pref1);
        while let Ok(Some(m)) = it.next().await {
            if matches!(m.media(), Some(Media::Photo(_))) {
                msgs_list.push(m);
                if msgs_list.len() >= 24 {
                    break;
                }
            }
        }
        let msg_ids: Vec<i32> = msgs_list.iter().map(|m| m.id()).collect();
        println!("BENCH_TG_CHANNEL: cid={target_cid} @{target_uname} ({target_title}) sample_n={}", msg_ids.len());

        // Connect slots 2 & 3 if available and resolve PeerRef for the same channel
        let mut multi_clients: Vec<(u8, Client, PeerRef)> = vec![(1, c1.clone(), pref1)];
        for s in [2u8, 3u8] {
            if pool.slot_path(s).exists() {
                if let Ok((cs, _)) = pool.get_or_connect_slot(s).await {
                    if let Ok(Some(p)) = cs.resolve_username(&target_uname).await {
                        if let Ok(Some(pr)) = p.to_ref().await {
                            multi_clients.push((s, cs, pr));
                        }
                    }
                }
            }
        }
        let multi_clients = Arc::new(multi_clients);
        println!("BENCH_TG_SLOTS: connected={}", multi_clients.len());

        for (acct_count, label) in [(1usize, "1_ACCT"), (multi_clients.len().min(3), "MULTI_ACCT")] {
            if acct_count > 1 && multi_clients.len() < 2 {
                continue;
            }
            for mode in [PhotoThumbMode::FullRes, PhotoThumbMode::Large800, PhotoThumbMode::Medium320] {
                let t0 = std::time::Instant::now();
                let queue = Arc::new(tokio::sync::Mutex::new(VecDeque::from(msg_ids.clone())));
                let mut set = tokio::task::JoinSet::new();
                for w_idx in 0..acct_count {
                    let (slot, cl, pr) = multi_clients[w_idx].clone();
                    let q = Arc::clone(&queue);
                    set.spawn(async move {
                        let sem = Arc::new(Semaphore::new(3));
                        let mut bytes_sum = 0usize;
                        let mut ok_n = 0usize;
                        let mut rpcs_sum = 0usize;
                        let mut fw_sum = 0usize;
                        let mut batch_ids = Vec::with_capacity(8);
                        loop {
                            batch_ids.clear();
                            {
                                let mut g = q.lock().await;
                                for _ in 0..8 {
                                    if let Some(id) = g.pop_front() {
                                        batch_ids.push(id);
                                    }
                                }
                            }
                            if batch_ids.is_empty() {
                                break;
                            }
                            let Ok(fetched) = cl.get_messages_by_id(pr, &batch_ids).await else { continue };
                            let mut inner = tokio::task::JoinSet::new();
                            for m in fetched.into_iter().flatten() {
                                if let Some(Media::Photo(ph)) = m.media() {
                                    let Ok(permit) = Arc::clone(&sem).acquire_owned().await else { break };
                                    let cl_c = cl.clone();
                                    let mid = m.id();
                                    inner.spawn(async move {
                                        let _p = permit;
                                        download_photo_with_mode(&cl_c, Some(pr), mid, &ph, mode, None, None, slot).await
                                    });
                                }
                            }
                            while let Some(Ok(out)) = inner.join_next().await {
                                rpcs_sum += out.rpcs;
                                fw_sum += out.flood_waits;
                                if !out.hit_err && !out.bytes.is_empty() {
                                    ok_n += 1;
                                    bytes_sum += out.bytes.len();
                                }
                            }
                        }
                        (ok_n, bytes_sum, rpcs_sum, fw_sum)
                    });
                }
                let mut tot_ok = 0usize;
                let mut tot_bytes = 0usize;
                let mut tot_rpcs = 0usize;
                let mut tot_fw = 0usize;
                while let Some(Ok((ok, b, r, fw))) = set.join_next().await {
                    tot_ok += ok;
                    tot_bytes += b;
                    tot_rpcs += r;
                    tot_fw += fw;
                }
                let sec = t0.elapsed().as_secs_f64();
                let avg_kb = if tot_ok > 0 { tot_bytes as f64 / tot_ok as f64 / 1024.0 } else { 0.0 };
                let rpcs_per_img = if tot_ok > 0 { tot_rpcs as f64 / tot_ok as f64 } else { 0.0 };
                let imgs_per_s = if sec > 0.0 { tot_ok as f64 / sec } else { 0.0 };
                let hrs_400k = if imgs_per_s > 0.0 { 400_000.0 / imgs_per_s / 3600.0 } else { 0.0 };
                let gb_400k = (avg_kb * 400_000.0) / (1024.0 * 1024.0);
                println!(
                    "BENCH_DL [{label}] mode={} accts={acct_count}: ok={tot_ok} sec={sec:.2}s ({imgs_per_s:.2} img/s) avg_kb={avg_kb:.2} rpcs/img={rpcs_per_img:.2} flood_waits={tot_fw} | 400k_proj: {hrs_400k:.2}h, {gb_400k:.2} GB",
                    mode.label()
                );
            }
        }
        pool.drop_all_slot_clients().await;
    }

    #[tokio::test]
    #[ignore]
    async fn bench_telegram_pipelining() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let pool = Arc::new(TelegramPool::new(&data_dir));
        let _ = pool.api_creds().expect("API creds required");

        let settings_txt = fs::read_to_string(data_dir.join("settings.json")).unwrap();
        let settings: serde_json::Value = serde_json::from_str(&settings_txt).unwrap();
        let ticked: HashSet<i64> = settings["selected_group_ids"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_i64())
            .collect();

        let (c1, _) = pool.get_or_connect_slot(1).await.expect("slot 1");
        let mut channels: Vec<(i64, String, String, PeerRef)> = Vec::new();
        let mut d_it = c1.iter_dialogs();
        while let Ok(Some(d)) = d_it.next().await {
            let p = d.peer();
            let cid = p.id().bare_id().unwrap_or(0);
            let uname = p.username().unwrap_or("").to_string();
            if ticked.contains(&cid) && !uname.is_empty() {
                if let Ok(Some(pr)) = p.to_ref().await {
                    channels.push((cid, p.name().unwrap_or("").to_string(), uname, pr));
                    if channels.len() >= 2 {
                        break;
                    }
                }
            }
        }
        assert!(!channels.is_empty(), "need >=1 ticked public channel");

        let per_chan = if channels.len() >= 2 { 64 } else { 128 };
        let mut sample_items: Vec<(usize, i32)> = Vec::new(); // (chan_idx, msg_id)
        for (cidx, (_, title, uname, pr1)) in channels.iter().enumerate() {
            let mut cnt = 0usize;
            let mut it = c1.iter_messages(*pr1);
            while let Ok(Some(m)) = it.next().await {
                if matches!(m.media(), Some(Media::Photo(_))) {
                    sample_items.push((cidx, m.id()));
                    cnt += 1;
                    if cnt >= per_chan {
                        break;
                    }
                }
            }
            println!("BENCH_PIPE_CHAN[{cidx}]: @{uname} ({title}) collected={cnt}");
        }
        let sample_n = sample_items.len();

        // Connect slots 1..=3 and resolve each channel PeerRef per slot
        let mut slot_clients: Vec<(u8, Client, Vec<Option<PeerRef>>)> = Vec::new();
        for s in [1u8, 2u8, 3u8] {
            if !pool.slot_path(s).exists() {
                continue;
            }
            let Ok((cs, _)) = pool.get_or_connect_slot(s).await else { continue };
            let mut prefs = Vec::with_capacity(channels.len());
            for (_, _, uname, pr1) in &channels {
                if s == 1 {
                    prefs.push(Some(*pr1));
                } else {
                    let resolved = if let Ok(Some(p)) = cs.resolve_username(uname).await {
                        p.to_ref().await.ok().flatten()
                    } else {
                        None
                    };
                    prefs.push(resolved);
                }
            }
            if prefs.iter().any(|x| x.is_some()) {
                slot_clients.push((s, cs, prefs));
            }
        }
        let accts_n = slot_clients.len();
        println!("BENCH_PIPE_READY: accts={accts_n} sample_n={sample_n}");

        // Compare getHistory (iter_messages) vs get_messages_by_id overhead once
        {
            let pr1 = channels[0].3;
            let t_hist = std::time::Instant::now();
            let mut got = 0usize;
            let mut it = c1.iter_messages(pr1);
            while let Ok(Some(_)) = it.next().await {
                got += 1;
                if got >= 100 {
                    break;
                }
            }
            let hist_ms = t_hist.elapsed().as_secs_f64() * 1000.0;

            let ids_64: Vec<i32> = sample_items.iter().filter(|(ci, _)| *ci == 0).map(|(_, id)| *id).take(64).collect();
            let t_byid = std::time::Instant::now();
            let _ = c1.get_messages_by_id(pr1, &ids_64).await;
            let byid_ms = t_byid.elapsed().as_secs_f64() * 1000.0;
            println!("BENCH_META_RPC: iter_messages(100)={hist_ms:.1}ms vs get_messages_by_id({})={byid_ms:.1}ms", ids_64.len());
        }

        // Benchmark continuous pipelined concurrency per account: 1, 2, 4, 6, 8 on "x"
        for (conc, batch_sz) in [(1usize, 50usize), (2, 50), (4, 50), (6, 50), (8, 50), (6, 100), (8, 100)] {
            let mut chunks: VecDeque<(usize, Vec<i32>)> = VecDeque::new();
            for cidx in 0..channels.len() {
                let ids: Vec<i32> = sample_items
                    .iter()
                    .filter(|(ci, _)| *ci == cidx)
                    .map(|(_, id)| *id)
                    .collect();
                for ch in ids.chunks(batch_sz) {
                    chunks.push_back((cidx, ch.to_vec()));
                }
            }
            let queue = Arc::new(tokio::sync::Mutex::new(chunks));
            let t0 = std::time::Instant::now();
            let mut workers = tokio::task::JoinSet::new();
            for (slot, cl, prefs) in slot_clients.clone() {
                let q = Arc::clone(&queue);
                workers.spawn(async move {
                    let sem = Arc::new(Semaphore::new(conc));
                    let mut dl_set: tokio::task::JoinSet<DlOutcome> = tokio::task::JoinSet::new();
                    let mut ok_n = 0usize;
                    let mut bytes_sum = 0usize;
                    let mut fw_sum = 0usize;
                    loop {
                        let next_chunk = {
                            let mut g = q.lock().await;
                            if let Some(pos) = g.iter().position(|(ci, _)| prefs.get(*ci).and_then(|p| *p).is_some()) {
                                g.remove(pos)
                            } else {
                                None
                            }
                        };
                        let Some((cidx, ids)) = next_chunk else { break };
                        let Some(pr) = prefs[cidx] else { continue };
                        let Ok(fetched) = cl.get_messages_by_id(pr, &ids).await else { continue };
                        for m in fetched.into_iter().flatten() {
                            if let Some(Media::Photo(ph)) = m.media() {
                                let permit = loop {
                                    if let Ok(p) = Arc::clone(&sem).try_acquire_owned() {
                                        break p;
                                    }
                                    tokio::select! {
                                        res = Arc::clone(&sem).acquire_owned() => break res.unwrap(),
                                        Some(done) = dl_set.join_next(), if !dl_set.is_empty() => {
                                            if let Ok(out) = done {
                                                fw_sum += out.flood_waits;
                                                if !out.hit_err && !out.bytes.is_empty() {
                                                    ok_n += 1;
                                                    bytes_sum += out.bytes.len();
                                                }
                                            }
                                        }
                                    }
                                };
                                let cl_c = cl.clone();
                                let mid = m.id();
                                dl_set.spawn(async move {
                                    let _p = permit;
                                    download_photo_with_mode(&cl_c, Some(pr), mid, &ph, PhotoThumbMode::Large800, None, None, slot).await
                                });
                            }
                        }
                    }
                    while let Some(Ok(out)) = dl_set.join_next().await {
                        fw_sum += out.flood_waits;
                        if !out.hit_err && !out.bytes.is_empty() {
                            ok_n += 1;
                            bytes_sum += out.bytes.len();
                        }
                    }
                    (ok_n, bytes_sum, fw_sum)
                });
            }
            let mut tot_ok = 0usize;
            let mut tot_bytes = 0usize;
            let mut tot_fw = 0usize;
            while let Some(Ok((ok, b, fw))) = workers.join_next().await {
                tot_ok += ok;
                tot_bytes += b;
                tot_fw += fw;
            }
            let sec = t0.elapsed().as_secs_f64();
            let imgs_per_s = if sec > 0.0 { tot_ok as f64 / sec } else { 0.0 };
            let mib_s_tot = if sec > 0.0 { tot_bytes as f64 / (1024.0 * 1024.0) / sec } else { 0.0 };
            let mib_s_per_acct = mib_s_tot / accts_n.max(1) as f64;
            let avg_kb = if tot_ok > 0 { tot_bytes as f64 / tot_ok as f64 / 1024.0 } else { 0.0 };
            let hrs_400k = if imgs_per_s > 0.0 { 400_000.0 / imgs_per_s / 3600.0 } else { 0.0 };
            let gb_400k = (avg_kb * 400_000.0) / (1024.0 * 1024.0);
            println!(
                "BENCH_PIPE conc={conc}/acct batch={batch_sz}: ok={tot_ok} sec={sec:.2}s ({imgs_per_s:.2} img/s) total={mib_s_tot:.2} MiB/s ({mib_s_per_acct:.2} MiB/s/acct) avg_kb={avg_kb:.2} fw={tot_fw} | 400k={hrs_400k:.2}h ({gb_400k:.2} GB)"
            );
        }
        pool.drop_all_slot_clients().await;
    }

    #[tokio::test]
    #[ignore]
    async fn bench_media_pool_vs_regular_n300() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let pool = Arc::new(TelegramPool::new(&data_dir));
        let (api_id, _) = pool.api_creds().expect("API creds required");

        let settings_txt = fs::read_to_string(data_dir.join("settings.json")).unwrap();
        let settings: serde_json::Value = serde_json::from_str(&settings_txt).unwrap();
        let ticked: HashSet<i64> = settings["selected_group_ids"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_i64())
            .collect();

        let (c1, s1) = pool.get_or_connect_slot(1).await.expect("slot 1");
        let mut channels: Vec<(i64, String, String, PeerRef)> = Vec::new();
        let mut d_it = c1.iter_dialogs();
        while let Ok(Some(d)) = d_it.next().await {
            let p = d.peer();
            let cid = p.id().bare_id().unwrap_or(0);
            let uname = p.username().unwrap_or("").to_string();
            if ticked.contains(&cid) && !uname.is_empty() {
                if let Ok(Some(pr)) = p.to_ref().await {
                    channels.push((cid, p.name().unwrap_or("").to_string(), uname, pr));
                    if channels.len() >= 2 {
                        break;
                    }
                }
            }
        }
        assert!(!channels.is_empty());
        let per_chan = if channels.len() >= 2 { 150 } else { 300 };
        let mut sample_items: Vec<(usize, i32)> = Vec::new();
        for (cidx, (_, title, uname, pr1)) in channels.iter().enumerate() {
            let mut cnt = 0usize;
            let mut dc_counts: HashMap<i32, usize> = HashMap::new();
            let mut it = c1.iter_messages(*pr1);
            while let Ok(Some(m)) = it.next().await {
                if let Some(Media::Photo(ph)) = m.media() {
                    *dc_counts.entry(ph.dc_id().unwrap_or(0)).or_insert(0) += 1;
                    sample_items.push((cidx, m.id()));
                    cnt += 1;
                    if cnt >= per_chan {
                        break;
                    }
                }
            }
            println!("BENCH300_CHAN[{cidx}]: @{uname} ({title}) n={cnt} dc_dist={dc_counts:?}");
        }
        let n_total = sample_items.len();

        let mut slots: Vec<(u8, Client, Arc<FileSession>, Vec<Option<PeerRef>>)> = vec![];
        for s in [1u8, 2u8, 3u8] {
            if !pool.slot_path(s).exists() {
                continue;
            }
            let (cs, sess) = if s == 1 {
                (c1.clone(), Arc::clone(&s1))
            } else {
                let Ok(res) = pool.get_or_connect_slot(s).await else { continue };
                res
            };
            let mut prefs = Vec::with_capacity(channels.len());
            for (_, _, uname, pr1) in &channels {
                if s == 1 {
                    prefs.push(Some(*pr1));
                } else {
                    let resolved = if let Ok(Some(p)) = cs.resolve_username(uname).await {
                        p.to_ref().await.ok().flatten()
                    } else {
                        None
                    };
                    prefs.push(resolved);
                }
            }
            if prefs.iter().any(|x| x.is_some()) {
                slots.push((s, cs, sess, prefs));
            }
        }
        println!("BENCH300_READY: slots={} sample_n={n_total}", slots.len());

        // Diagnostic helper closure
        let run_pass = |use_mp: bool, acct_n: usize, lanes: usize, tag: &str| {
            let slots_c = slots[..acct_n.min(slots.len())].to_vec();
            let chans_n = channels.len();
            let sample_c = sample_items.clone();
            let tag_s = tag.to_string();
            async move {
                let mut chunks: VecDeque<(usize, Vec<i32>)> = VecDeque::new();
                for cidx in 0..chans_n {
                    let ids: Vec<i32> = sample_c.iter().filter(|(ci, _)| *ci == cidx).map(|(_, id)| *id).collect();
                    for ch in ids.chunks(100) {
                        chunks.push_back((cidx, ch.to_vec()));
                    }
                }
                let queue = Arc::new(tokio::sync::Mutex::new(chunks));

                let mut active_workers = Vec::with_capacity(slots_c.len());
                for (slot, cl, sess, prefs) in slots_c {
                    let mp = if use_mp {
                        let m = MediaLanePool::connect_for_client(api_id, cl.clone(), Arc::clone(&sess), lanes)
                            .await
                            .ok()
                            .map(Arc::new);
                        if let Some(ref p) = m {
                            if slot == 1 && lanes == 2 {
                                println!("  [{tag_s}] slot={slot} media_only_dcs={}", p.media_only_dc_count());
                            }
                        }
                        m
                    } else {
                        None
                    };
                    active_workers.push((slot, cl, mp, prefs));
                }

                let t0 = std::time::Instant::now();
                let mut workers = tokio::task::JoinSet::new();
                for (slot, cl, mp, prefs) in active_workers {
                    let q = Arc::clone(&queue);
                    workers.spawn(async move {
                        let sem = Arc::new(Semaphore::new(lanes));
                        let mut dl_set: tokio::task::JoinSet<(DlOutcome, f64)> = tokio::task::JoinSet::new();
                        let mut lat_ms: Vec<f64> = Vec::new();
                        let mut ok_n = 0usize;
                        let mut bytes_sum = 0usize;
                        let mut fw_sum = 0usize;
                        let mut rc_sum = 0usize;
                        let mut ref_sum = 0usize;
                        loop {
                            let next_chunk = {
                                let mut g = q.lock().await;
                                if let Some(pos) = g.iter().position(|(ci, _)| prefs.get(*ci).and_then(|p| *p).is_some()) {
                                    g.remove(pos)
                                } else {
                                    None
                                }
                            };
                            let Some((cidx, ids)) = next_chunk else { break };
                            let Some(pr) = prefs[cidx] else { continue };
                            let Ok(fetched) = cl.get_messages_by_id(pr, &ids).await else { continue };
                            for m in fetched.into_iter().flatten() {
                                if let Some(Media::Photo(ph)) = m.media() {
                                    let permit = loop {
                                        if let Ok(p) = Arc::clone(&sem).try_acquire_owned() {
                                            break p;
                                        }
                                        tokio::select! {
                                            res = Arc::clone(&sem).acquire_owned() => break res.unwrap(),
                                            Some(done) = dl_set.join_next(), if !dl_set.is_empty() => {
                                                if let Ok((out, ms)) = done {
                                                    lat_ms.push(ms);
                                                    fw_sum += out.flood_waits;
                                                    rc_sum += out.reconnects;
                                                    ref_sum += out.file_ref_refreshes;
                                                    if !out.hit_err && !out.bytes.is_empty() {
                                                        ok_n += 1;
                                                        bytes_sum += out.bytes.len();
                                                    }
                                                }
                                            }
                                        }
                                    };
                                    let cl_c = cl.clone();
                                    let mp_c = mp.clone();
                                    let mid = m.id();
                                    dl_set.spawn(async move {
                                        let _p = permit;
                                        let t1 = std::time::Instant::now();
                                        let out = download_photo_via_media_or_regular(
                                            &cl_c,
                                            mp_c.as_deref(),
                                            Some(pr),
                                            mid,
                                            &ph,
                                            PhotoThumbMode::Large800,
                                            None,
                                            None,
                                            slot,
                                        )
                                        .await;
                                        (out, t1.elapsed().as_secs_f64() * 1000.0)
                                    });
                                }
                            }
                        }
                        while let Some(Ok((out, ms))) = dl_set.join_next().await {
                            lat_ms.push(ms);
                            fw_sum += out.flood_waits;
                            rc_sum += out.reconnects;
                            ref_sum += out.file_ref_refreshes;
                            if !out.hit_err && !out.bytes.is_empty() {
                                ok_n += 1;
                                bytes_sum += out.bytes.len();
                            }
                        }
                        (ok_n, bytes_sum, fw_sum, rc_sum, ref_sum, lat_ms)
                    });
                }

                let mut tot_ok = 0usize;
                let mut tot_bytes = 0usize;
                let mut tot_fw = 0usize;
                let mut tot_rc = 0usize;
                let mut tot_ref = 0usize;
                let mut all_lats: Vec<f64> = Vec::with_capacity(n_total);
                while let Some(Ok((ok, b, fw, rc, rf, lats))) = workers.join_next().await {
                    tot_ok += ok;
                    tot_bytes += b;
                    tot_fw += fw;
                    tot_rc += rc;
                    tot_ref += rf;
                    all_lats.extend(lats);
                }
                let sec = t0.elapsed().as_secs_f64();
                all_lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let pct = |p: f64| -> f64 {
                    if all_lats.is_empty() { return 0.0; }
                    let idx = ((all_lats.len() - 1) as f64 * p).round() as usize;
                    all_lats[idx]
                };
                let imgs_s = if sec > 0.0 { tot_ok as f64 / sec } else { 0.0 };
                let mib_s = if sec > 0.0 { tot_bytes as f64 / (1024.0 * 1024.0) / sec } else { 0.0 };
                let mib_acct = mib_s / acct_n.max(1) as f64;
                let avg_kb = if tot_ok > 0 { tot_bytes as f64 / tot_ok as f64 / 1024.0 } else { 0.0 };
                let hrs_400k = if imgs_s > 0.0 { 400_000.0 / imgs_s / 3600.0 } else { 0.0 };
                println!(
                    "BENCH300 [{tag_s}] accts={acct_n} conc={lanes}: ok={tot_ok} sec={sec:.2}s ({imgs_s:.2} img/s) total={mib_s:.2} MiB/s ({mib_acct:.2} MiB/s/acct) avg_kb={avg_kb:.2} p50={:.0}ms p95={:.0}ms max={:.0}ms fw={tot_fw} rc={tot_rc} ref={tot_ref} | 400k={hrs_400k:.2}h",
                    pct(0.50), pct(0.95), pct(1.00)
                );
            }
        };

        // 1. Diagnose conc=2,4,8 on 3 accounts (Regular DC)
        if slots.len() >= 3 {
            run_pass(false, 3, 2, "REG_DIAG").await;
            run_pass(false, 3, 4, "REG_DIAG").await;
            run_pass(false, 3, 8, "REG_BASELINE").await;
        }
        // 2. Compare 1-account Regular(8) vs MediaLanePool(2,4,6,8)
        run_pass(false, 1, 8, "REG_1ACCT").await;
        for lanes in [2usize, 4, 6, 8] {
            run_pass(true, 1, lanes, "MEDIA_1ACCT").await;
        }
        // 3. Compare 3-account MediaLanePool(2,4,6,8)
        if slots.len() >= 3 {
            for lanes in [2usize, 4, 6, 8] {
                run_pass(true, 3, lanes, "MEDIA_3ACCT").await;
            }
        }
        pool.drop_all_slot_clients().await;
    }

    #[tokio::test]
    #[ignore]
    async fn diag_media_lane() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let pool = Arc::new(TelegramPool::new(&data_dir));
        let (api_id, _) = pool.api_creds().expect("API creds");
        let (c1, s1) = pool.get_or_connect_slot(1).await.expect("slot 1");
        let tl::enums::Config::Config(cfg) = c1.invoke(&tl::functions::help::GetConfig {}).await.unwrap();
        for tl::enums::DcOption::Option(o) in &cfg.dc_options {
            if !o.ipv6 && !o.cdn {
                println!(
                    "DCOPT id={} ip={}:{} media_only={} tcpo={} static={}",
                    o.id, o.ip_address, o.port, o.media_only, o.tcpo_only, o.r#static
                );
            }
        }
        let mp = MediaLanePool::connect_for_client(api_id, c1.clone(), Arc::clone(&s1), 2).await.unwrap();
        println!("media_only_dcs={}", mp.media_only_dc_count());

        let settings: serde_json::Value = serde_json::from_str(&fs::read_to_string(data_dir.join("settings.json")).unwrap()).unwrap();
        let ticked: HashSet<i64> = settings["selected_group_ids"].as_array().unwrap().iter().filter_map(|v| v.as_i64()).collect();
        let mut d_it = c1.iter_dialogs();
        while let Ok(Some(d)) = d_it.next().await {
            let p = d.peer();
            let cid = p.id().bare_id().unwrap_or(0);
            if ticked.contains(&cid) {
                if let Ok(Some(pr)) = p.to_ref().await {
                    let mut m_it = c1.iter_messages(pr);
                    while let Ok(Some(m)) = m_it.next().await {
                        if let Some(Media::Photo(ph)) = m.media() {
                            let t = std::time::Instant::now();
                            let out = download_photo_via_media_or_regular(&c1, Some(&mp), Some(pr), m.id(), &ph, PhotoThumbMode::Large800, None, None, 1).await;
                            println!("TEST_DL mid={} dc={:?} ms={:.1} bytes={} err={} rpcs={} rc={}", m.id(), ph.dc_id(), t.elapsed().as_secs_f64()*1000.0, out.bytes.len(), out.hit_err, out.rpcs, out.reconnects);
                            break;
                        }
                    }
                    break;
                }
            }
        }
        pool.drop_all_slot_clients().await;
    }

    #[tokio::test]
    #[ignore]
    async fn bench_media_pool_prewarmed_n1000() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        let data_dir = root.join("data");
        let pool = Arc::new(TelegramPool::new(&data_dir));
        let (api_id, _) = pool.api_creds().expect("API creds required");

        let settings_txt = fs::read_to_string(data_dir.join("settings.json")).unwrap();
        let settings: serde_json::Value = serde_json::from_str(&settings_txt).unwrap();
        let ticked: HashSet<i64> = settings["selected_group_ids"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_i64())
            .collect();

        let (c1, s1) = pool.get_or_connect_slot(1).await.expect("slot 1");
        let mut channels: Vec<(i64, String, String, PeerRef)> = Vec::new();
        let mut d_it = c1.iter_dialogs();
        while let Ok(Some(d)) = d_it.next().await {
            let p = d.peer();
            let cid = p.id().bare_id().unwrap_or(0);
            let uname = p.username().unwrap_or("").to_string();
            if ticked.contains(&cid) && !uname.is_empty() {
                if let Ok(Some(pr)) = p.to_ref().await {
                    channels.push((cid, p.name().unwrap_or("").to_string(), uname, pr));
                    if channels.len() >= 2 {
                        break;
                    }
                }
            }
        }
        assert!(!channels.is_empty());
        let per_chan = if channels.len() >= 2 { 500 } else { 1000 };
        let mut sample_items: Vec<(usize, i32)> = Vec::new();
        for (cidx, (_, title, uname, pr1)) in channels.iter().enumerate() {
            let mut cnt = 0usize;
            let mut dc_counts: HashMap<i32, usize> = HashMap::new();
            let mut it = c1.iter_messages(*pr1);
            while let Ok(Some(m)) = it.next().await {
                if let Some(Media::Photo(ph)) = m.media() {
                    *dc_counts.entry(ph.dc_id().unwrap_or(0)).or_insert(0) += 1;
                    sample_items.push((cidx, m.id()));
                    cnt += 1;
                    if cnt >= per_chan {
                        break;
                    }
                }
            }
            println!("BENCH1000_CHAN[{cidx}]: @{uname} ({title}) n={cnt} dc_dist={dc_counts:?}");
        }
        let n_total = sample_items.len();

        let mut slots: Vec<(u8, Client, Arc<FileSession>, Vec<Option<PeerRef>>)> = vec![];
        for s in [1u8, 2u8, 3u8] {
            if !pool.slot_path(s).exists() {
                continue;
            }
            let (cs, sess) = if s == 1 {
                (c1.clone(), Arc::clone(&s1))
            } else {
                let Ok(res) = pool.get_or_connect_slot(s).await else { continue };
                res
            };
            let mut prefs = Vec::with_capacity(channels.len());
            for (_, _, uname, pr1) in &channels {
                if s == 1 {
                    prefs.push(Some(*pr1));
                } else {
                    let resolved = if let Ok(Some(p)) = cs.resolve_username(uname).await {
                        p.to_ref().await.ok().flatten()
                    } else {
                        None
                    };
                    prefs.push(resolved);
                }
            }
            if prefs.iter().any(|x| x.is_some()) {
                slots.push((s, cs, sess, prefs));
            }
        }
        println!("BENCH1000_READY: slots={} sample_n={n_total}", slots.len());

        let lanes = 6usize;
        let mut active_workers = Vec::with_capacity(slots.len());
        for (slot, cl, sess, prefs) in slots {
            let mp = MediaLanePool::connect_for_client(api_id, cl.clone(), Arc::clone(&sess), lanes)
                .await
                .map(Arc::new)
                .expect("MediaLanePool connect");
            // Pre-warm lanes & foreign DC authorizations across up to 6 concurrent items per account
            if let Some((cidx, pr)) = prefs.iter().enumerate().find_map(|(i, p)| p.map(|r| (i, r))) {
                let warm_ids: Vec<i32> = sample_items
                    .iter()
                    .filter(|(ci, _)| *ci == cidx)
                    .take(12)
                    .map(|(_, id)| *id)
                    .collect();
                if let Ok(fetched) = cl.get_messages_by_id(pr, &warm_ids).await {
                    let mut warm_set = tokio::task::JoinSet::new();
                    for m in fetched.into_iter().flatten() {
                        if let Some(Media::Photo(ph)) = m.media() {
                            let cl_c = cl.clone();
                            let mp_c = Arc::clone(&mp);
                            let mid = m.id();
                            warm_set.spawn(async move {
                                let _ = download_photo_via_media_or_regular(
                                    &cl_c,
                                    Some(mp_c.as_ref()),
                                    Some(pr),
                                    mid,
                                    &ph,
                                    PhotoThumbMode::Large800,
                                    None,
                                    None,
                                    slot,
                                )
                                .await;
                            });
                        }
                    }
                    while warm_set.join_next().await.is_some() {}
                }
            }
            active_workers.push((slot, cl, mp, prefs));
        }

        let mut chunks: VecDeque<(usize, Vec<i32>)> = VecDeque::new();
        for cidx in 0..channels.len() {
            let ids: Vec<i32> = sample_items.iter().filter(|(ci, _)| *ci == cidx).map(|(_, id)| *id).collect();
            for ch in ids.chunks(100) {
                chunks.push_back((cidx, ch.to_vec()));
            }
        }
        let queue = Arc::new(tokio::sync::Mutex::new(chunks));

        let t0 = std::time::Instant::now();
        let mut workers = tokio::task::JoinSet::new();
        for (slot, cl, mp, prefs) in active_workers {
            let q = Arc::clone(&queue);
            workers.spawn(async move {
                let sem = Arc::new(Semaphore::new(lanes));
                let mut dl_set: tokio::task::JoinSet<(DlOutcome, f64)> = tokio::task::JoinSet::new();
                let mut lat_ms: Vec<f64> = Vec::new();
                let mut ok_n = 0usize;
                let mut bytes_sum = 0usize;
                let mut fw_sum = 0usize;
                let mut rc_sum = 0usize;
                let mut ref_sum = 0usize;
                loop {
                    let next_chunk = {
                        let mut g = q.lock().await;
                        if let Some(pos) = g.iter().position(|(ci, _)| prefs.get(*ci).and_then(|p| *p).is_some()) {
                            g.remove(pos)
                        } else {
                            None
                        }
                    };
                    let Some((cidx, ids)) = next_chunk else { break };
                    let Some(pr) = prefs[cidx] else { continue };
                    let Ok(fetched) = cl.get_messages_by_id(pr, &ids).await else { continue };
                    for m in fetched.into_iter().flatten() {
                        if let Some(Media::Photo(ph)) = m.media() {
                            let permit = loop {
                                if let Ok(p) = Arc::clone(&sem).try_acquire_owned() {
                                    break p;
                                }
                                tokio::select! {
                                    res = Arc::clone(&sem).acquire_owned() => break res.unwrap(),
                                    Some(done) = dl_set.join_next(), if !dl_set.is_empty() => {
                                        if let Ok((out, ms)) = done {
                                            lat_ms.push(ms);
                                            fw_sum += out.flood_waits;
                                            rc_sum += out.reconnects;
                                            ref_sum += out.file_ref_refreshes;
                                            if !out.hit_err && !out.bytes.is_empty() {
                                                ok_n += 1;
                                                bytes_sum += out.bytes.len();
                                            }
                                        }
                                    }
                                }
                            };
                            let cl_c = cl.clone();
                            let mp_c = Arc::clone(&mp);
                            let mid = m.id();
                            dl_set.spawn(async move {
                                let _p = permit;
                                let t1 = std::time::Instant::now();
                                let out = download_photo_via_media_or_regular(
                                    &cl_c,
                                    Some(mp_c.as_ref()),
                                    Some(pr),
                                    mid,
                                    &ph,
                                    PhotoThumbMode::Large800,
                                    None,
                                    None,
                                    slot,
                                )
                                .await;
                                (out, t1.elapsed().as_secs_f64() * 1000.0)
                            });
                        }
                    }
                }
                while let Some(Ok((out, ms))) = dl_set.join_next().await {
                    lat_ms.push(ms);
                    fw_sum += out.flood_waits;
                    rc_sum += out.reconnects;
                    ref_sum += out.file_ref_refreshes;
                    if !out.hit_err && !out.bytes.is_empty() {
                        ok_n += 1;
                        bytes_sum += out.bytes.len();
                    }
                }
                (ok_n, bytes_sum, fw_sum, rc_sum, ref_sum, lat_ms)
            });
        }

        let mut tot_ok = 0usize;
        let mut tot_bytes = 0usize;
        let mut tot_fw = 0usize;
        let mut tot_rc = 0usize;
        let mut tot_ref = 0usize;
        let mut all_lats: Vec<f64> = Vec::with_capacity(n_total);
        while let Some(Ok((ok, b, fw, rc, rf, lats))) = workers.join_next().await {
            tot_ok += ok;
            tot_bytes += b;
            tot_fw += fw;
            tot_rc += rc;
            tot_ref += rf;
            all_lats.extend(lats);
        }
        let sec = t0.elapsed().as_secs_f64();
        all_lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pct = |p: f64| -> f64 {
            if all_lats.is_empty() { return 0.0; }
            let idx = ((all_lats.len() - 1) as f64 * p).round() as usize;
            all_lats[idx]
        };
        let imgs_s = if sec > 0.0 { tot_ok as f64 / sec } else { 0.0 };
        let mib_s = if sec > 0.0 { tot_bytes as f64 / (1024.0 * 1024.0) / sec } else { 0.0 };
        let avg_kb = if tot_ok > 0 { tot_bytes as f64 / tot_ok as f64 / 1024.0 } else { 0.0 };
        let hrs_400k = if imgs_s > 0.0 { 400_000.0 / imgs_s / 3600.0 } else { 0.0 };
        println!(
            "BENCH1000 [MEDIA_WARM] accts=3 conc=6: ok={tot_ok} sec={sec:.2}s ({imgs_s:.2} img/s) total={mib_s:.2} MiB/s avg_kb={avg_kb:.2} p50={:.0}ms p95={:.0}ms max={:.0}ms fw={tot_fw} rc={tot_rc} ref={tot_ref} | 400k={hrs_400k:.2}h",
            pct(0.50), pct(0.95), pct(1.00)
        );
        pool.drop_all_slot_clients().await;
    }
}
