use anyhow::Result;
use grammers_client::sender::{
    connect, connect_with_auth, ConnectionParams, InvocationError, ServerAddr,
};
use grammers_client::{tl, Client};
use crate::telegram::FileSession;
use grammers_session::Session;
use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;

/// Strict 512 KiB chunk cap so serialized `upload.file` stays under
/// `grammers-mtproto 0.12.0` `Message::MAX_BODY_SIZE` (`1_044_368` bytes).
pub const MAX_MEDIA_CHUNK_SIZE: i32 = 524_288;

#[derive(Debug, Clone, Copy)]
pub struct DcEndpointChoice {
    pub media_addr: Option<SocketAddr>,
    pub regular_addr: Option<SocketAddr>,
}

#[cfg(test)]
impl DcEndpointChoice {
    pub fn preferred(&self) -> Option<(SocketAddr, bool)> {
        if let Some(a) = self.media_addr {
            Some((a, true))
        } else {
            self.regular_addr.map(|a| (a, false))
        }
    }
}

/// Extract per-DC IPv4 endpoints from a single account's `help.getConfig`,
/// preferring `media_only == true` and falling back to regular static endpoints.
pub fn extract_media_dc_endpoints(dc_options: &[tl::enums::DcOption]) -> HashMap<i32, DcEndpointChoice> {
    let mut out: HashMap<i32, DcEndpointChoice> = HashMap::new();
    for tl::enums::DcOption::Option(opt) in dc_options {
        if opt.tcpo_only || opt.cdn || opt.ipv6 {
            continue;
        }
        let Ok(ip) = opt.ip_address.parse::<IpAddr>() else {
            continue;
        };
        let Ok(port) = u16::try_from(opt.port) else {
            continue;
        };
        let addr = SocketAddr::new(ip, port);
        let entry = out.entry(opt.id).or_insert(DcEndpointChoice {
            media_addr: None,
            regular_addr: None,
        });
        if opt.media_only {
            if entry.media_addr.is_none() {
                entry.media_addr = Some(addr);
            }
        } else if opt.r#static && entry.regular_addr.is_none() {
            entry.regular_addr = Some(addr);
        }
    }
    out
}

pub fn load_use_media_only_pool(data_dir: &std::path::Path) -> bool {
    let p = data_dir.join("settings.json");
    std::fs::read_to_string(p)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("use_media_only_pool").and_then(|x| x.as_bool()))
        .unwrap_or(true)
}

enum LaneCmd {
    GetFile {
        req: tl::functions::upload::GetFile,
        reply: oneshot::Sender<std::result::Result<tl::enums::upload::File, InvocationError>>,
    },
    ImportAuth {
        req: tl::functions::auth::ImportAuthorization,
        reply: oneshot::Sender<std::result::Result<tl::enums::auth::Authorization, InvocationError>>,
    },
}

struct LaneHandle {
    tx: mpsc::Sender<LaneCmd>,
    abort_handle: JoinHandle<()>,
}

impl LaneHandle {
    fn terminate(self) {
        self.abort_handle.abort();
    }
}

struct DcLanes {
    sem: Arc<Semaphore>,
    idle: Arc<Mutex<VecDeque<LaneHandle>>>,
}

/// RAII lease ensuring a canceled download never returns a half-read stream or leaks a permit.
pub struct LaneLease {
    handle: Option<LaneHandle>,
    idle: Arc<Mutex<VecDeque<LaneHandle>>>,
    _permit: OwnedSemaphorePermit,
}

impl LaneLease {
    fn complete(mut self, healthy: bool) {
        if let Some(h) = self.handle.take() {
            if healthy && !h.tx.is_closed() {
                if let Ok(mut q) = self.idle.lock() {
                    q.push_back(h);
                    return;
                }
            }
            h.terminate();
        }
    }
}

impl Drop for LaneLease {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            h.terminate();
        }
    }
}

pub struct MediaDlOutcome {
    pub bytes: Vec<u8>,
    pub rpcs: usize,
    pub flood_waits: usize,
    pub reconnects: usize,
    pub file_ref_expired: bool,
    pub hit_err: bool,
}

pub struct MediaLanePool {
    api_id: i32,
    control_client: Client,
    session: Arc<FileSession>,
    home_dc: i32,
    endpoints: HashMap<i32, DcEndpointChoice>,
    lanes_per_dc: usize,
    dc_lanes: tokio::sync::Mutex<HashMap<i32, Arc<DcLanes>>>,
    dc_auth_keys: tokio::sync::Mutex<HashMap<i32, [u8; 256]>>,
    exported_dcs: tokio::sync::Mutex<HashMap<i32, bool>>,
    dead_media_dcs: Mutex<std::collections::HashSet<i32>>,
    pub reconnect_count: AtomicU64,
    pub flood_wait_count: AtomicU64,
}

impl MediaLanePool {
    pub async fn connect_for_client(
        api_id: i32,
        control_client: Client,
        session: Arc<FileSession>,
        lanes_per_dc: usize,
    ) -> Result<Self> {
        let tl::enums::Config::Config(cfg) =
            control_client.invoke(&tl::functions::help::GetConfig {}).await?;
        let endpoints = extract_media_dc_endpoints(&cfg.dc_options);
        let home_dc = session.home_dc_id()?;
        Ok(Self {
            api_id,
            control_client,
            session,
            home_dc,
            endpoints,
            lanes_per_dc: lanes_per_dc.clamp(1, 16),
            dc_lanes: tokio::sync::Mutex::new(HashMap::new()),
            dc_auth_keys: tokio::sync::Mutex::new(HashMap::new()),
            exported_dcs: tokio::sync::Mutex::new(HashMap::new()),
            dead_media_dcs: Mutex::new(std::collections::HashSet::new()),
            reconnect_count: AtomicU64::new(0),
            flood_wait_count: AtomicU64::new(0),
        })
    }

    #[allow(dead_code)]
    pub fn media_only_dc_count(&self) -> usize {
        self.endpoints.values().filter(|e| e.media_addr.is_some()).count()
    }

    fn endpoint_for_dc(&self, dc_id: i32) -> Option<(SocketAddr, bool)> {
        let skip_media = self
            .dead_media_dcs
            .lock()
            .map(|s| s.contains(&dc_id))
            .unwrap_or(false);
        if let Some(choice) = self.endpoints.get(&dc_id) {
            if !skip_media {
                if let Some(a) = choice.media_addr {
                    return Some((a, true));
                }
            }
            if let Some(a) = choice.regular_addr {
                return Some((a, false));
            }
        }
        self.session
            .dc_option(dc_id)
            .ok()
            .flatten()
            .map(|o| (SocketAddr::V4(o.ipv4), false))
    }

    async fn get_dc_auth_key(&self, dc_id: i32) -> Option<[u8; 256]> {
        if let Some(k) = self.dc_auth_keys.lock().await.get(&dc_id).copied() {
            return Some(k);
        }
        if let Ok(Some(opt)) = self.session.dc_option(dc_id) {
            if let Some(k) = opt.auth_key {
                self.dc_auth_keys.lock().await.insert(dc_id, k);
                return Some(k);
            }
        }
        None
    }

    async fn cache_dc_auth_key(&self, dc_id: i32, key: [u8; 256]) {
        self.dc_auth_keys.lock().await.insert(dc_id, key);
        if let Ok(Some(mut opt)) = self.session.dc_option(dc_id) {
            if opt.auth_key.is_none() {
                opt.auth_key = Some(key);
                let _ = self.session.set_dc_option(&opt).await;
            }
        }
    }

    async fn spawn_lane(&self, dc_id: i32) -> std::result::Result<LaneHandle, InvocationError> {
        let Some((addr, _is_media)) = self.endpoint_for_dc(dc_id) else {
            return Err(InvocationError::Dropped("missing DC endpoint"));
        };
        let params = ConnectionParams::default();
        let make_transport = &params.transport; // grammers 0.12 uses transport::Full here
        let init_req = tl::functions::InvokeWithLayer {
            layer: tl::LAYER,
            query: tl::functions::InitConnection {
                api_id: self.api_id,
                device_model: params.device_model.clone(),
                system_version: params.system_version.clone(),
                app_version: params.app_version.clone(),
                system_lang_code: params.system_lang_code.clone(),
                lang_pack: String::new(),
                lang_code: params.lang_code.clone(),
                proxy: None,
                params: None,
                query: tl::functions::help::GetConfig {},
            },
        };

        let existing_key = self.get_dc_auth_key(dc_id).await;
        let server_addr = ServerAddr::Tcp { address: addr };
        let timeout_dur = std::time::Duration::from_secs(8);
        let mut sender = if let Some(k) = existing_key {
            tokio::time::timeout(
                timeout_dur,
                connect_with_auth(make_transport(), server_addr.clone(), k),
            )
            .await
            .map_err(|_| InvocationError::Dropped("connect_with_auth timeout"))?
            .map_err(InvocationError::Io)?
        } else {
            let s = tokio::time::timeout(timeout_dur, connect(make_transport(), server_addr.clone()))
                .await
                .map_err(|_| InvocationError::Dropped("connect timeout"))??;
            self.cache_dc_auth_key(dc_id, s.auth_key()).await;
            s
        };

        let init_res = tokio::time::timeout(timeout_dur, sender.invoke(&init_req))
            .await
            .map_err(|_| InvocationError::Dropped("init_req timeout"))?;
        if let Err(err) = init_res {
            if format!("{err:?}").contains("BadStatus") {
                sender = tokio::time::timeout(timeout_dur, connect(make_transport(), server_addr))
                    .await
                    .map_err(|_| InvocationError::Dropped("reconnect timeout"))??;
                self.cache_dc_auth_key(dc_id, sender.auth_key()).await;
                tokio::time::timeout(timeout_dur, sender.invoke(&init_req))
                    .await
                    .map_err(|_| InvocationError::Dropped("reinit timeout"))??;
            } else {
                return Err(err);
            }
        }

        let (tx, mut rx) = mpsc::channel::<LaneCmd>(1);
        let abort_handle = tokio::spawn(async move {
            while let Some(cmd) = rx.recv().await {
                match cmd {
                    LaneCmd::GetFile { req, reply } => {
                        let res = sender.invoke(&req).await;
                        let broken = matches!(
                            &res,
                            Err(InvocationError::Io(_))
                                | Err(InvocationError::Transport(_))
                                | Err(InvocationError::Deserialize(_))
                        );
                        let _ = reply.send(res);
                        if broken {
                            break;
                        }
                    }
                    LaneCmd::ImportAuth { req, reply } => {
                        let res = sender.invoke(&req).await;
                        let broken = matches!(
                            &res,
                            Err(InvocationError::Io(_))
                                | Err(InvocationError::Transport(_))
                                | Err(InvocationError::Deserialize(_))
                        );
                        let _ = reply.send(res);
                        if broken {
                            break;
                        }
                    }
                }
            }
        });

        Ok(LaneHandle { tx, abort_handle })
    }

    async fn acquire_lane(&self, dc_id: i32) -> std::result::Result<LaneLease, InvocationError> {
        let group = {
            let mut map = self.dc_lanes.lock().await;
            Arc::clone(map.entry(dc_id).or_insert_with(|| {
                Arc::new(DcLanes {
                    sem: Arc::new(Semaphore::new(self.lanes_per_dc)),
                    idle: Arc::new(Mutex::new(VecDeque::new())),
                })
            }))
        };
        let permit = Arc::clone(&group.sem)
            .acquire_owned()
            .await
            .map_err(|_| InvocationError::Dropped("lane semaphore closed"))?;
        let existing = group
            .idle
            .lock()
            .ok()
            .and_then(|mut q| {
                while let Some(h) = q.pop_front() {
                    if !h.tx.is_closed() {
                        return Some(h);
                    }
                }
                None
            });
        let handle = match existing {
            Some(h) => h,
            None => match self.spawn_lane(dc_id).await {
                Ok(h) => h,
                Err(err) => {
                    let newly_marked = self
                        .dead_media_dcs
                        .lock()
                        .map(|mut dead| dead.insert(dc_id))
                        .unwrap_or(false);
                    if newly_marked {
                        if let Ok(h) = self.spawn_lane(dc_id).await {
                            return Ok(LaneLease {
                                handle: Some(h),
                                idle: Arc::clone(&group.idle),
                                _permit: permit,
                            });
                        }
                    }
                    return Err(err);
                }
            },
        };
        Ok(LaneLease {
            handle: Some(handle),
            idle: Arc::clone(&group.idle),
            _permit: permit,
        })
    }

    async fn authorize_foreign_dc_on_lane(
        &self,
        dc_id: i32,
        lease: &LaneLease,
    ) -> std::result::Result<(), InvocationError> {
        if dc_id == self.home_dc {
            return Ok(());
        }
        let mut exp_map = self.exported_dcs.lock().await;
        if exp_map.get(&dc_id).copied().unwrap_or(false) {
            return Ok(());
        }
        let tl::enums::auth::ExportedAuthorization::Authorization(exp) = self
            .control_client
            .invoke(&tl::functions::auth::ExportAuthorization { dc_id })
            .await?;
        let Some(h) = lease.handle.as_ref() else {
            return Err(InvocationError::Dropped("missing lane handle"));
        };
        let (tx, rx) = oneshot::channel();
        h.tx.send(LaneCmd::ImportAuth {
            req: tl::functions::auth::ImportAuthorization {
                id: exp.id,
                bytes: exp.bytes,
            },
            reply: tx,
        })
        .await
        .map_err(|_| InvocationError::Dropped("lane closed during importAuthorization"))?;
        rx.await
            .map_err(|_| InvocationError::Dropped("lane dropped during importAuthorization"))??;
        exp_map.insert(dc_id, true);
        Ok(())
    }

    pub async fn download_location(
        &self,
        initial_dc: i32,
        location: tl::enums::InputFileLocation,
        known_size: Option<usize>,
    ) -> MediaDlOutcome {
        let mut dc = initial_dc;
        let mut buf = Vec::new();
        let mut offset: i64 = 0;
        let mut rpcs = 0usize;
        let mut flood_waits = 0usize;
        let mut reconnects = 0usize;
        let mut retries_left = 3usize;

        loop {
            let Ok(lease) = self.acquire_lane(dc).await else {
                reconnects += 1;
                self.reconnect_count.fetch_add(1, Ordering::Relaxed);
                if retries_left == 0 {
                    return MediaDlOutcome {
                        bytes: Vec::new(),
                        rpcs,
                        flood_waits,
                        reconnects,
                        file_ref_expired: false,
                        hit_err: true,
                    };
                }
                retries_left -= 1;
                continue;
            };

            let req = tl::functions::upload::GetFile {
                precise: false,
                cdn_supported: false,
                location: location.clone(),
                offset,
                limit: MAX_MEDIA_CHUNK_SIZE,
            };
            rpcs += 1;
            let (tx, rx) = oneshot::channel();
            let send_ok = if let Some(h) = lease.handle.as_ref() {
                h.tx.send(LaneCmd::GetFile { req, reply: tx }).await.is_ok()
            } else {
                false
            };
            if !send_ok {
                lease.complete(false);
                reconnects += 1;
                self.reconnect_count.fetch_add(1, Ordering::Relaxed);
                if retries_left == 0 {
                    return MediaDlOutcome {
                        bytes: Vec::new(),
                        rpcs,
                        flood_waits,
                        reconnects,
                        file_ref_expired: false,
                        hit_err: true,
                    };
                }
                retries_left -= 1;
                continue;
            }

            let rpc_res = tokio::time::timeout(std::time::Duration::from_secs(10), rx)
                .await
                .unwrap_or_else(|_| Ok(Err(InvocationError::Dropped("lane rpc timeout"))))
                .unwrap_or_else(|_| Err(InvocationError::Dropped("lane actor dropped")));
            match rpc_res {
                Ok(tl::enums::upload::File::File(f)) => {
                    lease.complete(true);
                    let chunk_len = f.bytes.len();
                    if chunk_len > 0 {
                        buf.extend_from_slice(&f.bytes);
                    }
                    let reached_known = known_size.is_some_and(|s| offset as usize + chunk_len >= s);
                    if reached_known || chunk_len < MAX_MEDIA_CHUNK_SIZE as usize || chunk_len == 0 {
                        return MediaDlOutcome {
                            bytes: buf,
                            rpcs,
                            flood_waits,
                            reconnects,
                            file_ref_expired: false,
                            hit_err: false,
                        };
                    }
                    offset += MAX_MEDIA_CHUNK_SIZE as i64;
                }
                Ok(tl::enums::upload::File::CdnRedirect(_)) => {
                    lease.complete(true);
                    return MediaDlOutcome {
                        bytes: Vec::new(),
                        rpcs,
                        flood_waits,
                        reconnects,
                        file_ref_expired: false,
                        hit_err: true,
                    };
                }
                Err(InvocationError::Rpc(rpc)) if rpc.name == "AUTH_KEY_UNREGISTERED" => {
                    let auth_res = self.authorize_foreign_dc_on_lane(dc, &lease).await;
                    lease.complete(auth_res.is_ok());
                    if auth_res.is_err() || retries_left == 0 {
                        return MediaDlOutcome {
                            bytes: Vec::new(),
                            rpcs,
                            flood_waits,
                            reconnects,
                            file_ref_expired: false,
                            hit_err: true,
                        };
                    }
                    retries_left -= 1;
                }
                Err(InvocationError::Rpc(rpc)) if rpc.code == 303 => {
                    lease.complete(true);
                    dc = rpc.value.unwrap_or(dc as u32) as i32;
                }
                Err(InvocationError::Rpc(rpc)) if rpc.name.starts_with("FILE_REFERENCE_") => {
                    lease.complete(true);
                    return MediaDlOutcome {
                        bytes: Vec::new(),
                        rpcs,
                        flood_waits,
                        reconnects,
                        file_ref_expired: true,
                        hit_err: true,
                    };
                }
                Err(InvocationError::Rpc(rpc))
                    if rpc.name == "FLOOD_WAIT" || rpc.name == "FLOOD_PREMIUM_WAIT" =>
                {
                    lease.complete(true);
                    flood_waits += 1;
                    self.flood_wait_count.fetch_add(1, Ordering::Relaxed);
                    let wait_s = u64::from(rpc.value.unwrap_or(15));
                    tokio::time::sleep(std::time::Duration::from_secs(wait_s + 1)).await;
                }
                Err(e) => {
                    let broken = matches!(
                        e,
                        InvocationError::Io(_)
                            | InvocationError::Transport(_)
                            | InvocationError::Deserialize(_)
                            | InvocationError::Dropped(_)
                    );
                    lease.complete(!broken);
                    if broken && retries_left > 0 {
                        reconnects += 1;
                        self.reconnect_count.fetch_add(1, Ordering::Relaxed);
                        retries_left -= 1;
                        continue;
                    }
                    return MediaDlOutcome {
                        bytes: Vec::new(),
                        rpcs,
                        flood_waits,
                        reconnects,
                        file_ref_expired: false,
                        hit_err: true,
                    };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_media_dc_endpoints_prefers_media_only_and_skips_cdn_ipv6() {
        let mk = |id: i32, ip: &str, port: i32, media_only: bool, ipv6: bool, cdn: bool| {
            tl::enums::DcOption::Option(tl::types::DcOption {
                this_port_only: false,
                ipv6,
                media_only,
                tcpo_only: false,
                cdn,
                r#static: true,
                id,
                ip_address: ip.to_string(),
                port,
                secret: None,
            })
        };
        let dc_options = vec![
            mk(2, "149.154.167.51", 443, false, false, false),
            mk(2, "149.154.167.222", 443, true, false, false),
            mk(2, "2001:67c:4e8::2", 443, true, true, false),
            mk(2, "149.154.167.99", 443, true, false, true),
            mk(4, "149.154.167.91", 443, false, false, false),
        ];
        let eps = extract_media_dc_endpoints(&dc_options);
        assert_eq!(
            eps.get(&2).and_then(|c| c.preferred()),
            Some(("149.154.167.222:443".parse().unwrap(), true))
        );
        assert_eq!(
            eps.get(&4).and_then(|c| c.preferred()),
            Some(("149.154.167.91:443".parse().unwrap(), false))
        );
    }

    #[tokio::test]
    async fn test_lane_lease_drop_guarantees_permit_release() {
        let sem = Arc::new(Semaphore::new(2));
        let idle: Arc<Mutex<VecDeque<LaneHandle>>> = Arc::new(Mutex::new(VecDeque::new()));
        let (tx, _rx) = mpsc::channel(1);
        let h = tokio::spawn(async {});
        let permit = Arc::clone(&sem).acquire_owned().await.unwrap();
        let lease = LaneLease {
            handle: Some(LaneHandle { tx, abort_handle: h }),
            idle: Arc::clone(&idle),
            _permit: permit,
        };
        assert_eq!(sem.available_permits(), 1);
        drop(lease); // canceled transfer drop
        assert_eq!(sem.available_permits(), 2);
        assert!(idle.lock().unwrap().is_empty(), "canceled stream must not return to idle pool");
    }
}
