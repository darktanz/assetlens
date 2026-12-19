use std::ffi::c_void;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct GpuProfile {
    pub adapter_name: String,
    pub vendor_id: u32,
    pub dedicated_vram_mb: u64,
    pub shared_mem_mb: u64,
    pub is_integrated: bool,
    pub native_fp16_ops: bool,
    pub d3d12_available: bool,
    pub recommended_bs: usize,
    pub sequential_load: bool,
}

impl GpuProfile {
    pub fn summary_line(&self) -> String {
        format!(
            "adapter='{}' vendor=0x{:04x} vram={}MB shared={}MB igpu={} fp16_ops={} d3d12={} rec_bs={} seq_load={}",
            self.adapter_name,
            self.vendor_id,
            self.dedicated_vram_mb,
            self.shared_mem_mb,
            self.is_integrated,
            self.native_fp16_ops,
            self.d3d12_available,
            self.recommended_bs,
            self.sequential_load
        )
    }
}

pub fn classify_gpu_profile(
    adapter_name: String,
    vendor_id: u32,
    dedicated_vram_mb: u64,
    shared_mem_mb: u64,
    native_fp16_ops: bool,
    d3d12_available: bool,
) -> GpuProfile {
    let is_integrated =
        dedicated_vram_mb < 1536 || (vendor_id == 0x8086 && dedicated_vram_mb < 2048);
    let recommended_bs = if is_integrated || dedicated_vram_mb < 3500 {
        2
    } else if dedicated_vram_mb < 5500 {
        4
    } else if dedicated_vram_mb < 10500 {
        // 8 GB consumer GPUs share ~2.5-3 GB with desktop/browser apps; BS=8 avoids PCIe thrash (6.65 vs 0.61 img/s).
        8
    } else {
        16
    };
    let sequential_load = is_integrated || dedicated_vram_mb <= 4300;
    GpuProfile {
        adapter_name,
        vendor_id,
        dedicated_vram_mb,
        shared_mem_mb,
        is_integrated,
        native_fp16_ops,
        d3d12_available,
        recommended_bs,
        sequential_load,
    }
}

pub fn read_settings_json(data_dir: &Path) -> Option<serde_json::Value> {
    let txt = std::fs::read_to_string(data_dir.join("settings.json")).ok()?;
    serde_json::from_str::<serde_json::Value>(&txt).ok()
}

pub fn explicit_fp16_shape_override(data_dir: &Path) -> Option<bool> {
    read_settings_json(data_dir).and_then(|j| j.get("use_fp16_shape").and_then(|x| x.as_bool()))
}

pub fn load_use_fp16_shape_for_gpu(data_dir: &Path, gpu: &GpuProfile) -> bool {
    if let Some(v) = explicit_fp16_shape_override(data_dir) {
        return v;
    }
    gpu.d3d12_available && gpu.native_fp16_ops
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareProfileMode {
    Auto,
    High,
    Balanced,
    Eco,
}

impl HardwareProfileMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "high" | "high_end" | "max" => Self::High,
            "balanced" | "medium" => Self::Balanced,
            "eco" | "low" | "low_end" => Self::Eco,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::High => "high",
            Self::Balanced => "balanced",
            Self::Eco => "eco",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageBRuntimeConfig {
    pub mode: HardwareProfileMode,
    pub batch_size: usize,
    pub sequential_load: bool,
    pub eco_mode: bool,
    pub cpu_threads: usize,
}

pub fn load_hardware_profile(data_dir: &Path) -> HardwareProfileMode {
    if let Some(j) = read_settings_json(data_dir) {
        if let Some(s) = j.get("hardware_profile").and_then(|v| v.as_str()) {
            return HardwareProfileMode::parse(s);
        }
        if j.get("eco_mode").and_then(|v| v.as_bool()) == Some(true) {
            return HardwareProfileMode::Eco;
        }
    }
    HardwareProfileMode::Auto
}

pub fn explicit_eco_override(data_dir: &Path) -> Option<bool> {
    read_settings_json(data_dir).and_then(|j| j.get("eco_mode").and_then(|x| x.as_bool()))
}

/// Maps the selected hardware profile + detected GPU into Stage B execution
/// limits only (batch size, sequential load, CPU thread count, Eco yield).
/// Never changes thumbnail resolution, CLIP 3-view count, or vector spaces.
pub fn effective_stage_b_config_with_cores(
    mode: HardwareProfileMode,
    gpu: &GpuProfile,
    eco_override: Option<bool>,
    cores: usize,
) -> StageBRuntimeConfig {
    let cores = cores.max(1);
    match mode {
        HardwareProfileMode::High => StageBRuntimeConfig {
            mode,
            batch_size: 16,
            sequential_load: false,
            eco_mode: false,
            cpu_threads: cores,
        },
        HardwareProfileMode::Balanced => StageBRuntimeConfig {
            mode,
            batch_size: gpu.recommended_bs.clamp(4, 8),
            sequential_load: false,
            eco_mode: false,
            cpu_threads: ((cores * 3) / 4).max(2).min(cores),
        },
        HardwareProfileMode::Eco => StageBRuntimeConfig {
            mode,
            batch_size: 2,
            sequential_load: true,
            eco_mode: true,
            cpu_threads: (cores / 2).max(1),
        },
        HardwareProfileMode::Auto => {
            let eco = eco_override.unwrap_or(gpu.is_integrated);
            StageBRuntimeConfig {
                mode,
                batch_size: gpu.recommended_bs,
                sequential_load: gpu.sequential_load,
                eco_mode: eco,
                cpu_threads: if eco { (cores / 2).max(1) } else { cores },
            }
        }
    }
}

pub fn effective_stage_b_config(data_dir: &Path, gpu: &GpuProfile) -> StageBRuntimeConfig {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    effective_stage_b_config_with_cores(
        load_hardware_profile(data_dir),
        gpu,
        explicit_eco_override(data_dir),
        cores,
    )
}

#[cfg(windows)]
mod win_dxgi {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u32; 2],
        flags: u32,
    }

    #[repr(C)]
    struct D3d12Options4 {
        msaa_64kb_aligned: i32,
        shared_tier: u32,
        native_16bit_shader_ops_supported: i32,
    }

    #[repr(C)]
    struct DxgiQueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    type D3d12CreateDeviceFn =
        unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32;

    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770aae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };
    const IID_IDXGIADAPTER3: Guid = Guid {
        data1: 0x645967a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };
    const IID_ID3D12DEVICE: Guid = Guid {
        data1: 0x189819f1,
        data2: 0x1db6,
        data3: 0x4b57,
        data4: [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
    };
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;
    const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;
    const D3D12_FEATURE_D3D12_OPTIONS4: u32 = 23;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const u8) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> i32;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const u8) -> *mut c_void;
    }

    unsafe fn vtbl_entry(obj: *mut c_void, idx: usize) -> *const c_void {
        let vtbl = *(obj as *const *const *const c_void);
        *vtbl.add(idx)
    }

    unsafe fn release_com(obj: *mut c_void) {
        if !obj.is_null() {
            let f: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(vtbl_entry(obj, 2));
            let _ = f(obj);
        }
    }

    pub fn probe() -> GpuProfile {
        unsafe {
            let h_dxgi = LoadLibraryA(b"dxgi.dll\0".as_ptr());
            if h_dxgi.is_null() {
                return classify_gpu_profile("CPU (No DXGI)".into(), 0, 0, 0, false, false);
            }
            let proc = GetProcAddress(h_dxgi, b"CreateDXGIFactory1\0".as_ptr());
            if proc.is_null() {
                FreeLibrary(h_dxgi);
                return classify_gpu_profile("CPU (No DXGI1)".into(), 0, 0, 0, false, false);
            }
            let create_factory: unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32 =
                std::mem::transmute(proc);
            let mut factory: *mut c_void = std::ptr::null_mut();
            if create_factory(&IID_IDXGIFACTORY1, &mut factory) < 0 || factory.is_null() {
                FreeLibrary(h_dxgi);
                return classify_gpu_profile("CPU (Factory Failed)".into(), 0, 0, 0, false, false);
            }

            let h_d3d12 = LoadLibraryA(b"d3d12.dll\0".as_ptr());
            let d3d12_create_fn: Option<D3d12CreateDeviceFn> = if !h_d3d12.is_null() {
                let p = GetProcAddress(h_d3d12, b"D3D12CreateDevice\0".as_ptr());
                if p.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<*mut c_void, D3d12CreateDeviceFn>(p))
                }
            } else {
                None
            };

            let enum_adapters1: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(vtbl_entry(factory, 12));

            let mut best: Option<GpuProfile> = None;
            for idx in 0..16u32 {
                let mut adapter: *mut c_void = std::ptr::null_mut();
                if enum_adapters1(factory, idx, &mut adapter) < 0 || adapter.is_null() {
                    break;
                }
                let get_desc1: unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32 =
                    std::mem::transmute(vtbl_entry(adapter, 10));
                let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
                if get_desc1(adapter, &mut desc) >= 0 && (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 {
                    let nul = desc.description.iter().position(|&c| c == 0).unwrap_or(desc.description.len());
                    let name = String::from_utf16_lossy(&desc.description[..nul]).trim().to_string();
                    let vram_mb = (desc.dedicated_video_memory as u64) / (1024 * 1024);
                    let shared_mb = (desc.shared_system_memory as u64) / (1024 * 1024);

                    let mut d3d12_ok = false;
                    let mut fp16_ok = false;
                    if let Some(create_dev) = d3d12_create_fn {
                        let mut dev: *mut c_void = std::ptr::null_mut();
                        if create_dev(adapter, D3D_FEATURE_LEVEL_11_0, &IID_ID3D12DEVICE, &mut dev) >= 0 && !dev.is_null() {
                            d3d12_ok = true;
                            let check_feat: unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> i32 =
                                std::mem::transmute(vtbl_entry(dev, 13));
                            let mut opts4 = D3d12Options4 {
                                msaa_64kb_aligned: 0,
                                shared_tier: 0,
                                native_16bit_shader_ops_supported: 0,
                            };
                            if check_feat(
                                dev,
                                D3D12_FEATURE_D3D12_OPTIONS4,
                                (&mut opts4 as *mut D3d12Options4).cast(),
                                std::mem::size_of::<D3d12Options4>() as u32,
                            ) >= 0
                            {
                                fp16_ok = opts4.native_16bit_shader_ops_supported != 0;
                            }
                            release_com(dev);
                        }
                    }

                    let cand = classify_gpu_profile(name, desc.vendor_id, vram_mb, shared_mb, fp16_ok, d3d12_ok);
                    let take = match &best {
                        None => true,
                        Some(cur) => cand.dedicated_vram_mb > cur.dedicated_vram_mb,
                    };
                    if take {
                        best = Some(cand);
                    }
                }
                release_com(adapter);
            }

            if !h_d3d12.is_null() {
                FreeLibrary(h_d3d12);
            }
            release_com(factory);
            FreeLibrary(h_dxgi);

            best.unwrap_or_else(|| classify_gpu_profile("CPU (No Hardware Adapter)".into(), 0, 0, 0, false, false))
        }
    }

    pub fn query_free_vram_mb() -> Option<u64> {
        unsafe {
            let h_dxgi = LoadLibraryA(b"dxgi.dll\0".as_ptr());
            if h_dxgi.is_null() {
                return None;
            }
            let proc = GetProcAddress(h_dxgi, b"CreateDXGIFactory1\0".as_ptr());
            if proc.is_null() {
                FreeLibrary(h_dxgi);
                return None;
            }
            let create_factory: unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32 =
                std::mem::transmute(proc);
            let mut factory: *mut c_void = std::ptr::null_mut();
            if create_factory(&IID_IDXGIFACTORY1, &mut factory) < 0 || factory.is_null() {
                FreeLibrary(h_dxgi);
                return None;
            }
            let enum_adapters1: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(vtbl_entry(factory, 12));

            let mut best: Option<(usize, u64)> = None;
            for idx in 0..16u32 {
                let mut adapter: *mut c_void = std::ptr::null_mut();
                if enum_adapters1(factory, idx, &mut adapter) < 0 || adapter.is_null() {
                    break;
                }
                let get_desc1: unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32 =
                    std::mem::transmute(vtbl_entry(adapter, 10));
                let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
                if get_desc1(adapter, &mut desc) >= 0 && (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 {
                    let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
                        std::mem::transmute(vtbl_entry(adapter, 0));
                    let mut adapter3: *mut c_void = std::ptr::null_mut();
                    if qi(adapter, &IID_IDXGIADAPTER3, &mut adapter3) >= 0 && !adapter3.is_null() {
                        let query_mem: unsafe extern "system" fn(
                            *mut c_void,
                            u32,
                            u32,
                            *mut DxgiQueryVideoMemoryInfo,
                        ) -> i32 = std::mem::transmute(vtbl_entry(adapter3, 14));
                        let mut info: DxgiQueryVideoMemoryInfo = std::mem::zeroed();
                        if query_mem(adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) >= 0 {
                            let free_mb = info.budget.saturating_sub(info.current_usage) / (1024 * 1024);
                            let take = best.is_none_or(|(cur_ded, _)| desc.dedicated_video_memory > cur_ded);
                            if take {
                                best = Some((desc.dedicated_video_memory, free_mb));
                            }
                        }
                        release_com(adapter3);
                    }
                }
                release_com(adapter);
            }
            release_com(factory);
            FreeLibrary(h_dxgi);
            best.map(|(_, free_mb)| free_mb)
        }
    }
}

pub const BIREFNET_PREWARM_MIN_FREE_VRAM_MB: u64 = 6000;

/// Pre-warm BiRefNet only when not in Eco mode and DXGI reports comfortable free local VRAM.
pub fn should_prewarm_cutout(eco_mode: bool, free_vram_mb: Option<u64>) -> bool {
    !eco_mode && free_vram_mb.is_some_and(|mb| mb >= BIREFNET_PREWARM_MIN_FREE_VRAM_MB)
}

pub fn query_free_vram_mb() -> Option<u64> {
    #[cfg(windows)]
    {
        win_dxgi::query_free_vram_mb()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

pub fn probe_gpu() -> GpuProfile {
    #[cfg(windows)]
    {
        win_dxgi::probe()
    }
    #[cfg(not(windows))]
    {
        classify_gpu_profile("Non-Windows".into(), 0, 0, 0, false, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpu_guardrail_tiers() {
        let rtx4060 = classify_gpu_profile("RTX 4060".into(), 0x10de, 7957, 16300, true, true);
        assert_eq!(rtx4060.recommended_bs, 8);
        assert!(!rtx4060.sequential_load);
        assert!(!rtx4060.is_integrated);

        let rtx4070 = classify_gpu_profile("RTX 4070 12GB".into(), 0x10de, 12288, 16300, true, true);
        assert_eq!(rtx4070.recommended_bs, 16);
        assert!(!rtx4070.sequential_load);

        let gpu6 = classify_gpu_profile("RTX 3060 6GB".into(), 0x10de, 6012, 16300, true, true);
        assert_eq!(gpu6.recommended_bs, 8);
        assert!(!gpu6.sequential_load);

        let gpu4 = classify_gpu_profile("GTX 1650 4GB".into(), 0x10de, 3960, 16300, false, true);
        assert_eq!(gpu4.recommended_bs, 4);
        assert!(gpu4.sequential_load);

        let igpu = classify_gpu_profile("Intel UHD".into(), 0x8086, 128, 8192, false, true);
        assert_eq!(igpu.recommended_bs, 2);
        assert!(igpu.sequential_load);
        assert!(igpu.is_integrated);
    }

    #[test]
    fn test_hardware_profile_mappings() {
        let rtx4060 = classify_gpu_profile("RTX 4060".into(), 0x10de, 7957, 16300, true, true);
        let auto_cfg = effective_stage_b_config_with_cores(HardwareProfileMode::Auto, &rtx4060, None, 12);
        assert_eq!(auto_cfg.batch_size, 8);
        assert!(!auto_cfg.sequential_load);
        assert!(!auto_cfg.eco_mode);
        assert_eq!(auto_cfg.cpu_threads, 12);

        let bal_cfg = effective_stage_b_config_with_cores(HardwareProfileMode::Balanced, &rtx4060, None, 12);
        assert_eq!(bal_cfg.batch_size, 8);
        assert!(!bal_cfg.sequential_load);
        assert!(!bal_cfg.eco_mode);
        assert_eq!(bal_cfg.cpu_threads, 9);

        let eco_cfg = effective_stage_b_config_with_cores(HardwareProfileMode::Eco, &rtx4060, None, 12);
        assert_eq!(eco_cfg.batch_size, 2);
        assert!(eco_cfg.sequential_load);
        assert!(eco_cfg.eco_mode);
        assert_eq!(eco_cfg.cpu_threads, 6);

        let igpu = classify_gpu_profile("Intel UHD".into(), 0x8086, 128, 8192, false, true);
        let high_on_igpu = effective_stage_b_config_with_cores(HardwareProfileMode::High, &igpu, None, 8);
        assert_eq!(high_on_igpu.batch_size, 16);
        assert!(!high_on_igpu.eco_mode);
        assert_eq!(high_on_igpu.cpu_threads, 8);
    }

    #[test]
    fn test_should_prewarm_cutout_free_vram_guard() {
        assert!(!should_prewarm_cutout(false, Some(5100)), "tight free VRAM must skip pre-warm");
        assert!(!should_prewarm_cutout(false, Some(5999)), "just below 6000 MB must skip pre-warm");
        assert!(should_prewarm_cutout(false, Some(6000)), "6000 MB free allows pre-warm");
        assert!(should_prewarm_cutout(false, Some(7200)), "7200 MB free allows pre-warm");
        assert!(!should_prewarm_cutout(true, Some(12000)), "Eco mode must skip pre-warm");
        assert!(!should_prewarm_cutout(false, None), "unknown free VRAM must fall back to lazy load");
    }
}
