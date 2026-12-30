use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareTier {
    Tier0Cpu,
    Tier1EntryGpu,
    Tier2MidGpu,
    Tier3WorkstationGpu,
}

impl std::fmt::Display for HardwareTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tier0Cpu => write!(f, "Tier 0 (CPU / Low RAM)"),
            Self::Tier1EntryGpu => write!(f, "Tier 1 (Entry GPU / Unified 8-16GB)"),
            Self::Tier2MidGpu => write!(f, "Tier 2 (Midrange GPU 6-8GB VRAM)"),
            Self::Tier3WorkstationGpu => write!(f, "Tier 3 (Workstation GPU 12GB+ VRAM)"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackend {
    None,
    Cuda,
    Rocm,
    Vulkan,
    AppleSiliconLinux,
    Metal,
    DirectMl,
}

impl std::fmt::Display for GpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::None => "none",
            Self::Cuda => "CUDA",
            Self::Rocm => "ROCm",
            Self::Vulkan => "Vulkan",
            Self::AppleSiliconLinux => "Apple Silicon",
            Self::Metal => "Metal",
            Self::DirectMl => "DirectML",
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub cpu_cores: usize,
    pub total_ram_mb: u64,
    pub available_ram_mb: u64,
    pub unified_memory: bool,
    pub gpu_backend: GpuBackend,
    pub total_vram_mb: Option<u64>,
    pub free_vram_mb: Option<u64>,
    pub tier: HardwareTier,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadFitDecision {
    FitsGpu,
    FallbackCpu { reason: String },
    InsufficientMemory { needed_mb: u64, available_mb: u64 },
}

impl HardwareProfile {
    pub fn detect() -> Self {
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let (total_ram_mb, available_ram_mb) = read_proc_meminfo().unwrap_or((8192, 2048));
        let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let (gpu_backend, total_vram_mb, free_vram_mb, unified_memory) =
            detect_gpu_and_unified(&cpuinfo, total_ram_mb);

        let tier = classify_tier(total_ram_mb, unified_memory, gpu_backend, total_vram_mb);

        Self {
            cpu_cores,
            total_ram_mb,
            available_ram_mb,
            unified_memory,
            gpu_backend,
            total_vram_mb,
            free_vram_mb,
            tier,
        }
    }

    pub fn recommended_cpu_threads(&self, override_threads: Option<usize>) -> usize {
        if let Some(t) = override_threads {
            return t.max(1);
        }
        // ONNX Runtime spin-wait overhead grows rapidly past ~8 intra-op threads
        // for small speech models (Kokoro 82M / Piper).
        let auto = if self.cpu_cores > 2 {
            self.cpu_cores - 2
        } else {
            self.cpu_cores.max(1)
        };
        auto.clamp(1, 8)
    }

    pub fn check_model_fit(
        &self,
        required_ram_mb: u64,
        required_vram_mb: Option<u64>,
        unified_floor_mb: u64,
    ) -> LoadFitDecision {
        // Re-read live MemAvailable so concurrent apps (browsers, local LLMs) are respected.
        let live_avail_ram = read_proc_meminfo()
            .map(|(_, a)| a)
            .unwrap_or(self.available_ram_mb);
        let live_free_vram = if !self.unified_memory && required_vram_mb.is_some() {
            query_live_free_vram_mb(self.gpu_backend).or(self.free_vram_mb)
        } else {
            self.free_vram_mb
        };
        self.check_model_fit_with_available_and_vram(
            required_ram_mb,
            required_vram_mb,
            unified_floor_mb,
            live_avail_ram,
            live_free_vram,
        )
    }

    /// Fit check against an explicit available-RAM figure. Split out so
    /// tests and UI reasoning are hermetic and do not depend on the host's
    /// live memory (the plain [`Self::check_model_fit`] re-reads MemAvailable).
    pub fn check_model_fit_with_available(
        &self,
        required_ram_mb: u64,
        required_vram_mb: Option<u64>,
        unified_floor_mb: u64,
        live_avail_ram: u64,
    ) -> LoadFitDecision {
        self.check_model_fit_with_available_and_vram(
            required_ram_mb,
            required_vram_mb,
            unified_floor_mb,
            live_avail_ram,
            self.free_vram_mb,
        )
    }

    /// Hermetic fit check taking both live available RAM and live free VRAM.
    pub fn check_model_fit_with_available_and_vram(
        &self,
        required_ram_mb: u64,
        required_vram_mb: Option<u64>,
        unified_floor_mb: u64,
        live_avail_ram: u64,
        live_free_vram: Option<u64>,
    ) -> LoadFitDecision {
        if self.unified_memory {
            let needed_with_floor = required_vram_mb
                .unwrap_or(required_ram_mb)
                .max(required_ram_mb)
                .saturating_add(unified_floor_mb);
            if required_vram_mb.is_some() && live_avail_ram >= needed_with_floor {
                return match self.gpu_backend {
                    GpuBackend::None => LoadFitDecision::FallbackCpu {
                        reason: "CPU execution selected on unified memory".to_string(),
                    },
                    _ => LoadFitDecision::FitsGpu,
                };
            }
            // If GPU path + floor doesn't fit (or model is CPU-only), allow CPU execution above floor.
            let cpu_floor = if required_ram_mb <= 800 {
                unified_floor_mb.min(512)
            } else {
                unified_floor_mb.min(1024)
            };
            if live_avail_ram >= required_ram_mb.saturating_add(cpu_floor) {
                return LoadFitDecision::FallbackCpu {
                    reason: if required_vram_mb.is_none() {
                        "model runs on CPU".to_string()
                    } else {
                        format!(
                            "unified memory tight ({live_avail_ram} MB free < {needed_with_floor} MB needed with floor)"
                        )
                    },
                };
            }
            return LoadFitDecision::InsufficientMemory {
                needed_mb: required_ram_mb.saturating_add(cpu_floor),
                available_mb: live_avail_ram,
            };
        }

        // Discrete GPU or CPU-only host
        if let (Some(need_vram), Some(free_vram)) = (required_vram_mb, live_free_vram) {
            if self.gpu_backend != GpuBackend::None
                && free_vram >= need_vram.saturating_add(256)
                && live_avail_ram >= required_ram_mb.saturating_add(512)
            {
                return LoadFitDecision::FitsGpu;
            }
            if live_avail_ram >= required_ram_mb.saturating_add(1024) {
                return LoadFitDecision::FallbackCpu {
                    reason: format!(
                        "free VRAM low ({free_vram} MB free < {} MB needed)",
                        need_vram.saturating_add(256)
                    ),
                };
            }
            return LoadFitDecision::InsufficientMemory {
                needed_mb: required_ram_mb.saturating_add(1024),
                available_mb: live_avail_ram,
            };
        }

        if live_avail_ram >= required_ram_mb.saturating_add(512) {
            LoadFitDecision::FallbackCpu {
                reason: "no discrete GPU VRAM detected".to_string(),
            }
        } else {
            LoadFitDecision::InsufficientMemory {
                needed_mb: required_ram_mb.saturating_add(512),
                available_mb: live_avail_ram,
            }
        }
    }
}

pub fn parse_proc_meminfo(contents: &str) -> Option<(u64, u64)> {
    let mut total_kb = None;
    let mut avail_kb = None;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok());
        }
    }
    match (total_kb, avail_kb) {
        (Some(t), Some(a)) => Some((t / 1024, a / 1024)),
        _ => None,
    }
}

fn read_proc_meminfo() -> Option<(u64, u64)> {
    let raw = fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo(&raw)
}

fn query_live_free_vram_mb(backend: GpuBackend) -> Option<u64> {
    match backend {
        GpuBackend::Cuda => nvidia_smi_query().and_then(|txt| {
            txt.lines()
                .filter_map(|line| {
                    let mut parts = line.split(',').map(str::trim);
                    let _total = parts.next()?.parse::<u64>().ok()?;
                    parts.next()?.parse::<u64>().ok()
                })
                .max()
        }),
        GpuBackend::Rocm => read_best_rocm_card().map(|(_, free, _)| free),
        _ => None,
    }
}

fn read_best_rocm_card() -> Option<(u64, u64, bool)> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    let mut best: Option<(u64, u64, bool)> = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("card") || name_str.contains('-') {
            continue;
        }
        let dev_dir = entry.path().join("device");
        let vram_total_path = dev_dir.join("mem_info_vram_total");
        let vram_used_path = dev_dir.join("mem_info_vram_used");
        let Ok(total_bytes) = fs::read_to_string(&vram_total_path)
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .ok_or(())
        else {
            continue;
        };
        let total_mb = total_bytes / (1024 * 1024);
        let used_mb = fs::read_to_string(&vram_used_path)
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|b| b / (1024 * 1024))
            .unwrap_or(0);
        let free_mb = total_mb.saturating_sub(used_mb);
        // Check vendor/product heuristic for UMA/APU vs discrete GPU.
        let is_apu = total_mb <= 4096
            && fs::read_to_string(dev_dir.join("mem_info_gtt_total"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .is_some_and(|gtt| gtt > total_bytes.saturating_mul(2));
        if best.is_none_or(|(b_total, _, _)| total_mb > b_total) {
            best = Some((total_mb, free_mb, is_apu));
        }
    }
    best
}

fn detect_gpu_and_unified(
    cpuinfo: &str,
    total_ram_mb: u64,
) -> (GpuBackend, Option<u64>, Option<u64>, bool) {
    // 1. Check NVIDIA via nvidia-smi (bounded). Pick GPU with most total VRAM.
    if let Some(txt) = nvidia_smi_query()
        && let Some((total, free)) = txt
            .lines()
            .filter_map(|line| {
                let mut parts = line.split(',').map(str::trim);
                let total = parts.next()?.parse::<u64>().ok()?;
                let free = parts.next()?.parse::<u64>().ok()?;
                Some((total, free))
            })
            .max_by_key(|(total, _)| *total)
    {
        return (GpuBackend::Cuda, Some(total), Some(free), false);
    }

    // 2. Check DRM sysfs for discrete/APU AMD cards before falling back to Apple/iGPU.
    if let Some((total_mb, free_mb, is_apu)) = read_best_rocm_card() {
        return (GpuBackend::Rocm, Some(total_mb), Some(free_mb), is_apu);
    }

    let apple_cpu = is_apple_cpu(cpuinfo);
    let mut has_apple_drm = false;
    let mut has_real_gpu_render_node = false;
    if let Ok(entries) = fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if !name_str.starts_with("card") || name_str.contains('-') {
                continue;
            }
            let dev_dir = entry.path().join("device");
            if is_apple_drm(&dev_dir) {
                has_apple_drm = true;
            }
            if let Ok(uevent) = fs::read_to_string(dev_dir.join("uevent")) {
                let lower = uevent.to_ascii_lowercase();
                // Ignore virtual/software render nodes (virtio, vmwgfx, qxl, bochs, vgem, simpledrm).
                let is_virtual = lower.contains("virtio")
                    || lower.contains("vmwgfx")
                    || lower.contains("qxl")
                    || lower.contains("bochs")
                    || lower.contains("vgem")
                    || lower.contains("simpledrm")
                    || lower.contains("evdi");
                if !is_virtual
                    && (lower.contains("driver=i915")
                        || lower.contains("driver=xe")
                        || lower.contains("driver=amdgpu"))
                {
                    has_real_gpu_render_node = true;
                }
            }
        }
    }

    if has_apple_drm || apple_cpu {
        return (
            GpuBackend::AppleSiliconLinux,
            Some(total_ram_mb),
            None,
            true,
        );
    }

    // Real Intel/AMD integrated GPU without dedicated VRAM sysfs: conservative Tier1 max via Vulkan.
    if has_real_gpu_render_node && Path::new("/dev/dri/renderD128").exists() {
        return (GpuBackend::Vulkan, None, None, true);
    }

    (GpuBackend::None, None, None, false)
}

/// `nvidia-smi` memory query with a hard deadline; `None` on any failure
/// (missing binary, non-zero exit, timeout, unparsable output).
fn nvidia_smi_query() -> Option<String> {
    use std::io::Read as _;
    use std::process::Stdio;
    let mut child = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stdout.read_to_end(&mut bytes);
        bytes
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return None;
            }
        }
    };
    if !status.success() {
        let _ = reader.join();
        return None;
    }
    let bytes = reader.join().ok()?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

fn is_apple_drm(dev_dir: &Path) -> bool {
    fs::read_to_string(dev_dir.join("uevent"))
        .map(|s| s.contains("apple") || s.contains("agx"))
        .unwrap_or(false)
}

fn is_apple_cpu(cpuinfo: &str) -> bool {
    let lower = cpuinfo.to_lowercase();
    lower.contains("apple") || lower.contains("icestorm") || lower.contains("firestorm")
}

pub fn classify_tier(
    total_ram_mb: u64,
    unified_memory: bool,
    gpu_backend: GpuBackend,
    total_vram_mb: Option<u64>,
) -> HardwareTier {
    if gpu_backend == GpuBackend::None {
        return HardwareTier::Tier0Cpu;
    }
    if unified_memory {
        return if total_ram_mb <= 8192 {
            HardwareTier::Tier0Cpu
        } else if total_ram_mb <= 16384 {
            HardwareTier::Tier1EntryGpu
        } else if total_ram_mb <= 32768 {
            HardwareTier::Tier2MidGpu
        } else {
            HardwareTier::Tier3WorkstationGpu
        };
    }
    match total_vram_mb.unwrap_or(0) {
        0..=2048 => HardwareTier::Tier0Cpu,
        2049..=5120 => HardwareTier::Tier1EntryGpu,
        5121..=10240 => HardwareTier::Tier2MidGpu,
        _ => HardwareTier::Tier3WorkstationGpu,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_meminfo() {
        let sample = "MemTotal:        7654320 kB\nMemFree:          380000 kB\nMemAvailable:    1950000 kB\n";
        let (total, avail) = parse_proc_meminfo(sample).unwrap();
        assert_eq!(total, 7474);
        assert_eq!(avail, 1904);
    }

    #[test]
    fn unified_memory_floor_guards_against_oom() {
        let profile = HardwareProfile {
            cpu_cores: 8,
            total_ram_mb: 7474,
            available_ram_mb: 1900,
            unified_memory: true,
            gpu_backend: GpuBackend::AppleSiliconLinux,
            total_vram_mb: Some(7474),
            free_vram_mb: None,
            tier: HardwareTier::Tier0Cpu,
        };
        // A heavy 2500 MB model cannot fit above unified floor on an 8GB M1 when ~1.9GB is free.
        // Pass the available figure explicitly: check_model_fit re-reads the
        // live host memory, which would make this test machine-dependent.
        let decision = profile.check_model_fit_with_available(2500, Some(2500), 2560, 1900);
        assert!(matches!(
            decision,
            LoadFitDecision::InsufficientMemory { .. }
        ));
    }

    #[test]
    fn tier_classification_covers_all_vram_ranges() {
        assert_eq!(
            classify_tier(16384, false, GpuBackend::None, None),
            HardwareTier::Tier0Cpu
        );
        assert_eq!(
            classify_tier(16384, false, GpuBackend::Cuda, Some(4096)),
            HardwareTier::Tier1EntryGpu
        );
        assert_eq!(
            classify_tier(32768, false, GpuBackend::Cuda, Some(8192)),
            HardwareTier::Tier2MidGpu
        );
        assert_eq!(
            classify_tier(65536, false, GpuBackend::Cuda, Some(24576)),
            HardwareTier::Tier3WorkstationGpu
        );
    }

    #[test]
    fn unified_memory_gpu_check_respects_ram_when_higher_than_vram() {
        let profile = HardwareProfile {
            cpu_cores: 8,
            total_ram_mb: 16384,
            available_ram_mb: 4400,
            unified_memory: true,
            gpu_backend: GpuBackend::AppleSiliconLinux,
            total_vram_mb: Some(16384),
            free_vram_mb: None,
            tier: HardwareTier::Tier1EntryGpu,
        };
        // Cohere-like model: RAM 1900 > VRAM 1800, floor 2560 -> needs 4460 MB total.
        let decision = profile.check_model_fit_with_available(1900, Some(1800), 2560, 4400);
        assert!(matches!(decision, LoadFitDecision::FallbackCpu { .. }));
    }
}
