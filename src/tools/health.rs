use candle_core::Device;

use crate::domain::report::{Check, HealthReport};
use crate::tools::SurgeryContext;

pub fn health(ctx: &SurgeryContext) -> HealthReport {
    let started = std::time::Instant::now();
    let mut checks = Vec::new();
    let root = ctx.root().to_path_buf();
    let root_exists = root.is_dir();
    checks.push(Check {
        name: "surgery_root.exists".to_string(),
        status: if root_exists { "OK" } else { "FAIL" }.to_string(),
        detail: root.display().to_string(),
    });
    let writable = if root_exists {
        let probe_path = root.join(".write-probe");
        let ok = std::fs::write(&probe_path, b"ok").is_ok();
        let _ = std::fs::remove_file(&probe_path);
        ok
    } else {
        false
    };
    checks.push(Check {
        name: "surgery_root.writable".to_string(),
        status: if writable { "OK" } else { "FAIL" }.to_string(),
        detail: if writable { "writes succeed".to_string() } else { "write failed under root".to_string() },
    });
    let device_ok = if ctx.config.device == "metal" { Device::new_metal(0).is_ok() } else { true };
    checks.push(Check {
        name: "candle.device".to_string(),
        status: if device_ok { "OK" } else { "FAIL" }.to_string(),
        detail: ctx.config.device.clone(),
    });
    HealthReport {
        ok: root_exists && writable && device_ok,
        root: root.display().to_string(),
        root_writable: writable,
        checks,
        elapsed_ms: started.elapsed().as_millis() as u64,
    }
}
