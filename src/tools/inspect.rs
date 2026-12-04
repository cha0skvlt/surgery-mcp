use std::io::Read;

use anyhow::{Context, Result};

use crate::domain::report::InspectReport;
use crate::infra::paths::confine_input;
use crate::tools::SurgeryContext;

pub fn inspect(ctx: &SurgeryContext, model: &str) -> Result<InspectReport> {
    let started = std::time::Instant::now();
    let dir = confine_input(model, ctx.root())?;
    let mut modules = Vec::new();
    for entry in std::fs::read_dir(&dir).with_context(|| format!("read dir {}", dir.display()))? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            continue;
        }
        let header = read_header(&path)?;
        for key in header.as_object().expect("header object").keys() {
            if key != "__metadata__" {
                modules.push(key.clone());
            }
        }
    }
    modules.sort();
    let layers = modules
        .iter()
        .filter_map(|m| {
            let idx = m.find("layers.")?;
            m[idx + 7..].split('.').next()?.parse::<usize>().ok()
        })
        .max()
        .expect("layers")
        + 1;
    let config_text = std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("read config.json in {}", dir.display()))?;
    let config: serde_json::Value = serde_json::from_str(&config_text).context("parse config.json")?;
    let d_model = config.get("hidden_size").and_then(|v| v.as_u64()).expect("hidden_size") as usize;
    Ok(InspectReport {
        ok: true,
        model: dir.display().to_string(),
        layers,
        d_model,
        modules,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

fn read_header(path: &std::path::Path) -> Result<serde_json::Value> {
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len).with_context(|| format!("read header len {}", path.display()))?;
    let mut buf = vec![0u8; u64::from_le_bytes(len) as usize];
    file.read_exact(&mut buf).with_context(|| format!("read header {}", path.display()))?;
    serde_json::from_slice(&buf).with_context(|| format!("parse header {}", path.display()))
}
