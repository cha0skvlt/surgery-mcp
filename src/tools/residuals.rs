use anyhow::{Context, Result};

use crate::domain::report::ResidualsReport;
use crate::infra::model;
use crate::infra::paths::{confine_input, confine_output};
use crate::tools::SurgeryContext;

pub fn residuals(ctx: &SurgeryContext, model: &str, prompts: &str, out: &str) -> Result<ResidualsReport> {
    let started = std::time::Instant::now();
    let dir = confine_input(model, ctx.root())?;
    let prompts_path = confine_input(prompts, ctx.root())?;
    let text = std::fs::read_to_string(&prompts_path).with_context(|| format!("read {}", prompts_path.display()))?;
    let pairs = parse_prompts(&text, &prompts_path.display().to_string())?;
    let mut loaded = model::load(&dir, &ctx.config.device)?;
    let rows = model::residuals(&mut loaded.model, &loaded.tokenizer, &dir, &pairs, ctx.config.batch_size)?;
    let out_path = confine_output(&ctx.root().join(out), ctx.root())?;
    let tmp = out_path.with_extension("tmp");
    let mut content = String::new();
    for row in &rows {
        content.push_str(&row.iter().map(|x| format!("{:.6}", x)).collect::<Vec<_>>().join(","));
        content.push('\n');
    }
    std::fs::write(&tmp, &content).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, &out_path).with_context(|| format!("rename {}", out_path.display()))?;
    Ok(ResidualsReport {
        ok: true,
        path: out_path.display().to_string(),
        n: rows.len(),
        dim: rows[0].len(),
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

pub fn parse_prompts(text: &str, source: &str) -> Result<Vec<(String, String)>> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            let line = i + 1;
            let v: serde_json::Value = serde_json::from_str(l).with_context(|| format!("{source}:{line}: invalid json: {l}"))?;
            let system = v.get("system").and_then(|x| x.as_str()).with_context(|| format!("{source}:{line}: missing string field 'system': {l}"))?.to_string();
            let user = v.get("user").and_then(|x| x.as_str()).with_context(|| format!("{source}:{line}: missing string field 'user': {l}"))?.to_string();
            Ok((system, user))
        })
        .collect()
}
