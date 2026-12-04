use anyhow::{Context, Result};
use ndarray::Array3;

use crate::domain::report::AblateReport;
use crate::domain::spec::AblateSpec;
use crate::infra::abliterate::{direction_layers, project, weight_at};
use crate::infra::model;
use crate::infra::paths::confine_input;
use crate::infra::weights::{load_dir, save_dir, to_matrix, write_matrix};
use crate::tools::SurgeryContext;
use crate::tools::residuals::parse_prompts;

pub fn abliterate(ctx: &SurgeryContext, spec: &AblateSpec) -> Result<AblateReport> {
    let started = std::time::Instant::now();
    let dir = confine_input(&spec.model, ctx.root())?;
    let mut map = load_dir(&dir).with_context(|| format!("load {}", dir.display()))?;
    let good_path = confine_input(&spec.good, ctx.root())?;
    let bad_path = confine_input(&spec.bad, ctx.root())?;
    let good_text = std::fs::read_to_string(&good_path).with_context(|| format!("read {}", good_path.display()))?;
    let bad_text = std::fs::read_to_string(&bad_path).with_context(|| format!("read {}", bad_path.display()))?;
    let good_pairs = parse_prompts(&good_text, &good_path.display().to_string())?;
    let bad_pairs = parse_prompts(&bad_text, &bad_path.display().to_string())?;
    let mut loaded = model::load(&dir, &ctx.config.device)?;
    let good_rows = model::residuals(&mut loaded.model, &loaded.tokenizer, &dir, &good_pairs, ctx.config.batch_size)?;
    let bad_rows = model::residuals(&mut loaded.model, &loaded.tokenizer, &dir, &bad_pairs, ctx.config.batch_size)?;
    let n_layers = read_n_layers(&dir)?;
    let good = to_array3(&good_rows, n_layers)?;
    let bad = to_array3(&bad_rows, n_layers)?;
    let vs = direction_layers(&good, &bad)?;
    let d_model = vs[0].len();
    let targets = ["o_proj.weight", "down_proj.weight"];
    for (name, tensor) in map.iter_mut() {
        if !name.contains("layers.") || !targets.iter().any(|t| name.ends_with(t)) {
            continue;
        }
        let idx = name.find("layers.").expect("layers");
        let layer: usize = name[idx + 7..].split('.').next().expect("layer").parse().expect("layer index");
        let v = &vs[layer];
        assert_eq!(v.len(), tensor.shape[0], "direction dim mismatch on {name}");
        let lambda = weight_at(layer, n_layers, spec.max_weight, spec.max_weight_position, spec.min_weight, spec.min_weight_distance);
        let w = to_matrix(tensor);
        let w_prime = project(&w, v, lambda, spec.sign);
        write_matrix(tensor, &w_prime);
    }
    let out = ctx.root().join(&spec.out);
    let dest = save_dir(&map, &out, ctx.root(), &dir, ctx.config.max_shard_bytes)?;
    Ok(AblateReport {
        ok: true,
        path: dest.display().to_string(),
        layers: n_layers,
        d_model,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

fn read_n_layers(dir: &std::path::Path) -> Result<usize> {
    let text = std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("read config.json in {}", dir.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).context("parse config.json")?;
    Ok(v.get("num_hidden_layers").and_then(|x| x.as_u64()).expect("num_hidden_layers") as usize)
}

fn to_array3(rows: &[Vec<f64>], n_layers: usize) -> Result<Array3<f64>> {
    assert!(!rows.is_empty(), "empty residuals");
    let n = rows.len();
    let total = rows[0].len();
    assert!(rows.iter().all(|r| r.len() == total), "ragged residuals");
    anyhow::ensure!(total % n_layers == 0, "residual dim not divisible by layers");
    let d = total / n_layers;
    let mut arr = Array3::zeros((n, n_layers, d));
    for (i, row) in rows.iter().enumerate() {
        for l in 0..n_layers {
            for j in 0..d {
                arr[[i, l, j]] = row[l * d + j];
            }
        }
    }
    Ok(arr)
}
