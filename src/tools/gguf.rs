use anyhow::{Context, Result};
use candle_core::DType;
use ndarray::{Array1, Array2};

use crate::domain::report::{GgufConvertReport, GgufEditReport, GgufReport};
use crate::infra::abliterate::{project, weight_at};
use crate::infra::gguf;
use crate::infra::paths::{atomic_publish, confine_input, confine_output};
use crate::infra::weights;
use crate::tools::SurgeryContext;

pub fn gguf_inspect(ctx: &SurgeryContext, path: &str) -> Result<GgufReport> {
    let started = std::time::Instant::now();
    let path = confine_input(path, ctx.root())?;
    let mut gguf = gguf::open(&path)?;
    let names = gguf.names();
    let mut dtypes: std::collections::BTreeMap<String, usize> = Default::default();
    for name in &names {
        *dtypes.entry(format!("{:?}", gguf.info(name).ggml_dtype)).or_insert(0) += 1;
    }
    let sample_name = names
        .iter()
        .find(|n| gguf.info(n).shape.elem_count() <= 100_000_000)
        .expect("sample tensor")
        .clone();
    let sample = gguf.tensor_f16(&sample_name)?;
    let values = sample.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let sample_finite = values.iter().all(|x| x.is_finite());
    Ok(GgufReport {
        ok: true,
        path: path.display().to_string(),
        tensors: names.len(),
        dtypes: dtypes.into_iter().collect(),
        sample: format!("{sample_name} {:?}", gguf.info(&sample_name).shape.dims()),
        sample_finite,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

pub fn gguf_to_f16(ctx: &SurgeryContext, path: &str, out: &str) -> Result<GgufConvertReport> {
    let started = std::time::Instant::now();
    let path = confine_input(path, ctx.root())?;
    let mut gguf = gguf::open(&path)?;
    let names = gguf.names();
    let plan = plan_shards(&gguf, &names, ctx.config.max_shard_bytes);
    let total = plan.len();
    let out_dir = ctx.root().join(out);
    confine_output(&out_dir.join("model.safetensors"), ctx.root())?;
    let mut weight_map = std::collections::BTreeMap::new();
    let mut total_bytes = 0u64;
    for (i, shard) in plan.iter().enumerate() {
        let mut entries = Vec::with_capacity(shard.len());
        for name in shard {
            let (shape, data) = gguf.tensor_f16_bytes(name)?;
            total_bytes += data.len() as u64;
            entries.push((name.clone(), shape, data));
        }
        let bytes = weights::serialize_entries(&entries)?;
        let file = shard_name(i, total);
        let dest = confine_output(&out_dir.join(&file), ctx.root())?;
        weights::publish_file(&bytes, &dest)?;
        for name in shard {
            weight_map.insert(name.clone(), file.clone());
        }
    }
    let result_path = write_index(&out_dir, total, total_bytes, weight_map)?;
    Ok(GgufConvertReport {
        ok: true,
        path: result_path.display().to_string(),
        tensors: names.len(),
        shards: total,
        total_bytes,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

pub fn gguf_edit(
    ctx: &SurgeryContext,
    path: &str,
    out: &str,
    direction: &str,
    sign: f64,
    max_weight: f64,
    max_weight_position: f64,
    min_weight: f64,
    min_weight_distance: f64,
) -> Result<GgufEditReport> {
    let started = std::time::Instant::now();
    let path = confine_input(path, ctx.root())?;
    let direction_path = confine_input(direction, ctx.root())?;
    let text = std::fs::read_to_string(&direction_path).with_context(|| format!("read {}", direction_path.display()))?;
    let directions: Vec<Vec<f64>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|s| s.trim().parse::<f64>().expect("direction value")).collect())
        .collect();
    let n_layers = directions.len();
    assert!(n_layers > 0, "empty direction");
    let mut gguf = gguf::open(&path)?;
    let names = gguf.names();
    let plan = plan_shards(&gguf, &names, ctx.config.max_shard_bytes);
    let total = plan.len();
    let out_dir = ctx.root().join(out);
    confine_output(&out_dir.join("model.safetensors"), ctx.root())?;
    let mut weight_map = std::collections::BTreeMap::new();
    let mut total_bytes = 0u64;
    let mut edited = 0usize;
    for (i, shard) in plan.iter().enumerate() {
        let mut entries = Vec::with_capacity(shard.len());
        for name in shard {
            let target = name.ends_with("attn_out.weight") || name.ends_with("attn_output.weight") || name.ends_with("ffn_down.weight");
            let (shape, data) = if target {
                let idx = name.find("blk.").expect("blk segment");
                let layer: usize = name[idx + 4..].split('.').next().expect("layer").parse().expect("layer index");
                assert!(layer < n_layers, "layer {layer} out of direction range");
                let (shape, values) = gguf.tensor_f32(name)?;
                assert_eq!(shape.len(), 2, "target tensor dims on {name}");
                let (rows, cols) = (shape[0], shape[1]);
                let dim = directions[layer].len();
                assert!(rows == dim || cols == dim, "direction dim mismatch on {name}");
                let transposed = cols == dim && rows != dim;
                let matrix = Array2::from_shape_vec((rows, cols), values.into_iter().map(|x| x as f64).collect()).expect("matrix");
                let matrix = if transposed { matrix.reversed_axes().to_owned() } else { matrix };
                let vector = Array1::from_vec(directions[layer].clone());
                let lambda = weight_at(layer, n_layers, max_weight, max_weight_position, min_weight, min_weight_distance);
                let edited_matrix = project(&matrix, &vector, lambda, sign);
                let edited_matrix = if transposed { edited_matrix.reversed_axes().to_owned() } else { edited_matrix };
                edited += 1;
                (shape, array_to_f16(&edited_matrix))
            } else {
                gguf.tensor_f16_bytes(name)?
            };
            total_bytes += data.len() as u64;
            entries.push((name.clone(), shape, data));
        }
        let bytes = weights::serialize_entries(&entries)?;
        let file = shard_name(i, total);
        let dest = confine_output(&out_dir.join(&file), ctx.root())?;
        weights::publish_file(&bytes, &dest)?;
        for name in shard {
            weight_map.insert(name.clone(), file.clone());
        }
    }
    let result_path = write_index(&out_dir, total, total_bytes, weight_map)?;
    Ok(GgufEditReport {
        ok: true,
        path: result_path.display().to_string(),
        tensors: names.len(),
        edited,
        shards: total,
        total_bytes,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

fn plan_shards(gguf: &gguf::Gguf, names: &[String], max_shard_bytes: u64) -> Vec<Vec<String>> {
    let mut plan: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut cur_size = 0u64;
    for name in names {
        let size = gguf.info(name).shape.elem_count() as u64 * 2;
        if !cur.is_empty() && cur_size + size > max_shard_bytes {
            plan.push(std::mem::take(&mut cur));
            cur_size = 0;
        }
        cur.push(name.clone());
        cur_size += size;
    }
    if !cur.is_empty() {
        plan.push(cur);
    }
    plan
}

fn shard_name(index: usize, total: usize) -> String {
    if total == 1 {
        "model.safetensors".to_string()
    } else {
        format!("model-{:05}-of-{:05}.safetensors", index + 1, total)
    }
}

fn write_index(out_dir: &std::path::Path, total: usize, total_bytes: u64, weight_map: std::collections::BTreeMap<String, String>) -> Result<std::path::PathBuf> {
    if total == 1 {
        return Ok(out_dir.join("model.safetensors"));
    }
    let index = serde_json::json!({ "metadata": { "total_size": total_bytes }, "weight_map": weight_map });
    let index_path = out_dir.join("model.safetensors.index.json");
    let tmp = index_path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(&index)?).with_context(|| format!("write {}", tmp.display()))?;
    atomic_publish(&tmp, &index_path)?;
    Ok(index_path)
}

fn array_to_f16(matrix: &Array2<f64>) -> Vec<u8> {
    let mut out = Vec::with_capacity(matrix.len() * 2);
    for value in matrix.iter() {
        out.extend_from_slice(&weights::f32_to_f16(*value as f32).to_le_bytes());
    }
    out
}
