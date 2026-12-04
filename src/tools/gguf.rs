use anyhow::{Context, Result};
use candle_core::DType;

use crate::domain::report::{GgufConvertReport, GgufReport};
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
    let mut plan: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut cur_size: u64 = 0;
    for name in &names {
        let size = gguf.info(name).shape.elem_count() as u64 * 2;
        if !cur.is_empty() && cur_size + size > ctx.config.max_shard_bytes {
            plan.push(std::mem::take(&mut cur));
            cur_size = 0;
        }
        cur.push(name.clone());
        cur_size += size;
    }
    if !cur.is_empty() {
        plan.push(cur);
    }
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
        let file = if total == 1 { "model.safetensors".to_string() } else { format!("model-{:05}-of-{:05}.safetensors", i + 1, total) };
        let dest = confine_output(&out_dir.join(&file), ctx.root())?;
        weights::publish_file(&bytes, &dest)?;
        for name in shard {
            weight_map.insert(name.clone(), file.clone());
        }
    }
    let result_path = if total == 1 {
        out_dir.join("model.safetensors")
    } else {
        let index = serde_json::json!({ "metadata": { "total_size": total_bytes }, "weight_map": weight_map });
        let index_path = out_dir.join("model.safetensors.index.json");
        let tmp = index_path.with_extension("tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&index)?).with_context(|| format!("write {}", tmp.display()))?;
        atomic_publish(&tmp, &index_path)?;
        index_path
    };
    Ok(GgufConvertReport {
        ok: true,
        path: result_path.display().to_string(),
        tensors: names.len(),
        shards: total,
        total_bytes,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}
