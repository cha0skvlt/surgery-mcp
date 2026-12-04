use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::domain::report::MoeBuildReport;
use crate::infra::paths::{atomic_publish, confine_input};
use crate::infra::weights::{load_dir, save_dir, Tensor, Weights};
use crate::tools::SurgeryContext;

pub fn moe_build(ctx: &SurgeryContext, source: &str, out: &str, experts: usize, top_k: usize, shared: bool) -> Result<MoeBuildReport> {
    let started = std::time::Instant::now();
    let src = confine_input(source, ctx.root())?;
    let map = load_dir(&src)?;
    let config_text = std::fs::read_to_string(src.join("config.json")).with_context(|| format!("read config.json in {}", src.display()))?;
    let mut config: Value = serde_json::from_str(&config_text).context("parse config.json")?;
    let hidden = config.get("hidden_size").and_then(|v| v.as_u64()).expect("hidden_size") as usize;
    let intermediate = config.get("intermediate_size").and_then(|v| v.as_u64()).expect("intermediate_size") as usize;
    let n_layers = config.get("num_hidden_layers").and_then(|v| v.as_u64()).expect("num_hidden_layers") as usize;
    let dtype = map.values().next().expect("tensor").dtype;
    let elem = match dtype {
        crate::infra::weights::Dtype::BF16 | crate::infra::weights::Dtype::F16 => 2,
        crate::infra::weights::Dtype::F32 => 4,
    };
    let zeros = |shape: &[usize]| vec![0u8; shape.iter().product::<usize>() * elem];
    let mut new_map = Weights::new();
    for (name, tensor) in &map {
        let mlp_projection = name.contains(".mlp.") && (name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") || name.ends_with("down_proj.weight"));
        if !mlp_projection {
            new_map.insert(name.clone(), tensor.clone());
        }
    }
    for layer in 0..n_layers {
        let prefix = format!("model.layers.{layer}.mlp");
        let gate = map.get(&format!("{prefix}.gate_proj.weight")).expect("gate_proj").clone();
        let up = map.get(&format!("{prefix}.up_proj.weight")).expect("up_proj").clone();
        let down = map.get(&format!("{prefix}.down_proj.weight")).expect("down_proj").clone();
        for expert in 0..experts {
            new_map.insert(format!("{prefix}.experts.{expert}.gate_proj.weight"), gate.clone());
            new_map.insert(format!("{prefix}.experts.{expert}.up_proj.weight"), up.clone());
            new_map.insert(format!("{prefix}.experts.{expert}.down_proj.weight"), down.clone());
        }
        new_map.insert(format!("{prefix}.gate.weight"), Tensor { shape: vec![experts, hidden], dtype, data: zeros(&[experts, hidden]) });
        if shared {
            new_map.insert(format!("{prefix}.shared_expert.gate_proj.weight"), gate.clone());
            new_map.insert(format!("{prefix}.shared_expert.up_proj.weight"), up.clone());
            new_map.insert(format!("{prefix}.shared_expert.down_proj.weight"), down.clone());
            new_map.insert(format!("{prefix}.shared_expert_gate.weight"), Tensor { shape: vec![1, hidden], dtype, data: zeros(&[1, hidden]) });
        }
    }
    config["model_type"] = json!("qwen2_moe");
    config["architectures"] = json!(["Qwen2MoeForCausalLM"]);
    config["num_experts"] = json!(experts);
    config["num_experts_per_tok"] = json!(top_k);
    config["moe_intermediate_size"] = json!(intermediate);
    config["shared_expert_intermediate_size"] = json!(if shared { intermediate } else { 0 });
    config["decoder_sparse_step"] = json!(1);
    config["norm_topk_prob"] = json!(true);
    config["max_window_layers"] = json!(n_layers);
    config["use_sliding_window"] = json!(false);
    config["sliding_window"] = config.get("max_position_embeddings").cloned().expect("max_position_embeddings");
    let out_dir = ctx.root().join(out);
    let dest = save_dir(&new_map, &out_dir, ctx.root(), &src, ctx.config.max_shard_bytes)?;
    let config_path = out_dir.join("config.json");
    let tmp = config_path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(&config)?).with_context(|| format!("write {}", tmp.display()))?;
    atomic_publish(&tmp, &config_path)?;
    Ok(MoeBuildReport {
        ok: true,
        path: dest.display().to_string(),
        experts,
        top_k,
        shared,
        tensors: new_map.len(),
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}
