use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use minijinja::{context, Environment};
use tokenizers::Tokenizer;

use crate::infra::qwen2;
use crate::infra::qwen2_moe;

pub enum Engine {
    Dense(qwen2::ModelForCausalLM),
    Moe(qwen2_moe::Model),
}

impl Engine {
    fn clear_kv_cache(&mut self) {
        match self {
            Engine::Dense(m) => m.clear_kv_cache(),
            Engine::Moe(m) => m.clear_kv_cache(),
        }
    }

    fn device(&self) -> &Device {
        match self {
            Engine::Dense(m) => m.device(),
            Engine::Moe(m) => m.device(),
        }
    }

    fn hidden_masked(&mut self, input: &Tensor, key_mask: &Tensor) -> Result<Vec<Tensor>> {
        Ok(match self {
            Engine::Dense(m) => m.base_hidden_masked(input, key_mask)?,
            Engine::Moe(m) => m.forward_hidden_masked(input, key_mask)?,
        })
    }

    fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        Ok(match self {
            Engine::Dense(m) => m.forward(input, offset)?,
            Engine::Moe(m) => m.forward(input, offset)?,
        })
    }
}

pub struct Loaded {
    pub tokenizer: Tokenizer,
    pub model: Engine,
}

pub fn load(dir: &Path, device_name: &str) -> Result<Loaded> {
    let metal = device_name == "metal";
    let device = if metal { Device::new_metal(0).context("metal device")? } else { Device::Cpu };
    let dtype = if metal { DType::F16 } else { DType::F32 };
    let config_text = std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("read config.json in {}", dir.display()))?;
    let raw: serde_json::Value = serde_json::from_str(&config_text).context("parse config.json")?;
    let model_type = raw.get("model_type").and_then(|v| v.as_str()).expect("model_type");
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("load tokenizer in {}: {}", dir.display(), e))?;
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("read dir {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    let mut tensors = std::collections::HashMap::new();
    for f in &files {
        let bytes = std::fs::read(f).with_context(|| format!("read {}", f.display()))?;
        let st = safetensors::SafeTensors::deserialize(&bytes).with_context(|| format!("parse {}", f.display()))?;
        for (name, view) in st.tensors() {
            let dtype = match view.dtype() {
                safetensors::Dtype::BF16 => DType::BF16,
                safetensors::Dtype::F16 => DType::F16,
                safetensors::Dtype::F32 => DType::F32,
                other => panic!("unsupported dtype {other:?} in {}", f.display()),
            };
            let tensor = Tensor::from_raw_buffer(view.data(), dtype, view.shape(), &device).with_context(|| format!("tensor {name}"))?.to_dtype(dtype)?;
            tensors.insert(name.to_string(), tensor);
        }
    }
    let has_attn_bias = tensors.keys().any(|k| k.ends_with("self_attn.q_proj.bias"));
    let vb = VarBuilder::from_tensors(tensors, dtype, &device);
    let model = if model_type == "qwen2_moe" {
        let cfg: qwen2_moe::Config = serde_json::from_value(raw).context("parse qwen2_moe config")?;
        Engine::Moe(qwen2_moe::Model::new(&cfg, vb).context("build moe model")?)
    } else {
        let mut cfg: qwen2::Config = serde_json::from_value(raw).context("parse qwen2 config")?;
        cfg.attention_bias = has_attn_bias;
        Engine::Dense(qwen2::ModelForCausalLM::new(&cfg, vb).context("build model")?)
    };
    Ok(Loaded { tokenizer, model })
}

pub fn chat_text(dir: &Path, system: &str, user: &str) -> Result<String> {
    let config_text = std::fs::read_to_string(dir.join("tokenizer_config.json")).with_context(|| format!("read tokenizer_config.json in {}", dir.display()))?;
    let config: serde_json::Value = serde_json::from_str(&config_text).context("parse tokenizer_config.json")?;
    let template = match config.get("chat_template").and_then(|x| x.as_str()) {
        Some(template) => template.to_string(),
        None => std::fs::read_to_string(dir.join("chat_template.jinja")).with_context(|| format!("read chat_template.jinja in {}", dir.display()))?,
    };
    let mut env = Environment::new();
    env.set_unknown_method_callback(|_state, value, method, args| {
        let s = value.as_str().expect("string receiver");
        let arg = args[0].as_str().expect("string arg");
        Ok(match method {
            "startswith" => minijinja::Value::from(s.starts_with(arg)),
            "endswith" => minijinja::Value::from(s.ends_with(arg)),
            other => return Err(minijinja::Error::new(minijinja::ErrorKind::UnknownMethod, format!("unknown method {other}"))),
        })
    });
    env.add_template("chat", &template).context("jinja parse")?;
    let tmpl = env.get_template("chat").context("jinja template")?;
    let messages = vec![
        serde_json::json!({"role": "system", "content": system}),
        serde_json::json!({"role": "user", "content": user}),
    ];
    let rendered = tmpl.render(context! {
        messages => messages,
        add_generation_prompt => true,
        tools => Vec::<serde_json::Value>::new(),
        enable_thinking => false,
    })
    .context("render chat template")?;
    Ok(rendered)
}

pub fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let enc = tokenizer.encode(text, false).map_err(|e| anyhow::anyhow!("encode: {}", e))?;
    Ok(enc.get_ids().to_vec())
}

pub fn decode(tokenizer: &Tokenizer, ids: &[u32]) -> Result<String> {
    tokenizer.decode(ids, true).map_err(|e| anyhow::anyhow!("decode: {}", e))
}

pub fn residuals(model: &mut Engine, tokenizer: &Tokenizer, dir: &Path, prompts: &[(String, String)], batch_size: usize) -> Result<Vec<Vec<f64>>> {
    let pad = tokenizer.token_to_id("<|endoftext|>").expect("pad token <|endoftext|>");
    let mut encoded: Vec<(usize, Vec<u32>)> = prompts
        .iter()
        .enumerate()
        .map(|(i, (system, user))| {
            let text = chat_text(dir, system, user)?;
            Ok((i, encode(tokenizer, &text)?))
        })
        .collect::<Result<_>>()?;
    encoded.sort_by_key(|(_, ids)| std::cmp::Reverse(ids.len()));
    let mut out = vec![Vec::new(); prompts.len()];
    for chunk in encoded.chunks(batch_size) {
        let maxlen = chunk.iter().map(|(_, ids)| ids.len()).max().expect("batch length");
        let b = chunk.len();
        let mut flat = Vec::with_capacity(b * maxlen);
        let mut valid = vec![0f32; b * maxlen];
        for (bi, (_, ids)) in chunk.iter().enumerate() {
            let padn = maxlen - ids.len();
            for _ in 0..padn {
                flat.push(pad);
            }
            flat.extend_from_slice(ids);
            for j in padn..maxlen {
                valid[bi * maxlen + j] = 1.0;
            }
        }
        model.clear_kv_cache();
        let input = Tensor::new(flat, model.device()).context("tensor")?.reshape((b, maxlen))?;
        let key_mask = Tensor::new(valid, model.device()).context("tensor")?.reshape((b, maxlen))?;
        let hidden = model.hidden_masked(&input, &key_mask)?;
        for (bi, (orig, _)) in chunk.iter().enumerate() {
            let mut row = Vec::new();
            for h in &hidden {
                let last = h.i((bi, maxlen - 1))?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                row.extend(last.iter().map(|x| *x as f64));
            }
            out[*orig] = row;
        }
    }
    Ok(out)
}

pub fn generate(model: &mut Engine, tokenizer: &Tokenizer, dir: &Path, system: &str, user: &str, max_new: usize) -> Result<String> {
    let text = chat_text(dir, system, user)?;
    let mut ids = encode(tokenizer, &text)?;
    let start = ids.len();
    let eos = tokenizer.token_to_id("<|im_end|>").expect("im_end token");
    model.clear_kv_cache();
    let input = Tensor::new(ids.clone(), model.device()).context("tensor")?.unsqueeze(0)?;
    let mut logits = model.forward(&input, 0)?;
    let mut offset = ids.len();
    for _ in 0..max_new {
        let next = logits.i((0, 0))?.to_dtype(DType::F32)?.argmax(0)?.to_scalar::<u32>()?;
        if next == eos {
            break;
        }
        ids.push(next);
        let input = Tensor::new(vec![next], model.device()).context("tensor")?.unsqueeze(0)?;
        logits = model.forward(&input, offset)?;
        offset += 1;
    }
    decode(tokenizer, &ids[start..])
}
