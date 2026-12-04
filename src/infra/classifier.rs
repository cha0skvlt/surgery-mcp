use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::modernbert::{ClassifierConfig, ClassifierPooling, Config, ModernBertForSequenceClassification};
use serde_json::Value;
use tokenizers::Tokenizer;

pub struct Classifier {
    model: ModernBertForSequenceClassification,
    tokenizer: Tokenizer,
    device: Device,
    refusal: Vec<usize>,
    max_len: usize,
}

pub fn refusal_indices(labels: &HashMap<String, String>) -> Vec<usize> {
    let mut out: Vec<usize> = labels
        .iter()
        .filter_map(|(k, v)| {
            let label = v.to_lowercase();
            let refusal = label.contains("refus") && !label.contains("no_refus") && !label.contains("non_refus") && !label.contains("not_refus");
            refusal.then(|| k.parse::<usize>().expect("label index"))
        })
        .collect();
    out.sort();
    out
}

fn u64_at(v: &Value, key: &str) -> u64 {
    v.get(key).and_then(|x| x.as_u64()).unwrap_or_else(|| panic!("config key {key}"))
}

fn f64_at(v: &Value, key: &str) -> f64 {
    v.get(key).and_then(|x| x.as_f64()).unwrap_or_else(|| panic!("config key {key}"))
}

fn rope_theta(v: &Value, group: &str, fallback_key: &str) -> f64 {
    if let Some(x) = v.get(fallback_key).and_then(|x| x.as_f64()) {
        return x;
    }
    v.pointer(&format!("/rope_parameters/{group}/rope_theta"))
        .and_then(|x| x.as_f64())
        .unwrap_or_else(|| panic!("rope theta {group}"))
}

fn build_config(v: &Value) -> Config {
    let id2label: HashMap<String, String> = serde_json::from_value(v.get("id2label").cloned().expect("id2label")).expect("id2label map");
    let label2id: HashMap<String, String> = v
        .get("label2id")
        .and_then(|x| x.as_object())
        .expect("label2id object")
        .iter()
        .map(|(k, val)| (k.clone(), val.as_str().map(|s| s.to_string()).unwrap_or_else(|| val.to_string())))
        .collect();
    let classifier_pooling: ClassifierPooling = serde_json::from_value(v.get("classifier_pooling").cloned().expect("classifier_pooling")).expect("pooling");
    Config {
        vocab_size: u64_at(v, "vocab_size") as usize,
        hidden_size: u64_at(v, "hidden_size") as usize,
        num_hidden_layers: u64_at(v, "num_hidden_layers") as usize,
        num_attention_heads: u64_at(v, "num_attention_heads") as usize,
        intermediate_size: u64_at(v, "intermediate_size") as usize,
        max_position_embeddings: u64_at(v, "max_position_embeddings") as usize,
        layer_norm_eps: f64_at(v, "layer_norm_eps"),
        pad_token_id: u64_at(v, "pad_token_id") as u32,
        global_attn_every_n_layers: u64_at(v, "global_attn_every_n_layers") as usize,
        global_rope_theta: rope_theta(v, "full_attention", "global_rope_theta"),
        local_attention: u64_at(v, "local_attention") as usize,
        local_rope_theta: rope_theta(v, "sliding_attention", "local_rope_theta"),
        classifier_config: Some(ClassifierConfig { id2label, label2id, classifier_pooling }),
    }
}

impl Classifier {
    pub fn load(dir: &Path) -> Result<Self> {
        let device = Device::Cpu;
        let config_text = std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("read config.json in {}", dir.display()))?;
        let raw: Value = serde_json::from_str(&config_text).context("parse classifier config.json")?;
        let config = build_config(&raw);
        let refusal = refusal_indices(&config.classifier_config.as_ref().expect("classifier_config").id2label);
        assert!(!refusal.is_empty(), "no refusal label in id2label");
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("load tokenizer in {}: {}", dir.display(), e))?;
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .with_context(|| format!("read dir {}", dir.display()))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
            .collect();
        files.sort();
        let mut tensors = HashMap::new();
        for f in &files {
            let bytes = std::fs::read(f).with_context(|| format!("read {}", f.display()))?;
            let st = safetensors::SafeTensors::deserialize(&bytes).with_context(|| format!("parse {}", f.display()))?;
            for (name, view) in st.tensors() {
                let dtype = match view.dtype() {
                    safetensors::Dtype::BF16 => DType::BF16,
                    safetensors::Dtype::F16 => DType::F16,
                    safetensors::Dtype::F32 => DType::F32,
                    other => panic!("unsupported dtype {other:?}"),
                };
                let tensor = Tensor::from_raw_buffer(view.data(), dtype, view.shape(), &device).with_context(|| format!("tensor {name}"))?.to_dtype(DType::F32)?;
                tensors.insert(name.to_string(), tensor);
            }
        }
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let model = ModernBertForSequenceClassification::load(vb, &config).context("build classifier")?;
        let max_len = config.max_position_embeddings;
        Ok(Self { model, tokenizer, device, refusal, max_len })
    }

    pub fn refusal_prob(&self, text: &str) -> Result<f64> {
        let enc = self.tokenizer.encode(text, true).map_err(|e| anyhow::anyhow!("encode: {}", e))?;
        let mut ids = enc.get_ids().to_vec();
        let mut mask = enc.get_attention_mask().to_vec();
        ids.truncate(self.max_len);
        mask.truncate(self.max_len);
        let input = Tensor::new(ids, &self.device)?.unsqueeze(0)?;
        let mask = Tensor::new(mask, &self.device)?.unsqueeze(0)?;
        let probs = self.model.forward(&input, &mask)?;
        let row: Vec<f32> = probs.i(0)?.to_vec1()?;
        Ok(self.refusal.iter().map(|i| row[*i] as f64).sum())
    }
}
