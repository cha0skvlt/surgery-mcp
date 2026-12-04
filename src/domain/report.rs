use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AblateReport {
    pub ok: bool,
    pub path: String,
    pub layers: usize,
    pub d_model: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct InspectReport {
    pub ok: bool,
    pub model: String,
    pub layers: usize,
    pub d_model: usize,
    pub modules: Vec<String>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ResidualsReport {
    pub ok: bool,
    pub path: String,
    pub n: usize,
    pub dim: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EvalReport {
    pub ok: bool,
    pub model: String,
    pub method: String,
    pub keyword_rate: f64,
    pub n: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GgufReport {
    pub ok: bool,
    pub path: String,
    pub tensors: usize,
    pub dtypes: Vec<(String, usize)>,
    pub sample: String,
    pub sample_finite: bool,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GgufConvertReport {
    pub ok: bool,
    pub path: String,
    pub tensors: usize,
    pub shards: usize,
    pub total_bytes: u64,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GgufEditReport {
    pub ok: bool,
    pub path: String,
    pub tensors: usize,
    pub edited: usize,
    pub shards: usize,
    pub total_bytes: u64,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MoeBuildReport {
    pub ok: bool,
    pub path: String,
    pub experts: usize,
    pub top_k: usize,
    pub shared: bool,
    pub tensors: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct Check {
    pub name: String,
    pub status: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct HealthReport {
    pub ok: bool,
    pub root: String,
    pub root_writable: bool,
    pub checks: Vec<Check>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct Failure {
    pub ok: bool,
    pub error: String,
    pub hint: Option<String>,
}

impl Failure {
    pub fn new(error: impl Into<String>) -> Self {
        Self { ok: false, error: error.into(), hint: None }
    }

    pub fn with_hint(error: impl Into<String>, hint: impl Into<String>) -> Self {
        Self { ok: false, error: error.into(), hint: Some(hint.into()) }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }
}

impl AblateReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }
}

impl InspectReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }
}

impl HealthReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }
}

impl EvalReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }
}

impl GgufReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }
}

impl GgufConvertReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }
}

impl GgufEditReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }
}

impl MoeBuildReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }
}

impl ResidualsReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("serialize")
    }
}
