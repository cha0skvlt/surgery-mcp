use std::path::PathBuf;

use figment::{Figment, providers::{Env, Serialized}};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub root: PathBuf,
    pub log: String,
    pub device: String,
    pub ablate_timeout_s: u64,
    pub batch_size: usize,
    pub max_shard_bytes: u64,
    #[serde(default)]
    pub classifier_dir: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            root: default_root(),
            log: "info".to_string(),
            device: "cpu".to_string(),
            ablate_timeout_s: 3600,
            batch_size: 8,
            max_shard_bytes: 5 * 1024 * 1024 * 1024,
            classifier_dir: None,
        }
    }
}

impl Config {
    pub fn load() -> anyhow::Result<Self> {
        let config: Config = Figment::from(Serialized::defaults(Self::default()))
            .merge(Env::prefixed("SURGERY_"))
            .extract()?;
        Ok(config)
    }

    pub fn tmp_dir(&self) -> PathBuf {
        self.root.join(".tmp")
    }
}

fn default_root() -> PathBuf {
    std::env::var("SURGERY_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("./surgery-out"))
}
