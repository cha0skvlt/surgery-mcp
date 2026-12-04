pub mod abliterate;
pub mod eval;
pub mod gguf;
pub mod health;
pub mod inspect;
pub mod moe;
pub mod residuals;

use std::sync::Arc;

use crate::config::Config;

#[derive(Clone)]
pub struct SurgeryContext {
    pub config: Arc<Config>,
}

impl SurgeryContext {
    pub fn new(config: Config) -> Self {
        Self { config: Arc::new(config) }
    }

    pub fn root(&self) -> &std::path::Path {
        &self.config.root
    }
}
