use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use candle_core::quantized::gguf_file::{Content, TensorInfo};
use candle_core::{DType, Device, Tensor};

pub struct Gguf {
    pub content: Content,
    file: File,
    pub path: PathBuf,
}

pub fn open(path: &Path) -> Result<Gguf> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let content = Content::read(&mut file).with_context(|| format!("parse {}", path.display()))?;
    Ok(Gguf { content, file, path: path.to_path_buf() })
}

impl Gguf {
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.content.tensor_infos.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn info(&self, name: &str) -> &TensorInfo {
        self.content.tensor_infos.get(name).expect("tensor info")
    }

    pub fn tensor_f16(&mut self, name: &str) -> Result<Tensor> {
        let qtensor = self.content.tensor(&mut self.file, name, &Device::Cpu).with_context(|| format!("read tensor {name}"))?;
        Ok(qtensor.dequantize(&Device::Cpu)?.to_dtype(DType::F16)?)
    }
}
