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

    pub fn tensor_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let qtensor = self.content.tensor(&mut self.file, name, &Device::Cpu).with_context(|| format!("read tensor {name}"))?;
        let tensor = qtensor.dequantize(&Device::Cpu)?;
        let shape = tensor.dims().to_vec();
        let values = tensor.flatten_all()?.to_vec1::<f32>()?;
        Ok((shape, values))
    }

    pub fn tensor_f16_bytes(&mut self, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
        let qtensor = self.content.tensor(&mut self.file, name, &Device::Cpu).with_context(|| format!("read tensor {name}"))?;
        let tensor = qtensor.dequantize(&Device::Cpu)?;
        let shape = tensor.dims().to_vec();
        let values: Vec<f32> = tensor.flatten_all()?.to_vec1()?;
        let mut data = Vec::with_capacity(values.len() * 2);
        for value in values {
            data.extend_from_slice(&crate::infra::weights::f32_to_f16(value).to_le_bytes());
        }
        Ok((shape, data))
    }
}
