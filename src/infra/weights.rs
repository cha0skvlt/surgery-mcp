use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ndarray::Array2;
use safetensors::{Dtype as StDtype, SafeTensors};

use crate::infra::paths::{atomic_publish, confine_output};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dtype {
    BF16,
    F16,
    F32,
}

#[derive(Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub data: Vec<u8>,
}

pub type Weights = HashMap<String, Tensor>;

fn dtype_of(d: StDtype) -> Dtype {
    match d {
        StDtype::BF16 => Dtype::BF16,
        StDtype::F16 => Dtype::F16,
        StDtype::F32 => Dtype::F32,
        other => panic!("unsupported safetensors dtype {other:?}"),
    }
}

fn st_dtype(d: Dtype) -> StDtype {
    match d {
        Dtype::BF16 => StDtype::BF16,
        Dtype::F16 => StDtype::F16,
        Dtype::F32 => StDtype::F32,
    }
}

pub fn load_dir(dir: &Path) -> Result<Weights> {
    let mut map = HashMap::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read dir {}", dir.display()))? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            continue;
        }
        let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes).with_context(|| format!("parse {}", path.display()))?;
        for (name, view) in st.tensors() {
            map.insert(
                name.to_string(),
                Tensor { shape: view.shape().to_vec(), dtype: dtype_of(view.dtype()), data: view.data().to_vec() },
            );
        }
    }
    Ok(map)
}

pub fn save_dir(map: &Weights, out: &Path, root: &Path, src: &Path) -> Result<PathBuf> {
    let dest = confine_output(&out.join("model.safetensors"), root)?;
    let tmp = dest.with_extension("tmp");
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    let mut owned: Vec<Vec<u8>> = Vec::with_capacity(keys.len());
    for k in &keys {
        owned.push(map[*k].data.clone());
    }
    let tensors: Vec<(String, safetensors::tensor::TensorView)> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let t = &map[*k];
            Ok::<_, anyhow::Error>(((*k).clone(), safetensors::tensor::TensorView::new(st_dtype(t.dtype), t.shape.clone(), &owned[i])?))
        })
        .collect::<Result<_>>()?;
    let serialized = safetensors::serialize(tensors, None).context("serialize safetensors")?;
    std::fs::write(&tmp, &serialized).with_context(|| format!("write {}", tmp.display()))?;
    atomic_publish(&tmp, &dest)?;
    let check = std::fs::read(&dest).with_context(|| format!("readback {}", dest.display()))?;
    SafeTensors::deserialize(&check).with_context(|| format!("readback parse {}", dest.display()))?;
    for aux in ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"] {
        let from = src.join(aux);
        if from.exists() {
            std::fs::copy(&from, out.join(aux)).with_context(|| format!("copy {aux}"))?;
        }
    }
    Ok(dest)
}

pub fn to_matrix(t: &Tensor) -> Array2<f64> {
    let (rows, cols) = match t.shape.as_slice() {
        [r, c] => (*r, *c),
        other => panic!("expected 2D tensor, got {other:?}"),
    };
    let mut arr = Array2::zeros((rows, cols));
    for i in 0..rows * cols {
        let value = match t.dtype {
            Dtype::BF16 => bf16_to_f32(u16::from_le_bytes([t.data[i * 2], t.data[i * 2 + 1]])) as f64,
            Dtype::F16 => f16_to_f32(u16::from_le_bytes([t.data[i * 2], t.data[i * 2 + 1]])) as f64,
            Dtype::F32 => f32::from_le_bytes([t.data[i * 4], t.data[i * 4 + 1], t.data[i * 4 + 2], t.data[i * 4 + 3]]) as f64,
        };
        arr[[i / cols, i % cols]] = value;
    }
    arr
}

pub fn write_matrix(t: &mut Tensor, arr: &Array2<f64>) {
    let cols = t.shape[1];
    let count = t.shape[0] * cols;
    let mut data = Vec::with_capacity(count * 2);
    for i in 0..count {
        let value = arr[[i / cols, i % cols]] as f32;
        match t.dtype {
            Dtype::BF16 => data.extend_from_slice(&f32_to_bf16(value).to_le_bytes()),
            Dtype::F16 => data.extend_from_slice(&f32_to_f16(value).to_le_bytes()),
            Dtype::F32 => data.extend_from_slice(&value.to_le_bytes()),
        }
    }
    t.data = data;
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    let rounded = b.wrapping_add(0x7fff + ((b >> 16) & 1));
    (rounded >> 16) as u16
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as u32;
    let value = if exp == 0 {
        (frac as f32 / 1024.0) * (2f32).powi(-14)
    } else if exp == 31 {
        if frac == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + frac as f32 / 1024.0) * (2f32).powi(exp - 15)
    };
    if sign == 1 { -value } else { value }
}

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;
    if exp == 0xff {
        return (sign << 15) | 0x7c00 | ((frac >> 13) as u16);
    }
    let mut e = exp - 127 + 15;
    let mut f = (frac >> 13) as u16;
    if e >= 31 {
        return (sign << 15) | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign << 15;
        }
        f |= 0x400;
        f >>= (14 - e) as u32;
        e = 1;
    }
    (sign << 15) | ((e as u16) << 10) | f
}
