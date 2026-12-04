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

pub fn serialize_entries(entries: &[(String, Vec<usize>, Vec<u8>)]) -> Result<Vec<u8>> {
    let tensors: Vec<(String, safetensors::tensor::TensorView)> = entries
        .iter()
        .map(|(name, shape, data)| Ok::<_, anyhow::Error>((name.clone(), safetensors::tensor::TensorView::new(StDtype::F16, shape.clone(), data)?)))
        .collect::<Result<_>>()?;
    safetensors::serialize(tensors, None).context("serialize safetensors")
}

fn serialize_shard(map: &Weights, keys: &[&String]) -> Result<Vec<u8>> {
    let owned: Vec<Vec<u8>> = keys.iter().map(|k| map[*k].data.clone()).collect();
    let tensors: Vec<(String, safetensors::tensor::TensorView)> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let t = &map[*k];
            Ok::<_, anyhow::Error>(((*k).clone(), safetensors::tensor::TensorView::new(st_dtype(t.dtype), t.shape.clone(), &owned[i])?))
        })
        .collect::<Result<_>>()?;
    safetensors::serialize(tensors, None).context("serialize safetensors")
}

pub fn publish_file(bytes: &[u8], dest: &Path) -> Result<()> {
    let tmp = dest.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
    atomic_publish(&tmp, dest)?;
    let check = std::fs::read(dest).with_context(|| format!("readback {}", dest.display()))?;
    SafeTensors::deserialize(&check).with_context(|| format!("readback parse {}", dest.display()))?;
    Ok(())
}

pub fn save_dir(map: &Weights, out: &Path, root: &Path, src: &Path, max_shard_bytes: u64) -> Result<PathBuf> {
    let probe = confine_output(&out.join("model.safetensors"), root)?;
    let out_dir = probe.parent().expect("out parent").to_path_buf();
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    let mut shards: Vec<Vec<&String>> = Vec::new();
    let mut cur: Vec<&String> = Vec::new();
    let mut cur_size: u64 = 0;
    for k in &keys {
        let size = map[*k].data.len() as u64;
        if !cur.is_empty() && cur_size + size > max_shard_bytes {
            shards.push(std::mem::take(&mut cur));
            cur_size = 0;
        }
        cur.push(*k);
        cur_size += size;
    }
    if !cur.is_empty() {
        shards.push(cur);
    }
    if shards.len() == 1 {
        let dest = out_dir.join("model.safetensors");
        let bytes = serialize_shard(map, &shards[0])?;
        publish_file(&bytes, &dest)?;
        copy_aux(src, &out_dir)?;
        return Ok(dest);
    }
    let n = shards.len();
    let mut weight_map = std::collections::BTreeMap::new();
    for (i, shard) in shards.iter().enumerate() {
        let name = format!("model-{:05}-of-{:05}.safetensors", i + 1, n);
        let bytes = serialize_shard(map, shard)?;
        publish_file(&bytes, &out_dir.join(&name))?;
        for k in shard {
            weight_map.insert((*k).clone(), name.clone());
        }
    }
    let total_size: u64 = map.values().map(|t| t.data.len() as u64).sum();
    let index = serde_json::json!({ "metadata": { "total_size": total_size }, "weight_map": weight_map });
    let index_path = out_dir.join("model.safetensors.index.json");
    let index_bytes = serde_json::to_vec_pretty(&index).context("serialize index")?;
    let tmp = index_path.with_extension("tmp");
    std::fs::write(&tmp, &index_bytes).with_context(|| format!("write {}", tmp.display()))?;
    atomic_publish(&tmp, &index_path)?;
    copy_aux(src, &out_dir)?;
    Ok(index_path)
}

fn copy_aux(src: &Path, out_dir: &Path) -> Result<()> {
    for entry in std::fs::read_dir(src).with_context(|| format!("read dir {}", src.display()))? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).expect("file name");
        if name.ends_with(".safetensors") || name.ends_with(".index.json") || name.ends_with(".tmp") {
            continue;
        }
        std::fs::copy(&path, out_dir.join(name)).with_context(|| format!("copy {name}"))?;
    }
    Ok(())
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

pub fn f32_to_f16(value: f32) -> u16 {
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
