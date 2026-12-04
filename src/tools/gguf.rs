use anyhow::Result;
use candle_core::DType;

use crate::domain::report::GgufReport;
use crate::infra::gguf;
use crate::infra::paths::confine_input;
use crate::tools::SurgeryContext;

pub fn gguf_inspect(ctx: &SurgeryContext, path: &str) -> Result<GgufReport> {
    let started = std::time::Instant::now();
    let path = confine_input(path, ctx.root())?;
    let mut gguf = gguf::open(&path)?;
    let names = gguf.names();
    let mut dtypes: std::collections::BTreeMap<String, usize> = Default::default();
    for name in &names {
        *dtypes.entry(format!("{:?}", gguf.info(name).ggml_dtype)).or_insert(0) += 1;
    }
    let sample_name = names
        .iter()
        .find(|n| gguf.info(n).shape.elem_count() <= 100_000_000)
        .expect("sample tensor")
        .clone();
    let sample = gguf.tensor_f16(&sample_name)?;
    let values = sample.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let sample_finite = values.iter().all(|x| x.is_finite());
    Ok(GgufReport {
        ok: true,
        path: path.display().to_string(),
        tensors: names.len(),
        dtypes: dtypes.into_iter().collect(),
        sample: format!("{sample_name} {:?}", gguf.info(&sample_name).shape.dims()),
        sample_finite,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}
