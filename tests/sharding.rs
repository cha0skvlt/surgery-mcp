use surgery_mcp::infra::weights::{load_dir, save_dir, Dtype, Tensor, Weights};
use tempfile::tempdir;

#[test]
fn sharded_save_and_reload() {
    let root = tempdir().unwrap();
    let src = root.path().join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(src.join("config.json"), b"{}").unwrap();

    let mut map = Weights::new();
    for i in 0..3 {
        map.insert(format!("t{i}"), Tensor { shape: vec![4, 4], dtype: Dtype::F32, data: vec![0u8; 4 * 4 * 4] });
    }

    let out = root.path().join("out");
    let path = save_dir(&map, &out, root.path(), &src, 100).unwrap();
    assert!(path.to_string_lossy().ends_with("model.safetensors.index.json"));

    let shards = std::fs::read_dir(&out).unwrap().filter(|e| {
        let p = e.as_ref().unwrap().path();
        p.extension().and_then(|x| x.to_str()) == Some("safetensors")
    }).count();
    assert_eq!(shards, 3);
    assert!(out.join("config.json").exists());

    let reloaded = load_dir(&out).unwrap();
    assert_eq!(reloaded.len(), 3);
}
