use surgery_mcp::infra::weights::{to_matrix, write_matrix, Dtype, Tensor};
use ndarray::Array2;

fn bf16_tensor(rows: usize, cols: usize) -> Tensor {
    Tensor { shape: vec![rows, cols], dtype: Dtype::BF16, data: vec![0u8; rows * cols * 2] }
}

#[test]
fn bf16_roundtrip_preserves_values() {
    let mut t = bf16_tensor(2, 3);
    let values = Array2::from_shape_vec((2, 3), vec![0.0, 1.0, -1.0, 0.5, 100.0, -0.25]).unwrap();
    write_matrix(&mut t, &values);
    let back = to_matrix(&t);
    for (a, b) in values.iter().zip(back.iter()) {
        assert!((a - b).abs() <= a.abs() * 0.01, "{a} vs {b}");
    }
}

#[test]
fn bf16_identity_roundtrip_is_exact() {
    let mut t = bf16_tensor(1, 4);
    let values = Array2::from_shape_vec((1, 4), vec![0.0, 0.5, 2.0, 8.0]).unwrap();
    write_matrix(&mut t, &values);
    let back = to_matrix(&t);
    for (a, b) in values.iter().zip(back.iter()) {
        assert_eq!(*a, *b);
    }
}

#[test]
fn f32_roundtrip_is_exact() {
    let mut t = Tensor { shape: vec![2, 2], dtype: Dtype::F32, data: vec![0u8; 4 * 4] };
    let values = Array2::from_shape_vec((2, 2), vec![0.1, -3.25, 1e6, 0.0]).unwrap();
    write_matrix(&mut t, &values);
    let back = to_matrix(&t);
    for (a, b) in values.iter().zip(back.iter()) {
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }
}
