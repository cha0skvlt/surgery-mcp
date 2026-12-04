use surgery_mcp::infra::abliterate::{direction, project, weight_at};
use ndarray::{Array1, Array2};

#[test]
fn projection_removes_v_component() {
    let w = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let v = Array1::from_vec(vec![1.0, 0.0]);
    let out = project(&w, &v, 1.0, -1.0);
    assert!((out[[0, 0]] - 0.0).abs() < 1e-9);
    assert!((out[[0, 1]] - 0.0).abs() < 1e-9);
    assert!((out[[1, 0]] - 0.0).abs() < 1e-9);
    assert!((out[[1, 1]] - 1.0).abs() < 1e-9);
}

#[test]
fn direction_orthogonal_to_good() {
    let good = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 1.0, 0.0]).unwrap();
    let bad = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, 0.0, 1.0]).unwrap();
    let v = direction(&good, &bad).unwrap();
    let good_mean: Array1<f64> = good.mean_axis(ndarray::Axis(0)).unwrap();
    assert!(v.dot(&good_mean).abs() < 1e-9);
}

#[test]
fn weight_peak_at_position() {
    let peak = weight_at(16, 33, 1.0, 0.5, 0.0, 0.5);
    let edge = weight_at(0, 33, 1.0, 0.5, 0.0, 0.5);
    assert!((peak - 1.0).abs() < 1e-9);
    assert!(edge < peak);
}
