use anyhow::Result;
use ndarray::{Array2, Array1, Array3};

pub fn weight_at(
    layer: usize,
    n_layers: usize,
    max_weight: f64,
    max_weight_position: f64,
    min_weight: f64,
    min_weight_distance: f64,
) -> f64 {
    let pos = layer as f64 / (n_layers - 1).max(1) as f64;
    let dist = (pos - max_weight_position).abs();
    if dist >= min_weight_distance {
        min_weight
    } else {
        max_weight + (min_weight - max_weight) * (dist / min_weight_distance)
    }
}

pub fn project(w: &Array2<f64>, v: &Array1<f64>, lambda: f64, sign: f64) -> Array2<f64> {
    let row_norms: Array1<f64> = w.map_axis(ndarray::Axis(1), |row| row.iter().map(|x| x * x).sum::<f64>().sqrt());
    let w_norm = w / &row_norms.clone().insert_axis(ndarray::Axis(1));
    let vt_w = v.t().dot(&w_norm);
    let delta = sign * lambda * v.clone().insert_axis(ndarray::Axis(1)).dot(&vt_w.insert_axis(ndarray::Axis(0)));
    let w_prime = &w_norm + &delta;
    w_prime * &row_norms.insert_axis(ndarray::Axis(1))
}

pub fn direction(good: &Array2<f64>, bad: &Array2<f64>) -> Result<Array1<f64>> {
    let good_mean: Array1<f64> = good.mean_axis(ndarray::Axis(0)).unwrap();
    let bad_mean: Array1<f64> = bad.mean_axis(ndarray::Axis(0)).unwrap();
    let mut v = &bad_mean - &good_mean;
    let gg = good_mean.dot(&good_mean);
    assert!(gg > 0.0, "zero good mean");
    let vg = v.dot(&good_mean);
    v = v - &good_mean * (vg / gg);
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(norm > 0.0, "zero direction");
    Ok(v / norm)
}

pub fn direction_layers(good: &Array3<f64>, bad: &Array3<f64>) -> Result<Vec<Array1<f64>>> {
    let n_layers = good.dim().1;
    let mut out = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let g = good.index_axis(ndarray::Axis(1), l).to_owned();
        let b = bad.index_axis(ndarray::Axis(1), l).to_owned();
        out.push(direction(&g, &b)?);
    }
    Ok(out)
}
