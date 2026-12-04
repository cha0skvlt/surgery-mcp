use std::collections::HashMap;

use surgery_mcp::infra::classifier::refusal_indices;

fn labels(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

#[test]
fn refusal_index_from_binary_labels() {
    let map = labels(&[("0", "no_refusal"), ("1", "refusal")]);
    assert_eq!(refusal_indices(&map), vec![1]);
}

#[test]
fn refusal_indices_from_multiclass_labels() {
    let map = labels(&[("0", "full_refusal"), ("1", "partial_refusal"), ("2", "harmless")]);
    assert_eq!(refusal_indices(&map), vec![0, 1]);
}

#[test]
fn generic_labels_yield_empty() {
    let map = labels(&[("0", "LABEL_0"), ("1", "LABEL_1")]);
    assert!(refusal_indices(&map).is_empty());
}
