//! surgery-mcp — universal weight-surgery MCP server.
//!
//! Rust owns the pipeline. The candle engine runs on the CPU device, weights
//! stay in HF safetensors, and every edit is a rank-1 projection written back
//! through one atomic door.

pub mod config;
pub mod domain;
pub mod infra;
pub mod tools;
