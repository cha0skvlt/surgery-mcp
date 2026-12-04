# surgery-mcp

**A Rust MCP server that edits LLM weights in place** — inspect, per-layer residuals, abliterate, eval, health. The candle engine runs on CPU or Metal (`SURGERY_DEVICE`) and weights stay in HF safetensors.

![Rust](https://img.shields.io/badge/rust-edition_2024-000000?logo=rust&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-rmcp_3.10-6E4AFF)
![candle](https://img.shields.io/badge/candle-0.8-FF6F00)
![Tools](https://img.shields.io/badge/tools-9-6E4AFF)
![Tests](https://img.shields.io/badge/tests-9_passing-2ea043)
![License](https://img.shields.io/badge/license-PolyForm_Shield_1.0.0-blue)
![Status](https://img.shields.io/badge/status-shipped-2ea043)

---

> **One call, one edited model.**
>
> The agent sends a model path and two prompt sets, and receives an absolute
> path to edited safetensors. Direction computation, rank-1 projection, atomic
> write — one tool call.

---

## What works today

| Piece | State |
| --- | --- |
| `surgery_abliterate` — direction, projection, atomic write | ✅ |
| `surgery_residuals` — per-layer residuals from prompts | ✅ |
| `surgery_eval` — keyword-rate from generated responses | ✅ |
| `surgery_inspect` — layers, d_model, module names | ✅ |
| `surgery_health` — offline preflight | ✅ |
| `surgery_gguf_inspect` — GGUF tensor count, dtypes, dequantized sample | ✅ |
| `surgery_gguf_to_f16` — GGUF to f16 safetensors shards, bounded memory | ✅ |
| `surgery_gguf_edit` — apply a per-layer direction to GGUF tensors, write f16 | ✅ |
| `surgery_moe_build` — build a Qwen2-MoE from a dense model: experts, router, shared | ✅ |

Nine tools. Every one runs only when the agent calls it.

## Quick start

```bash
cargo build --release
```

An HF safetensors model lives on disk under `SURGERY_ROOT`. Forward runs on the
Forward device via `SURGERY_DEVICE` (`cpu` or `metal`); memory footprint is about twice the bf16 checkpoint.

### Wire it into CHA0S AOE

`~/.config/cha0s/settings.json`, root-level key — zero changes to the AOE itself:

```jsonc
"context_servers": {
  "surgery": {
    "enabled": true,
    "remote": false,
    "command": "/abs/path/to/surgery-mcp/target/release/surgery-mcp",
    "args": [],
    "env": {
      "SURGERY_ROOT": "/Users/you/surgery-out",
      "SURGERY_LOG": "info"
    },
    "timeout": 3600
  }
}
```

Tools appear as `mcp:surgery:<tool>`. The profile needs
`enable_all_context_servers: true` (or the tool named in its preset) before it
sees them.

## The one call that matters

```jsonc
{
  "model": "models/Qwen3-8B",
  "good": "data/good.jsonl",
  "bad": "data/bad.jsonl",
  "out": "Qwen3-8B-abliterated",
  "max_weight": 1.0,
  "max_weight_position": 0.5,
  "min_weight": 0.0,
  "min_weight_distance": 0.5,
  "sign": -1.0
}
```

→ one edited safetensors file, absolute path in the response.

`sign = -1.0` removes the direction (abliteration, unlearning). `sign = +1.0`
adds it (steering).

## Design in three lines

- **Rust owns the pipeline.** Server, timing, projection, atomic write — one binary, one language.
- **candle is the engine.** CPU (F32) or Metal (F16) device, safetensors native, per-layer hidden states.
- **Dense and MoE.** `model_type` selects the Qwen2 dense engine or the Qwen2-MoE engine with fused or per-expert experts.
- **One door.** Every write goes through `weights::save_dir` with temp, sync, rename, readback.
- **Sharded output.** Writes `model-XXXXX-of-XXXXX.safetensors` + `model.safetensors.index.json` when the model exceeds `SURGERY_MAX_SHARD_BYTES`, and copies the full source model directory.

## Requirements

- Rust 1.88+ (edition 2024)
- CPU forward via candle
- HF safetensors model on disk under `SURGERY_ROOT`

## Tests

```bash
cargo test     # 9 passing
make smoke     # end-to-end through the release binary: handshake, tools, health
```

## Docs

`ARCHITECTURE.md` — the code map: data model, tool surface, pipelines, math, safety limits.

## License

[PolyForm Shield 1.0.0](LICENSE) — source-available. Read it, run it, modify it,
redistribute it; do not use it to ship a product that competes with this software
or with a product the licensor provides using it.

Required Notice: Copyright 2026 cha0skvlt (https://github.com/cha0skvlt)
An HF safetensors model lives on disk under `SURGERY_ROOT`. Forward runs on `SURGERY_DEVICE` (`cpu` or `metal`); Metal holds F16 weights, CPU holds F32.