# surgery-mcp

**A weight-surgery server for open LLMs.** An agent points it at a model and a
task; it looks inside, edits the weights, and writes a new model. One binary,
one call per operation.

![MCP](https://img.shields.io/badge/MCP-server-6E4AFF)
![Tools](https://img.shields.io/badge/tools-9-6E4AFF)
![Tests](https://img.shields.io/badge/tests-10_passing-2ea043)
![License](https://img.shields.io/badge/license-PolyForm_Shield_1.0.0-blue)
![Status](https://img.shields.io/badge/status-shipped-2ea043)

---

> **Point at a model, name the change, get a new model.**
>
> The agent sends a model path and a task; the server returns an absolute path
> to the edited model. Every operation is one tool call.

---

## What it is

A model is a huge book of settings. `surgery-mcp` is the tool that opens the
book, finds the settings that shape a behaviour, changes them, and writes a new
book. The agent drives it; the server does the work.

## What it does

**Look inside a model.** Layers, size, parts. Know what you are working with
before touching it.

**See how a model reacts.** Ask a model a set of prompts and read its internal
reaction at every layer. This is the raw material for any targeted edit.

**Remove a behaviour.** Take a model that refuses, and remove the refusal. The
rest of the model — language, knowledge, reasoning — stays in place.

**Add or steer a behaviour.** Push a model toward a style or a habit: shorter
answers, tool use, a persona. The same mechanism, the other direction.

**Measure the result.** A built-in classifier scores refusals before and after,
so "the behaviour is gone" is a measured fact, not a guess.

**Check the setup.** One call confirms the workspace, the device, and that
everything needed is in place.

**Read Ollama / GGUF models.** Your local Ollama models are compressed files.
The server reads them, reports what is inside, and reads a sample to prove it is readable.
it is readable.

**Turn a compressed model into an editable one.** Convert a GGUF model into
plain f16 weights, ready for surgery.

**Edit weights inside a GGUF model.** Apply a learned change to the right weights and write a new f16 model, with the rest copied through.

**Work with mixture-of-experts models.** Models built as a team of specialists
are supported, both the common layouts.

**Build your own expert team.** Take a normal dense model and turn it into a
mixture-of-experts model: choose how many experts, how many are active, and
whether there is a shared expert.

**Run fast on Apple silicon.** The server uses the Apple GPU when asked, with
half-precision weights: several times faster than the CPU path, with a
negligible accuracy cost.

**Handle large models.** Big models are written in parts, so a single file size
never blocks the work.

## Verified on real models

| Capability | Result |
| --- | --- |
| Remove refusal on an 8B model | only the target layers changed; the model reloads and runs |
| Apple GPU, half precision | 4–5× faster than CPU; 0.18% deviation from the CPU result |
| Read a 16.5 GB Ollama model | 704 tensors; Q4_K, Q5_0, Q8_0 all decode; sample is finite |
| Convert GGUF to editable weights | 422 tensors in 714 ms |
| Edit weights inside a GGUF model | 46 tensors edited in 1424 ms; output reloads |
| Mixture-of-experts forward | runs on a real MoE model; reactions differ per prompt; no NaN |
| Build a MoE from a dense model | output matches the source model to 0.00002 |
| Large-model output | 16 parts plus an index; the model reloads |

## What it does not do yet

- Read internal reactions directly inside a compressed GGUF mixture-of-experts
  model. That path needs more work.
- Edit an arbitrary single tensor by name. Editing today goes through prepared
  operations: remove a behaviour, steer, edit a GGUF model, build a MoE.

## Quick start

```bash
cargo build --release
```

Set `SURGERY_ROOT` to the folder that holds your models and outputs. Set
`SURGERY_DEVICE` to `cpu` or `metal`.

### Wire it into CHA0S AOE

`~/.config/cha0s/settings.json`, root-level key:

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

Tools appear as `mcp:surgery:<tool>`.

## Requirements

- Rust 1.88+ (edition 2024)
- A model on disk under `SURGERY_ROOT`
- macOS with Apple silicon for the GPU path; any CPU otherwise

## Tests

```bash
cargo test     # 10 passing
make smoke     # end-to-end: handshake, all 9 tools, health
```

## License

[PolyForm Shield 1.0.0](LICENSE) — source-available. Read it, run it, modify it,
redistribute it; do not use it to ship a product that competes with this software
or with a product the licensor provides using it.

Required Notice: Copyright 2026 cha0skvlt (https://github.com/cha0skvlt)
**Edit weights inside a GGUF model.** Apply a learned change to the right weights and write a new f16 model, with the rest copied through.