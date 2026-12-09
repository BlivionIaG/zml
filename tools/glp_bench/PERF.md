# LFM3-Omni-2B prefill / decode performance on zml

Machine: Apple Silicon, 48 GiB unified memory (14 CPU cores, Metal GPU).
Build: `./bazel.sh build -c opt --//platforms:metal=true //examples/llm:llm`.
Model: `LiquidAI/LFM3-Omni-2B` (bf16, text backbone only), greedy (`--topk=1`),
`--seqlen=64`, prompt "Teach me how TLS certificates work." (18 tokens).

## Measured (warm, after compile)

| platform / attention | prefill (18 tok) | decode (incremental, validated) | debug decode (recompute) |
|---|---:|---:|---:|
| CPU, 4 PJRT devices, stablehlo (debug build) | — | 6.5 tok/s | 8.7 tok/s |
| CPU, 1 PJRT device, stablehlo (opt) | 0.20 s / 91.8 tok/s | 6.9 tok/s | — |
| CPU, 4 PJRT devices, stablehlo (opt) | 0.17 s / 105.4 tok/s | ~6.5 tok/s | — |
| Metal, stablehlo | 0.06–0.08 s / 220–300 tok/s | 64.6–68.1 tok/s | — |
| **Metal, flash attention (auto)** | **0.06–0.08 s / 213–310 tok/s** | **62–67 tok/s** | 20–27 tok/s |

Prefill of a padded 64-position graph processes 63 real prompt tokens in
~0.05 s in the recompute path's later steps (~1.2k tok/s). The 18-token
figure is dominated by the static 64-position prefill shape.

Decode speedup vs the 6.5 tok/s CPU baseline: **~10x**. The incremental graph
is the validated default; `--recompute-decode` remains as a slow debug path.

## What changed

- **Metal backend**: the optimized build enables the Metal PJRT plugin
  (`--//platforms:metal=true`) and `Platform.auto` selects it. Flash
  attention (`flash_attention.metal`) is used for full/sliding attention;
  `--backend=stablehlo` remains the portable path. Decode is bandwidth
  bound: 66 tok/s x 4.3 GiB of bf16 weights ~= 284 GB/s.
- **`-c opt`**: host-side graph construction and runners; the previous
  default binary was a debug build.
- **`--platform=` and `--cpu-devices=`**: CPU runs defaulted to 4 PJRT
  devices, sharding the model and adding per-layer collectives. One CPU
  device is the default now; 4 devices only wins slightly on prefill.
- **Prefill logs tokens/s**; decode's conv/KV index buffers stay per-step
  (they are incremented and donated by the layer runner, so hoisting them
  corrupts step 2 onward).

## Correctness fixes found while optimizing

1. `ShortConv` decode rolled the **entire** conv cache once per layer, so
   every layer after the first saw a doubly-shifted window. Layer-1
   step-1 residual cosine vs the reference was 0.962; after rolling only
   the active layer's row it is 0.99999.
2. The decode token position was `all_tokens.len` (one past the fed token);
   it is now `len - 1`, matching the prefill's zero-based positions and the
   cache slot the token is written to.
3. Batch mode (`--prompts-file`) ignored `--recompute-decode` and
   `--decode-steps`; both are plumbed through now.
4. `--dump-hidden` could only capture the first prefill (`complete` gate);
   the flag is reset per run, so decode/later prefill passes can be
   compared (used to verify fix 1).
5. The two constant conv/KV index buffers had been hoisted out of the decode
   loop; the layer runner increments and donates them, so step 2 onward ran
   with out-of-range cache indices. Restored per-step, incremental decode is
   coherent ("TLS (Transport Layer Security) certificates..." at 62.6 tok/s).

Step-1 residual rows for incremental decode vs prefill agree to
`cos >= 0.99995` on every layer, and the incremental graph now matches the
recompute path's text. Recompute stays only as a debugging fallback.
