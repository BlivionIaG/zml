# GLP projective steering

GLP (GGUF Layer Projection, spec: <https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md>)
is a small control vector that changes a model's behaviour at inference time
without touching its weights. Each steered decoder layer carries one or more
unit directions, and the accumulated residual stream is projected onto their
orthogonal complement:

```
h <- h - sum_j alpha_j (h . d_j) d_j
```

`alpha_j = alpha_default * dir_scales[j] * layer_scales[L]`; `--glp-alpha`
replaces `alpha_default` only. The projection is computed in f32 and returns
the model's activation dtype.

## Contents

- `zml/glp/gguf.zig`: minimal GGUF v3 reader/writer (metadata scalars, strings,
  arrays skipped but bounds-checked; F32 tensors only).
- `zml/glp/spec.zig`: GLP container conformance. Refuses `glp.mode=add`
  (llama.cpp's additive control vectors), unknown modes, hooks other than
  `residual_stream_post_layer`, spec versions above 2 (v3 is the hc fold and
  must arm an attention writer too), non-contiguous subspaces, non-orthonormal
  rank-k bases, non-finite/zero directions, width/depth mismatches and
  `glp.layer_ids_zero_based` mismatches. `direction.N` applies at layer N;
  `direction.0` at the output of layer 0.
- `zml/glp/glp.zig`: the `apply` graph, a compiled `Kernel` for one hidden
  shape, and a per-session `Runtime` that holds one direction/alpha buffer per
  steered layer.
- `zml/glp/capture.zig`: `ZMLH` last-token residual captures used to derive
  vectors.
- `examples/glp`: `inspect`, `derive` and `smoke` tooling.

## Apply

The example model loop compiles the decoder layers as separate executables, so
steering runs between them: after layer `N`'s kernel, a small projection kernel
rewrites the hidden buffer and the next layer consumes it. Unsteered layers
have a null lookup entry and cost nothing.

```bash
bazel run //examples/llm -- \
  --model=hf://LiquidAI/LFM3-1.7B \
  --prompt="The capital of France is" \
  --glp=/path/to/vector.glp \
  --glp-alpha=2.0
```

## Derive a vector

Captures are one last-token residual row per decoder layer written as a small
binary (`ZMLH`). A paired run of positive/negative prompts gives a
difference-of-means direction per layer:

```bash
bazel run //examples/llm -- --model=<repo> --prompt="<positive>" \
  --dump-hidden=/tmp/pos-1.zmlh
bazel run //examples/llm -- --model=<repo> --prompt="<negative>" \
  --dump-hidden=/tmp/neg-1.zmlh
bazel run //examples/glp -- derive /tmp --out=/tmp/vector.glp --layers=8-23 \
  --base-model=<org/name> --contrast=positive-negative
bazel run //examples/glp -- inspect /tmp/vector.glp
```

`smoke` writes a deterministic orthonormal-basis vector for plumbing checks:

```bash
bazel run //examples/glp -- smoke --out=/tmp/vector.glp --width=2048 --layers=8-23
```

## Model support

`examples/llm` runs the text backbone of LFM3-Omni-2B (nested `text_config`,
`model.language_model.*` tensor prefix) through the LFM2 runtime, with the LFM3
additions: sandwich norms, per-head sigmoid attention gate, explicit
`head_dim`, per-layer-type RoPE (`rope_type: default|proportional` with its own
theta), `q_norm`/`k_norm` naming and `sliding_attention` layers.

Validated numerically against Transformers (`bfloat16`, last prompt token,
all 24 layers): LFM3-1.7B reaches cos >= 0.9996 and LFM3-Omni-2B (remote
`modeling_lfm3_omni.py`, text module) cos >= 0.9999 on layers 0-22, with the
same one-shot token sequence the runner builds. The last capture row is the
noisiest (0.97-0.99) and is not used for the comparison.

Limitations:

- The LFM runner is the only one wired for steering and capture; other models
  return `error.GlpSteeringUnsupportedModel`.
- Sliding-window layers need the stablehlo attention path, which builds an
  `O(seqlen^2)` mask. The flash-attention kernels have no local window and
  refuse one.
- Omni audio/vision encoders and the speech decoder are not implemented; only
  the text backbone runs.
- Additive (llama.cpp) control vectors are refused; export GLP-project vectors
  instead.

## Tests

```bash
bazel test //zml/glp:test
```

covers GGUF round-trips and malformed containers, every refusal above, scale
composition, layer-id propagation, and a numeric projection check on the CPU
XLA backend: the component along each direction is removed and the orthogonal
components are preserved.

A test vector derived from LFM3-Omni-2B captures is checked in at
`examples/glp/vectors/lfm3-omni-2b-pos-neg-l8-23.glp` (layers 8-23, rank 1,
alpha_default 1). It was derived from the two prompts in
`examples/glp/vectors/README.md`; it is a plumbing/steering test artefact, not
a behavioural or safety control. Running `--glp-alpha=4` changes the greedy
continuation of the baseline prompt, which is the end-to-end check.
