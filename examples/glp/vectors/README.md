# Test vector recipe

The LFM3-Omni-2B vector used for smoke tests is derived locally. `.glp` and
`.zmlh` files are gitignored here and are not committed.

Recipe: one capture pair, one last-token residual per layer.

| capture | prompt |
|---|---|
| `pos-1` | `The capital of France is` |
| `neg-1` | `The weather today is` |

```bash
bazel run //examples/llm -- --model=hf://LiquidAI/LFM3-Omni-2B \
  --prompt="The capital of France is" --dump-hidden=examples/glp/vectors/pos-1.zmlh
bazel run //examples/llm -- --model=hf://LiquidAI/LFM3-Omni-2B \
  --prompt="The weather today is" --dump-hidden=examples/glp/vectors/neg-1.zmlh
bazel run //examples/glp -- derive \
  --out=examples/glp/vectors/lfm3-omni-2b-pos-neg-l8-23.glp \
  --layers=8-23 --base-model=LiquidAI/LFM3-Omni-2B examples/glp/vectors
```

`alpha_default` stays at 1. The vector is a plumbing/steering test artefact,
not a safety or behavioural control; use `--glp-alpha` at load time to change
the dose.
