# Test vectors

`lfm3-omni-2b-pos-neg-l8-23.glp` is a rank-1 GLP vector for
`LiquidAI/LFM3-Omni-2B` (text backbone, hidden 2048, 24 layers), steering
layers 8-23.

It was derived from one capture pair, one last-token residual per layer:

| capture | prompt |
|---|---|
| `pos-1` | `The capital of France is` |
| `neg-1` | `The weather today is` |

```bash
bazel run //examples/llm -- --model=hf://LiquidAI/LFM3-Omni-2B \
  --prompt="The capital of France is" --dump-hidden=/tmp/glp/pos-1.zmlh
bazel run //examples/llm -- --model=hf://LiquidAI/LFM3-Omni-2B \
  --prompt="The weather today is" --dump-hidden=/tmp/glp/neg-1.zmlh
bazel run //examples/glp -- derive --out=/tmp/glp/lfm3-omni-2b-pos-neg-l8-23.glp \
  --layers=8-23 --base-model=LiquidAI/LFM3-Omni-2B /tmp/glp
```

`alpha_default` stays at 1; the checked-in file is a steering plumbing test
artefact, not a safety or behavioural control. Use `--glp-alpha` at load time
to change the dose (for example `4.0`).
