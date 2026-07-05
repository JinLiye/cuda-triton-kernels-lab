# LayerNorm

This section starts with a forward-only Triton LayerNorm.

The forward pass computes per row:

```text
mean = mean(x)
var = mean((x - mean)^2)
rstd = 1 / sqrt(var + eps)
y = (x - mean) * rstd * weight + bias
```

It also saves `mean` and `rstd`, which are the intermediate tensors needed by a
future backward pass.

## Run

```bash
python3 layernorm.py
```

## Benchmark

```bash
python3 layernorm.py --benchmark --no-plot
```
