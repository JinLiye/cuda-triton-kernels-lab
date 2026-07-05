# Dropout

This section implements inverted dropout in Triton.

For each element:

```text
keep = rand() > p
y = keep ? x / (1 - p) : 0
```

The scale factor keeps the expected value unchanged during training.

## Run

```bash
python3 dropout.py
```

## Benchmark

```bash
python3 dropout.py --benchmark --no-plot
```
