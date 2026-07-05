# Triton Programming

This section contains small Triton kernels for learning GPU operator authoring
from Python.

## Environment

The Docker image installs:

```text
torch
triton
```

Verify inside the container:

```bash
python3 -c "import torch, triton; print(torch.__version__); print(triton.__version__); print(torch.cuda.is_available())"
```

## Run

```bash
cd 02-triton-programming/01-vector-add
python3 vector_add.py
```

## Benchmark

```bash
cd 02-triton-programming/01-vector-add
python3 benchmark_vector_add.py
```

The benchmark compares `torch.add(..., out=...)` and the Triton kernel across
different vector sizes. It reports effective memory bandwidth in GB/s.
