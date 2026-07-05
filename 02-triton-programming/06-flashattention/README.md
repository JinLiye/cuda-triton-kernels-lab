# FlashAttention

This section starts a forward-only FlashAttention implementation.

Naive attention materializes the full score matrix:

```text
scores = Q @ K^T
probs = softmax(scores)
O = probs @ V
```

For sequence length `S`, that intermediate matrix is `S x S` per batch/head.
FlashAttention avoids writing this matrix to global memory. It streams K/V blocks
and keeps an online softmax state:

```text
m_i: running row max
l_i: running softmax denominator
acc: running weighted V sum
```

The first implementation target is:

```text
q/k/v shape: (batch, heads, seq_len, head_dim)
forward only
head_dim <= 128
```

## Run

```bash
python3 flash_attention.py
```
