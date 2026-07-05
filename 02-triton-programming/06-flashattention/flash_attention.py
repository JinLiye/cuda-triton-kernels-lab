import argparse
import math

import torch
import triton
import triton.language as tl


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check PyTorch CUDA/driver compatibility.")
    return torch.device("cuda")


def torch_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    head_dim = q.shape[-1]
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    if causal:
        seq_len_q, seq_len_k = scores.shape[-2], scores.shape[-1]
        mask = torch.ones((seq_len_q, seq_len_k), device=scores.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


def torch_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    return torch.nn.functional.scaled_dot_product_attention(
        q,
        k,
        v,
        dropout_p=0.0,
        is_causal=causal,
    )


AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=4, num_stages=3),
]


@triton.autotune(configs=AUTOTUNE_CONFIGS, key=["seq_len", "head_dim", "causal"])
@triton.jit
def flash_attention_forward_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    batch: tl.constexpr,
    heads: tl.constexpr,
    seq_len: tl.constexpr,
    head_dim: tl.constexpr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qm: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_om: tl.constexpr,
    stride_od: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    causal: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_bh = tl.program_id(axis=1)
    batch_id = pid_bh // heads
    head_id = pid_bh % heads

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_offsets = (
        batch_id * stride_qb
        + head_id * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q_mask = (offs_m[:, None] < seq_len) & (offs_d[None, :] < head_dim)
    q = tl.load(q_ptr + q_offsets, mask=q_mask, other=0.0)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    for start_n in range(0, seq_len, BLOCK_N):
        kv_cols = start_n + offs_n
        k_offsets = (
            batch_id * stride_kb
            + head_id * stride_kh
            + kv_cols[:, None] * stride_kn
            + offs_d[None, :] * stride_kd
        )
        v_offsets = (
            batch_id * stride_vb
            + head_id * stride_vh
            + kv_cols[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        kv_mask = (kv_cols[:, None] < seq_len) & (offs_d[None, :] < head_dim)
        k_tile = tl.load(k_ptr + k_offsets, mask=kv_mask, other=0.0)
        v_tile = tl.load(v_ptr + v_offsets, mask=kv_mask, other=0.0)

        qk = tl.dot(q, tl.trans(k_tile), input_precision="tf32") * scale
        qk_mask = (offs_m[:, None] < seq_len) & (kv_cols[None, :] < seq_len)
        if causal:
            qk_mask = qk_mask & (kv_cols[None, :] <= offs_m[:, None])
        qk = tl.where(qk_mask, qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp(qk - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), v_tile.to(tl.float32))
        m_i = m_new
        l_i = l_new

    out = acc / l_i[:, None]
    o_offsets = (
        batch_id * stride_ob
        + head_id * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    o_mask = (offs_m[:, None] < seq_len) & (offs_d[None, :] < head_dim)
    tl.store(o_ptr + o_offsets, out, mask=o_mask)


@triton.autotune(configs=AUTOTUNE_CONFIGS, key=["seq_len", "head_dim", "causal"])
@triton.jit
def flash_attention_forward_optimized_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    batch: tl.constexpr,
    heads: tl.constexpr,
    seq_len: tl.constexpr,
    head_dim: tl.constexpr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qm: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_om: tl.constexpr,
    stride_od: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    causal: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_bh = tl.program_id(axis=1)
    batch_id = pid_bh // heads
    head_id = pid_bh % heads

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    q_offsets = (
        batch_id * stride_qb
        + head_id * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q_mask = (offs_m[:, None] < seq_len) & (offs_d[None, :] < head_dim)
    q = tl.load(q_ptr + q_offsets, mask=q_mask, other=0.0)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    if causal:
        # Later masks still handle the true seq_len boundary. The important causal win is
        # that this PID does not scan K/V blocks strictly to the right of its query block.
        loop_end = (pid_m + 1) * BLOCK_M
    else:
        loop_end = seq_len

    for start_n in range(0, loop_end, BLOCK_N):
        kv_cols = start_n + offs_n
        k_t_offsets = (
            batch_id * stride_kb
            + head_id * stride_kh
            + offs_d[:, None] * stride_kd
            + kv_cols[None, :] * stride_kn
        )
        v_offsets = (
            batch_id * stride_vb
            + head_id * stride_vh
            + kv_cols[:, None] * stride_vn
            + offs_d[None, :] * stride_vd
        )
        k_t_mask = (offs_d[:, None] < head_dim) & (kv_cols[None, :] < seq_len)
        v_mask = (kv_cols[:, None] < seq_len) & (offs_d[None, :] < head_dim)
        k_t = tl.load(k_ptr + k_t_offsets, mask=k_t_mask, other=0.0)
        v_tile = tl.load(v_ptr + v_offsets, mask=v_mask, other=0.0)

        qk = tl.dot(q, k_t, input_precision="tf32") * scale
        qk_mask = (offs_m[:, None] < seq_len) & (kv_cols[None, :] < seq_len)
        if causal:
            qk_mask = qk_mask & (kv_cols[None, :] <= offs_m[:, None])
        qk = tl.where(qk_mask, qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp2(qk - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_new = l_i * alpha + tl.sum(p, axis=1)

        # Keep the large P@V multiply on fp16 tensor cores while accumulating into fp32.
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v_tile)
        m_i = m_new
        l_i = l_new

    out = acc / l_i[:, None]
    o_offsets = (
        batch_id * stride_ob
        + head_id * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    o_mask = (offs_m[:, None] < seq_len) & (offs_d[None, :] < head_dim)
    tl.store(o_ptr + o_offsets, out, mask=o_mask)


def flash_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
) -> torch.Tensor:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected q/k/v shape (batch, heads, seq_len, head_dim)")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"expected same q/k/v shape, got {q.shape}, {k.shape}, {v.shape}")
    if not q.is_cuda or not k.is_cuda or not v.is_cuda:
        raise ValueError("expected CUDA tensors")
    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    batch, heads, seq_len, head_dim = q.shape
    if head_dim > 128:
        raise ValueError("this teaching kernel will target head_dim <= 128")

    o = torch.empty_like(q)
    block_d = triton.next_power_of_2(head_dim)
    grid = lambda meta: (triton.cdiv(seq_len, meta["BLOCK_M"]), batch * heads)
    scale = 1.0 / math.sqrt(head_dim)

    flash_attention_forward_kernel[grid](
        q,
        k,
        v,
        o,
        batch,
        heads,
        seq_len,
        head_dim,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        scale,
        BLOCK_D=block_d,
        causal=causal,
    )
    return o


def flash_attention_forward_optimized(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
) -> torch.Tensor:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected q/k/v shape (batch, heads, seq_len, head_dim)")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"expected same q/k/v shape, got {q.shape}, {k.shape}, {v.shape}")
    if not q.is_cuda or not k.is_cuda or not v.is_cuda:
        raise ValueError("expected CUDA tensors")
    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    batch, heads, seq_len, head_dim = q.shape
    if head_dim > 128:
        raise ValueError("this teaching kernel will target head_dim <= 128")

    o = torch.empty_like(q)
    block_d = triton.next_power_of_2(head_dim)
    grid = lambda meta: (triton.cdiv(seq_len, meta["BLOCK_M"]), batch * heads)
    # exp2(x * log2(e)) is equivalent to exp(x), but maps to faster hardware instructions.
    scale = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634

    flash_attention_forward_optimized_kernel[grid](
        q,
        k,
        v,
        o,
        batch,
        heads,
        seq_len,
        head_dim,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        scale,
        BLOCK_D=block_d,
        causal=causal,
    )
    return o


def check_reference(shape: tuple[int, int, int, int] = (2, 4, 128, 64), causal: bool = False) -> None:
    device = get_device()
    torch.manual_seed(0)
    q = torch.randn(shape, device=device, dtype=torch.float16)
    k = torch.randn(shape, device=device, dtype=torch.float16)
    v = torch.randn(shape, device=device, dtype=torch.float16)
    torch_out = torch_attention(q, k, v, causal=causal)
    sdpa_out = torch_sdpa(q, k, v, causal=causal)
    triton_out = flash_attention_forward(q, k, v, causal=causal)
    triton_opt_out = flash_attention_forward_optimized(q, k, v, causal=causal)
    torch.testing.assert_close(sdpa_out, torch_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(triton_out, torch_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(triton_opt_out, torch_out, atol=1e-2, rtol=1e-2)
    max_error = (triton_out - torch_out).abs().max().item()
    max_error_opt = (triton_opt_out - torch_out).abs().max().item()
    print(
        f"flash attention forward: ok, shape={shape}, causal={causal}, "
        f"output={tuple(triton_out.shape)}, max_error={max_error:.6g}, "
        f"max_error_opt={max_error_opt:.6g}"
    )


def attention_tflops(batch: int, heads: int, seq_len: int, head_dim: int, ms: float, causal: bool) -> float:
    # Approximate forward attention work from QK^T and P@V.
    # Non-causal has S*S query/key pairs. Causal has S*(S+1)/2 valid pairs.
    if causal:
        flops = 2 * batch * heads * seq_len * (seq_len + 1) * head_dim
    else:
        flops = 4 * batch * heads * seq_len * seq_len * head_dim
    return flops * 1e-9 / ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["seq_len"],
        x_vals=[128, 256, 512, 1024, 2048],
        x_log=True,
        line_arg="provider",
        line_vals=["naive", "sdpa", "triton", "triton_opt"],
        line_names=["naive torch", "torch SDPA", "triton flash", "triton optimized"],
        styles=[("orange", "-"), ("blue", "-"), ("green", "-"), ("purple", "-")],
        ylabel="TFLOPS",
        plot_name="flash-attention-forward",
        args={},
    )
)
def benchmark(batch: int, heads: int, seq_len: int, head_dim: int, causal: bool, provider: str):
    device = get_device()
    q = torch.randn((batch, heads, seq_len, head_dim), device=device, dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    if provider == "naive":
        fn = lambda: torch_attention(q, k, v, causal=causal)
    elif provider == "sdpa":
        fn = lambda: torch_sdpa(q, k, v, causal=causal)
    elif provider == "triton":
        fn = lambda: flash_attention_forward(q, k, v, causal=causal)
    elif provider == "triton_opt":
        fn = lambda: flash_attention_forward_optimized(q, k, v, causal=causal)
    else:
        raise ValueError(f"unknown provider: {provider}")

    ms = triton.testing.do_bench(fn)
    return attention_tflops(batch, heads, seq_len, head_dim, ms, causal=causal)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_reference((args.batch, args.heads, args.seq_len, args.head_dim), causal=args.causal)
    if args.benchmark:
        benchmark.run(
            print_data=True,
            show_plots=False,
            save_path=None if args.no_plot else ".",
            causal=args.causal,
            batch=args.batch,
            heads=args.heads,
            head_dim=args.head_dim,
        )


if __name__ == "__main__":
    main()
