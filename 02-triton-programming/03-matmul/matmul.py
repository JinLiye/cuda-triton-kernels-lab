import argparse

import torch
import triton
import triton.language as tl


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check PyTorch CUDA/driver compatibility.")
    return torch.device("cuda")


def torch_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(a, b)


@triton.jit
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(n, block_n)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    offs_k = tl.arange(0, block_k)

    # A[m,k] @ B[k,n]
    a_offsets = offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_offsets = offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k_start in range(0, k, block_k):
        k_mask = offs_k < k - k_start # (0,1,2,...,block_k-1) < k - [ 0 / 1 / 2 / 3 /... / block_k - 1
        a_mask = (offs_m[:, None] < m) & k_mask[None, :]
        b_mask = k_mask[:, None] & (offs_n[None, :] < n)

        a_tile = tl.load(a_ptr + a_offsets, mask=a_mask, other=0.0)
        b_tile = tl.load(b_ptr + b_offsets, mask=b_mask, other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision="tf32")

        a_offsets += block_k * stride_ak
        b_offsets += block_k * stride_bk

    c_offsets = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < m) & (offs_n[None, :] < n)
    tl.store(c_ptr + c_offsets, acc, mask=c_mask)


@triton.jit
def matmul_grouped_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_size_m: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(m, block_m)
    num_pid_n = tl.cdiv(n, block_n)
    num_pid_in_group = group_size_m * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_size_m
    group_size_m_actual = tl.minimum(num_pid_m - first_pid_m, group_size_m)

    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m_actual)
    pid_n = pid_in_group // group_size_m_actual

    offs_m = pid_m * block_m + tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    offs_k = tl.arange(0, block_k)

    a_offsets = offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_offsets = offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k_start in range(0, k, block_k):
        k_mask = offs_k < k - k_start
        a_mask = (offs_m[:, None] < m) & k_mask[None, :]
        b_mask = k_mask[:, None] & (offs_n[None, :] < n)

        a_tile = tl.load(a_ptr + a_offsets, mask=a_mask, other=0.0)
        b_tile = tl.load(b_ptr + b_offsets, mask=b_mask, other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision="ieee")

        a_offsets += block_k * stride_ak
        b_offsets += block_k * stride_bk

    c_offsets = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < m) & (offs_n[None, :] < n)
    tl.store(c_ptr + c_offsets, acc, mask=c_mask)


AUTOTUNE_CONFIGS = [
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=4),
]


@triton.autotune(configs=AUTOTUNE_CONFIGS, key=["m", "n", "k"])
@triton.jit
def matmul_autotuned_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(m, BLOCK_M)
    num_pid_n = tl.cdiv(n, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m_actual = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)

    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m_actual)
    pid_n = pid_in_group // group_size_m_actual

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_offsets = offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_offsets = offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, k, BLOCK_K):
        k_mask = offs_k < k - k_start
        a_mask = (offs_m[:, None] < m) & k_mask[None, :]
        b_mask = k_mask[:, None] & (offs_n[None, :] < n)

        a_tile = tl.load(a_ptr + a_offsets, mask=a_mask, other=0.0)
        b_tile = tl.load(b_ptr + b_offsets, mask=b_mask, other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision="ieee")

        a_offsets += BLOCK_K * stride_ak
        b_offsets += BLOCK_K * stride_bk

    c_offsets = offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < m) & (offs_n[None, :] < n)
    tl.store(c_ptr + c_offsets, acc, mask=c_mask)


def choose_meta(m: int, n: int, k: int) -> dict[str, int]:
    # Conservative starter values. Later we will tune these based on shape and GPU.
    return {
        "block_m": 16,
        "block_n": 16,
        "block_k": 32,
        "group_size_m": 8,
        "num_warps": 4,
        "num_stages": 3,
    }


def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"expected 2D tensors, got a={tuple(a.shape)}, b={tuple(b.shape)}")
    if not a.is_cuda or not b.is_cuda:
        raise ValueError("expected CUDA tensors")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"incompatible shapes: a={tuple(a.shape)}, b={tuple(b.shape)}")

    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()

    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    meta = choose_meta(m, n, k)
    grid = (triton.cdiv(m, meta["block_m"]) * triton.cdiv(n, meta["block_n"]),)

    matmul_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        meta["block_m"],
        meta["block_n"],
        meta["block_k"],
        num_warps=meta["num_warps"],
        num_stages=meta["num_stages"],
    )
    return c


def triton_matmul_grouped(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"expected 2D tensors, got a={tuple(a.shape)}, b={tuple(b.shape)}")
    if not a.is_cuda or not b.is_cuda:
        raise ValueError("expected CUDA tensors")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"incompatible shapes: a={tuple(a.shape)}, b={tuple(b.shape)}")

    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()

    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    meta = choose_meta(m, n, k)
    grid = (triton.cdiv(m, meta["block_m"]) * triton.cdiv(n, meta["block_n"]),)

    matmul_grouped_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        meta["block_m"],
        meta["block_n"],
        meta["block_k"],
        meta["group_size_m"],
        num_warps=meta["num_warps"],
        num_stages=meta["num_stages"],
    )
    return c


def triton_matmul_autotuned(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"expected 2D tensors, got a={tuple(a.shape)}, b={tuple(b.shape)}")
    if not a.is_cuda or not b.is_cuda:
        raise ValueError("expected CUDA tensors")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"incompatible shapes: a={tuple(a.shape)}, b={tuple(b.shape)}")

    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()

    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

    matmul_autotuned_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
    )
    return c


def check_correctness(shape: tuple[int, int, int] = (128, 256, 192)) -> None:
    device = get_device()
    m, n, k = shape
    a = torch.randn((m, k), device=device, dtype=torch.float32)
    b = torch.randn((k, n), device=device, dtype=torch.float32)

    torch_output = torch_matmul(a, b)
    triton_output = triton_matmul(a, b)
    triton_grouped_output = triton_matmul_grouped(a, b)
    triton_autotuned_output = triton_matmul_autotuned(a, b)
    torch.testing.assert_close(torch_output, triton_output, rtol=1e-1, atol=1e-1)
    torch.testing.assert_close(torch_output, triton_grouped_output, rtol=1e-1, atol=1e-1)
    torch.testing.assert_close(torch_output, triton_autotuned_output, rtol=1e-1, atol=1e-1)


def tflops(m: int, n: int, k: int, ms: float) -> float:
    flops = 2 * m * n * k
    return flops * 1e-9 / ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=[128, 256, 512, 1024, 2048, 4096, 8192],
        x_log=True,
        line_arg="provider",
        line_vals=["torch", "triton", "triton_grouped", "triton_autotuned"],
        line_names=["torch.matmul", "triton row-major", "triton grouped", "triton autotuned"],
        styles=[("blue", "-"), ("green", "-"), ("red", "-"), ("purple", "-")],
        ylabel="TFLOPS",
        plot_name="matmul-performance",
        args={},
    )
)
def benchmark(size: int, provider: str):
    device = get_device()
    m = n = k = size
    a = torch.randn((m, k), device=device, dtype=torch.float32)
    b = torch.randn((k, n), device=device, dtype=torch.float32)

    if provider == "torch":
        fn = lambda: torch_matmul(a, b)
    elif provider == "triton":
        fn = lambda: triton_matmul(a, b)
    elif provider == "triton_grouped":
        fn = lambda: triton_matmul_grouped(a, b)
    elif provider == "triton_autotuned":
        fn = lambda: triton_matmul_autotuned(a, b)
    else:
        raise ValueError(f"unknown provider: {provider}")

    ms = triton.testing.do_bench(fn)
    return tflops(m, n, k, ms)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="Run matmul benchmark.")
    parser.add_argument("--m", type=int, default=128)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--k", type=int, default=192)
    parser.add_argument("--no-plot", action="store_true", help="Print benchmark data without saving plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_correctness((args.m, args.n, args.k))
    print(f"correctness: ok, shape=({args.m}, {args.n}, {args.k})")
    if args.benchmark:
        benchmark.run(print_data=True, show_plots=False, save_path=None if args.no_plot else ".")


if __name__ == "__main__":
    main()
