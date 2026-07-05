import argparse

import torch
import triton
import triton.language as tl


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check PyTorch CUDA/driver compatibility.")
    return torch.device("cuda")


@triton.jit
def dropout_kernel(
    x_ptr,
    y_ptr,
    n_elements: tl.constexpr,
    p: tl.constexpr,
    seed: tl.constexpr,
    block_size: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * block_size + tl.arange(0, block_size)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    random = tl.rand(seed, offsets)
    keep = random > p
    scale = 1.0 / (1.0 - p)
    y = tl.where(keep, x * scale, 0.0)
    tl.store(y_ptr + offsets, y, mask=mask)


def triton_dropout(
    x: torch.Tensor,
    p: float = 0.5,
    seed: int = 0,
    block_size: int = 1024,
) -> torch.Tensor:
    if not x.is_cuda:
        raise ValueError("expected a CUDA tensor")
    if not x.is_contiguous():
        x = x.contiguous()
    if not 0.0 <= p < 1.0:
        raise ValueError(f"dropout probability must be in [0, 1), got p={p}")

    y = torch.empty_like(x)
    n_elements = x.numel()
    grid = (triton.cdiv(n_elements, block_size),)
    dropout_kernel[grid](x, y, n_elements, p, seed, block_size)
    return y


def torch_dropout(x: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    return torch.nn.functional.dropout(x, p=p, training=True)


def check_correctness(n_elements: int = 1 << 20, p: float = 0.5) -> None:
    device = get_device()
    x = torch.ones(n_elements, device=device, dtype=torch.float32)
    y = triton_dropout(x, p=p, seed=1234)

    keep_ratio = (y != 0).float().mean().item()
    expected_keep_ratio = 1.0 - p
    mean_value = y.mean().item()

    print(f"keep_ratio: {keep_ratio:.4f}, expected: {expected_keep_ratio:.4f}")
    print(f"mean_value: {mean_value:.4f}, expected near: 1.0000")

    if abs(keep_ratio - expected_keep_ratio) > 0.02:
        raise AssertionError("dropout keep ratio is outside tolerance")
    if abs(mean_value - 1.0) > 0.05:
        raise AssertionError("inverted dropout mean is outside tolerance")


def gbps(n_elements: int, element_size: int, ms: float) -> float:
    # Dropout reads x and writes y. Random generation is compute-side work.
    bytes_moved = 2 * n_elements * element_size
    return bytes_moved * 1e-6 / ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["n_elements"],
        x_vals=[2**i for i in range(10, 27)],
        x_log=True,
        line_arg="provider",
        line_vals=["torch", "triton"],
        line_names=["torch dropout", "triton dropout"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="dropout-bandwidth",
        args={"p": 0.5},
    )
)
def benchmark(n_elements: int, p: float, provider: str):
    device = get_device()
    x = torch.randn(n_elements, device=device, dtype=torch.float32)

    if provider == "torch":
        fn = lambda: torch_dropout(x, p=p)
    elif provider == "triton":
        fn = lambda: triton_dropout(x, p=p, seed=1234)
    else:
        raise ValueError(f"unknown provider: {provider}")

    ms = triton.testing.do_bench(fn)
    return gbps(n_elements, x.element_size(), ms)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="Run dropout benchmark.")
    parser.add_argument("--n-elements", type=int, default=1 << 20)
    parser.add_argument("--p", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-plot", action="store_true", help="Print benchmark data without saving plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_correctness(args.n_elements, args.p)

    if args.benchmark:
        benchmark.run(print_data=True, show_plots=False, save_path=None if args.no_plot else ".")


if __name__ == "__main__":
    main()
