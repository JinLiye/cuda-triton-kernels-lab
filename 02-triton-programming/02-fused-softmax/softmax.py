import argparse
import functools

import torch
import triton
import triton.language as tl


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check PyTorch CUDA/driver compatibility.")
    return torch.device("cuda")


def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    # This intentionally materializes intermediates. It is useful as a readable
    # baseline, but it performs more global-memory reads/writes than fused softmax.
    x_max = x.max(dim=1, keepdim=True).values
    numerator = torch.exp(x - x_max)
    denominator = numerator.sum(dim=1, keepdim=True)
    return numerator / denominator


@triton.jit
def softmax_kernel(
    x_ptr,
    y_ptr,
    n_rows: tl.constexpr,
    n_cols: tl.constexpr,
    input_row_stride: tl.constexpr,
    output_row_stride: tl.constexpr,
    block_size: tl.constexpr,
):
    row_id = tl.program_id(axis=0)
    row_step = tl.num_programs(axis=0)
    col_offsets = tl.arange(0, block_size)
    mask = col_offsets < n_cols

    # Persistent style: launch at most a multiple of SM count programs, and let
    # each program process rows row_id, row_id + row_step, ...
    for row in tl.range(row_id, n_rows, row_step):
        x_offsets = row * input_row_stride + col_offsets
        y_offsets = row * output_row_stride + col_offsets

        row_values = tl.load(x_ptr + x_offsets, mask=mask, other=-float("inf"))
        row_values = row_values - tl.max(row_values, axis=0)
        numerator = tl.exp(row_values)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator

        tl.store(y_ptr + y_offsets, softmax_output, mask=mask)


def choose_num_warps(block_size: int) -> int:
    if block_size < 2048:
        return 4
    if block_size < 4096:
        return 8
    return 16


def choose_num_programs(n_rows: int, device: torch.device) -> int:
    properties = torch.cuda.get_device_properties(device)
    num_sms = properties.multi_processor_count
    return min(n_rows, num_sms)


def choose_num_stages(device: torch.device) -> int:
    properties = torch.cuda.get_device_properties(device)
    sram_per_sm = getattr(
        properties,
        "shared_memory_per_multiprocessor",
        properties.shared_memory_per_block,
    )
    return 4 if sram_per_sm > 200000 else 2


def get_triton_device_properties(device: torch.device) -> dict:
    return triton.runtime.driver.active.utils.get_device_properties(device.index)


@functools.lru_cache(maxsize=None)
def get_occupancy_num_programs(
    device_index: int,
    n_rows: int,
    n_cols: int,
    input_row_stride: int,
    output_row_stride: int,
    dtype: torch.dtype,
    block_size: int,
    num_warps: int,
    num_stages: int,
) -> int:
    device = torch.device(f"cuda:{device_index}")
    properties = get_triton_device_properties(device)
    num_sms = properties["multiprocessor_count"]
    num_regs = properties["max_num_regs"]
    total_sram_per_sm = properties["max_shared_mem"]
    warp_size = properties["warpSize"]

    x = torch.empty((n_rows, n_cols), device=device, dtype=dtype)
    y = torch.empty_like(x)

    kernel = softmax_kernel.warmup(
        x,
        y,
        n_rows,
        n_cols,
        input_row_stride,
        output_row_stride,
        block_size,
        num_warps=num_warps,
        num_stages=num_stages,
        grid=(1,),
    )
    if hasattr(kernel, "_init_handles"):
        kernel._init_handles()

    n_regs = kernel.n_regs
    metadata = kernel.metadata
    if isinstance(metadata, dict):
        sram_needed_per_program = metadata.get("shared", 0)
    else:
        sram_needed_per_program = getattr(metadata, "shared", 0)
    reg_occupancy = num_regs // (n_regs * warp_size * num_warps)
    if sram_needed_per_program > 0:
        sram_occupancy = total_sram_per_sm // sram_needed_per_program
    else:
        sram_occupancy = reg_occupancy

    programs_per_sm = max(1, min(reg_occupancy, sram_occupancy))
    return min(n_rows, num_sms * programs_per_sm)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got shape={tuple(x.shape)}")
    if not x.is_cuda:
        raise ValueError("expected a CUDA tensor")
    if not x.is_contiguous():
        x = x.contiguous()

    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    if block_size > 131072:
        raise ValueError(f"n_cols={n_cols} is too large for this simple row-wise softmax")

    y = torch.empty_like(x)
    num_warps = choose_num_warps(block_size)
    num_stages = choose_num_stages(x.device)
    num_programs = choose_num_programs(n_rows, x.device)

    softmax_kernel[(num_programs,)](
        x,
        y,
        n_rows,
        n_cols,
        x.stride(0),
        y.stride(0),
        block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y


def triton_softmax_occupancy(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2:
        raise ValueError(f"expected a 2D tensor, got shape={tuple(x.shape)}")
    if not x.is_cuda:
        raise ValueError("expected a CUDA tensor")
    if not x.is_contiguous():
        x = x.contiguous()

    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    if block_size > 131072:
        raise ValueError(f"n_cols={n_cols} is too large for this simple row-wise softmax")

    y = torch.empty_like(x)
    num_warps = choose_num_warps(block_size)
    num_stages = choose_num_stages(x.device)
    num_programs = get_occupancy_num_programs(
        x.device.index or 0,
        n_rows,
        n_cols,
        x.stride(0),
        y.stride(0),
        x.dtype,
        block_size,
        num_warps,
        num_stages,
    )

    softmax_kernel[(num_programs,)](
        x,
        y,
        n_rows,
        n_cols,
        x.stride(0),
        y.stride(0),
        block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y


def check_correctness(shape: tuple[int, int] = (1823, 781)) -> None:
    device = get_device()
    x = torch.randn(shape, device=device, dtype=torch.float32)

    torch_output = torch.softmax(x, dim=1)
    triton_output = triton_softmax(x)
    triton_occupancy_output = triton_softmax_occupancy(x)

    torch.testing.assert_close(torch_output, triton_output, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(torch_output, triton_occupancy_output, rtol=1e-5, atol=1e-6)
    max_error = (torch_output - triton_output).abs().max().item()
    max_occupancy_error = (torch_output - triton_occupancy_output).abs().max().item()
    print(
        "correctness: ok, "
        f"shape={shape}, "
        f"max_error={max_error:.6g}, "
        f"max_occupancy_error={max_occupancy_error:.6g}"
    )


def gbps(n_rows: int, n_cols: int, element_size: int, ms: float) -> float:
    # Fused softmax reads x once and writes y once from global memory. The max,
    # exp, sum and division stay inside the kernel.
    bytes_moved = 2 * n_rows * n_cols * element_size
    return bytes_moved * 1e-6 / ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["n_cols"],
        x_vals=[2**i for i in range(5, 14)],
        x_log=True,
        line_arg="provider",
        line_vals=["torch", "naive", "triton", "triton_occupancy"],
        line_names=["torch.softmax", "naive torch", "triton simple", "triton occupancy"],
        styles=[("blue", "-"), ("orange", "-"), ("green", "-"), ("red", "-")],
        ylabel="GB/s",
        plot_name="softmax-bandwidth",
        args={"n_rows": 4096},
    )
)
def benchmark(n_rows: int, n_cols: int, provider: str):
    device = get_device()
    x = torch.randn((n_rows, n_cols), device=device, dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]

    if provider == "torch":
        fn = lambda: torch.softmax(x, dim=1)
    elif provider == "naive":
        fn = lambda: naive_softmax(x)
    elif provider == "triton":
        fn = lambda: triton_softmax(x)
    elif provider == "triton_occupancy":
        fn = lambda: triton_softmax_occupancy(x)
    else:
        raise ValueError(f"unknown provider: {provider}")

    ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=quantiles)
    return (
        gbps(n_rows, n_cols, x.element_size(), ms),
        gbps(n_rows, n_cols, x.element_size(), max_ms),
        gbps(n_rows, n_cols, x.element_size(), min_ms),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="Run bandwidth benchmark.")
    parser.add_argument("--n-rows", type=int, default=1823)
    parser.add_argument("--n-cols", type=int, default=781)
    parser.add_argument("--no-plot", action="store_true", help="Print benchmark data without saving plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_correctness((args.n_rows, args.n_cols))
    if args.benchmark:
        benchmark.run(print_data=True, show_plots=False, save_path=None if args.no_plot else ".")


if __name__ == "__main__":
    main()
