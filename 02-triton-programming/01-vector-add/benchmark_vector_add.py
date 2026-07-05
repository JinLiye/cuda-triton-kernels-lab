import torch
import triton
import argparse

from vector_add import get_device, torch_vector_add, triton_vector_add


def gbps(n_elements: int, element_size: int, ms: float) -> float:
    # Vector add reads x/y and writes out.
    bytes_moved = 3 * n_elements * element_size
    return bytes_moved * 1e-6 / ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["n_elements"],
        x_vals=[2**i for i in range(10, 27)],
        x_log=True,
        line_arg="provider",
        line_vals=["torch", "triton"],
        line_names=["Torch", "Triton"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="vector-add-bandwidth",
        args={},
    )
)
def benchmark(n_elements: int, provider: str):
    device = get_device()
    x = torch.randn(n_elements, device=device, dtype=torch.float32)
    y = torch.randn(n_elements, device=device, dtype=torch.float32)
    out = torch.empty_like(x)
    quantiles = [0.5, 0.2, 0.8]

    if provider == "torch":
        fn = lambda: torch_vector_add(x, y, out)
    elif provider == "triton":
        fn = lambda: triton_vector_add(x, y, out)
    else:
        raise ValueError(f"unknown provider: {provider}")

    ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=quantiles)
    return (
        gbps(n_elements, x.element_size(), ms),
        gbps(n_elements, x.element_size(), max_ms),
        gbps(n_elements, x.element_size(), min_ms),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-plot", action="store_true", help="Print benchmark data without saving plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark.run(print_data=True, show_plots=False, save_path=None if args.no_plot else ".")


if __name__ == "__main__":
    main()
