import argparse

import torch
import triton
import triton.language as tl


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check PyTorch CUDA/driver compatibility.")
    return torch.device("cuda")


def torch_layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps)


@triton.jit
def layernorm_forward_kernel(
    x_ptr,
    y_ptr,
    weight_ptr,
    bias_ptr,
    mean_ptr,
    rstd_ptr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    row_stride: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(axis=0)
    cols = tl.arange(0, block_size)
    mask = cols < n_cols
    row_start = row * row_stride

    x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / n_cols

    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)

    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = diff * rstd * weight + bias

    tl.store(y_ptr + row_start + cols, y, mask=mask)
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)


def choose_num_warps(block_size: int) -> int:
    return min(max(block_size // 256, 1), 8)


def triton_layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim < 2:
        raise ValueError(f"expected at least 2D input, got shape={tuple(x.shape)}")
    if not x.is_cuda or not weight.is_cuda or not bias.is_cuda:
        raise ValueError("expected CUDA tensors")
    if weight.shape != (x.shape[-1],) or bias.shape != (x.shape[-1],):
        raise ValueError("weight and bias must have shape (x.shape[-1],)")
    if not x.is_contiguous():
        x = x.contiguous()

    x_2d = x.reshape(-1, x.shape[-1])
    n_rows, n_cols = x_2d.shape
    block_size = triton.next_power_of_2(n_cols)
    # 65536 是 triton单program最大可用字节数上限
    max_block_size = 65536 // x.element_size()  
    if block_size > max_block_size:
        raise RuntimeError(
            f"feature dimension {n_cols} is too large for this fused layernorm "
            f"with dtype element_size={x.element_size()}"
        )

    y = torch.empty_like(x_2d)
    mean = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    num_warps = choose_num_warps(block_size)

    layernorm_forward_kernel[(n_rows,)](
        x_2d,
        y,
        weight,
        bias,
        mean,
        rstd,
        n_cols,
        eps,
        x_2d.stride(0),
        block_size,
        num_warps=num_warps,
    )
    return y.reshape_as(x), mean, rstd


@triton.jit
def layernorm_backward_dx_kernel(
    x_ptr,
    dx_ptr,
    dy_ptr,
    weight_ptr,
    mean_ptr,
    rstd_ptr,
    n_cols: tl.constexpr,
    row_stride: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(axis=0)
    cols = tl.arange(0, block_size)
    mask = cols < n_cols
    row_start = row * row_stride

    x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # 这一行的平均值和rstd
    mean = tl.load(mean_ptr + row)
    rstd = tl.load(rstd_ptr + row)

    x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
    # dy_weight = dL/d HAT(x)
    dy_weight = tl.where(mask, dy * weight, 0.0) 

    c1 = tl.sum(x_hat * dy_weight, axis=0) / n_cols
    c2 = tl.sum(dy_weight, axis=0) / n_cols
    dx = (dy_weight - (x_hat * c1 + c2)) * rstd
    tl.store(dx_ptr + row_start + cols, dx, mask=mask)


def triton_layer_norm_backward_dx(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
) -> torch.Tensor:
    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()
    if not x.is_contiguous():
        x = x.contiguous()

    x_2d = x.reshape(-1, x.shape[-1])
    dy_2d = grad_output.reshape(-1, grad_output.shape[-1])
    n_rows, n_cols = x_2d.shape
    block_size = triton.next_power_of_2(n_cols)
    max_block_size = 65536 // x.element_size()
    if block_size > max_block_size:
        raise RuntimeError(
            f"feature dimension {n_cols} is too large for this fused layernorm backward"
        )

    dx = torch.empty_like(x_2d)
    num_warps = choose_num_warps(block_size)
    layernorm_backward_dx_kernel[(n_rows,)](
        x_2d,
        dx,
        dy_2d,
        weight,
        mean,
        rstd,
        n_cols,
        x_2d.stride(0),
        block_size,
        num_warps=num_warps,
    )
    return dx.reshape_as(x)


@triton.jit
def layernorm_backward_atomic_kernel(
    x_ptr,
    dx_ptr,
    dy_ptr,
    weight_ptr,
    dweight_ptr,
    dbias_ptr,
    mean_ptr,
    rstd_ptr,
    n_cols: tl.constexpr,
    row_stride: tl.constexpr,
    block_size: tl.constexpr,
):
    row = tl.program_id(axis=0)
    cols = tl.arange(0, block_size)
    mask = cols < n_cols
    row_start = row * row_stride

    x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row_start + cols, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + row)
    rstd = tl.load(rstd_ptr + row)

    x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
    dy_weight = tl.where(mask, dy * weight, 0.0)

    c1 = tl.sum(x_hat * dy_weight, axis=0) / n_cols
    c2 = tl.sum(dy_weight, axis=0) / n_cols
    dx = (dy_weight - (x_hat * c1 + c2)) * rstd
    tl.store(dx_ptr + row_start + cols, dx, mask=mask)

    dweight = dy * x_hat
    dbias = dy
    tl.atomic_add(dweight_ptr + cols, dweight, sem="relaxed", mask=mask)
    tl.atomic_add(dbias_ptr + cols, dbias, sem="relaxed", mask=mask)


def triton_layer_norm_backward_atomic(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()
    if not x.is_contiguous():
        x = x.contiguous()

    x_2d = x.reshape(-1, x.shape[-1])
    dy_2d = grad_output.reshape(-1, grad_output.shape[-1])
    n_rows, n_cols = x_2d.shape
    block_size = triton.next_power_of_2(n_cols)
    max_block_size = 65536 // x.element_size()
    if block_size > max_block_size:
        raise RuntimeError(
            f"feature dimension {n_cols} is too large for this fused layernorm backward"
        )

    dx = torch.empty_like(x_2d)
    dweight = torch.zeros_like(weight)
    dbias = torch.zeros_like(weight)
    num_warps = choose_num_warps(block_size)

    layernorm_backward_atomic_kernel[(n_rows,)](
        x_2d,
        dx,
        dy_2d,
        weight,
        dweight,
        dbias,
        mean,
        rstd,
        n_cols,
        x_2d.stride(0),
        block_size,
        num_warps=num_warps,
    )
    return dx.reshape_as(x), dweight, dbias


class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        normalized_shape: tuple[int],
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        y, mean, rstd = triton_layer_norm(x, weight, bias, eps)
        ctx.save_for_backward(x, weight, bias, mean, rstd)
        ctx.normalized_shape = normalized_shape
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, bias, mean, rstd = ctx.saved_tensors
        dx, dweight, dbias = triton_layer_norm_backward_atomic(grad_output, x, weight, mean, rstd)
        return dx, None, dweight, dbias, None


layer_norm = LayerNormFunction.apply


def check_correctness(shape: tuple[int, int] = (1151, 8192), dtype: torch.dtype = torch.float16) -> None:
    device = get_device()
    torch.manual_seed(0)
    x = -2.3 + 0.5 * torch.randn(shape, device=device, dtype=dtype)
    weight = torch.rand((shape[-1],), device=device, dtype=dtype)
    bias = torch.rand((shape[-1],), device=device, dtype=dtype)

    y_triton, mean, rstd = triton_layer_norm(x, weight, bias)
    y_torch = torch_layer_norm(x, weight, bias, eps=1e-5)

    torch.testing.assert_close(y_triton, y_torch, atol=1e-2, rtol=0)
    max_error = (y_triton - y_torch).abs().max().item()
    print(f"correctness: ok, shape={shape}, dtype={dtype}, max_error={max_error:.6g}")
    print(f"saved intermediates: mean={tuple(mean.shape)}, rstd={tuple(rstd.shape)}")


def check_autograd(shape: tuple[int, int] = (257, 1024), dtype: torch.dtype = torch.float16) -> None:
    device = get_device()
    torch.manual_seed(0)
    x = (-2.3 + 0.5 * torch.randn(shape, device=device, dtype=dtype)).requires_grad_(True)
    weight = torch.rand((shape[-1],), device=device, dtype=dtype, requires_grad=True)
    bias = torch.rand((shape[-1],), device=device, dtype=dtype, requires_grad=True)
    grad_output = 0.1 * torch.randn_like(x)

    y_triton = layer_norm(x, (shape[-1],), weight, bias, 1e-5)
    y_torch = torch_layer_norm(x, weight, bias, 1e-5)
    torch.testing.assert_close(y_triton, y_torch, atol=1e-2, rtol=0)

    y_triton.backward(grad_output, retain_graph=True)
    dx_triton = x.grad.detach().clone()
    dw_triton = weight.grad.detach().clone()
    db_triton = bias.grad.detach().clone()

    x.grad = None
    weight.grad = None
    bias.grad = None

    y_torch.backward(grad_output)
    torch.testing.assert_close(dx_triton, x.grad, atol=1e-2, rtol=0)
    torch.testing.assert_close(dw_triton, weight.grad, atol=1e-2, rtol=0)
    torch.testing.assert_close(db_triton, bias.grad, atol=1e-2, rtol=0)
    print(f"autograd fallback: ok, shape={shape}, dtype={dtype}")


def gbps(n_rows: int, n_cols: int, element_size: int, ms: float) -> float:
    bytes_moved = 2 * n_rows * n_cols * element_size
    return bytes_moved * 1e-6 / ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["n_cols"],
        x_vals=[512 * i for i in range(2, 17)],
        line_arg="provider",
        line_vals=["torch", "triton"],
        line_names=["torch layer_norm", "triton forward"],
        styles=[("blue", "-"), ("green", "-")],
        ylabel="GB/s",
        plot_name="layernorm-forward-bandwidth",
        args={"n_rows": 4096, "dtype": torch.float16},
    )
)
def benchmark(n_rows: int, n_cols: int, dtype: torch.dtype, provider: str):
    device = get_device()
    x = -2.3 + 0.5 * torch.randn((n_rows, n_cols), device=device, dtype=dtype)
    weight = torch.rand((n_cols,), device=device, dtype=dtype)
    bias = torch.rand((n_cols,), device=device, dtype=dtype)
    eps = 1e-5

    if provider == "torch":
        fn = lambda: torch_layer_norm(x, weight, bias, eps)
    elif provider == "triton":
        fn = lambda: triton_layer_norm(x, weight, bias, eps)[0]
    else:
        raise ValueError(f"unknown provider: {provider}")

    ms = triton.testing.do_bench(fn)
    return gbps(n_rows, n_cols, x.element_size(), ms)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="Run forward benchmark.")
    parser.add_argument("--m", type=int, default=1151)
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--no-plot", action="store_true", help="Print benchmark data without saving plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    check_correctness((args.m, args.n), dtype=dtype)
    check_autograd(dtype=dtype)
    if args.benchmark:
        benchmark.run(print_data=True, show_plots=False, save_path=None if args.no_plot else ".")


if __name__ == "__main__":
    main()
