import torch
import triton
import triton.language as tl


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Check PyTorch CUDA/driver compatibility.")
    return torch.device("cuda")


@triton.jit
def vector_add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements: tl.constexpr,
    block_size: tl.constexpr,
):
    program_id = tl.program_id(axis=0)
    block_start = program_id * block_size
    offsets = block_start + tl.arange(0, block_size)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def torch_vector_add(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    torch.add(x, y, out=out)
    return out


def triton_vector_add(
    x: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    n_elements = out.numel()
    grid = (triton.cdiv(n_elements, block_size),)
    vector_add_kernel[grid](x, y, out, n_elements, block_size)
    return out


def check_correctness(n_elements: int = 1 << 20, block_size: int = 1024) -> None:
    device = get_device()
    x = torch.randn(n_elements, device=device, dtype=torch.float32)
    y = torch.randn(n_elements, device=device, dtype=torch.float32)
    torch_out = torch.empty_like(x)
    triton_out = torch.empty_like(x)

    torch_vector_add(x, y, torch_out)
    triton_vector_add(x, y, triton_out, block_size=block_size)
    torch.testing.assert_close(torch_out, triton_out)


def main() -> None:
    check_correctness()
    print("vector_add correctness: ok")


if __name__ == "__main__":
    main()
