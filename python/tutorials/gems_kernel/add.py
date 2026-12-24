import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

@triton.jit
def add_func(x, y, alpha):
    return x + y * alpha


@triton.jit
def add_func_tensor_scalar(x, y, alpha):
    return x + y * alpha


@triton.jit
def add_func_scalar_tensor(x, y, alpha):
    return x + y * alpha


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}),
        triton.Config({'BLOCK_SIZE': 256}),
        triton.Config({'BLOCK_SIZE': 512}),
        triton.Config({'BLOCK_SIZE': 1024}),
        #triton.Config({'BLOCK_SIZE': 2048}),
        triton.Config({'BLOCK_SIZE': 64}),
    ],
    key=['n_elements'], 
)
@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    alpha,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    out = add_func(x, y, alpha)
    tl.store(out_ptr + offsets, out, mask=mask)

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}),
        triton.Config({'BLOCK_SIZE': 256}),
        triton.Config({'BLOCK_SIZE': 512}),
        triton.Config({'BLOCK_SIZE': 1024}),
        #triton.Config({'BLOCK_SIZE': 2048}),
        triton.Config({'BLOCK_SIZE': 64}),
    ],
    key=['n_elements'], 
)
@triton.jit
def add_kernel_tensor_scalar(
    x_ptr,
    out_ptr,
    scalar_y,
    alpha,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    out = add_func_tensor_scalar(x, scalar_y, alpha)
    tl.store(out_ptr + offsets, out, mask=mask)

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}),
        triton.Config({'BLOCK_SIZE': 256}),
        triton.Config({'BLOCK_SIZE': 512}),
        triton.Config({'BLOCK_SIZE': 1024}),
        triton.Config({'BLOCK_SIZE': 64}),
    ],
    key=['n_elements'], 
)
@triton.jit
def add_kernel_scalar_tensor(
    y_ptr,
    out_ptr,
    scalar_x,
    alpha,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    y = tl.load(y_ptr + offsets, mask=mask)
    out = add_func_scalar_tensor(scalar_x, y, alpha)
    tl.store(out_ptr + offsets, out, mask=mask)


def add(A, B, *, alpha=1):
    logger.debug("GEMS ADD")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if B.device != A.device:
            B = B.to(A.device)
        out = torch.empty_like(A)
        n = A.numel()
        grid = lambda META: (triton.cdiv(n, META["BLOCK_SIZE"]),)
        add_kernel[grid](A, B, out, alpha, n)
        return out
    elif isinstance(A, torch.Tensor):
        # A is tensor, B is scalar
        out = torch.empty_like(A)
        n = A.numel()
        grid = lambda META: (triton.cdiv(n, META["BLOCK_SIZE"]),)
        add_kernel_tensor_scalar[grid](A, out, float(B), float(alpha), n)
        return out
    elif isinstance(B, torch.Tensor):
        # A is scalar, B is tensor
        out = torch.empty_like(B)
        n = B.numel()
        grid = lambda META: (triton.cdiv(n, META["BLOCK_SIZE"]),)
        add_kernel_scalar_tensor[grid](B, out, float(A), float(alpha), n)
        return out
    else:
        return torch.tensor(A + B * alpha)

if __name__ == "__main__":
    torch.manual_seed(0)
    #triton.runtime.driver.set_active_to_cpu()

    a = torch.randn(512, 512, device='cpu', dtype=torch.float32)
    b = torch.randn(512, 512, device='cpu', dtype=torch.float32)
    alpha_val = 2.0
    scalar_val = 3.5

    # tensor + tensor
    triton_out = add(a, b, alpha=alpha_val)
    torch_out = torch.add(a, b, alpha=alpha_val)
    print(f"add (tensor+tensor) correctness: {torch.allclose(triton_out, torch_out, atol=1e-5, rtol=1e-5)}")

    # tensor + scalar
    triton_ts = add(a, scalar_val, alpha=alpha_val)
    torch_ts = torch.add(a, scalar_val * alpha_val)
    print(f"add (tensor+scalar) correctness: {torch.allclose(triton_ts, torch_ts, atol=1e-5, rtol=1e-5)}")

    # scalar + tensor
    triton_st = add(scalar_val, b, alpha=alpha_val)
    torch_st = torch.add(scalar_val, b * alpha_val)
    print(f"add (scalar+tensor) correctness: {torch.allclose(triton_st, torch_st, atol=1e-5, rtol=1e-5)}")

    LINE_VALS = ['triton-cpu', 'torch-cpu-native']
    LINE_NAMES = ['TritonCPU', 'TorchCPU (native)']
    LINE_STYLES = [('blue', '-'), ('green', '--')]

    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=["N"],
            x_vals=[1024 * i for i in range(1, 21)],
            line_arg='provider',
            line_vals=LINE_VALS,
            line_names=LINE_NAMES,
            styles=LINE_STYLES,
            ylabel='GB/s',
            plot_name=f'add-performance',
            args={'alpha': 1.0},
        ))
    def benchmark(N, alpha, provider):
        a = torch.randn(N, N, device='cpu', dtype=torch.float32)
        b = torch.randn(N, N, device='cpu', dtype=torch.float32)
        #triton.runtime.driver.set_active_to_cpu()
        quantiles = [0.5, 0.2, 0.8]
        if provider == 'triton-cpu':
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: add(a, b, alpha=alpha), quantiles=quantiles, measure_time_with_hooks=True)
        elif provider == 'torch-cpu-native':
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: torch.add(a, b, alpha=alpha), quantiles=quantiles)
        # read A + read B + write C, each N*N float32
        gbps = lambda ms: 3 * N * N * a.element_size() * 1e-9 / (ms * 1e-3)
        return gbps(ms), gbps(max_ms), gbps(min_ms)

    benchmark.run(print_data=True, show_plots=True)
