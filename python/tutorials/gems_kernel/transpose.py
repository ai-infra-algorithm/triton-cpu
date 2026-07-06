import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 2, 'BLOCK_N': 4}),
        triton.Config({'BLOCK_M': 2, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 4, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 16}),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 8, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 8, 'BLOCK_N': 2}),
        triton.Config({'BLOCK_M': 4, 'BLOCK_N': 2}),
    ],
    key=['M', 'N'],
)  
@triton.jit
def transpose_kernel(
    in_ptr, out_ptr,
    M: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    in_block_ptr = in_ptr + offs_m[:, None] * N + offs_n[None, :]
    block = tl.load(in_block_ptr, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0)

    block_t = tl.trans(block)

    out_block_ptr = out_ptr + offs_n[:, None] * M + offs_m[None, :]
    tl.store(out_block_ptr, block_t, mask=(offs_n[:, None] < N) & (offs_m[None, :] < M))

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 2, 'BLOCK_N': 4}),
        triton.Config({'BLOCK_M': 2, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 4, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 16}),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 8, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 8, 'BLOCK_N': 2}),
        triton.Config({'BLOCK_M': 4, 'BLOCK_N': 2}),
    ],
    key=['M', 'N'],
)  
@triton.jit
def transpose_kernel_scatter(
    in_ptr, out_ptr,
    M: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    in_block_ptr = in_ptr + offs_m[:, None] * N + offs_n[None, :]
    
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    
    block = tl.load(in_block_ptr, mask=mask, other=0.0)

    out_block_ptr = out_ptr + (offs_n[None, :] * M + offs_m[:, None])

    tl.store(out_block_ptr, block, mask=mask)
 
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 2, 'BLOCK_N': 4}),
        triton.Config({'BLOCK_M': 2, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 4, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 16}),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 8, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 8, 'BLOCK_N': 2}),
        triton.Config({'BLOCK_M': 4, 'BLOCK_N': 2}),
    ],
    key=['M', 'N'],
)   
@triton.jit
def transpose_kernel_gather(
    in_ptr, out_ptr,
    M: tl.constexpr, N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):

    pid_m = tl.program_id(0) 
    pid_n = tl.program_id(1) 

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    # in_block_ptr = in_ptr + offs_m[None, :] * N + offs_n[:, None]
    offset = offs_m[None, :] * N + offs_n[:, None]
    in_block_ptr = in_ptr + offset

    mask = (offs_m[None, :] < M) & (offs_n[:, None] < N)

    # 非连续加载
    block = tl.load(in_block_ptr, mask=mask, other=0.0)
    
    out_block_ptr = out_ptr + offs_n[:, None] * M + offs_m[None, :]

    # 连续存储
    tl.store(out_block_ptr, block, mask=mask)

def transpose(x):
    M, N = x.shape
    out = torch.empty((N, M), dtype=x.dtype, device=x.device)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]), triton.cdiv(N, META["BLOCK_N"]))
    transpose_kernel[grid](x, out, M, N)
    # transpose_kernel_scatter[grid](x, out, M, N)
    # transpose_kernel_gather[grid](x, out, M, N)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    #triton.runtime.driver.set_active_to_cpu()

    # Correctness check
    M, N = 256, 256
    x = torch.randn(M, N, dtype=torch.float32, device='cpu')
    y = transpose(x)
    y_ref = x.T.contiguous()
    print(f"Correctness check: {torch.allclose(y, y_ref)}")

    LINE_VALS = ['triton-cpu', 'torch-cpu-native']
    LINE_NAMES = ['TritonCPU', 'TorchCPU (native)']
    LINE_STYLES = [('blue', '-'), ('green', '--')]

    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=["M", "N"],
            x_vals=[512 * i for i in range(1, 21)],
            line_arg='provider',
            line_vals=LINE_VALS,
            line_names=LINE_NAMES,
            styles=LINE_STYLES,
            ylabel='GB/s',
            plot_name=f'transpose-performance',
            args={},
        ))
    def benchmark(M, N, provider):
        device = 'cpu'
        x = torch.randn((M, N), device=device, dtype=torch.float32)

        #triton.runtime.driver.set_active_to_cpu()

        quantiles = [0.5, 0.2, 0.8]
        if provider == 'triton-cpu':
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: transpose(x), quantiles=quantiles, measure_time_with_hooks=True)
        elif provider == 'torch-cpu-native':
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: x.T.contiguous(), quantiles=quantiles)

        # 带宽：读 M*N 个元素 + 写 M*N 个元素，每个元素 4 字节 (float32)
        gbps = lambda ms: 2 * M * N * x.element_size() * 1e-9 / (ms * 1e-3)
        return gbps(ms), gbps(max_ms), gbps(min_ms)

    benchmark.run(print_data=True, show_plots=True)
