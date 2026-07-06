import logging

import torch
import triton
import triton.language as tl



logger = logging.getLogger(__name__)

DIVISIBLE_M=True
DIVISIBLE_N=True
DIVISIBLE_K=True

@triton.autotune(
    configs=[
        triton.Config({'TILE_M': 8, 'TILE_N': 32, 'TILE_K': 8, 'GROUP_M': 1}),
        triton.Config({'TILE_M': 16, 'TILE_N': 32, 'TILE_K': 16, 'GROUP_M': 1}),
        triton.Config({'TILE_M': 16, 'TILE_N': 32, 'TILE_K': 8, 'GROUP_M': 1}),
        triton.Config({'TILE_M': 8, 'TILE_N': 32, 'TILE_K': 8, 'GROUP_M': 1}),
        triton.Config({'TILE_M': 8, 'TILE_N': 32, 'TILE_K': 8, 'GROUP_M': 2}),
        triton.Config({'TILE_M': 8, 'TILE_N': 32, 'TILE_K': 8, 'GROUP_M': 4}),
        triton.Config({'TILE_M': 8, 'TILE_N': 32, 'TILE_K': 8, 'GROUP_M': 8}),
        triton.Config({'TILE_M': 8, 'TILE_N': 32, 'TILE_K': 16, 'GROUP_M': 1}),
        triton.Config({'TILE_M': 16, 'TILE_N': 64, 'TILE_K': 8, 'GROUP_M': 1}),
        triton.Config({'TILE_M': 8, 'TILE_N': 64, 'TILE_K': 16, 'GROUP_M': 1}),
    ],
    key=['M', 'N', 'K'], 
)
@triton.jit
def baddbmm_kernel(
    A,
    B,
    O,
    bias,
    alpha,
    beta,
    M,
    N,
    K,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
    DIVISIBLE_K: tl.constexpr,
    bias_batch_stride: tl.constexpr,
    bias_M_stride: tl.constexpr,
    bias_N_stride: tl.constexpr,
):
    # batch offsets
    pid_b = tl.program_id(2)
    A += pid_b * M * K
    B += pid_b * K * N
    O += pid_b * M * N
    bias += pid_b * bias_batch_stride

    pidx = tl.program_id(0)
    pidy = tl.program_id(1)

    if GROUP_M == 1:
        pid_m, pid_n = pidx, pidy
    else:
        gridx = tl.num_programs(0)
        gridy = tl.num_programs(1)
        pid = pidx + pidy * gridx
        num_CTA_per_group = gridy * GROUP_M
        group_id = pid // num_CTA_per_group
        inner_group_id = pid % num_CTA_per_group
        GROUP_SIZE = tl.where(
            (group_id * GROUP_M + GROUP_M) > gridx, gridx % GROUP_M, GROUP_M
        )
        pid_m = group_id * GROUP_M + inner_group_id % GROUP_SIZE
        pid_n = inner_group_id // GROUP_SIZE

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)

    if not DIVISIBLE_M:
        mask_m = offs_m < M
    if not DIVISIBLE_N:
        mask_n = offs_n < N

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]
    o_ptrs = O + offs_m[:, None] * N + offs_n[None, :]

    num_iters = tl.cdiv(K, TILE_K)
    accumulator = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    for _ in range(num_iters):
        if DIVISIBLE_K:
            if DIVISIBLE_M:
                mask_a = None
            else:
                mask_a = mask_m[:, None]
            if DIVISIBLE_N:
                mask_b = None
            else:
                mask_b = mask_n[None, :]
        else:
            mask_k = offs_k < K
            if DIVISIBLE_M:
                mask_a = mask_k[None, :]
            else:
                mask_a = mask_m[:, None] & mask_k[None, :]
            if DIVISIBLE_N:
                mask_b = mask_k[:, None]
            else:
                mask_b = mask_k[:, None] & mask_n[None, :]
        a = tl.load(a_ptrs, mask=mask_a)
        b = tl.load(b_ptrs, mask=mask_b)
        accumulator += tl.dot(a, b, allow_tf32=False)
        offs_k += TILE_K
        a_ptrs += TILE_K
        b_ptrs += TILE_K * N

    bias_ptrs = bias + offs_m[:, None] * bias_M_stride + offs_n[None, :] * bias_N_stride

    if DIVISIBLE_M and DIVISIBLE_N:
        mask_c = None
    else:
        mask_c = True
        if not DIVISIBLE_M:
            mask_c &= offs_m[:, None] < M
        if not DIVISIBLE_N:
            mask_c &= offs_n[None, :] < N

    bi = tl.load(bias_ptrs, mask=mask_c)
    out = accumulator * alpha + bi * beta
    o = out.to(bi.dtype)
    tl.store(o_ptrs, o, mask=mask_c)


def baddbmm(bias, A, B, beta=1.0, alpha=1.0):
    batch, M, K = A.shape
    _, _, N = B.shape
    A = A.contiguous()
    B = B.contiguous()
    out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)

    bias = torch.broadcast_to(bias, (batch, M, N))
    bias_batch_stride = bias.stride(0)
    bias_M_stride = bias.stride(1)
    bias_N_stride = bias.stride(-1)
    grid = lambda meta: (
        triton.cdiv(M, meta["TILE_M"]),
        triton.cdiv(N, meta["TILE_N"]),
        batch,
    )
    baddbmm_kernel[grid](A, B, out, bias, alpha, beta, M, N, K, DIVISIBLE_M=DIVISIBLE_M, DIVISIBLE_N=DIVISIBLE_N, DIVISIBLE_K=DIVISIBLE_K, bias_batch_stride=bias_batch_stride, bias_M_stride=bias_M_stride, bias_N_stride=bias_N_stride)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    #triton.runtime.driver.set_active_to_cpu()

    bias = torch.randn(16, 512, 512).cpu()
    A = torch.randn(16, 512, 512).cpu()
    B = torch.randn(16, 512, 512).cpu()
    out = baddbmm(bias, A, B)
    out_ref = torch.baddbmm(bias, A, B)
    print(out)
    print(out_ref)
    print(f"Correctness check: {torch.allclose(out, out_ref, atol=1e-4, rtol=1e-4)}")

    LINE_VALS = ['triton-cpu', 'torch-cpu-native']
    LINE_NAMES = ['TritonCPU', 'TorchCPU (native)']
    LINE_STYLES = [('blue', '-'), ('green', '--')]

    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=["M", "N", "K"],
            x_vals=[128 * i for i in range(2, 21)],
            line_arg='provider',
            line_vals=LINE_VALS,
            line_names=LINE_NAMES,
            styles=LINE_STYLES,
            ylabel='GFLOPS',
            plot_name=f'baddbmm-performance',
            args={'batch': 1},
        ))
    def benchmark(M, N, K, batch, provider):
        device = 'cpu' if 'cpu' in provider else 'cuda'
        A = torch.randn((batch, M, K), device=device, dtype=torch.float32)
        B = torch.randn((batch, K, N), device=device, dtype=torch.float32)
        bias = torch.randn((batch, M, N), device=device, dtype=torch.float32)

        if device == 'cpu':
            #triton.runtime.driver.set_active_to_cpu()
            pass
        else:
            triton.runtime.driver.set_active_to_gpu()

        quantiles = [0.5, 0.2, 0.8]
        if provider == 'torch-gpu':
            ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.baddbmm(bias, A, B), quantiles=quantiles)
        elif provider == 'triton-gpu':
            ms, min_ms, max_ms = triton.testing.do_bench(lambda: baddbmm(bias, A, B), quantiles=quantiles)
        elif provider == 'torch-cpu-native':
            ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.baddbmm(bias, A, B), quantiles=quantiles)
        elif provider == 'triton-cpu':
            ms, min_ms, max_ms = triton.testing.do_bench(lambda: baddbmm(bias, A, B),
                                                         quantiles=quantiles, measure_time_with_hooks=True)
        # FLOPs: batch * (2*M*N*K for matmul + 3*M*N for alpha*result + beta*bias + add)
        perf = lambda ms: batch * (2 * M * N * K + 3 * M * N) * 1e-9 / (ms * 1e-3)
        return perf(ms), perf(max_ms), perf(min_ms)

    benchmark.run(print_data=True, show_plots=True)