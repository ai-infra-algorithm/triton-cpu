import logging
import math
from functools import reduce

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def dim_compress(inp, dims):
    """Move reduction dims to the last positions and make contiguous (replaces flag_gems.utils.dim_compress)."""
    if isinstance(dims, int):
        dims = [dims]
    dims = sorted([d % inp.ndim for d in dims])
    perm = [i for i in range(inp.ndim) if i not in dims] + dims
    return inp.permute(perm).contiguous()


# ──────────────────────────────────────────────────────────────
# Kernels  (tle.program_id → tl.program_id; @libentry removed)
# ──────────────────────────────────────────────────────────────

@triton.jit
def mean_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    # accumulation dtype
    if tl.constexpr(inp.dtype.element_ty == tl.float16) or tl.constexpr(
        inp.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = inp.dtype.element_ty

    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M

    inp_val = tl.load(inp_ptrs, mask=mask, other=0).to(cdtype)
    sum_val = tl.sum(inp_val)
    mid_ptr = mid + pid
    tl.store(mid_ptr, sum_val)


@triton.jit
def mean_kernel_2(mid, out, M, MID_SIZE, BLOCK_MID: tl.constexpr):
    if tl.constexpr(mid.dtype.element_ty == tl.float16) or tl.constexpr(
        mid.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = mid.dtype.element_ty

    offset = tl.arange(0, BLOCK_MID)
    mask = offset < MID_SIZE
    mid_val = tl.load(mid + offset, mask=mask, other=0).to(cdtype)
    sum_val = tl.sum(mid_val)
    # divide by total element count M to get mean
    mean_val = sum_val / M
    tl.store(out, mean_val)


@triton.autotune(
    configs=[
        triton.Config({'TILE_N': 32, 'TILE_K': 32, 'ONE_TILE_PER_CTA': 1}),
        triton.Config({'TILE_N': 64, 'TILE_K': 64, 'ONE_TILE_PER_CTA': 0}),
        triton.Config({'TILE_N': 64, 'TILE_K': 32, 'ONE_TILE_PER_CTA': 1}),
        triton.Config({'TILE_N': 32, 'TILE_K': 64, 'ONE_TILE_PER_CTA': 0}),

    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def mean_dim_kernel_non_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    # accumulation dtype
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K)[None, :]

    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)[:, None]
        inp_offset = pid_m * N * K + n_offsets * K + k_offsets
        mask = (n_offsets < N) & (k_offsets < K)
        input_ptrs = input_ptr + inp_offset
        inp = tl.load(input_ptrs, mask=mask, other=0).to(cdtype)
        # sum along reduction axis (N) -> keep dims so axis 0 corresponds to TILE_K
        summed = tl.sum(inp, axis=0, keep_dims=True)
        # divide by N to get mean
        out = summed / N
        out_offset = pid_m * K + k_offsets
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out, mask=k_offsets < K)
    else:
        sum_tile = tl.zeros([TILE_N, TILE_K], dtype=cdtype)
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)[:, None]
            inp_offsets = pid_m * N * K + n_offsets * K + k_offsets
            mask = (n_offsets < N) & (k_offsets < K)
            inp = tl.load(input_ptr + inp_offsets, mask=mask, other=0).to(cdtype)
            sum_tile += inp
        summed = tl.sum(sum_tile, axis=0, keep_dims=True)
        out = summed / N
        out_offset = pid_m * K + k_offsets
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out, mask=k_offsets < K)


@triton.autotune(
    configs=[
        triton.Config({'TILE_N': 1024, 'ONE_TILE_PER_CTA': 1}),
        triton.Config({'TILE_N': 256,  'ONE_TILE_PER_CTA': 0}),
    ],
    key=['M', 'N'],
)
@triton.jit
def mean_dim_kernel_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid_m = tl.program_id(0)
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        inp_offset = pid_m * N + n_offsets
        input_ptrs = input_ptr + inp_offset
        mask = n_offsets < N
        inp = tl.load(input_ptrs, mask=mask, other=0).to(cdtype)
        summed = tl.sum(inp, axis=0)
        out = summed / N
        out_offset = pid_m
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out)
    else:
        sum_vec = tl.zeros(
            [
                TILE_N,
            ],
            dtype=cdtype,
        )
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            inp_offsets = pid_m * N + n_offsets
            mask = n_offsets < N
            inp = tl.load(input_ptr + inp_offsets, mask=mask, other=0).to(cdtype)
            sum_vec += inp
        summed = tl.sum(sum_vec, axis=0)
        out = summed / N
        out_offset = pid_m
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 4, 'BLOCK_N': 256}),
        triton.Config({'BLOCK_M': 8, 'BLOCK_N': 128}),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 64}),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 32}),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 16}),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 8}),
        triton.Config({'BLOCK_M': 256, 'BLOCK_N': 4}),
    ],
    key=['M', 'N'],
)
@triton.jit
def mean_dim_kernel(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    if tl.constexpr(inp.dtype.element_ty == tl.float16) or tl.constexpr(
        inp.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = inp.dtype.element_ty

    # Map the program id to the row of inp it should compute.
    pid = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inp = inp + pid * N
    out = out + pid
    row_mask = pid < M

    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=cdtype)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask and col_mask

        a = tl.load(inp + cols, mask, other=0).to(cdtype)
        _sum += a
    summed = tl.sum(_sum, axis=1)[:, None]
    mean = summed / N
    tl.store(out, mean, row_mask)


# ──────────────────────────────────────────────────────────────
# Python wrappers  (torch_device_fn context removed; dim_compress local)
# ──────────────────────────────────────────────────────────────

def mean(inp, *, dtype=None):
    logger.debug("GEMS MEAN")
    M = inp.numel()
    if dtype is None:
        dtype = inp.dtype
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
    mid_size = triton.cdiv(M, block_size)
    block_mid = triton.next_power_of_2(mid_size)

    mid = torch.empty((mid_size,), dtype=dtype, device=inp.device)
    out = torch.empty([], dtype=dtype, device=inp.device)

    mean_kernel_1[(mid_size, 1, 1)](inp, mid, M, block_size)
    mean_kernel_2[(1, 1, 1)](mid, out, M, mid_size, block_mid)
    return out


def mean_dim_comm(inp, dim=None, keepdim=False, *, dtype=None, out=None):
    logger.debug("GEMS MEAN_DIM")
    if dtype is None:
        dtype = inp.dtype
        if dtype is torch.bool:
            inp = inp.to(torch.int64)
            dtype = torch.int64

    if dim == []:
        # mean over all elements
        if not keepdim:
            return mean(inp, dtype=dtype)
        else:
            dim_num = inp.ndim
            return torch.reshape(mean(inp, dtype=dtype), [1] * dim_num)

    shape = list(inp.shape)

    # -------- normalize dim to a list of ints --------
    if isinstance(dim, int):
        dim = [dim]
    else:
        try:
            dim = list(dim)
        except TypeError:
            raise TypeError(
                f"dim must be an int, iterable of ints, or [], got {type(dim)}"
            )

    dim = [d % inp.ndim for d in dim]
    # -------------------------------------------------

    if len(dim) == 1:
        dim0 = dim[0]
        N = inp.shape[dim0]  # reduction length
        # product of dims before dim0; use initializer 1 for empty slice
        M = reduce(lambda x, y: x * y, shape[:dim0], 1)
        inp = inp.contiguous()
        K = inp.numel() // M // N
        shape[dim0] = 1
        if out is None:
            out = torch.empty(shape, dtype=dtype, device=inp.device)

        if K > 1:
            grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
            mean_dim_kernel_non_inner[grid](
                out,
                inp,
                M,
                N,
                K,
            )
        else:
            grid = (M, 1, 1)
            mean_dim_kernel_inner[grid](
                out,
                inp,
                M,
                N,
            )
        if not keepdim:
            out = out.squeeze(dim=dim0)
        return out
    else:
        inp = dim_compress(inp, dim)
        N = 1
        for i in dim:
            N *= shape[i]
            shape[i] = 1
        M = inp.numel() // N
        if out is None:
            out = torch.empty(shape, dtype=dtype, device=inp.device)

        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
        mean_dim_kernel[grid](inp, out, M, N)
        if not keepdim:
            out = out.squeeze(dim=dim)
        return out


def mean_dim(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS MEAN_DIM (wrapper)")
    return mean_dim_comm(inp, dim, keepdim, dtype=dtype)


# ──────────────────────────────────────────────────────────────
# Test & Benchmark
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(0)
    #triton.runtime.driver.set_active_to_cpu()

    x = torch.randn(512, 512, device='cpu', dtype=torch.float32)

    # flat mean
    triton_out = mean(x)
    torch_out = torch.mean(x)
    print(f"mean (flat)    correctness: {torch.allclose(triton_out, torch_out, atol=1e-4, rtol=1e-4)}")

    # mean along dim=1 (inner)
    triton_out1 = mean_dim(x, dim=1)
    torch_out1 = torch.mean(x, dim=1)
    print(f"mean (dim=1)   correctness: {torch.allclose(triton_out1, torch_out1, atol=1e-4, rtol=1e-4)}")

    # mean along dim=1 of 3-D tensor (non-inner / K>1 path)
    x3 = torch.randn(4, 64, 64, device='cpu', dtype=torch.float32)
    triton_out3 = mean_dim(x3, dim=1)
    torch_out3 = torch.mean(x3, dim=1)
    print(f"mean (3D dim=1)correctness: {torch.allclose(triton_out3, torch_out3, atol=1e-4, rtol=1e-4)}")

    # mean keepdim
    triton_outk = mean_dim(x, dim=1, keepdim=True)
    torch_outk = torch.mean(x, dim=1, keepdim=True)
    print(f"mean (keepdim) correctness: {torch.allclose(triton_outk, torch_outk, atol=1e-4, rtol=1e-4)}")

    LINE_VALS = ['triton-cpu', 'torch-cpu-native']
    LINE_NAMES = ['TritonCPU', 'TorchCPU (native)']
    LINE_STYLES = [('blue', '-'), ('green', '--')]

    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=["M", "N"],
            x_vals=[128 * i for i in range(2, 21)],
            line_arg='provider',
            line_vals=LINE_VALS,
            line_names=LINE_NAMES,
            styles=LINE_STYLES,
            ylabel='GB/s',
            plot_name='mean_dim-performance',
            args={},
        ))
    def benchmark(M, N, provider):
        x = torch.randn(M, N, device='cpu', dtype=torch.float32)
        #triton.runtime.driver.set_active_to_cpu()
        quantiles = [0.5, 0.2, 0.8]
        if provider == 'triton-cpu':
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: mean_dim(x, dim=1), quantiles=quantiles, measure_time_with_hooks=True)
        elif provider == 'torch-cpu-native':
            ms, min_ms, max_ms = triton.testing.do_bench(
                lambda: torch.mean(x, dim=1), quantiles=quantiles)
        perf = lambda ms: (M * N + M) * x.element_size() * 1e-9 / (ms * 1e-3)
        return perf(ms), perf(max_ms), perf(min_ms)

    benchmark.run(print_data=True, show_plots=True)
