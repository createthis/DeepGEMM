#!/usr/bin/env python3
import os
import time

import torch
import deep_gemm

# ---------------------------------------------
# JIT logging / debug knobs
# ---------------------------------------------
# Print the full nvcc/nvrtc compile command once when the kernel is JIT-compiled.
os.environ.setdefault("DG_JIT_PRINT_COMPILER_COMMAND", "1")
# Optionally get more debug info:
# os.environ.setdefault("DG_JIT_DEBUG", "1")
# os.environ.setdefault("DG_JIT_PTXAS_VERBOSE", "1")
# os.environ.setdefault("DG_JIT_PTXAS_CHECK", "1")

device = "cuda"


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def kv_cache_cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
    num_blocks, block_size, num_heads, head_dim = x.shape
    assert num_heads == 1
    x_amax = x.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)
    x_fp8 = torch.empty(
        (num_blocks, block_size * (head_dim + 4)),
        device=x.device,
        dtype=torch.uint8,
    )
    x_fp8[:, : block_size * head_dim] = (
        x_scaled.view(num_blocks, block_size * head_dim)
        .view(dtype=torch.uint8)
    )
    x_fp8[:, block_size * head_dim :] = (
        sf.view(num_blocks, block_size)
        .view(dtype=torch.uint8)
    )
    return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4)


@torch.no_grad()
def bench_fp8_paged_mqa_logits(
    batch_size: int = 64,
    next_n: int = 2,
    heads: int = 64,
    index_dim: int = 128,
    avg_kv: int = 8192,
    blocksize: int = 64,
    max_model_len: int = 111 * 1000,
    is_context_lens_2d: bool = False,
    iters: int = 50,
):
    torch.manual_seed(0)

    # Shapes follow tests/test_attention.py
    q = torch.randn(
        (batch_size, next_n, heads, index_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    kv_cache = torch.randn(
        (max_model_len * 3, blocksize, 1, index_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    weights = torch.randn(
        (batch_size * next_n, heads),
        device=device,
        dtype=torch.float32,
    )

    # FP8 casts (same helpers as tests/test_attention.py for KV).
    q_fp8 = q.to(torch.float8_e4m3fn)
    kv_cache_fp8 = kv_cache_cast_to_fp8(kv_cache)

    # Random context lengths around avg_kv
    context_lens = torch.randint(
        int(0.7 * avg_kv),
        int(1.3 * avg_kv),
        (batch_size,),
        device=device,
        dtype=torch.int32,
    )
    context_lens_list = context_lens.tolist()
    max_block_len = ceil_div(max(context_lens_list), blocksize) * blocksize

    # Block tables
    num_blocks_total = kv_cache.shape[0]
    block_tables = torch.zeros(
        (batch_size, max_block_len),
        device=device,
        dtype=torch.int32,
    )
    counter = 0
    block_idx_pool = torch.randperm(
        num_blocks_total, device=device, dtype=torch.int32
    )
    for i in range(batch_size):
        nb = ceil_div(context_lens_list[i], blocksize)
        block_tables[i, :nb] = block_idx_pool[counter : counter + nb]
        counter += nb

    if is_context_lens_2d:
        # Build per-(batch,next_n) context lengths as in tests
        context_lens_2d = (
            (context_lens.unsqueeze(1) + 1)
            * torch.rand(batch_size, next_n, device=device)
        ).to(torch.int32)
        context_lens_2d[:, next_n - 1] = context_lens
        ctx_for_meta = context_lens_2d
    else:
        ctx_for_meta = context_lens

    # JIT metadata (this triggers paged_mqa_logits metadata specialization)
    schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
        ctx_for_meta, blocksize, deep_gemm.get_num_sms()
    )

    # One warmup to trigger JIT & capture compile cmd
    if is_context_lens_2d:
        logits = deep_gemm.fp8_paged_mqa_logits(
            q_fp8,
            kv_cache_fp8,
            weights,
            ctx_for_meta,
            block_tables,
            schedule_metadata,
            max_model_len,
            clean_logits=False,
        )
    else:
        logits = deep_gemm.fp8_paged_mqa_logits(
            q_fp8,
            kv_cache_fp8,
            weights,
            ctx_for_meta,
            block_tables,
            schedule_metadata,
            max_model_len,
            clean_logits=True,
        )

    torch.cuda.synchronize()

    # Benchmark loop
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        if is_context_lens_2d:
            logits = deep_gemm.fp8_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                ctx_for_meta,
                block_tables,
                schedule_metadata,
                max_model_len,
                clean_logits=False,
            )
        else:
            logits = deep_gemm.fp8_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                ctx_for_meta,
                block_tables,
                schedule_metadata,
                max_model_len,
                clean_logits=True,
            )
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    avg_us = 1e6 * sum(times) / len(times)

    # Rough TFLOPS estimate, same idea as test_paged_mqa_logits
    sum_lens = sum(context_lens.to(torch.int64))
    tflops = 2.0 * sum_lens * next_n * heads * index_dim / 1e12 / (avg_us * 1e-6)

    print(
        f"fp8_paged_mqa_logits benchmark:\n"
        f"  BSZ={batch_size}, NextN={next_n}, H={heads}, D={index_dim}, avg_kv={avg_kv}\n"
        f"  iters={iters}, avg time = {avg_us:.1f} us, approx {tflops:.1f} TFLOPS"
    )


if __name__ == "__main__":
    # You can toggle these to exercise both metadata modes.
    bench_fp8_paged_mqa_logits(is_context_lens_2d=False)
    bench_fp8_paged_mqa_logits(is_context_lens_2d=True)
