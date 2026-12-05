# checks the plugin's fused path (VLLM_POD_DISPATCH=4) against vLLM's own FlashAttention call, on vLLM's KV cache
# layout, through the same plan/run functions the server uses. also compiles (and caches) the fused kernel, so the
# server never JIT-compiles during a benchmark, then times fused vs FlashInfer BatchPOD vs vLLM FA3 on 9 batch shapes.
# run with the same FLASHINFER_WORKSPACE_BASE as the server: python test_fused_layout.py
import inspect
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

assert os.environ.get("FLASHINFER_WORKSPACE_BASE"), "set FLASHINFER_WORKSPACE_BASE (same as the server)"
import vllm_pod_dispatch as pd  # noqa: E402
from vllm_pod_dispatch import fused  # noqa: E402
from vllm.vllm_flash_attn import flash_attn_varlen_func  # noqa: E402

fused.use_include()
pd.MODE = 4
import flashinfer  # noqa: E402
pd._has_out = all(k in inspect.signature(flashinfer.BatchPODWithPagedKVCacheWrapper.run).parameters for k in ("out_p", "out_d"))
HQ, HKV, D, PS = 32, 8, 128, 16
dev = "cuda"


def make_case(qlens, seqs, seed, layers=1):
    torch.manual_seed(seed)
    qlens, seqs = np.array(qlens), np.array(seqs)
    n = len(qlens)
    pages = (seqs + PS - 1) // PS
    num_blocks = int(pages.sum()) + 7
    # vLLM layout: [num_blocks, num_kv_heads, block_size, 2 * head_size]; one cache per layer
    caches = [torch.randn(num_blocks, HKV, PS, 2 * D, dtype=torch.bfloat16, device=dev) for _ in range(layers)]
    kvs = [c.transpose(1, 2).split(D, dim=-1) for c in caches]
    perm = torch.randperm(num_blocks, device=dev).to(torch.int32)
    width = int(pages.max()) + 3
    bt = torch.zeros(n, width, dtype=torch.int32, device=dev)
    pos = 0
    for i in range(n):
        bt[i, :pages[i]] = perm[pos:pos + pages[i]]
        pos += pages[i]
    qsl = np.concatenate([[0], np.cumsum(qlens)])
    q = torch.randn(int(qsl[-1]), HQ, D, dtype=torch.bfloat16, device=dev)
    b = SimpleNamespace(block_size=PS, dcp_world_size=1, rswa_window=None, kv_cache_dtype=torch.bfloat16,
                        num_heads_q=HQ, num_heads_kv=HKV, headdim=D, vllm_config=None)
    cam = SimpleNamespace(num_reqs=n, query_start_loc_cpu=torch.from_numpy(qsl.astype(np.int32)),
                          seq_lens_cpu_upper_bound=torch.from_numpy(seqs.astype(np.int32)))
    md = SimpleNamespace(max_query_len=int(qlens.max()), causal=True, mm_prefix_query_range_tensor=None,
                         block_table=bt)
    return dict(qlens=qlens, seqs=seqs, qsl=qsl, q=q, kvs=kvs, bt=bt, b=b, cam=cam, md=md)


def fa_ref(c, k_cache, v_cache):
    return flash_attn_varlen_func(c["q"], k_cache, v_cache, max_seqlen_q=int(c["qlens"].max()),
                                  cu_seqlens_q=torch.from_numpy(c["qsl"].astype(np.int32)).to(dev),
                                  max_seqlen_k=int(c["seqs"].max()),
                                  seqused_k=torch.from_numpy(c["seqs"].astype(np.int32)).to(dev),
                                  softmax_scale=1 / math.sqrt(D), causal=True, block_table=c["bt"], fa_version=3)


def run_case(name, qlens, seqs, seed=0, expect_plan=True, steps=2, layers=2):
    c = make_case(qlens, seqs, seed, layers)
    ok = True
    worst = 0.0
    for step in range(steps):  # several steps x layers: exercises the per-layer descriptors and the ring
        pd._stats["steps"] += 1
        fused.next_step()
        p = pd._plan(c["b"], c["cam"], c["md"])
        if not expect_plan:
            print(f"{name}: plan {'None (falls back to FA3) PASS' if p is None else 'NOT None FAIL'}")
            return p is None
        assert p is not None, f"{name}: plan returned None"
        for li, (k_cache, v_cache) in enumerate(c["kvs"]):
            o = torch.full_like(c["q"], float("nan"))
            fused.run(p, ("test", name, li), c["q"], k_cache, v_cache, o, HQ, HKV)
            ref = fa_ref(c, k_cache, v_cache)
            torch.cuda.synchronize()
            err = (o.float() - ref.float()).abs().max().item()
            worst = max(worst, err)
            ok = ok and torch.isfinite(o).all().item() and torch.allclose(o.float(), ref.float(), atol=1e-2, rtol=1e-2)
    print(f"{name}: max diff vs vLLM FA3 {worst:.5f} over {steps} steps x {layers} layers {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def bench(fn, iters=20, reps=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / iters)
    return sorted(ts)


def pod_plan(c):
    """FlashInfer BatchPOD plan through the plugin's mode-1 path, with the cost-model gate switched off."""
    saved = (pd.MODE, pd.RATIO, pd.RATIO_MAX, pd.MIN_DECODE_KV)
    pd.MODE, pd.RATIO, pd.RATIO_MAX, pd.MIN_DECODE_KV = 1, 0.0, float("inf"), 0
    try:
        return pd._plan(c["b"], c["cam"], c["md"])
    finally:
        pd.MODE, pd.RATIO, pd.RATIO_MAX, pd.MIN_DECODE_KV = saved


def plan_ms(fn, reps=5):
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    return r, sorted(ts)[reps // 2]


def time_case(name, qlens, seqs):
    """kernel time (us, median of 5 reps of 20 calls) of the fused kernel, FlashInfer BatchPOD and vLLM's FA3 on
    the same batch and the same vLLM-layout KV cache. planning is timed separately (CPU wall time, ms)."""
    c = make_case(qlens, seqs, 0, 1)
    k_cache, v_cache = c["kvs"][0]
    ref = fa_ref(c, k_cache, v_cache)
    p, plan_f = plan_ms(lambda: pd._plan(c["b"], c["cam"], c["md"]))
    pp, plan_p = plan_ms(lambda: pod_plan(c))
    o = torch.empty_like(c["q"])
    o_pod = torch.empty_like(c["q"])
    p.sync.zero_()
    fused.run(p, ("time", name), c["q"], k_cache, v_cache, o, HQ, HKV)
    pd.run_pod(pp, c["q"], k_cache, v_cache, o_pod)
    torch.cuda.synchronize()
    e_f = (o.float() - ref.float()).abs().max().item()
    e_p = (o_pod.float() - ref.float()).abs().max().item()
    # the kernel's decode counters are zeroed once per step by plan(); re-zero them before every timed call
    # (a ~2 us memset, counted against the fused kernel)
    t_f = bench(lambda: (p.sync.zero_(), fused.run(p, ("time", name), c["q"], k_cache, v_cache, o, HQ, HKV)))
    t_p = bench(lambda: pd.run_pod(pp, c["q"], k_cache, v_cache, o_pod))
    t_a = bench(lambda: fa_ref(c, k_cache, v_cache))
    f, b, a = t_f[2], t_p[2], t_a[2]
    print(f"{name}\n  fused {f:8.1f} us {[round(x, 1) for x in t_f]}  max diff vs FA3 {e_f:.5f}  plan {plan_f:.2f} ms"
          f"\n  POD   {b:8.1f} us {[round(x, 1) for x in t_p]}  max diff vs FA3 {e_p:.5f}  plan {plan_p:.2f} ms"
          f"\n  FA3   {a:8.1f} us {[round(x, 1) for x in t_a]}"
          f"\n  fused vs FA3 {(a / f - 1) * 100:+.1f}% | fused vs POD {(b / f - 1) * 100:+.1f}% | "
          f"POD vs FA3 {(a / b - 1) * 100:+.1f}%", flush=True)


if __name__ == "__main__":
    print("gpu:", torch.cuda.get_device_name(), flush=True)
    results = [
        run_case("decodes first, 1 prefill", [1] * 16 + [512], [1000 + 37 * i for i in range(16)] + [4096]),
        run_case("decodes first, 3 prefills", [1] * 40 + [300, 77, 1024], [2047] * 40 + [5000, 333, 8191]),
        run_case("prefill first", [700, 1, 1, 1], [9000, 4000, 4001, 16]),
        run_case("decodes on both sides", [1, 1, 300, 128, 1, 1, 1], [5, 513, 2000, 129, 8000, 1024, 17]),
        run_case("short decodes, partial pages", [1] * 8 + [33], [1, 2, 15, 16, 17, 31, 500, 511] + [33]),
        run_case("long decodes (32 chunks)", [1] * 4 + [976], [16384, 16000, 9999, 12345] + [8192]),
        run_case("big decode batch", [1] * 128 + [1024], [8192] * 128 + [16384], steps=1, layers=1),
        run_case("interleaved prefills (expect FA3)", [1, 256, 1, 129, 1], [700, 3000, 17, 129, 1],
                 expect_plan=False),
    ]
    if not all(results):
        print("SOME FAILED", flush=True)
        sys.exit(1)
    print("ALL PASS", flush=True)
    print("BatchPOD writes straight into the output buffer:", pd._has_out, flush=True)
    # the six kernel-level shapes (one prefill request + N decodes), then serving-like and risky shapes
    for qp, kp, nd, kd in [(1024, 16384, 64, 4096), (2048, 16384, 64, 8192), (512, 16384, 16, 8192),
                           (512, 16384, 128, 1024), (1024, 16384, 64, 16384), (512, 4096, 64, 2048),
                           (976, 8192, 48, 8192), (1020, 8192, 4, 2048), (64, 8192, 64, 8192)]:
        time_case(f"prefill {qp}@{kp} + {nd} decodes @{kd}", [1] * nd + [qp], [kd] * nd + [kp])
