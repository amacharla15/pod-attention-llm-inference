# checks the plugin's POD path against vLLM's own FlashAttention call on vLLM's KV cache layout
import math
from types import SimpleNamespace
import numpy as np
import torch
import inspect
import flashinfer
import vllm_pod_dispatch as pd
from vllm.vllm_flash_attn import flash_attn_varlen_func

HQ, HKV, D, PS = 32, 8, 128, 16
dev = "cuda"
pd.RATIO = 0.0
pd.MIN_DECODE_KV = 0


def run_case(name, qlens, seqs, seed=0):
    torch.manual_seed(seed)
    n = len(qlens)
    qlens = np.array(qlens)
    seqs = np.array(seqs)
    pages = (seqs + PS - 1) // PS
    num_blocks = int(pages.sum()) + 7
    # vLLM layout: [num_blocks, num_kv_heads, block_size, 2 * head_size]
    kv_cache = torch.randn(num_blocks, HKV, PS, 2 * D, dtype=torch.bfloat16, device=dev)
    k_cache, v_cache = kv_cache.transpose(1, 2).split(D, dim=-1)
    perm = torch.randperm(num_blocks, device=dev).to(torch.int32)
    width = int(pages.max()) + 3
    bt = torch.zeros(n, width, dtype=torch.int32, device=dev)
    pos = 0
    for i in range(n):
        bt[i, :pages[i]] = perm[pos:pos + pages[i]]
        pos += pages[i]
    qsl = np.concatenate([[0], np.cumsum(qlens)])
    nt = int(qsl[-1])
    q = torch.randn(nt, HQ, D, dtype=torch.bfloat16, device=dev)

    b = SimpleNamespace(block_size=PS, dcp_world_size=1, rswa_window=None, kv_cache_dtype=torch.bfloat16,
                        num_heads_q=HQ, num_heads_kv=HKV, headdim=D)
    cam = SimpleNamespace(num_reqs=n, query_start_loc_cpu=torch.from_numpy(qsl.astype(np.int32)),
                          seq_lens_cpu_upper_bound=torch.from_numpy(seqs.astype(np.int32)))
    md = SimpleNamespace(max_query_len=int(qlens.max()), causal=True, mm_prefix_query_range_tensor=None,
                         block_table=bt)
    p = pd._plan(b, cam, md)
    assert p is not None, "plan returned None"
    has_out = "out_p" in inspect.signature(flashinfer.BatchPODWithPagedKVCacheWrapper.run).parameters
    outs = []
    for direct in ([False, True] if has_out else [False]):
        pd._has_out = direct
        o = torch.zeros_like(q)
        pd.run_pod(p, q, k_cache, v_cache, o)
        outs.append(o)
    out = outs[-1]
    same = all(torch.equal(outs[0], o) for o in outs)

    ver = 3 if torch.cuda.get_device_capability()[0] == 9 else 2
    ref = flash_attn_varlen_func(q, k_cache, v_cache, max_seqlen_q=int(qlens.max()),
                                 cu_seqlens_q=torch.from_numpy(qsl.astype(np.int32)).to(dev),
                                 max_seqlen_k=int(seqs.max()),
                                 seqused_k=torch.from_numpy(seqs.astype(np.int32)).to(dev),
                                 softmax_scale=1 / math.sqrt(D), causal=True, block_table=bt, fa_version=ver)
    torch.cuda.synchronize()
    err = (out.float() - ref.float()).abs().max().item()
    ok = torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)
    print(f"{name}: contig={p.contig} direct_out_tested={len(outs) > 1} copy/direct identical={same} "
          f"max diff vs FA {err:.5f} {'PASS' if ok and same else 'FAIL'}")
    return ok and same


results = [
    run_case("decodes first, 1 prefill", [1] * 16 + [512], [1000 + 37 * i for i in range(16)] + [4096]),
    run_case("decodes first, 3 prefills", [1] * 40 + [300, 77, 1024], [2047] * 40 + [5000, 333, 8191]),
    run_case("interleaved order", [1, 256, 1, 1, 129, 1, 1, 1], [700, 3000, 17, 4096, 129, 1, 8000, 65]),
    run_case("prefill first", [700, 1, 1, 1], [9000, 4000, 4001, 16]),
    run_case("big decode batch", [1] * 128 + [1024], [8192] * 128 + [16384]),
]
print("ALL PASS" if all(results) else "SOME FAILED")
