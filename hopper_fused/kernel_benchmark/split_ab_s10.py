# A/B for the vLLM sm_margin PR: does telling FA3 its real SM count matter when it runs inside a green context?
#
# vLLM's flash_attn_varlen_func passes sm_margin=0 to FA3 no matter what. FA3 reads the device's SM count (132),
# not the green context's, so inside a 92-SM pool it still plans for 132 SMs.
# this holds the SM split FIXED and changes only sm_margin, so the PR can state what the fix alone is worth.
#
# per config and split it times decode (pool A) and prefill (pool B) running at the same time, 3 ways:
#   off    sm_margin = 0 in get_scheduler_metadata and in the forward call      (vLLM today)
#   on     sm_margin = 132 - pool size in both                                  (the PR)
#   mixed  sm_margin in get_scheduler_metadata only, forward still 0           (what a caller gets today if they
#          follow get_scheduler_metadata's own sm_margin argument; checks it is still correct)
# all outputs are checked against one full-GPU FA3 call.
#
# usage (from /workspace, nothing else running on the GPU):  python sm_margin_ab_v1.py 2>&1 | tee sm_margin_ab_v1.txt
import inspect
import math
import re

import torch
import vllm.vllm_flash_attn.flash_attn_interface as fai
from flashinfer.green_ctx import split_device_green_ctx
from vllm.vllm_flash_attn import get_scheduler_metadata

HQ, HKV, D, PAGE = 32, 8, 128, 16
DT = torch.bfloat16
dev = torch.device("cuda:0")
SC = 1 / math.sqrt(D)
NSM = torch.cuda.get_device_properties(0).multi_processor_count
i32 = dict(dtype=torch.int32, device=dev)


def patched_fa():
    """installed flash_attn_varlen_func with an sm_margin keyword forwarded to the FA3 forward call."""
    src = inspect.getsource(fai.flash_attn_varlen_func)
    n = len(re.findall(r"\b0,\s*#\s*sm_margin", src))
    assert n == 1, f"expected one hardcoded sm_margin in the installed wrapper, found {n}"
    src = re.sub(r"\b0,(\s*)#\s*sm_margin", r"sm_margin,\1# sm_margin", src)
    # add the keyword at the end of the signature: find the ')' that closes 'def flash_attn_varlen_func('
    s = src.index("(")
    depth = 0
    for i in range(s, len(src)):
        depth += (src[i] == "(") - (src[i] == ")")
        if depth == 0:
            body = src[:i].rstrip()
            src = body + ("" if body.endswith(",") else ",") + " sm_margin=0" + src[i:]
            break
    ns = dict(fai.__dict__)
    exec(src, ns)
    return ns["flash_attn_varlen_func"]


fa = patched_fa()


def bench(fn, iters=20, reps=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(20000000)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / iters)
    return sorted(ts)[len(ts) // 2]


def on_streams(*pairs):
    """run each (stream, fn) concurrently, joined back to the current stream."""
    def go():
        main = torch.cuda.current_stream()
        for st, _ in pairs:
            st.wait_stream(main)
        for st, f in pairs:
            with torch.cuda.stream(st):
                f()
        for st, _ in pairs:
            main.wait_stream(st)
    return go


def run(chunk, pctx, bs, ctx, splits, pools):
    torch.manual_seed(1234)
    dp, pp = ctx // PAGE, pctx // PAGE
    total = bs * dp + pp
    k = torch.randn(total, PAGE, HKV, D, dtype=DT, device=dev)
    v = torch.randn_like(k)
    q_d = torch.randn(bs, HQ, D, dtype=DT, device=dev)
    q_p = torch.randn(chunk, HQ, D, dtype=DT, device=dev)
    d_qo, p_qo = torch.arange(bs + 1, **i32), torch.tensor([0, chunk], **i32)
    d_len, p_len = torch.full((bs,), ctx, **i32), torch.tensor([pctx], **i32)
    bt_d = torch.arange(bs * dp, **i32).view(bs, dp)
    bt_p = torch.arange(bs * dp, total, **i32).view(1, pp)
    common = dict(num_heads_q=HQ, num_heads_kv=HKV, headdim=D, qkv_dtype=DT, page_size=PAGE, causal=True)
    o_d, o_p = torch.empty_like(q_d), torch.empty_like(q_p)

    def call_d(meta_m, fwd_m):
        md = get_scheduler_metadata(bs, 1, ctx, cache_seqlens=d_len, cu_seqlens_q=d_qo, sm_margin=meta_m, **common)
        return lambda: fa(q_d, k, v, max_seqlen_q=1, cu_seqlens_q=d_qo, max_seqlen_k=ctx, seqused_k=d_len,
                          softmax_scale=SC, causal=True, block_table=bt_d, out=o_d, scheduler_metadata=md,
                          sm_margin=fwd_m, fa_version=3)

    def call_p(meta_m, fwd_m):
        mp = get_scheduler_metadata(1, chunk, pctx, cache_seqlens=p_len, cu_seqlens_q=p_qo, sm_margin=meta_m, **common)
        return lambda: fa(q_p, k, v, max_seqlen_q=chunk, cu_seqlens_q=p_qo, max_seqlen_k=pctx, seqused_k=p_len,
                          softmax_scale=SC, causal=True, block_table=bt_p, out=o_p, scheduler_metadata=mp,
                          sm_margin=fwd_m, fa_version=3)

    # reference: each alone on the full GPU
    full_d, full_p = call_d(0, 0), call_p(0, 0)
    full_d(); full_p()
    torch.cuda.synchronize()
    ref_d, ref_p = o_d.clone(), o_p.clone()
    t_full_d, t_full_p = bench(full_d), bench(full_p)
    tag = f"chunk {chunk} pctx {pctx} dec {bs}@{ctx}:"
    print(f"{tag} full GPU alone: prefill {t_full_p:.1f} decode {t_full_d:.1f} us", flush=True)

    for ds in splits:
        st_d, st_p, n_d, n_p = pools[ds]
        m_d, m_p = NSM - n_d, NSM - n_p
        res = {}
        for name, (md_, fd_, mp_, fp_) in {"off": (0, 0, 0, 0), "on": (m_d, m_d, m_p, m_p),
                                           "mixed": (m_d, 0, m_p, 0)}.items():
            fd, fp = call_d(md_, fd_), call_p(mp_, fp_)
            both = on_streams((st_d, fd), (st_p, fp))
            o_d.fill_(float("nan")); o_p.fill_(float("nan"))
            try:
                both()
                torch.cuda.synchronize()
            except RuntimeError as e:
                res[name] = f"ERROR ({str(e).splitlines()[0][:80]})"
                continue
            err = max((o_d.float() - ref_d.float()).abs().max().item(), (o_p.float() - ref_p.float()).abs().max().item())
            if not err < 2e-2:
                res[name] = f"WRONG (err {err})"
                continue
            res[name] = (bench(both), bench(on_streams((st_p, fp))), bench(on_streams((st_d, fd))))
        line = f"{tag} split dec {n_d} / pre {n_p} SMs |"
        for name, r in res.items():
            line += f" {name}: " + (r if isinstance(r, str) else f"both {r[0]:.1f} (pre {r[1]:.1f}, dec {r[2]:.1f})") + " |"
        if not isinstance(res["off"], str) and not isinstance(res["on"], str):
            line += f" on vs off {(res['off'][0] / res['on'][0] - 1) * 100:+.1f}%"
        print(line, flush=True)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print(f"gpu: {torch.cuda.get_device_name()} sms: {NSM}", flush=True)
    pools = {}
    for s in (32, 40, 48, 56, 64, 72):
        streams, res = split_device_green_ctx(dev, 1, s)
        pools[s] = (streams[0], streams[1], res[0].sm.smCount, res[1].sm.smCount)
        print(f"pool: decode {res[0].sm.smCount} SMs, prefill {res[1].sm.smCount} SMs", flush=True)
    run(1024, 16384, 64, 4096, (32, 40, 48), pools)
    run(2048, 16384, 64, 8192, (32, 40, 48), pools)
    run(1024, 16384, 64, 16384, (56, 64, 72), pools)
