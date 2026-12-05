# why is BatchPOD ~2x slower than prefill + decode run one after the other on some shapes?
# hypothesis: inside POD the long-context prefill gets much less KV splitting than the standalone prefill.
# test: time the standalone prefill with KV splitting turned off and compare it with POD.
import math
import torch
import flashinfer

HQ, HKV, D, PAGE = 32, 8, 128, 16
DT = torch.bfloat16
dev = "cuda"


def bench(fn, iters=20, reps=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(20000000)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / iters)
    return sorted(ts)[len(ts) // 2]


def run(chunk, pctx, bs, ctx):
    dp = (ctx + PAGE - 1) // PAGE
    pp = (pctx + PAGE - 1) // PAGE
    total = bs * dp + pp
    k = torch.randn(total, PAGE, HKV, D, dtype=DT, device=dev)
    v = torch.randn_like(k)
    kv = (k, v)
    q_d = torch.randn(bs, HQ, D, dtype=DT, device=dev)
    q_p = torch.randn(chunk, HQ, D, dtype=DT, device=dev)
    i32 = dict(dtype=torch.int32, device=dev)
    d_qo = torch.arange(bs + 1, **i32)
    d_indptr = torch.arange(bs + 1, **i32) * dp
    d_idx = torch.arange(bs * dp, **i32)
    d_last = torch.full((bs,), (ctx - 1) % PAGE + 1, **i32)
    p_qo = torch.tensor([0, chunk], **i32)
    p_indptr = torch.tensor([0, pp], **i32)
    p_idx = torch.arange(bs * dp, total, **i32)
    p_last = torch.tensor([(pctx - 1) % PAGE + 1], **i32)
    ws = lambda: torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev)

    res = {}
    # standalone prefill with the FA2 template (the one POD uses), split on and off
    for name, kw in [("pre_split", {}), ("pre_nosplit", {"disable_split_kv": True})]:
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws(), "NHD", backend="fa2")
        w.plan(p_qo, p_indptr, p_idx, p_last, HQ, HKV, D, PAGE, causal=True, q_data_type=DT, kv_data_type=DT, **kw)
        res[name] = bench(lambda: w.run(q_p, kv))
    dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws(), "NHD", use_tensor_cores=True)
    dec.plan(d_indptr, d_idx, d_last, HQ, HKV, D, PAGE, q_data_type=DT, kv_data_type=DT)
    res["decode"] = bench(lambda: dec.run(q_d, kv))
    pod = flashinfer.BatchPODWithPagedKVCacheWrapper(ws(), "NHD")
    pod.plan(p_qo, p_indptr, p_idx, p_last, d_qo, d_indptr, d_idx, d_last,
             num_qo_heads=HQ, num_kv_heads=HKV, head_dim=D, page_size=PAGE, q_data_type=DT, kv_data_type=DT)
    res["pod"] = bench(lambda: pod.run(q_p, kv, q_d, kv, causal_p=True))
    # POD with an empty-ish decode side is not possible, so also report POD with a single decode request
    print(f"chunk {chunk} pctx {pctx} decode_bs {bs} decode_ctx {ctx}: " +
          " ".join(f"{k}={v:.1f}" for k, v in res.items()) +
          f" seq={res['pre_split'] + res['decode']:.1f}")
    del k, v, kv
    torch.cuda.empty_cache()


print("gpu:", torch.cuda.get_device_name(), "flashinfer:", flashinfer.__version__)
for chunk, pctx in [(512, 16384), (1024, 16384), (512, 4096)]:
    for bs, ctx in [(1, 512), (16, 512), (16, 8192), (64, 1024), (64, 8192)]:
        run(chunk, pctx, bs, ctx)
