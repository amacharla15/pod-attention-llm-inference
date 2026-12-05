# can Hopper-native prefill and decode share the GPU without losing what makes them fast?
# cheap test before writing any fused kernel: give decode s SMs and prefill the rest (CUDA green contexts),
# run vLLM's own FA3 prefill and FA3 decode at the same time, compare with FA3 varlen on the whole batch.
import math
import torch
from vllm.vllm_flash_attn import flash_attn_varlen_func
from flashinfer.green_ctx import split_device_green_ctx

HQ, HKV, D, PAGE = 32, 8, 128, 16
DT = torch.bfloat16
dev = torch.device("cuda:0")
SC = 1 / math.sqrt(D)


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


def run(chunk, pctx, bs, ctx, shares):
    dp = (ctx + PAGE - 1) // PAGE
    pp = (pctx + PAGE - 1) // PAGE
    total = bs * dp + pp
    k = torch.randn(total, PAGE, HKV, D, dtype=DT, device=dev)
    v = torch.randn_like(k)
    q_d = torch.randn(bs, HQ, D, dtype=DT, device=dev)
    q_p = torch.randn(chunk, HQ, D, dtype=DT, device=dev)
    i32 = dict(dtype=torch.int32, device=dev)
    bt = torch.zeros(bs + 1, max(dp, pp), **i32)
    for i in range(bs):
        bt[i, :dp] = torch.arange(i * dp, (i + 1) * dp, **i32)
    bt[bs, :pp] = torch.arange(bs * dp, total, **i32)
    q_all = torch.cat([q_d, q_p])
    m_qo = torch.cat([torch.arange(bs + 1, **i32), torch.tensor([bs + chunk], **i32)])
    m_len = torch.tensor([ctx] * bs + [pctx], **i32)
    p_qo = torch.tensor([0, chunk], **i32)
    p_len = torch.tensor([pctx], **i32)
    d_qo = torch.arange(bs + 1, **i32)
    d_len = torch.full((bs,), ctx, **i32)
    o_all = torch.empty_like(q_all)
    o_p = torch.empty_like(q_p)
    o_d = torch.empty_like(q_d)

    def mixed():
        flash_attn_varlen_func(q_all, k, v, max_seqlen_q=chunk, cu_seqlens_q=m_qo, max_seqlen_k=max(ctx, pctx),
                               seqused_k=m_len, softmax_scale=SC, causal=True, block_table=bt, out=o_all,
                               fa_version=3)

    def pre():
        flash_attn_varlen_func(q_p, k, v, max_seqlen_q=chunk, cu_seqlens_q=p_qo, max_seqlen_k=pctx,
                               seqused_k=p_len, softmax_scale=SC, causal=True, block_table=bt[bs:], out=o_p,
                               fa_version=3)

    def dec():
        flash_attn_varlen_func(q_d, k, v, max_seqlen_q=1, cu_seqlens_q=d_qo, max_seqlen_k=ctx,
                               seqused_k=d_len, softmax_scale=SC, causal=True, block_table=bt[:bs], out=o_d,
                               fa_version=3)

    res = {"fa3_mixed": bench(mixed), "pre_full": bench(pre), "dec_full": bench(dec)}
    ref = o_all.clone()
    line = f"chunk {chunk} pctx {pctx} decode_bs {bs} decode_ctx {ctx}: " + " ".join(f"{a}={b:.1f}" for a, b in res.items())
    for s, (st_d, st_p) in shares.items():
        def both():
            main = torch.cuda.current_stream()
            st_d.wait_stream(main)
            st_p.wait_stream(main)
            with torch.cuda.stream(st_d):
                dec()
            with torch.cuda.stream(st_p):
                pre()
            main.wait_stream(st_d)
            main.wait_stream(st_p)
        both()
        torch.cuda.synchronize()
        ok = torch.allclose(o_d.float(), ref[:bs].float(), atol=1e-2, rtol=1e-2) and \
            torch.allclose(o_p.float(), ref[bs:].float(), atol=1e-2, rtol=1e-2)

        def pre_part():
            with torch.cuda.stream(st_p):
                pre()
            torch.cuda.current_stream().wait_stream(st_p)

        def dec_part():
            with torch.cuda.stream(st_d):
                dec()
            torch.cuda.current_stream().wait_stream(st_d)
        t_both = bench(both) if ok else float("nan")
        line += f" | dec_sms={s}: shared={t_both:.1f} pre_alone={bench(pre_part):.1f} dec_alone={bench(dec_part):.1f}"
    print(line, flush=True)
    del k, v
    torch.cuda.empty_cache()


print("gpu:", torch.cuda.get_device_name(), "sms:", torch.cuda.get_device_properties(0).multi_processor_count)
shares = {}
for s in [16, 32, 48, 64]:
    streams, resources = split_device_green_ctx(dev, 1, s)
    shares[resources[0].sm.smCount] = (streams[0], streams[1])
    print("decode partition", resources[0].sm.smCount, "SMs, prefill partition", resources[1].sm.smCount, "SMs")
for chunk, pctx, bs, ctx in [(512, 16384, 16, 8192), (512, 16384, 128, 1024), (1024, 16384, 64, 4096),
                             (2048, 16384, 64, 8192), (1024, 16384, 64, 16384), (512, 4096, 64, 2048)]:
    run(chunk, pctx, bs, ctx, shares)
