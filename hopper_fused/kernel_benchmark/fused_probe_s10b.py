# s10: does transposed (swapAB) GQA decode math let decode run faster beside prefill? (decode header v8)
#
# s9 showed: with TMA loads the fused kernel ties FA3 on config 1 (741 vs 746 us), and decode only reaches
# ~1.25 TB/s while prefill runs because its tensor-core math is starved (loads at ~1.9 TB/s would cost prefill
# only ~1.15x). the old decode math wastes 75% of each MMA (4 real query heads in a 16-row tile). the transposed
# math puts the heads on the n=8 side: 16 MMAs per 16-token stage instead of 32 (TensorRT-LLM XQA's swapAB idea).
#
# variants (same prefill, tile 128x64, registers 72/176/176/88, TMA tensor layout; configs 1 and 5):
#   m_old          math only (no K/V loads, synthetic shared memory), old layout   -> decode math speed beside prefill
#   m_t            math only, transposed                                           -> the kill test
#   tma_real_ef    real decode, TMA + evict_first, old math   (= s9 best, same-session baseline)
#   tma_real_t_ef  real decode, TMA + evict_first, transposed math (output checked)
# targets (config 1): decode >= ~1.9 TB/s while prefill runs; fused_both below FA3 (745.6 us, s9 same day),
# toward the green-context split (618.0 us, s9 same day).
#
# s10b = s10 + review fixes: smoke also checks a single-chunk decode and partial last pages (ctx 500, 1300),
# every timing prints its 5 repetitions, valid default variant.
# usage: bash run_all_s10b.sh    or:  python fused_probe_s10b.py <variant> [smoke]
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys

# name: (DEC_LOAD, DEC_MATH, DEC_EVICT); DEC_LOAD 0 cp.async, 1 TMA row copies, 2 TMA tensor copies
# name: (DEC_LOAD, DEC_MATH, DEC_EVICT, DEC_MATH_T, DEC_SKIP_LOADS)
VARIANTS = {
    "m_old": (2, True, False, False, True), "m_t": (2, True, False, True, True),
    "tma_real_ef": (2, True, True, False, False), "tma_real_t_ef": (2, True, True, True, False),
}
VAR = sys.argv[1] if len(sys.argv) > 1 else "tma_real_t_ef"
SMOKE = len(sys.argv) > 2 and sys.argv[2] == "smoke"
FAILED = []
assert VAR in VARIANTS, f"variant must be one of {list(VARIANTS)}"
LOAD, MATH, EVICT, MATH_T, SKIP = VARIANTS[VAR]
CHECK_DEC = MATH and not SKIP  # math-only variants compute on synthetic data
MODE = VAR  # printed in the result lines
TAG = f"fused_s10_{VAR}"  # same tag as s10: reuses the same compiled kernel
os.environ["FLASHINFER_WORKSPACE_BASE"] = f"/workspace/fi_ws_{TAG}"
HERE = pathlib.Path(__file__).resolve().parent

import torch
import flashinfer
import flashinfer.jit.env as jit_env
try:  # FA3 is only needed for mode 0 (timings vs FA3) and as a reference; modes 1-4 can run without vLLM
    from vllm.vllm_flash_attn import flash_attn_varlen_func, get_scheduler_metadata
    HAVE_FA3 = True
except ImportError:
    HAVE_FA3 = False

PROD, CONS, DEC = 72, 176, 88
FUSED = "(Ktraits::NUM_WARPS == 12 && Ktraits::CTA_KV == 64)"
FUSEDK = "(KernelTraits::NUM_WARPS == 12 && KernelTraits::CTA_KV == 64)"
CHUNK = 512


def sub(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"expected {count} of {old[:70]!r}, found {n}"
    return text.replace(old, new)


def make_include():
    src = jit_env.FLASHINFER_INCLUDE_DIR
    dst = pathlib.Path(f"/workspace/fi_include_{TAG}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    hop = dst / "flashinfer/attention/hopper"
    hdr = (HERE / "fused_decode_sm90_v8.cuh").read_text()
    hdr = sub(hdr, "constexpr int DEC_LOAD = 0;", f"constexpr int DEC_LOAD = {LOAD};")
    hdr = sub(hdr, "constexpr bool DEC_MATH = true;", f"constexpr bool DEC_MATH = {'true' if MATH else 'false'};")
    hdr = sub(hdr, "constexpr bool DEC_EVICT = false;", f"constexpr bool DEC_EVICT = {'true' if EVICT else 'false'};")
    hdr = sub(hdr, "constexpr bool DEC_MATH_T = false;", f"constexpr bool DEC_MATH_T = {'true' if MATH_T else 'false'};")
    hdr = sub(hdr, "constexpr bool DEC_SKIP_LOADS = false;",
              f"constexpr bool DEC_SKIP_LOADS = {'true' if SKIP else 'false'};")
    (hop / "fused_decode_sm90.cuh").write_text(hdr)
    pf = hop / "prefill_sm90.cuh"
    p = pf.read_text()
    p = sub(p, '#include "tile_scheduler.cuh"', '#include "tile_scheduler.cuh"\n#include "fused_decode_sm90.cuh"')
    p, n = re.subn(r"/\*CTA_Q_=\*/128,(\s*)/\*CTA_KV_=\*/96,", r"/*CTA_Q_=*/128,\1/*CTA_KV_=*/64,", p)
    assert n == 1, "tile site"
    p = sub(p, "__launch_bounds__(Ktraits::NUM_WARPS* cutlass::NumThreadsPerWarp, 1)",
            f"__launch_bounds__((Ktraits::NUM_WARPS + ({FUSED} ? 4 : 0)) * cutlass::NumThreadsPerWarp, 1)")
    p = sub(p, "warpgroup_reg_alloc<Ktraits::NUM_WARPS == 12 ? 216 : 144>",
            f"warpgroup_reg_alloc<Ktraits::NUM_WARPS == 12 ? ({FUSED} ? {CONS} : 216) : 144>")
    anchor = "  if (warp_group_idx == 0) {  // Producer\n"
    p = sub(p, anchor,
            f"  if constexpr ({FUSED}) {{\n"
            f"    if (warp_group_idx == 3) {{  // decode warpgroup\n"
            f"      cutlass::arch::warpgroup_reg_dealloc<{DEC}>();\n"
            f"      constexpr size_t kPrefillSmem = (sizeof(typename Ktraits::SharedStorage) + 127) / 128 * 128;\n"
            f"      fused::decode_warpgroup(reinterpret_cast<const fused::DecodeDesc*>(maybe_max_item_len_ptr),\n"
            f"                              shared_memory + kPrefillSmem, threadIdx.x - 3 * 128);\n"
            f"      return;\n"
            f"    }}\n"
            f"  }}\n" + anchor)
    p = sub(p, "    collective_epilogue.store_tail();\n",
            "    collective_epilogue.store_tail();\n"
            f"    if constexpr ({FUSED}) {{\n"
            "      if ((threadIdx.x & 127) == 0)\n"
            "        fused::mark_prefill_end(reinterpret_cast<const fused::DecodeDesc*>(maybe_max_item_len_ptr), warp_group_idx);\n"
            "    }\n")
    k = p.index("cudaError_t BatchPrefillWithPagedKVCacheKernelTraitsDispatched(")
    cta = "static constexpr int ctaSize = KernelTraits::NUM_WARPS * 32;"
    at = p.index(cta, k)
    p = p[:at] + f"static constexpr int ctaSize = (KernelTraits::NUM_WARPS + ({FUSEDK} ? 4 : 0)) * 32;" + p[at + len(cta):]
    sm = "int smem_size = sizeof(typename KernelTraits::SharedStorage);"
    at = p.index(sm, k)
    p = (p[:at] + f"int smem_size = {FUSEDK} ? (int)((sizeof(typename KernelTraits::SharedStorage) + 127) / 128 * 128 "
         f"+ fused::DEC_SMEM) : (int)sizeof(typename KernelTraits::SharedStorage);" + p[at + len(sm):])
    pf.write_text(p)
    jit_env.FLASHINFER_INCLUDE_DIR = dst
    orig = jit_env.get_aot_artifacts
    jit_env.get_aot_artifacts = lambda name: () if "sm90" in name else orig(name)
    print(f"patched include: {dst} (fused: {PROD}/{CONS}/{CONS}/{DEC}, tile 128x64, decode chunk {CHUNK}, "
          f"mode {MODE})", flush=True)


if __name__ == "__main__":
    make_include()

HQ, HKV, D, PAGE = 32, 8, 128, 16
DT = torch.bfloat16
dev = torch.device("cuda:0")
SC = 1 / math.sqrt(D)
i32 = dict(dtype=torch.int32, device=dev)
NAN = float("nan")
# best green-context SM split per config (us): sm_margin_ab_v1.txt ("on") and spatial_sm_margin.txt
SPLIT_BEST = {(1024, 16384, 64, 4096): 618.0, (2048, 16384, 64, 8192): 1204.7, (512, 16384, 16, 8192): 419.8,
              (512, 16384, 128, 1024): 416.6, (1024, 16384, 64, 16384): 1430.0, (512, 4096, 64, 2048): 212.5}
# FA3 mixed-batch call measured the same day as s9 (s9_fa3_check.txt), used when vLLM is not installed
FA3_S9 = {(1024, 16384, 64, 4096): 745.6, (1024, 16384, 64, 16384): 1752.9}


def tensor_map(t):
    """128-byte CUtensorMap for a [pages, 16, HKV, D] bf16 cache: dims (D, HKV, tokens), box (64, 1, 16),
    128 B swizzle. built with the driver's cuTensorMapEncodeTiled through ctypes; returned as a CUDA uint8 tensor."""
    import ctypes
    assert t.is_contiguous() and t.dtype == torch.bfloat16
    lib = ctypes.CDLL("libcuda.so.1")
    fn = lib.cuTensorMapEncodeTiled
    fn.restype = ctypes.c_int
    u64x3, u64x2, u32x3 = ctypes.c_uint64 * 3, ctypes.c_uint64 * 2, ctypes.c_uint32 * 3
    p64, p32 = ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, p64, p64, p32, p32,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    raw = ctypes.create_string_buffer(128 + 128)
    addr = (ctypes.addressof(raw) + 127) // 128 * 128
    pages, ps, hkv, d = t.shape
    es = t.element_size()
    BF16, INTERLEAVE_NONE, SWIZZLE_128B, L2_256B, OOB_NONE = 9, 0, 3, 3, 0
    rc = fn(addr, BF16, 3, t.data_ptr(), u64x3(d, hkv, pages * ps), u64x2(t.stride(2) * es, t.stride(1) * es),
            u32x3(64, 1, 16), u32x3(1, 1, 1), INTERLEAVE_NONE, SWIZZLE_128B, L2_256B, OOB_NONE)
    assert rc == 0, f"cuTensorMapEncodeTiled failed with CUresult {rc}"
    host = torch.frombuffer(bytearray(ctypes.string_at(addr, 128)), dtype=torch.uint8)
    return host.to(dev)


REPS = {}  # every repetition of the last bench of each function, sorted (us)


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
    REPS[fn] = sorted(ts)
    return sorted(ts)[len(ts) // 2]


def maxerr(a, b):
    d = (a.float() - b.float()).abs()
    return float("inf") if torch.isnan(d).any() else d.max().item()


def torch_ref(q, k, v, pages, kv_len, q_pos):
    kk = k[pages.long()].reshape(-1, HKV, D)[:kv_len].float().repeat_interleave(HQ // HKV, dim=1)
    vv = v[pages.long()].reshape(-1, HKV, D)[:kv_len].float().repeat_interleave(HQ // HKV, dim=1)
    s = torch.einsum("nhd,lhd->hnl", q.float(), kk) * SC
    mask = torch.arange(kv_len, device=dev)[None, :] > q_pos[:, None]
    return torch.einsum("hnl,lhd->nhd", s.masked_fill(mask[None], float("-inf")).softmax(-1), vv)


class DecodeJob:
    """the int64 descriptor + buffers the decode warpgroup reads (field order = fused::DecodeDesc)."""

    def __init__(self, q_d, k, v, d_indptr, d_idx, lens_cpu, empty=False):
        bs = q_d.shape[0]
        nch = [(n + CHUNK - 1) // CHUNK for n in lens_cpu]
        rc_req, rc_chunk, base = [], [], []
        for r, c in enumerate(nch):
            base.append(len(rc_req))
            rc_req += [r] * c
            rc_chunk += list(range(c))
        num_tiles = 0 if empty else len(rc_req) * HKV
        self.o = torch.full_like(q_d, NAN)
        self.sync = torch.zeros(bs * HKV + 1, **i32)  # per-(request, kv head) counters + tile counter
        self.keep = [torch.tensor(x, **i32) for x in (lens_cpu, rc_req, rc_chunk, nch, base)]
        self.part_o = torch.empty(max(len(rc_req) * HKV, 1) * 4 * D, dtype=torch.float32, device=dev)
        self.part_ml = torch.empty(max(len(rc_req) * HKV, 1) * 4 * 2, dtype=torch.float32, device=dev)
        kv_len, rc_r, rc_c, req_nch, req_base = self.keep
        st = k.stride()
        fields = [q_d.data_ptr(), self.o.data_ptr(), k.data_ptr(), v.data_ptr(), d_indptr.data_ptr(),
                  d_idx.data_ptr(), kv_len.data_ptr(), rc_r.data_ptr(), rc_c.data_ptr(), req_nch.data_ptr(),
                  req_base.data_ptr(), self.part_o.data_ptr(), self.part_ml.data_ptr(), self.sync.data_ptr(),
                  self.sync.data_ptr() + 4 * bs * HKV, num_tiles, CHUNK, PAGE, st[0], st[1], st[2], HKV, HQ]
        self.ts_cta = torch.zeros(16 * 4096, dtype=torch.int64, device=dev)
        self.ts_tile = torch.zeros(2 * max(num_tiles, 1), dtype=torch.int64, device=dev)
        fields += [self.ts_cta.data_ptr(), self.ts_tile.data_ptr()]
        self.tmaps = (tensor_map(k), tensor_map(v)) if LOAD == 2 else None
        fields += [m.data_ptr() for m in self.tmaps] if self.tmaps else [0, 0]
        self.num_tiles = num_tiles
        # K+V bytes each decode tile streams (one kv head, up to CHUNK rows)
        rows = [min(CHUNK, lens_cpu[r] - c * CHUNK) for r, c in zip(rc_req, rc_chunk)]
        self.tile_bytes = torch.tensor([x * D * 2 * 2 for x in rows for _ in range(HKV)], dtype=torch.float64)
        self.desc = torch.tensor(fields, dtype=torch.int64, device=dev)
        self.desc16 = self.desc.view(torch.uint16)
        # same job without the timestamp pointers (ts_cta, ts_tile = fields -4, -3): used for every timed run
        nots = list(fields)
        nots[-4] = nots[-3] = 0
        self.desc_nots = torch.tensor(nots, dtype=torch.int64, device=dev)
        self.desc16_nots = self.desc_nots.view(torch.uint16)
        self.refs = (q_d, k, v, d_indptr, d_idx)  # keep alive


def run(chunk, pctx, bs, ctx, ws):
    torch.manual_seed(1234)
    dp = (ctx + PAGE - 1) // PAGE
    pp = (pctx + PAGE - 1) // PAGE
    total = bs * dp + pp
    k = torch.randn(total, PAGE, HKV, D, dtype=DT, device=dev)
    v = torch.randn_like(k)
    kv = (k, v)
    q_d = torch.randn(bs, HQ, D, dtype=DT, device=dev)
    q_p = torch.randn(chunk, HQ, D, dtype=DT, device=dev)
    tag = f"[{TAG}] chunk {chunk} pctx {pctx} decode_bs {bs} decode_ctx {ctx}:"
    d_qo = torch.arange(bs + 1, **i32)
    d_indptr = torch.arange(bs + 1, **i32) * dp
    d_idx = torch.arange(bs * dp, **i32)
    d_len = torch.full((bs,), ctx, **i32)
    p_qo = torch.tensor([0, chunk], **i32)
    p_idx = torch.arange(bs * dp, total, **i32)
    p_len = torch.tensor([pctx], **i32)
    bt = torch.zeros(bs + 1, max(dp, pp), **i32)
    bt[:bs, :dp] = d_idx.view(bs, dp)
    bt[bs, :pp] = p_idx
    bt_d, bt_p = bt[:bs].contiguous(), bt[bs:].contiguous()
    q_all = torch.cat([q_d, q_p])
    m_qo = torch.cat([d_qo, torch.tensor([bs + chunk], **i32)])
    m_len = torch.cat([d_len, p_len])
    ref_p = ref_d = None
    e32 = 0.0
    if HAVE_FA3:
        common = dict(num_heads_q=HQ, num_heads_kv=HKV, headdim=D, qkv_dtype=DT, page_size=PAGE, causal=True)
        meta_m = get_scheduler_metadata(batch_size=bs + 1, max_seqlen_q=chunk, max_seqlen_k=max(ctx, pctx),
                                        cache_seqlens=m_len, cu_seqlens_q=m_qo, **common)
        meta_p = get_scheduler_metadata(batch_size=1, max_seqlen_q=chunk, max_seqlen_k=pctx, cache_seqlens=p_len,
                                        cu_seqlens_q=p_qo, **common)
        meta_d = get_scheduler_metadata(batch_size=bs, max_seqlen_q=1, max_seqlen_k=ctx, cache_seqlens=d_len,
                                        cu_seqlens_q=d_qo, **common)
        o_all, o_pref, o_dref = torch.empty_like(q_all), torch.empty_like(q_p), torch.empty_like(q_d)

        def fa3_mixed():
            flash_attn_varlen_func(q_all, k, v, max_seqlen_q=chunk, cu_seqlens_q=m_qo, max_seqlen_k=max(ctx, pctx),
                                   seqused_k=m_len, softmax_scale=SC, causal=True, block_table=bt, out=o_all,
                                   scheduler_metadata=meta_m, fa_version=3)

        def fa3_pre():
            flash_attn_varlen_func(q_p, k, v, max_seqlen_q=chunk, cu_seqlens_q=p_qo, max_seqlen_k=pctx,
                                   seqused_k=p_len, softmax_scale=SC, causal=True, block_table=bt_p, out=o_pref,
                                   scheduler_metadata=meta_p, fa_version=3)

        def fa3_dec():
            flash_attn_varlen_func(q_d, k, v, max_seqlen_q=1, cu_seqlens_q=d_qo, max_seqlen_k=ctx, seqused_k=d_len,
                                   softmax_scale=SC, causal=True, block_table=bt_d, out=o_dref,
                                   scheduler_metadata=meta_d, fa_version=3)

        for o in (o_pref, o_dref):
            o.fill_(NAN)
        fa3_pre()
        fa3_dec()
        torch.cuda.synchronize()
        ref_p, ref_d = o_pref.clone(), o_dref.clone()
        rows = torch.tensor([0, chunk // 2, chunk - 1], device=dev)
        e32 = maxerr(ref_p[rows], torch_ref(q_p[rows], k, v, p_idx, pctx, pctx - chunk + rows))
        for i in (0, bs - 1):
            e32 = max(e32, maxerr(ref_d[i:i + 1], torch_ref(q_d[i:i + 1], k, v, d_idx[i * dp:(i + 1) * dp], ctx,
                                                            torch.tensor([ctx - 1], device=dev))))
    if not e32 < 2e-2:
        print(f"{tag} FAILED reference check {e32:.4f}", flush=True)
        FAILED.append(tag)
        return

    # real prefill job, and a 1-token prefill job (for timing decode alone inside the fused kernel)
    pre = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws[0], "NHD", backend="fa3")
    pre.plan(p_qo, torch.tensor([0, pp], **i32), p_idx, torch.tensor([(pctx - 1) % PAGE + 1], **i32), HQ, HKV, D,
             PAGE, causal=True, q_data_type=DT, kv_data_type=DT)
    q_t = torch.randn(1, HQ, D, dtype=DT, device=dev)
    tiny = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws[1], "NHD", backend="fa3")
    tiny.plan(torch.tensor([0, 1], **i32), torch.tensor([0, 1], **i32), p_idx[:1], torch.tensor([PAGE], **i32), HQ,
              HKV, D, PAGE, causal=True, q_data_type=DT, kv_data_type=DT)
    o_p, o_t = torch.empty_like(q_p), torch.empty_like(q_t)
    lens_cpu = [ctx] * bs
    job = DecodeJob(q_d, k, v, d_indptr, d_idx, lens_cpu)
    nojob = DecodeJob(q_d, k, v, d_indptr, d_idx, lens_cpu, empty=True)

    def fused(wrapper, qq, oo, j, ts=False):
        def fn():
            j.sync.zero_()
            wrapper._max_item_len_ptr = j.desc16 if ts else j.desc16_nots
            wrapper.run(qq, kv, out=oo)
        return fn

    f_pre, f_dec, f_both = fused(pre, q_p, o_p, nojob), fused(tiny, q_t, o_t, job), fused(pre, q_p, o_p, job)
    if CHECK_DEC and ref_d is None:  # no vLLM: decode reference from fp32 torch, every request
        ref_d = torch.cat([torch_ref(q_d[i:i + 1], k, v, d_idx[i * dp:(i + 1) * dp], ctx,
                                     torch.tensor([ctx - 1], device=dev)) for i in range(bs)])
    if ref_p is None:  # no vLLM: reference = this kernel's prefill-only output, spot-checked against fp32 torch
        o_p.fill_(NAN)
        f_pre()
        torch.cuda.synchronize()
        ref_p = o_p.clone()
        rows = torch.tensor([0, chunk // 2, chunk - 1], device=dev)
        e32 = maxerr(ref_p[rows], torch_ref(q_p[rows], k, v, p_idx, pctx, pctx - chunk + rows))
        if not e32 < 2e-2:
            print(f"{tag} FAILED reference check {e32:.4f}", flush=True)
            FAILED.append(tag)
            return
    # correctness: decode alone, prefill alone, both (decode output only checked in mode 0)
    job.o.fill_(NAN)
    f_dec()
    torch.cuda.synchronize()
    e_dec = maxerr(job.o, ref_d) if CHECK_DEC else 0.0
    o_p.fill_(NAN)
    f_pre()
    torch.cuda.synchronize()
    e_pre = maxerr(o_p, ref_p)
    o_p.fill_(NAN)
    job.o.fill_(NAN)
    f_both()
    torch.cuda.synchronize()
    e_both = max(maxerr(o_p, ref_p), maxerr(job.o, ref_d) if CHECK_DEC else 0.0)
    errs = f"err dec {e_dec:.4f} pre {e_pre:.4f} both {e_both:.4f} fp32 {e32:.4f}"
    if not (e_dec < 2e-2 and e_pre < 2e-2 and e_both < 2e-2):
        print(f"{tag} FAILED correctness ({errs})", flush=True)
        FAILED.append(tag)
        return
    if SMOKE:
        print(f"{tag} smoke OK ({errs})", flush=True)
        return
    if HAVE_FA3 and CHECK_DEC:
        r = {"fa3_mixed": bench(fa3_mixed), "fa3_pre": bench(fa3_pre), "fa3_dec": bench(fa3_dec)}
    else:
        r = {}
    r.update({"fused_pre": bench(f_pre), "fused_dec": bench(f_dec), "fused_both": bench(f_both)})
    print(f"{tag} repetitions (us, sorted): fused_both {[round(x, 1) for x in REPS[f_both]]}"
          + (f" fa3_mixed {[round(x, 1) for x in REPS[fa3_mixed]]}" if "fa3_mixed" in r else ""), flush=True)
    split = SPLIT_BEST.get((chunk, pctx, bs, ctx))
    kv_bytes = bs * ctx * HKV * D * 2 * 2
    line = f"{tag} mode {MODE} " + " ".join(f"{n}={x:.1f}" for n, x in r.items())
    if "fa3_mixed" in r:
        line += f" | fused_both vs fa3_mixed {(r['fa3_mixed'] / r['fused_both'] - 1) * 100:+.1f}%"
    elif CHECK_DEC and (chunk, pctx, bs, ctx) in FA3_S9:
        f3 = FA3_S9[(chunk, pctx, bs, ctx)]
        line += f" | vs FA3 (s9 same day, {f3}) {(f3 / r['fused_both'] - 1) * 100:+.1f}%"
    if split:
        line += f" | vs best GPU split ({split}) {(split / r['fused_both'] - 1) * 100:+.1f}%"
    line += f" | fused decode {kv_bytes / (r['fused_dec'] * 1e-6) / 1e12:.2f} TB/s | {errs}"
    print(line, flush=True)

    # one timed launch of each, with the timestamps read back
    tl = {}
    f_ts = {"pre": fused(pre, q_p, o_p, nojob, ts=True), "dec": fused(tiny, q_t, o_t, job, ts=True),
            "both": fused(pre, q_p, o_p, job, ts=True)}
    for name, fn, j in (("pre", f_ts["pre"], nojob), ("dec", f_ts["dec"], job), ("both", f_ts["both"], job)):
        for _ in range(3):
            fn()
        j.ts_cta.zero_()
        j.ts_tile.zero_()
        torch.cuda.synchronize()
        fn()
        torch.cuda.synchronize()
        tl[name] = timeline(j)
    report(tag, tl, job, pre_bytes(chunk, pctx))
    del k, v
    torch.cuda.empty_cache()


def pre_bytes(chunk, pctx, cq=128, ckv=64):
    """K+V bytes the prefill streams into the SMs (each 128-row q tile of each qo head reads its causal kv tiles)."""
    tot = 0
    for qt in range((chunk + cq - 1) // cq):
        last = min((qt + 1) * cq, chunk) - 1 + (pctx - chunk)
        tot += (last + ckv) // ckv * ckv * D * 2 * 2 * HQ
    return tot


def timeline(j):
    """per-block and per-tile times in us since the earliest block start."""
    cta = j.ts_cta.view(-1, 16).cpu()
    live = cta[:, 0] != 0
    cta = cta[live]
    t0 = cta[:, 0].min()
    us = lambda x: (x - t0).double() / 1000.0
    out = {"blocks": int(live.sum()), "pre_end": us(cta[:, 1:3].max(1).values),
           "dec_end": us(cta[:, 4:8].max(1).values)}
    if j.num_tiles:
        tt = j.ts_tile.view(-1, 2).cpu()
        assert bool((tt[:, 0] != 0).all()), "some decode tile has no timestamp"
        out["tile_t"] = us(tt[:, 0])
        out["tile_blk"] = tt[:, 1]
    return out


def rate_tbs(t, b, lo, hi):
    """decode TB/s from tiles finishing in [lo, hi] (steady state; the window avoids start-up and tail)."""
    if hi - lo < 5:
        return float("nan")
    m = (t >= lo) & (t <= hi)
    return float(b[m].sum()) / ((hi - lo) * 1e-6) / 1e12


def report(tag, tl, job, pbytes):
    med = lambda x: float(x.median())
    b = job.tile_bytes
    P, Db, B = tl["pre"], tl["dec"], tl["both"]
    # prefill alone vs fused
    pa_med, pa_max = med(P["pre_end"]), float(P["pre_end"].max())
    pb_med, pb_max = med(B["pre_end"]), float(B["pre_end"].max())
    # decode alone: steady-state rate between 10% and 90% of tiles finished
    td = Db["tile_t"].sort().values
    n = len(td)
    d_alone = rate_tbs(Db["tile_t"], b, float(td[n // 10]), float(td[9 * n // 10]))
    d_end_alone = float(Db["dec_end"].max())
    # fused: decode during prefill = tiles finishing between 20% and 90% of the median prefill end
    t, blk = B["tile_t"], B["tile_blk"]
    ts = t.sort().values
    t90 = float(ts[int(0.90 * (len(ts) - 1))])
    # window = while prefill runs AND decode is still streaming (s6 used 0.9 * pb_med even when decode had
    # already finished, which understated decode's rate in the loads-only modes)
    d_during = rate_tbs(t, b, 0.2 * pb_med, min(0.9 * pb_med, t90))
    dec_end = float(B["dec_end"].max())
    t95 = float(ts[int(0.95 * (len(ts) - 1))])
    d_after = rate_tbs(t, b, pb_max, t95) if t95 > pb_max + 5 else float("nan")
    frac_during = float(b[t <= pb_max].sum() / b.sum())
    # decode tiles per block
    cnt = torch.bincount(blk.long(), minlength=B["blocks"]).double()
    pre_rate_alone = pbytes / (pa_max * 1e-6) / 1e12
    pre_rate_both = pbytes / (pb_max * 1e-6) / 1e12
    print(f"{tag}   blocks {B['blocks']} | prefill end alone med {pa_med:.0f} last {pa_max:.0f} us -> fused med {pb_med:.0f} "
          f"last {pb_max:.0f} us (prefill slowed {pb_med / pa_med:.2f}x)", flush=True)
    print(f"{tag}   decode alone {d_alone:.2f} TB/s (done {d_end_alone:.0f} us) | in fused: {d_during:.2f} TB/s while prefill "
          f"runs ({d_during / d_alone * 100:.0f}% of alone), {d_after:.2f} TB/s after | decode done {dec_end:.0f} us, "
          f"{frac_during * 100:.0f}% of decode bytes finished before prefill did", flush=True)
    print(f"{tag}   K/V into SMs: prefill alone {pre_rate_alone:.2f} TB/s | while overlapped prefill {pre_rate_both:.2f} + "
          f"decode {d_during:.2f} = {pre_rate_both + d_during:.2f} TB/s | decode tiles per block min {cnt.min():.0f} "
          f"med {cnt.median():.0f} max {cnt.max():.0f}", flush=True)


if __name__ == "__main__":
    print("gpu:", torch.cuda.get_device_name(), "flashinfer:", flashinfer.__version__, "variant:", VAR,
          "(load", LOAD, "math", MATH, "evict", EVICT, "transposed", MATH_T, "skip_loads", SKIP, ") vLLM FA3:",
          HAVE_FA3, flush=True)
    ws = [torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev) for _ in range(2)]
    cfgs = [(1024, 16384, 64, 4096), (2048, 16384, 64, 8192), (512, 16384, 16, 8192), (512, 16384, 128, 1024),
            (1024, 16384, 64, 16384), (512, 4096, 64, 2048)]
    # smoke: config 1, plus a single-chunk decode (ctx 500 < chunk 512) and a 3-chunk decode (ctx 1300), both
    # ending in a partially filled page
    cfgs = [cfgs[0], (512, 4096, 16, 500), (512, 4096, 16, 1300)] if SMOKE else [cfgs[0], cfgs[4]]
    for cfg in cfgs:
        run(*cfg, ws)
    if FAILED:
        print("FAILED:", FAILED, flush=True)
        sys.exit(1)
