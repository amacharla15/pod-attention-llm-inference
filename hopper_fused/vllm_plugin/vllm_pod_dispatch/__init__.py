import inspect
import os
import time
import numpy as np
import torch

# 0 = stock FA3, 1 = POD dispatch, 2 = plan POD but still run FA3 (planning overhead only),
# 3 = POD dispatch but with the old output copies (isolates the direct-output change),
# 4 = fused prefill+decode kernel (fused.py) for every eligible mixed batch
MODE = int(os.environ.get("VLLM_POD_DISPATCH", "0"))
RATIO = float(os.environ.get("VLLM_POD_RATIO", "2.5"))
# above this the prefill is too small to hide anything and POD's decode path is a bit slower than FA3's
RATIO_MAX = float(os.environ.get("VLLM_POD_RATIO_MAX", "20"))
MIN_DECODE_KV = int(os.environ.get("VLLM_POD_MIN_DECODE_KV", "65536"))
LOG_EVERY = int(os.environ.get("VLLM_POD_LOG_EVERY", "200"))

# per-layer attention time model fitted on H100 SXM microbenchmarks (us), see fit_cost_model.py
# decode: sum of decode kv lengths, prefill: sum of q_len * (kv_len - q_len / 2)
TD_A, TD_B = 1.3084e-3, 14.48
TP_A, TP_B = 2.4561e-5, 12.98

_patched = False
_has_out = False
_stats = {"steps": 0, "mixed": 0, "planned": 0, "plan_err": 0, "pod_layers": 0, "fa_layers_planned": 0,
          "copy_layers": 0, "fused_layers": 0, "fused_noncontig": 0, "fused_too_big": 0, "q_copies": 0, "fused_rejected": 0}
_t0 = time.time()


def _log_stats():
    s = _stats
    if s["steps"] % LOG_EVERY == 0:
        print(f"[pod-dispatch] mode {MODE} steps {s['steps']} mixed {s['mixed']} planned {s['planned']} "
              f"pod_layers {s['pod_layers']} copy_layers {s['copy_layers']} "
              f"planned_but_fa_layers {s['fa_layers_planned']} plan_err {s['plan_err']} "
              f"fused_layers {s['fused_layers']} fused_noncontig {s['fused_noncontig']} "
              f"fused_too_big {s['fused_too_big']} q_copies {s['q_copies']} fused_rejected {s['fused_rejected']} "
              f"elapsed {time.time() - _t0:.0f}s", flush=True)
        if MODE == 4:
            from . import shadow
            shadow.log()


def _flat_index(rows, npages, width):
    total = int(npages.sum())
    starts = np.repeat(rows * width, npages)
    offs = np.arange(total) - np.repeat(np.cumsum(npages) - npages, npages)
    return starts + offs


class PodPlan:
    pass


def _plan(b, cam, md):
    import flashinfer
    if getattr(b, "dcp_world_size", 1) > 1 or md.max_query_len <= 1:
        return None
    if md.causal is not True or md.mm_prefix_query_range_tensor is not None:
        return None
    if getattr(b, "rswa_window", None) is not None:
        return None
    vc = getattr(b, "vllm_config", None)
    # with speculative decoding seq_lens_cpu_upper_bound can overshoot the real decode lengths
    if vc is not None and getattr(vc, "speculative_config", None) is not None:
        return None
    if b.kv_cache_dtype not in (torch.bfloat16, torch.float16):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if not hasattr(b, "_pod_sm"):
        b._pod_sm = torch.cuda.get_device_capability()[0]
        if b._pod_sm != 9:
            print("[pod-dispatch] warning: cost model was fitted on H100 (SM90), this GPU is different", flush=True)
    if cam.seq_lens_cpu_upper_bound is None:
        return None

    n = cam.num_reqs
    qsl = cam.query_start_loc_cpu[:n + 1].numpy().astype(np.int64)
    seq = cam.seq_lens_cpu_upper_bound[:n].numpy().astype(np.int64)
    qlen = np.diff(qsl)
    dec = qlen == 1
    nd = int(dec.sum())
    if nd == 0 or nd == n:
        return None
    _stats["mixed"] += 1
    if MODE == 4:
        from . import fused
        return fused.plan(b, cam, md, _stats)

    ql_p = qlen[~dec]
    kv_p = seq[~dec]
    wd = int(seq[dec].sum())
    wp = float((ql_p * (kv_p - ql_p / 2.0)).sum())
    ratio = (TD_A * wd + TD_B) / (TP_A * wp + TP_B)
    if ratio < RATIO or ratio > RATIO_MAX or wd < MIN_DECODE_KV:
        return None

    ps = b.block_size
    dev = md.block_table.device
    rows_d = np.nonzero(dec)[0]
    rows_p = np.nonzero(~dec)[0]
    np_d = (seq[dec] + ps - 1) // ps
    np_p = (kv_p + ps - 1) // ps
    bt = md.block_table if md.block_table.is_contiguous() else md.block_table.contiguous()
    width = bt.shape[1]
    flat = np.concatenate([_flat_index(rows_d, np_d, width), _flat_index(rows_p, np_p, width)])
    flat_gpu = torch.from_numpy(flat).pin_memory().to(dev, non_blocking=True)
    kv_idx = bt.view(-1)[flat_gpu]
    n_pages_d = int(np_d.sum())

    i32 = torch.int32
    qo_d = torch.arange(nd + 1, dtype=i32)
    kv_indptr_d = torch.from_numpy(np.concatenate([[0], np.cumsum(np_d)]).astype(np.int32))
    last_d = torch.from_numpy(((seq[dec] - 1) % ps + 1).astype(np.int32))
    qo_p = torch.from_numpy(np.concatenate([[0], np.cumsum(ql_p)]).astype(np.int32))
    kv_indptr_p = torch.from_numpy(np.concatenate([[0], np.cumsum(np_p)]).astype(np.int32))
    last_p = torch.from_numpy(((kv_p - 1) % ps + 1).astype(np.int32))

    # two wrappers used in turn so a new plan never overwrites one still in flight
    if not hasattr(b, "_pod_wrappers"):
        b._pod_wrappers = [flashinfer.BatchPODWithPagedKVCacheWrapper(
            torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev), "NHD") for _ in range(2)]
        b._pod_turn = 0
    w = b._pod_wrappers[b._pod_turn]
    b._pod_turn ^= 1
    w.plan(qo_p, kv_indptr_p, kv_idx[n_pages_d:], last_p,
           qo_d, kv_indptr_d, kv_idx[:n_pages_d], last_d,
           num_qo_heads=b.num_heads_q, num_kv_heads=b.num_heads_kv, head_dim=b.headdim,
           page_size=ps, q_data_type=b.kv_cache_dtype, kv_data_type=b.kv_cache_dtype)

    p = PodPlan()
    p.wrapper = w
    p.page_size = ps
    p.nd = nd
    p.contig = bool(dec[:nd].all())
    if not p.contig:
        tok_d = qsl[:-1][dec]
        tok_p = np.concatenate([np.arange(qsl[r], qsl[r + 1]) for r in rows_p])
        p.d_idx = torch.from_numpy(tok_d).pin_memory().to(dev, non_blocking=True)
        p.p_idx = torch.from_numpy(tok_p).pin_memory().to(dev, non_blocking=True)
    return p


def run_pod(p, q, k_cache, v_cache, out):
    kv = (k_cache, v_cache)
    if p.contig and _has_out and MODE != 3 and out.is_contiguous():
        # POD writes straight into vLLM's output buffer, no extra copies
        p.wrapper.run(q[p.nd:], kv, q[:p.nd], kv, causal_p=True, out_p=out[p.nd:], out_d=out[:p.nd])
        return
    _stats["copy_layers"] += 1
    if p.contig:
        q_d, q_p = q[:p.nd], q[p.nd:]
    else:
        q_d, q_p = q.index_select(0, p.d_idx), q.index_select(0, p.p_idx)
    o_p, o_d = p.wrapper.run(q_p, kv, q_d, kv, causal_p=True)
    if p.contig:
        out[:p.nd].copy_(o_d)
        out[p.nd:].copy_(o_p)
    else:
        out.index_copy_(0, p.d_idx, o_d)
        out.index_copy_(0, p.p_idx, o_p)


def _impl_ok(impl, fa):
    return (getattr(impl, "dcp_world_size", 1) == 1
            and tuple(impl.sliding_window) == (-1, -1)
            and impl.alibi_slopes is None
            and not impl.logits_soft_cap
            and impl.sinks is None
            and not fa.is_quantized_kv_cache(impl.kv_cache_dtype)
            and impl.attn_type == fa.AttentionType.DECODER
            and abs(impl.scale - impl.head_size ** -0.5) < 1e-6)


def register():
    global _patched, _has_out
    if MODE == 0 or _patched:
        return
    _patched = True
    import flashinfer
    from vllm.v1.attention.backends import flash_attn as fa

    params = inspect.signature(flashinfer.BatchPODWithPagedKVCacheWrapper.run).parameters
    _has_out = "out_p" in params and "out_d" in params
    if MODE == 4:
        from . import fused
        fused.use_include()

    orig_build = fa.FlashAttentionMetadataBuilder.build
    orig_forward = fa.FlashAttentionImpl.forward

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        md = orig_build(self, common_prefix_len, common_attn_metadata, fast_build)
        md.pod = None
        if fast_build or common_prefix_len > 0:
            return md
        _stats["steps"] += 1
        if MODE == 4:
            from . import fused
            fused.next_step()
        try:
            md.pod = _plan(self, common_attn_metadata, md)
        except Exception as e:
            _stats["plan_err"] += 1
            print(f"[pod-dispatch] plan failed, using FA: {e!r}", flush=True)
        if md.pod is not None:
            _stats["planned"] += 1
        _log_stats()
        return md

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        p = getattr(attn_metadata, "pod", None) if attn_metadata is not None else None
        if p is None:
            return orig_forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                                output_scale, output_block_scale)
        k_cache, v_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        if (MODE == 2 or output_scale is not None or output_block_scale is not None
                or not _impl_ok(self, fa) or k_cache.shape[1] != p.page_size):
            _stats["fa_layers_planned"] += 1
            return orig_forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                                output_scale, output_block_scale)
        nt = attn_metadata.num_actual_tokens
        q = query[:nt]
        if q.dim() == 2:
            q = q.view(nt, self.num_heads, self.head_size)
        out = output[:nt].view(nt, self.num_heads, self.head_size)
        if MODE == 4:
            from . import fused
            if not out.is_contiguous():
                _stats["fa_layers_planned"] += 1
                return orig_forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                                    output_scale, output_block_scale)
            if not q.is_contiguous():  # the decode warpgroup assumes [tokens, heads, 128] packed q
                _stats["q_copies"] += 1
                q = q.contiguous()
            fused.run(p, id(self), q, k_cache, v_cache, out, self.num_heads, self.num_kv_heads)
            _stats["fused_layers"] += 1
            from . import shadow
            if shadow.PERIOD > 0:
                shadow.check(self, orig_forward, layer, query, key, value, kv_cache, attn_metadata, output,
                             q, k_cache, v_cache, nt)
            return output
        run_pod(p, q, k_cache, v_cache, out)
        _stats["pod_layers"] += 1
        return output

    fa.FlashAttentionMetadataBuilder.build = build
    fa.FlashAttentionImpl.forward = forward
    print(f"[pod-dispatch] enabled: mode {MODE}, ratio {RATIO}..{RATIO_MAX}, min decode kv {MIN_DECODE_KV}, "
          f"direct output buffers: {_has_out}", flush=True)
