# fused prefill + decode attention for vLLM's FlashAttention backend (VLLM_POD_DISPATCH=4).
#
# one kernel per layer for a mixed batch: FlashInfer's Hopper (SM90) paged prefill, patched to launch a fourth
# warpgroup that runs every decode request of the batch on the same SMs (fused_decode_sm90.cuh: TMA tensor
# loads with an L2 evict_first hint, transposed GQA math, split-KV over 512-token chunks with an in-kernel merge).
# the decode job reaches the kernel through FlashInfer's maybe_max_item_len_ptr argument (only read by its
# multi-item-scoring mask mode, which is not used here).
#
# limits: H100 (SM90), BF16 KV cache, head_dim 128, 4 query heads per kv head, page size 16, full causal
# attention; the prefill requests must be one contiguous block of the batch (decode requests can be anywhere).
import ctypes
import hashlib
import os
import pathlib
import re
import shutil

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
HEADER = HERE / "fused_decode_sm90.cuh"
INCLUDE_DIR = pathlib.Path(os.environ.get("VLLM_FUSED_INCLUDE", "/workspace/fi_include_fused_vllm"))
CHUNK = 512  # decode split-KV chunk (tokens); the kernel keeps one page id per lane: CHUNK / 16 <= 32
PROD, CONS, DEC = 72, 176, 88  # registers per thread: producer, 2 consumers, decode warpgroup
FUSED = "(Ktraits::NUM_WARPS == 12 && Ktraits::CTA_KV == 64)"
FUSEDK = "(KernelTraits::NUM_WARPS == 12 && KernelTraits::CTA_KV == 64)"
L_MAX = 256  # attention layers per process (per-layer sync counters and descriptors)
N_FIELDS = 32  # int64 slots per descriptor (28 used)
RING = 64  # pinned staging slots per layer for descriptor uploads


def _sub(text, old, new, count=1):
    n = text.count(old)
    assert n == count, f"expected {count} of {old[:70]!r}, found {n}"
    return text.replace(old, new)


def make_include(dst=INCLUDE_DIR):
    """copy FlashInfer's include dir and patch its SM90 paged prefill to launch the decode warpgroup."""
    import flashinfer.jit.env as jit_env
    hdr = HEADER.read_text()
    tag = hashlib.md5(hdr.encode()).hexdigest()
    if (dst / "FUSED_TAG").exists() and (dst / "FUSED_TAG").read_text() == tag:
        return dst
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(jit_env.FLASHINFER_INCLUDE_DIR, tmp)
    hop = tmp / "flashinfer/attention/hopper"
    (hop / "fused_decode_sm90.cuh").write_text(hdr)
    pf = hop / "prefill_sm90.cuh"
    p = pf.read_text()
    p = _sub(p, '#include "tile_scheduler.cuh"', '#include "tile_scheduler.cuh"\n#include "fused_decode_sm90.cuh"')
    p, n = re.subn(r"/\*CTA_Q_=\*/128,(\s*)/\*CTA_KV_=\*/96,", r"/*CTA_Q_=*/128,\1/*CTA_KV_=*/64,", p)
    assert n == 1, "tile site"
    p = _sub(p, "__launch_bounds__(Ktraits::NUM_WARPS* cutlass::NumThreadsPerWarp, 1)",
             f"__launch_bounds__((Ktraits::NUM_WARPS + ({FUSED} ? 4 : 0)) * cutlass::NumThreadsPerWarp, 1)")
    p = _sub(p, "warpgroup_reg_alloc<Ktraits::NUM_WARPS == 12 ? 216 : 144>",
             f"warpgroup_reg_alloc<Ktraits::NUM_WARPS == 12 ? ({FUSED} ? {CONS} : 216) : 144>")
    anchor = "  if (warp_group_idx == 0) {  // Producer\n"
    p = _sub(p, anchor,
             f"  if constexpr ({FUSED}) {{\n"
             f"    if (warp_group_idx == 3) {{  // decode warpgroup\n"
             f"      cutlass::arch::warpgroup_reg_dealloc<{DEC}>();\n"
             f"      constexpr size_t kPrefillSmem = (sizeof(typename Ktraits::SharedStorage) + 127) / 128 * 128;\n"
             f"      fused::decode_warpgroup(reinterpret_cast<const fused::DecodeDesc*>(maybe_max_item_len_ptr),\n"
             f"                              shared_memory + kPrefillSmem, threadIdx.x - 3 * 128);\n"
             f"      return;\n"
             f"    }}\n"
             f"  }}\n" + anchor)
    p = _sub(p, "    collective_epilogue.store_tail();\n",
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
    (tmp / "FUSED_TAG").write_text(tag)
    if dst.exists():
        shutil.rmtree(dst)
    os.replace(tmp, dst)
    return dst


def use_include(dst=INCLUDE_DIR):
    """make this process JIT-compile FlashInfer's SM90 prefill from the patched include dir."""
    import flashinfer.jit.env as jit_env
    assert (dst / "FUSED_TAG").exists(), f"{dst} missing: run python -m vllm_pod_dispatch.fused_setup first"
    if getattr(jit_env, "_fused_patched", False):
        return
    jit_env.FLASHINFER_INCLUDE_DIR = dst
    orig = jit_env.get_aot_artifacts
    jit_env.get_aot_artifacts = lambda name: () if "sm90" in name else orig(name)
    jit_env._fused_patched = True


def tensor_map(t):
    """128-byte CUtensorMap for a [pages, 16, kv_heads, 128] bf16 view with any strides (vLLM's K and V caches are
    views of [blocks, kv_heads, 16, 2 * 128]): dims (dim, token in page, kv head, page), box (64, 16, 1, 1),
    128 B swizzle. built with the driver's cuTensorMapEncodeTiled; returned as a CUDA uint8 tensor."""
    assert t.dtype == torch.bfloat16 and t.dim() == 4 and t.stride(3) == 1
    lib = ctypes.CDLL("libcuda.so.1")
    fn = lib.cuTensorMapEncodeTiled
    fn.restype = ctypes.c_int
    p64, p32 = ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, p64, p64, p32, p32,
                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    raw = ctypes.create_string_buffer(256)
    addr = (ctypes.addressof(raw) + 127) // 128 * 128
    pages, ps, hkv, d = t.shape
    es = t.element_size()
    dims = (ctypes.c_uint64 * 4)(d, ps, hkv, pages)
    strides = (ctypes.c_uint64 * 3)(t.stride(1) * es, t.stride(2) * es, t.stride(0) * es)
    box = (ctypes.c_uint32 * 4)(64, 16, 1, 1)
    elem = (ctypes.c_uint32 * 4)(1, 1, 1, 1)
    BF16, INTERLEAVE_NONE, SWIZZLE_128B, L2_256B, OOB_NONE = 9, 0, 3, 3, 0
    rc = fn(addr, BF16, 4, t.data_ptr(), dims, strides, box, elem, INTERLEAVE_NONE, SWIZZLE_128B, L2_256B, OOB_NONE)
    assert rc == 0, f"cuTensorMapEncodeTiled failed with CUresult {rc} (shape {tuple(t.shape)}, strides {t.stride()})"
    host = torch.frombuffer(bytearray(ctypes.string_at(addr, 128)), dtype=torch.uint8)
    return host.to(t.device)


def flat_index(rows, npages, width):
    total = int(npages.sum())
    starts = np.repeat(rows * width, npages)
    offs = np.arange(total) - np.repeat(np.cumsum(npages) - npages, npages)
    return starts + offs


def decode_meta(qsl, seq, dec, ps, chunk=CHUNK):
    """host-side decode job for one step. returns (int32 meta array, offsets dict, num work items, flat page
    order of decode requests). layout of meta: kv_indptr | kv_len | rc_req | rc_chunk | req_nchunks |
    req_rc_base | tok_row (all int32)."""
    rows_d = np.nonzero(dec)[0]
    lens = seq[dec].astype(np.int64)
    np_d = (lens + ps - 1) // ps
    nch = (lens + chunk - 1) // chunk
    rc_req = np.repeat(np.arange(len(rows_d)), nch)
    rc_chunk = np.arange(int(nch.sum())) - np.repeat(np.cumsum(nch) - nch, nch)
    req_base = np.cumsum(nch) - nch
    parts = {"kv_indptr": np.concatenate([[0], np.cumsum(np_d)]), "kv_len": lens, "rc_req": rc_req,
             "rc_chunk": rc_chunk, "req_nchunks": nch, "req_rc_base": req_base, "tok_row": qsl[:-1][dec]}
    offs, at = {}, 0
    for k, v in parts.items():
        offs[k] = at
        at += len(v)
    meta = np.concatenate([parts[k] for k in parts]).astype(np.int32)
    return meta, offs, len(rc_req), rows_d, np_d


class FusedPlan:
    pass


class FusedState:
    """per-metadata-builder state: two prefill wrappers used in turn, shared split-KV buffers."""

    def __init__(self, dev, num_heads_kv, max_work):
        import flashinfer
        self.dev = dev
        self.wrappers = [flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=dev), "NHD", backend="fa3") for _ in range(2)]
        self.turn = 0
        self.max_work = max_work
        self.part_o = torch.empty(max_work * num_heads_kv * 4 * 128, dtype=torch.float32, device=dev)
        self.part_ml = torch.empty(max_work * num_heads_kv * 4 * 2, dtype=torch.float32, device=dev)


def plan(b, cam, md, stats):
    """build the fused plan for one step, or None (then the caller runs FA3)."""
    why = None
    if b.kv_cache_dtype != torch.bfloat16:
        why = f"kv cache dtype {b.kv_cache_dtype} (needs bfloat16)"
    elif b.headdim != 128:
        why = f"head dim {b.headdim} (needs 128)"
    elif b.block_size != 16:
        why = f"block size {b.block_size} (needs 16: run vLLM with --block-size 16)"
    elif b.num_heads_q != 4 * b.num_heads_kv:
        why = f"{b.num_heads_q} q heads / {b.num_heads_kv} kv heads (needs 4 per kv head)"
    if why is not None:
        stats["fused_rejected"] += 1
        if stats["fused_rejected"] == 1:
            print(f"[pod-dispatch] fused kernel not usable for this model/config: {why}. using FA3.", flush=True)
        return None
    n = cam.num_reqs
    qsl = cam.query_start_loc_cpu[:n + 1].numpy().astype(np.int64)
    seq = cam.seq_lens_cpu_upper_bound[:n].numpy().astype(np.int64)
    qlen = np.diff(qsl)
    dec = qlen == 1
    nd = int(dec.sum())
    if nd == 0 or nd == n:
        return None
    rows_p = np.nonzero(~dec)[0]
    if rows_p[-1] - rows_p[0] + 1 != len(rows_p):  # prefill requests must be one contiguous block
        stats["fused_noncontig"] += 1
        return None
    ps = b.block_size
    dev = md.block_table.device
    meta, offs, nwork, rows_d, np_d = decode_meta(qsl, seq, dec, ps)
    if not hasattr(b, "_fused"):
        vc = getattr(b, "vllm_config", None)
        mml = getattr(getattr(vc, "model_config", None), "max_model_len", 32768) if vc is not None else 32768
        mns = getattr(getattr(vc, "scheduler_config", None), "max_num_seqs", 256) if vc is not None else 256
        b._fused = FusedState(dev, b.num_heads_kv, max(mns * ((mml + CHUNK - 1) // CHUNK), 1024))
    st = b._fused
    if nwork > st.max_work:
        stats["fused_too_big"] += 1
        return None

    kv_p = seq[~dec]
    np_p = (kv_p + ps - 1) // ps
    bt = md.block_table if md.block_table.is_contiguous() else md.block_table.contiguous()
    width = bt.shape[1]
    flat = np.concatenate([flat_index(rows_d, np_d, width), flat_index(rows_p, np_p, width)])
    flat_gpu = torch.from_numpy(flat).pin_memory().to(dev, non_blocking=True)
    kv_idx = bt.view(-1)[flat_gpu]
    n_pages_d = int(np_d.sum())

    p0, p1 = int(qsl[rows_p[0]]), int(qsl[rows_p[-1] + 1])
    i32 = torch.int32
    qo_p = torch.from_numpy((qsl[rows_p[0]:rows_p[-1] + 2] - p0).astype(np.int32))
    kv_indptr_p = torch.from_numpy(np.concatenate([[0], np.cumsum(np_p)]).astype(np.int32))
    last_p = torch.from_numpy(((kv_p - 1) % ps + 1).astype(np.int32))
    w = st.wrappers[st.turn]
    st.turn ^= 1
    w.plan(qo_p, kv_indptr_p, kv_idx[n_pages_d:], last_p, b.num_heads_q, b.num_heads_kv, b.headdim, ps,
           causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)

    fp = FusedPlan()
    fp.wrapper = w
    fp.p0, fp.p1 = p0, p1
    fp.nd = nd
    fp.nwork = nwork
    fp.page_size = ps
    fp.meta = torch.from_numpy(meta).pin_memory().to(dev, non_blocking=True)
    fp.kv_idx_d = kv_idx[:n_pages_d]
    fp.offs = offs
    # sem (nd * kv_heads counters) + tile counter for every layer; one memset per step
    fp.sync_stride = nd * b.num_heads_kv + 1
    fp.sync = torch.zeros(L_MAX * fp.sync_stride, dtype=i32, device=dev)
    fp.state = st
    return fp


class LayerSlots:
    """per-process descriptors: one device row per attention layer, written through a pinned ring."""

    def __init__(self, dev):
        self.idx = {}
        self.dev_desc = torch.zeros(L_MAX, N_FIELDS, dtype=torch.int64, device=dev)
        self.ring = torch.zeros(RING, L_MAX, N_FIELDS, dtype=torch.int64).pin_memory()
        self.ring_np = self.ring.numpy()
        self.step = 0
        self.tmaps = {}

    def layer(self, key):
        if key not in self.idx:
            assert len(self.idx) < L_MAX, "too many attention layers"
            self.idx[key] = len(self.idx)
        return self.idx[key]

    def tmap_pair(self, k_cache, v_cache):
        key = (k_cache.data_ptr(), tuple(k_cache.shape), tuple(k_cache.stride()), v_cache.data_ptr())
        if key not in self.tmaps:
            self.tmaps[key] = (tensor_map(k_cache), tensor_map(v_cache))
        return self.tmaps[key]


_slots = None


def run(fp, layer_key, q, k_cache, v_cache, out, num_heads_q, num_heads_kv):
    """one layer: prefill rows [p0, p1) through the patched FlashInfer kernel, decode rows by its 4th warpgroup."""
    global _slots
    if _slots is None:
        _slots = LayerSlots(q.device)
    s = _slots
    li = s.layer(layer_key)
    tk, tv = s.tmap_pair(k_cache, v_cache)
    st = fp.state
    meta = fp.meta.data_ptr()
    sem = fp.sync.data_ptr() + 4 * li * fp.sync_stride
    row = s.ring_np[s.step % RING, li]
    row[:28] = (
        q.data_ptr(), out.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        meta + 4 * fp.offs["kv_indptr"], fp.kv_idx_d.data_ptr(), meta + 4 * fp.offs["kv_len"],
        meta + 4 * fp.offs["rc_req"], meta + 4 * fp.offs["rc_chunk"], meta + 4 * fp.offs["req_nchunks"],
        meta + 4 * fp.offs["req_rc_base"], st.part_o.data_ptr(), st.part_ml.data_ptr(), sem,
        sem + 4 * fp.nd * num_heads_kv, fp.nwork * num_heads_kv, CHUNK, fp.page_size,
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), num_heads_kv, num_heads_q,
        0, 0, tk.data_ptr(), tv.data_ptr(), meta + 4 * fp.offs["tok_row"])
    s.dev_desc[li].copy_(s.ring[s.step % RING, li], non_blocking=True)
    w = fp.wrapper
    w._max_item_len_ptr = s.dev_desc[li].view(torch.uint16)
    w.run(q[fp.p0:fp.p1], (k_cache, v_cache), out=out[fp.p0:fp.p1])


def next_step():
    if _slots is not None:
        _slots.step += 1
