# shadow correctness check for the fused kernel inside a real vLLM run (VLLM_POD_DISPATCH=4, VLLM_FUSED_SHADOW=N).
#
# after every fused layer call, vLLM's own FA3 forward is run again on the SAME q and the SAME KV cache into a
# scratch buffer (vLLM writes the KV cache outside forward, so this has no side effects). the generation keeps
# using the fused output. every call: max |fused - FA3| over the whole layer output. every N-th call: an exact
# float32 reference for a few rows (the row where fused and FA3 differ most, a decode row, the last prefill row),
# and the error of BOTH kernels against it. if the fused kernel is correct, its float32 error should look like
# FA3's (both are bf16 kernels); a bug shows up as rows where fused is far worse than FA3.
import os

import numpy as np
import torch

PERIOD = int(os.environ.get("VLLM_FUSED_SHADOW", "0"))
S = {"calls": 0, "max_vs_fa3": 0.0, "sum_vs_fa3": 0.0, "ref_rows": 0, "max_err_fused": 0.0, "max_err_fa3": 0.0,
     "sum_err_fused": 0.0, "sum_err_fa3": 0.0, "fused_worse_rows": 0, "worst": ""}


def _ref_row(q, k_cache, v_cache, md_cpu, t, scale):
    """float32 attention for token row t of the batch: q [HQ, D] against its request's causal KV prefix."""
    qsl, seq, bt = md_cpu
    r = int(np.searchsorted(qsl, t, side="right") - 1)
    qlen = int(qsl[r + 1] - qsl[r])
    limit = int(seq[r]) - qlen + (t - int(qsl[r])) + 1  # keys this query may see (bottom-right causal)
    ps = k_cache.shape[1]
    pages = bt[r, :(limit + ps - 1) // ps].to(k_cache.device)
    hkv, d = k_cache.shape[2], k_cache.shape[3]
    k = k_cache[pages].reshape(-1, hkv, d)[:limit].float()
    v = v_cache[pages].reshape(-1, hkv, d)[:limit].float()
    hq = q.shape[1]
    g = hq // hkv
    qq = q[t].float().view(hkv, g, d)
    s = torch.einsum("hgd,nhd->hgn", qq, k) * scale
    p = torch.softmax(s, dim=-1)
    return torch.einsum("hgn,nhd->hgd", p, v).reshape(hq, d), r, qlen, limit


def check(impl, orig_forward, layer, query, key, value, kv_cache, md, output, q, k_cache, v_cache, nt):
    ref = torch.empty_like(output)
    orig_forward(impl, layer, query, key, value, kv_cache, md, ref)
    a = output[:nt].view(nt, -1, impl.head_size).float()
    b = ref[:nt].view(nt, -1, impl.head_size).float()
    d = (a - b).abs()
    per_row = d.amax(dim=(1, 2))
    m = per_row.max().item()
    S["calls"] += 1
    S["max_vs_fa3"] = max(S["max_vs_fa3"], m)
    S["sum_vs_fa3"] += m
    if PERIOD <= 0 or S["calls"] % PERIOD:
        return
    try:
        n = int(md.query_start_loc.shape[0]) - 1
        qsl = md.query_start_loc.cpu().numpy().astype(np.int64)
        seq = md.seq_lens[:n].cpu().numpy().astype(np.int64)
        md_cpu = (qsl, seq, md.block_table[:n].cpu())
        qlen = np.diff(qsl)
        rows = {int(per_row.argmax().item())}
        dec_rows = qsl[:-1][qlen == 1]
        if len(dec_rows):
            rows.add(int(dec_rows[len(dec_rows) // 2]))
        pre = np.nonzero(qlen > 1)[0]
        if len(pre):
            rows.add(int(qsl[pre[-1] + 1] - 1))
        for t in rows:
            x, r, ql, lim = _ref_row(q, k_cache, v_cache, md_cpu, t, impl.scale)
            ef = (a[t] - x).abs().max().item()
            ea = (b[t] - x).abs().max().item()
            S["ref_rows"] += 1
            S["sum_err_fused"] += ef
            S["sum_err_fa3"] += ea
            S["max_err_fa3"] = max(S["max_err_fa3"], ea)
            if ef > S["max_err_fused"]:
                S["max_err_fused"] = ef
                S["worst"] = f"row {t} (request {r}, q_len {ql}, keys {lim}): fused err {ef:.5f} vs FA3 err {ea:.5f}"
            if ef > 2 * ea + 1e-3:
                S["fused_worse_rows"] += 1
    except Exception as e:  # never break the generation because of the checker
        S["worst"] = f"reference failed: {e!r}"


def log():
    if S["calls"] == 0:
        return
    k = max(S["ref_rows"], 1)
    print(f"[fused-shadow] layer calls {S['calls']} | max |fused-FA3| {S['max_vs_fa3']:.5f} mean of per-call max "
          f"{S['sum_vs_fa3'] / S['calls']:.5f} | float32 reference rows {S['ref_rows']}: fused err mean "
          f"{S['sum_err_fused'] / k:.5f} max {S['max_err_fused']:.5f}, FA3 err mean {S['sum_err_fa3'] / k:.5f} max "
          f"{S['max_err_fa3']:.5f}, rows where fused err > 2x FA3 err + 0.001: {S['fused_worse_rows']} | worst: "
          f"{S['worst']}", flush=True)
