# vllm-pod-dispatch v6 (prototype)

Per-batch choice between vLLM's FlashAttention (FA3) path and FlashInfer BatchPOD for mixed
prefill+decode batches. POD is used only when the predicted decode attention time is at least
2.5x the prefill attention time. Off unless VLLM_POD_DISPATCH is 1 or 2.

VLLM_POD_DISPATCH: 0 = stock FA3, 1 = POD dispatch, 2 = plan POD but still run FA3 (planning overhead only), 3 = POD with output copies

Changes from v1:
- patch_flashinfer_pod.py adds out_p/out_d to BatchPOD.run so POD writes straight into vLLM's
  output buffer (no per-layer output copies). Without the patch the plugin falls back to copies.
- disabled when speculative decoding is on (upper-bound seq lens are not exact there)
- counts real per-layer POD executions, copies and fallbacks
- run_serving_v2.sh: repeats, alternating mode order, one result file per run, FLASH_ATTN forced
- check_logprobs.py / compare_logprobs.py: logprob comparison up to the first divergence
- fit_cost_model.py + data/: the cost model fit and the H100 logs it was fitted on

Limits: BF16/FP16 KV cache, full causal attention, no sliding window, no softcap, no sinks,
no ALiBi, no DCP, no speculative decoding. Cost model fitted on H100 SXM only.

v5: POD only when 2.5 <= predicted decode/prefill ratio <= 20 (VLLM_POD_RATIO_MAX). spatial_share_v1.py tests SM-partitioned FA3 prefill + FA3 decode with green contexts.

v6: VLLM_POD_DISPATCH=4 runs a fused prefill+decode kernel for every mixed batch (vllm_pod_dispatch/fused.py +
fused_decode_sm90.cuh): FlashInfer's SM90 paged prefill with a 4th warpgroup that runs all decode requests on the
same SMs (TMA tensor loads with L2 evict_first, transposed GQA math, 512-token split-KV with an in-kernel merge).
Reads vLLM's KV cache in place through 4-D tensor maps; decode rows can be anywhere in the batch, prefill rows must be
one contiguous block (else FA3). Needs H100, BF16 KV, head dim 128, 4 q heads per kv head, page size 16.
Setup: python -m vllm_pod_dispatch.fused_setup. Test: python test_fused_layout.py. Full run: bash run_e2e_s11.sh.
