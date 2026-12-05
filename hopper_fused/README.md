# Hopper (H100) fused prefill + decode attention kernel

On H100, FlashInfer's BatchPOD (the POD-Attention implementation used in the A100 experiments) is slower than
FlashAttention-3 on prefill-heavy batches, because it is built on the older Ampere-style kernel (no TMA, no wgmma).
This part of the project builds a Hopper-native version of the POD idea and tests it inside vLLM.

## What the kernel does

One kernel per layer runs a mixed batch (prefill requests + decode requests) on the same SMs:

- **Prefill**: FlashInfer 0.7.3's Hopper (SM90) paged prefill kernel, patched to a 128x64 tile and a new register
  split (72 / 176 / 176 / 88 registers per thread for producer, 2 consumers, decode).
- **Decode**: a 4th warpgroup added to every prefill CTA (`kernel/fused_decode_sm90.cuh`). It takes decode work
  items (request, kv head, 512-token chunk) from a global counter while the prefill warpgroups run, and merges the
  chunks of a request inside the kernel (split-KV).
  - K/V loads use TMA tensor copies with an L2 `evict_first` hint, so decode traffic disturbs prefill less.
  - Grouped-query math is transposed (S^T = K Q^T, O^T = V^T P^T): the 4 query heads that share a kv head sit on
    the n = 8 side of the MMA, so a 16-token stage needs 16 MMAs instead of 32. (Same idea as TensorRT-LLM XQA's
    swapAB.)
- Decode requests can be anywhere in the batch (a token-row table); prefill requests must be one contiguous block.
- Limits: H100 (SM90), BF16 KV cache, head dim 128, 4 query heads per kv head, page size 16, full causal attention.

## Results (H100 SXM, Dec 2026)

Kernel level, vLLM's KV layout, 32 q heads / 8 kv heads, one prefill + N decodes (`../results/h100_fused/kernel_vllm_layout.txt`):

| Batch | fused (us) | BatchPOD (us) | vLLM FA3 (us) | fused vs FA3 | fused vs POD |
|---|---|---|---|---|---|
| prefill 1024@16K + 64 decodes @4K | 650.6 | 1050.0 | 841.2 | +29.3% | +61.4% |
| prefill 2048@16K + 64 @8K | 1298.0 | 1941.1 | 1604.1 | +23.6% | +49.5% |
| prefill 512@16K + 16 @8K | 337.4 | 640.4 | 442.0 | +31.0% | +89.8% |
| prefill 512@16K + 128 @1K | 333.1 | 660.1 | 453.0 | +36.0% | +98.2% |
| prefill 1024@16K + 64 @16K | 1716.4 | 1584.6 | 1902.3 | +10.8% | -7.7% |
| prefill 512@4K + 64 @2K | 249.5 | 227.0 | 296.5 | +18.9% | -9.0% |
| prefill 976@8K + 48 @8K (serving-like) | 681.0 | 744.1 | 793.8 | +16.6% | +9.3% |
| prefill 1020@8K + 4 @2K (few decodes) | 310.4 | 459.2 | 284.3 | -8.4% | +47.9% |
| prefill 64@8K + 64 @8K (tiny prefill) | 768.9 | 744.7 | 789.8 | +2.7% | -3.1% |

The fused kernel loses to FA3 when there are only a few decodes (FlashInfer's prefill is slower than FA3's and
there is little decode work to hide), and loses to BatchPOD when decode dominates.

End-to-end serving, Qwen3-4B, vLLM 0.34.0, 8K input / 512 output, 48 concurrent, max-num-batched-tokens 1024,
block size 16 for every mode, 3 runs each (`../results/h100_fused/serving_qwen3_4b.txt`):

| Metric | vLLM FA3 | BatchPOD (dispatch) | fused |
|---|---|---|---|
| Output throughput (tok/s) | 1268.8 +- 1.6 | 1302.7 +- 7.0 (+2.7%) | **1327.5 +- 2.3 (+4.6%)** |
| Mean TPOT (ms) | 32.97 | 31.89 (-3.3%) | **31.43 (-4.7%)** |
| Mean TTFT (ms) | 1759.6 | 1813.9 (+3.1%) | **1697.2 (-3.5%)** |
| Median TTFT (ms) | 577.6 | 573.5 (-0.7%) | **537.4 (-7.0%)** |
| Mean end-to-end latency (ms) | 18607 | 18112 (-2.7%) | **17759 (-4.6%)** |

Correctness (`../results/h100_fused/correctness_qwen3_4b.txt`): on real Qwen3-4B inputs inside vLLM, the fused
kernel's error against a float32 exact reference matches FA3's (mean 0.0092 vs 0.0094 over 8,414 checked rows;
1 row where the fused error was more than twice FA3's). Greedy generations match FA3's as closely as BatchPOD's do
(18/64 identical for both, same p99 logprob difference).

## Limits of these results

- One model (Qwen3-4B), one GPU, one serving workload. Block size forced to 16 for every mode.
- Kernel timings use one head configuration (32 q / 8 kv heads, head dim 128).
- The fused kernel is used for every mixed batch; a dispatcher (fused / BatchPOD / FA3 by batch shape) is not built yet.
- Related work: POD-Attention (Kamath et al., ASPLOS 2025) for the idea of running prefill and decode in one
  kernel; TensorRT-LLM XQA and FlashInfer's Hopper XQA for the transposed GQA decode math.

## Layout

- `kernel/fused_decode_sm90.cuh`: the decode warpgroup (the version used in vLLM: 4-D TMA tensor maps, token-row table).
- `kernel_benchmark/`: the standalone kernel experiments (FlashInfer's own KV layout): `fused_probe_s10b.py` +
  `run_all_s10b.sh` (fused vs FA3), `split_ab_s10.py` (FA3 prefill and decode on separate SM partitions with green
  contexts), `emulate_transposed_v8.py` (CPU check of the transposed MMA fragment layout).
- `vllm_plugin/`: vLLM plugin (`VLLM_POD_DISPATCH=4` = fused kernel, `1` = BatchPOD dispatch). Full run:
  `run_e2e_s11b.sh` after the install steps in `run_e2e_s11.sh`; correctness: `run_shadow_s12.sh`.
