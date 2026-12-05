# H100 fused prefill+decode kernel: raw results (Dec 5, 2026)

All runs: NVIDIA H100 80GB HBM3 (SXM), driver 595.112.07, torch 2.14.0+cu130, vLLM 0.34.0, FlashInfer 0.7.3.

- `kernel_vllm_layout.txt`: kernel-level timings of the fused kernel, FlashInfer BatchPOD and vLLM's FA3 path on the
  same batch and the same vLLM-layout KV cache (32 q heads, 8 kv heads, head dim 128, page 16), plus the correctness
  tests that ran before them.
- `serving_qwen3_4b.txt`: `vllm bench serve`, Qwen3-4B, 8K input / 512 output, 48 concurrent, 200 prompts,
  max-num-batched-tokens 1024, block size 16 for every mode, 3 repeats per mode (order alternated).
  mode 0 = vLLM FA3, mode 1 = BatchPOD with the cost-model dispatch, mode 4 = fused kernel on every mixed batch.
- `correctness_qwen3_4b.txt`: logprob comparison (64 long prompts, greedy, 256 tokens) and the shadow check
  (every fused layer call also run through FA3; every 20th call checked against a float32 exact reference).
- `raw/`: full logs (server logs, bench JSON files) from the pod.
