# POD-Attention on A100 and H100

Can a GPU process new prompts and generate tokens for ongoing requests faster by running both in one kernel? I measured the original POD approach on two GPU generations, then built a Hopper kernel and tested it inside vLLM.

## Hopper kernel and vLLM serving

On one H100, my fused kernel produced **4.6% more output tokens per second** than vLLM’s FlashAttention-3 path and **1.9% more** than adaptive BatchPOD for the workload below.

| Qwen3-4B on one H100 SXM | Output tokens/s | Mean time per output token | Median time to first token |
| --- | ---: | ---: | ---: |
| FlashAttention-3 | 1,268.8 | 32.97 ms | 577.6 ms |
| Adaptive BatchPOD | 1,302.7 | 31.89 ms | 573.5 ms |
| Fused Hopper kernel | 1,327.5 | 31.43 ms | 537.4 ms |

I ran 200 prompts at concurrency 48 with 8,192 input and 512 output tokens per request. All three paths used block size 16 and a 1,024-token batch budget. I alternated the order over three runs per path. Other request mixes can favor different kernels.

The kernel adds a decode warpgroup to FlashInfer’s Hopper prefill kernel. It uses TMA for cache loads and rearranges grouped-query attention so the tensor cores stay busy during decode.

[Kernel design and setup](hopper_fused/README.md) · [vLLM plugin](hopper_fused/vllm_plugin/README.md) · [Serving logs](results/h100_fused/serving_qwen3_4b.txt) · [Numerical checks](results/h100_fused/correctness_qwen3_4b.txt)

*Keeping Decode on the Tensor Cores: Fused Prefill–Decode Attention on Hopper GPUs* is under review at AsHES 2027.

## Earlier replication study

[Read the CSCI 693 report (PDF)](reports/pod-attention-a100-h100.pdf)

I measured attention kernels in isolation across 54 workloads. On the A100, FlashInfer’s POD beat sequential execution in all 54 and two concurrent streams in 42. The geometric mean speedup over streams fell from 1.13× on A100 to 1.08× on H100 with FlashAttention-2 prefill. With FlashAttention-3 prefill on H100, POD fell behind overall at 0.93×. That change motivated the Hopper implementation above.

[A100 sweep](benchmarks/week4_a100_sweep.py) · [Profiling script](benchmarks/week5_a100_profile.py) · [Measurements](results/week4/) · [GPU traces](results/week5/)
