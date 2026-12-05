# POD-Attention for LLM Inference
This project studies the performance of POD-Attention for LLM inference.
The main goal is to compare POD-Attention with separate and concurrent prefill and decode attention execution and understand when combining the two workloads is beneficial.

## Experiment
The experiments will vary factors such as:
- prefill size
- decode batch size
- context length
- the amount of prefill work compared with decode work

For each workload, I will compare normal prefill/decode execution with POD-Attention and measure:
- latency
- throughput
- speedup

The main experiments will be run on an NVIDIA A100.
GPU execution timelines will also be used to look at how prefill and decode overlap and to help explain differences in performance.
After the A100 experiments, selected workloads will be repeated on an NVIDIA H100 using the same general setup. The A100 and H100 results will then be compared to see whether the performance benefit of POD-Attention changes between the two GPU architectures.

## Goal
The main question is:
**Under what workloads does POD-Attention improve prefill and decode execution, and does that behavior change between A100 and H100?**
Experiment code, measurements, and results will be added to this repository as the project progresses.

## H100: Hopper fused prefill + decode kernel
On H100, FlashInfer's BatchPOD is slower than FlashAttention-3 on prefill-heavy batches. I built a Hopper-native
fused prefill + decode kernel (FlashInfer's SM90 prefill + a decode warpgroup using TMA loads and transposed GQA
math) and tested it inside vLLM. With Qwen3-4B on one H100 (8K input, 48 concurrent requests), it improved serving
throughput by 4.6% over vLLM's FA3 path and 1.9% over BatchPOD, with lower time per output token and time to first
token. Details, limits and code: [`hopper_fused/`](hopper_fused/README.md); results: [`results/h100_fused/`](results/h100_fused/).
