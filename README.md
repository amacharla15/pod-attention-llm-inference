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