# Progress
## Week 1 - Understanding POD-Attention and setup
- Read the POD-Attention paper and focused on understanding prefill, decode, hybrid batches, and how POD-Attention works.
- Looked at the A100 experiments in the paper and decided to start with a small Figure 6 style test.
- Set up FlashInfer and understood the basic prefill, decode, and paged KV-cache inputs.
- Did a small H100 test using random Q/K/V tensors and checked that POD outputs were close to the normal prefill/decode outputs.
### Problems / notes
- Had a FlashInfer JIT/build issue with CUDA 12.4.
- Switched to CUDA 13 and the H100 test worked.
- Spent time understanding the attention inputs, heads, and KV cache.
## Week 2 - Initial A100 test
- Set up FlashInfer on an NVIDIA A100-SXM4-80GB.
- Made a small Figure 6 style benchmark using the Yi-6B attention shape.
- Used a 512-token prefill chunk and 16K decode context.
- Tested the first and last prefill chunks with decode batch sizes 54 and 55.
- Compared:
- sequential prefill and decode
- concurrent prefill and decode using CUDA streams
- POD-Attention
- Checked that POD outputs were close to the normal prefill/decode outputs.
- Measured runtime, throughput, and speedup.
- POD was faster in all four small test cases.
- Most of the time went to polishing the results rather than the technical code.
### Results so far
- chunk 0, batch 54
- chunk 31, batch 54
- chunk 0, batch 55
- chunk 31, batch 55
POD was the fastest in all four cases.
This was only a small Figure 6 style test, not an exact reproduction of the full paper experiment.
The code and CSV results are saved in the project repository.
## Week 3 - Extended A100 experiments
- Looked at the larger experiment setup in the paper, where they vary context length from 4K to 20K and prefill chunk size from 512 to 2K.
- Started using the Week 2 benchmark as the base and extending it to larger workload sizes.
- Trying different prefill sizes, decode batch sizes, and context lengths to see when POD-Attention helps more or less.
- Keeping the Week 2 timing and correctness checks the same so the results are easier to compare.
- Also checking if the benchmark needs any small changes before running a larger set of A100 experiments.

## Week 4 - Main A100 experiments**
- Extended the Week 2 benchmark to 54 workloads using the Llama-3-8B attention shape on an A100.
- Tested prefill chunk sizes of 512, 1024, and 2048, decode batch sizes of 16, 64, and 128, and context lengths from 512 to 16K.
- Compared prefill-only, decode-only, sequential execution, concurrent CUDA streams, and POD-Attention.
- Ran all 54 workloads three times using 10 warmup runs and 100 measured runs, with no correctness check failures.
- POD was faster than CUDA streams in 42 out of 54 workloads, but streams performed better in some cases with smaller decode batches.
- Saved the benchmark code and CSV results for Week 5 profiling and analysis.

**## Week 5 - A100 profiling and analysis**
- Looked at the Week 4 results and selected three workloads where POD showed a large improvement, a smaller improvement, and a case where CUDA streams were faster.
- Set up Nsight Systems on the A100 to study how prefill and decode execute on the GPU.
- Profiled prefill-only, decode-only, sequential execution, concurrent CUDA streams, and POD-Attention for the three workloads.
- Used NVTX markers to separate the different execution methods and collected GPU kernel timings and execution timelines.
- Found that prefill and decode overlap on separate CUDA streams, but the amount of overlap is different across workloads.
- POD performed better in two selected cases, while CUDA streams were faster in the smaller decode batch case.
- Saved the Nsight profiling reports and timelines in the project repository for further analysis.
- Next week I will compare the A100 results with the original paper and prepare graphs and tables.
## Week 6 - H100: Hopper fused prefill + decode kernel
- Repeated the POD comparison on an H100 SXM. BatchPOD was slower than FlashAttention-3 on prefill-heavy batches,
  because it uses the older Ampere-style kernel and does not use Hopper features (TMA, wgmma).
- Tried splitting the GPU between FA3 prefill and FA3 decode with green contexts (separate SM partitions). The
  split beat plain FA3; later it was also faster than my fused kernel on decode-heavy shapes, while the fused
  kernel was about 32% faster on shapes with a small prefill.
- Built a fused kernel: FlashInfer's Hopper prefill kernel with a 4th warpgroup that runs all decode requests on the
  same SMs. Measured where the time went: decode loads slowed prefill down in the memory system, and the decode
  math wasted 75% of each tensor-core instruction.
- Fixed both: TMA tensor loads with an L2 evict_first hint, and transposed GQA decode math (16 MMAs per 16-token
  stage instead of 32). Checked the transposed fragment layout with a CPU emulator before running it.
- Kernel level (vLLM KV layout): fused beat vLLM's FA3 path on all six main shapes (+10.8% to +36.0%) and beat
  BatchPOD on prefill-heavy shapes. It loses to FA3 when there are only a few decodes (-8.4%) and to BatchPOD when
  decode dominates (-3% to -9%).
### Problems / notes
- First vLLM run used the fused kernel for 0 batches: vLLM 0.34 picked a KV page size other than 16. Added a
  rejection message and ran every mode with block size 16.
- One logprob divergence (gap 2.0) looked suspicious, so I added a shadow check against a float32 reference.

## Week 7 - vLLM serving test and correctness
- Integrated the fused kernel into vLLM 0.34 as a plugin (VLLM_POD_DISPATCH=4). It reads vLLM's KV cache in place
  through 4-D TMA tensor maps.
- Serving test, Qwen3-4B, 8K input / 512 output, 48 concurrent, 3 runs per mode: +4.6% output throughput over FA3,
  +1.9% over BatchPOD; mean TPOT -4.7%, mean TTFT -3.5%, median TTFT -7.0%. Run-to-run spread was about 0.2%.
- Correctness on real inputs: fused error vs a float32 exact reference matched FA3 (mean 0.0092 vs 0.0094 over
  8,414 rows). Generation drift vs FA3 is the same as BatchPOD's (18/64 identical outputs for both).
- Next: more models and workloads, a dispatcher that picks fused / BatchPOD / FA3 per batch, and a short technical
  report before contacting the FlashInfer maintainers and the POD-Attention authors.
