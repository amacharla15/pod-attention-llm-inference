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