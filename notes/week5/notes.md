**## Week 5 - A100 profiling and analysis**
\- Started analyzing the Week 4 results to understand why POD-Attention performs better for some workloads but not others.
\- Selected three workloads from the 54 cases: one where POD had a large improvement, one where it was slower than CUDA streams, and one with a moderate improvement.
\- Set up Nsight Systems on the A100 and profiled prefill-only, decode-only, sequential execution, concurrent CUDA streams, and POD-Attention.
\- Used NVTX markers to separate the different execution methods and look at their GPU execution timelines.
\- Found that prefill and decode can overlap on separate CUDA streams, but the amount of overlap changes between workloads.
\- In the smaller decode batch case, CUDA streams were slightly faster than POD, while POD performed better in the other two selected cases.
\- Saved the profiling reports and GPU timelines in the project repository for further analysis.
\- Next week I plan to compare the profiling results with the original paper and prepare graphs and tables for the A100 experiments.