**## Week 4 - Main A100 experiments**

\- Extended the Week 2 benchmark to 54 workloads using the Llama-3-8B attention shape on an A100.

\- Varied prefill chunk sizes (512–2048), decode batch sizes (16–128), and context lengths (512–16K).

\- Compared prefill-only, decode-only, sequential, CUDA streams, and POD-Attention.

\- Ran all 54 workloads three times with no correctness failures.

\- POD was faster than CUDA streams in 42 out of 54 workloads, but streams performed better in some smaller decode batches.

\- Saved the results for Week 5 profiling and analysis.