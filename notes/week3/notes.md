## Week 3 - Extended A100 experiments
- Looked more closely at the larger experiment setup in the paper after finishing the small Figure 6 test.
- The paper varies context length from 4K to 20K and prefill chunk size from 512 to 2K, so I am using those ranges as a guide for extending my benchmark.
- Started extending the Week 2 code instead of creating a completely new benchmark.
- Trying larger prefill chunks and different context lengths and checking how POD changes when the amount of prefill and decode work changes.
- Keeping the 512-token, 16K context, batch 54/55 test from Week 2 as a reference point while adding other workload sizes.
- Also checking whether I need to change or optimize anything in the benchmark before running a larger set of A100 experiments.
- Keeping the same correctness check, GPU timing method, and median measurement so the new results can be compared with Week 2.