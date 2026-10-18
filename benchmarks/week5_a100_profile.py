"""
Week 5 - profiling the same A100 workloads from Week 4 with Nsight Systems.
This uses random attention tensors, not full Llama model weights.
"""
import argparse
import torch
import flashinfer
# Three cases picked from our Week 4 results.
# The last value says whether standalone decode used tensor cores.
cases = {
    "win": (2048, 64, 2048, False),       # POD was about 1.60x faster than streams
    "loss": (1024, 16, 512, True),        # POD was about 0.87x as fast as streams
    "moderate": (1024, 64, 4096, True),   # POD was about 1.24x faster than streams
}
H = 32 # query heads for Llama-3-8B attention shape
K = 8 # KV heads; 4 query heads share one KV head
D = 128 # head dimension
P = 16 # number of tokens in each KV-cache page
warmup = 5
repeats = 5 # only a few runs needed to inspect the GPU timeline
d = "cuda"
dt = torch.bfloat16
torch.manual_seed(0)
parser = argparse.ArgumentParser()
parser.add_argument("--case", choices=cases, default="win")
args = parser.parse_args()
chunk, B, ctx, use_tensor_cores = cases[args.case]
print("GPU:", torch.cuda.get_device_name(0))
print("Case:", args.case, "chunk:", chunk, "batch:", B, "context:", ctx)

# Same prefill/decode tensor shapes we used in the Week 4 benchmark.
# Prefill is the final chunk, so its keys include all tokens seen so far.
prefill_kv = max(ctx, chunk)
qp = torch.randn(chunk, H, D, device=d, dtype=dt)
kp = torch.randn(prefill_kv, K, D, device=d, dtype=dt)
vp = torch.randn_like(kp)
# Decode has B separate sequences, each producing one new query token.
# Each sequence already has ctx tokens in its KV cache.
qd = torch.randn(B, H, D, device=d, dtype=dt)
pages_per_seq = ctx // P
total_pages = B * pages_per_seq
cache = torch.randn(total_pages, 2, P, K, D, device=d, dtype=dt)
# These tell FlashInfer which cache pages belong to each decode sequence.
indptr = torch.arange(0, total_pages + 1, pages_per_seq, device=d, dtype=torch.int32)
indices = torch.arange(total_pages, device=d, dtype=torch.int32)
last = torch.full((B,), P, device=d, dtype=torch.int32)
# Temporary workspaces for standalone decode and POD.
ws_decode = torch.empty(128 * 1024 * 1024, device=d, dtype=torch.uint8)
ws_pod = torch.empty(128 * 1024 * 1024, device=d, dtype=torch.uint8)
# Use the same decode implementation that Week 4 selected for this case.
dec = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
    ws_decode, "NHD", use_tensor_cores=use_tensor_cores
)
dec.plan(indptr, indices, last, H, K, D, P, q_data_type=dt, kv_data_type=dt)

pod = flashinfer.pod.PODWithPagedKVCacheWrapper(ws_pod, "NHD")
pod.plan(indptr, indices, last, H, K, D, P, q_data_type=dt, kv_data_type=dt)
def prefill():
    return flashinfer.prefill.single_prefill_with_kv_cache(qp, kp, vp, causal=True)
def decode():
    return dec.run(qd, cache)
def pod_run():
    return pod.run(qp, kp, vp, qd, cache, causal_p=True)
def sequential():
    prefill() # first prefill
    decode() # then decode on the same CUDA stream
# Two CUDA streams let prefill and decode run at the same time if GPU allows it.
s1 = torch.cuda.Stream()
s2 = torch.cuda.Stream()
main = torch.cuda.current_stream()
def concurrent():
    start = torch.cuda.Event()
    start.record(main) # both streams wait for the same starting point
    s1.wait_event(start)
    s2.wait_event(start)
    with torch.cuda.stream(s1):
        prefill()
    with torch.cuda.stream(s2):
        decode()
    main.wait_stream(s1) # wait for both before moving on
    main.wait_stream(s2)
# First check that POD still agrees with standalone prefill and decode.
p_ref = prefill()
d_ref = decode()
p_pod, d_pod = pod_run()
torch.cuda.synchronize()
torch.testing.assert_close(p_pod, p_ref, rtol=1e-2, atol=1e-2)
torch.testing.assert_close(d_pod, d_ref, rtol=1e-2, atol=1e-2)
arms = [
    ("prefill_only", prefill),
    ("decode_only", decode),
    ("sequential", sequential),
    ("streams", concurrent),
    ("pod", pod_run),
]
# Warmup happens before profiling so setup and first kernel launches aren't in the trace.
for name, fn in arms:
    for _ in range(warmup):
        fn()
torch.cuda.synchronize()
# Same attempt to clear L2 before a run as in Week 4.
# The flush and GPU sleep are outside each marked attention operation.
flush = torch.zeros(128 * 1024 * 1024, device=d, dtype=torch.uint8)
# Nsight Systems starts collecting at this call, after all the setup.
torch.cuda.profiler.start()
for name, fn in arms:
    for _ in range(repeats):
        flush.add_(1)
        torch.cuda._sleep(500000)
        # This name will show up in Nsight Systems, above the CUDA kernels.
        torch.cuda.nvtx.range_push(name)
        fn()
        torch.cuda.synchronize() # finish this run before starting the next one
        torch.cuda.nvtx.range_pop()
torch.cuda.profiler.stop()
print("PASS: profiling finished for", args.case)
print("Open the .nsys-rep file to compare the GPU streams and kernels.")
