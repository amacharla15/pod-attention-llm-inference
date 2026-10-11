# Week 4 A100 experiment for POD-Attention
# Week 2 tested only four cases, here we try different prefill and decode sizes
# using random attention inputs(not running the full Llama model)
# argument parse is for --smoke, --slice and --run when starting the script
import argparse
import csv
# helps create every combination of workloads
import itertools
# for median and p10/p90 timings
import statistics
# create GPU tensors and use CUDA events for timing
import torch
# standalone attention and POD-Attention kernels
import flashinfer

# These are the workload sizes we are varying for the A100 test
# number of new prefill tokens in one chunk
CHUNKS =[512, 1024, 2048]
# number of different decode sequences running together
BATCHES=[16, 64, 128]
# KV cache length for each decode sequence
CTXS =[512, 1024, 2048, 4096, 8192, 16384]

# Llama-3-8B attention shape: 32 query heads, 8 KV heads, head size 128
# so 4 query heads share one KV head. P=16 tokens in each KV-cache page
H, K, D, P=32, 8, 128, 16
# first 10 runs are only for warming up, not included in results
WARMUP= 10
# measure 100 times and report the median
REPEATS=100
# five ways we measure the same workload
# sequential = prefill then decode, streams = try both at same time
# pod = one POD kernel handles prefill and decode together
ARMS =["prefill", "decode", "sequential", "streams", "pod"]
# columns that will go into the result CSV
# each workload gets one row, containing timings for all five methods
cols =["gpu", "versions", "chunk", "batch", "ctx", "prefill_kv", "dec_type", "cuda_dec_ms", "tensor_dec_ms"]
for arm in ARMS:
    # median and lower/upper timing values for each metho
    cols+=[arm + "_ms", arm + "_p10", arm + "_p90"]
cols+=["pod_vs_seq", "pod_vs_streams", "prefill_err", "decode_err", "ok"]

# make random BF16 tensors directly on GPU
# using the same data type for both normal and POD attention
def rand(*shape):
    return torch.randn(*shape, device="cuda",dtype=torch.bfloat16)

# how different the result is compared to the normal attention output
def err(out,ref):
    diff=(out.float() - ref.float()).abs().max()
    return (diff/ref.float().abs().max()).item()

# choosing a small test first, or run the full grid
parser=argparse.ArgumentParser()
parser.add_argument("--smoke",action="store_true")
parser.add_argument("--slice",action="store_true")
parser.add_argument("--run",type=int,default=1)
args = parser.parse_args()
# smoke = just one workload to check if everything runs
if args.smoke:
    mode, work ="smoke",[(1024,64,4096)]
# slice = same chunk and batch, but try all six contexts
elif args.slice:
    mode, work ="slice",[(1024,64,ctx) for ctx in CTXS]
else:
    # full = 3 chunk sizes x 3 batches x 6 contexts = 54 workloads
    mode,work ="full", list(itertools.product(CHUNKS, BATCHES, CTXS))

# fixed random seed so we create the same test data on repeated runs
torch.manual_seed(0)
gpu = torch.cuda.get_device_name(0)
versions = "torch " + torch.__version__ + ", cuda " + torch.version.cuda + ", flashinfer " + flashinfer.__version__
print("GPU:", gpu)
print("Versions:", versions)

# 128 MB buffer: we touch this before timing to try to push old KV data out of L2
# the cache clear is outside the timed region and is not a guaranteed full L2 flush
flush = torch.zeros(128 * 1024 *1024, device="cuda", dtype=torch.uint8)
# temporary workspace needed by normal CUDA-core decode

buf1 = torch.empty(128* 1024*1024, device="cuda", dtype=torch.uint8)
# temporary workspace for tensor-core decode
buf2 = torch.empty(128* 1024*1024, device="cuda", dtype=torch.uint8)
# temporary workspace for POD
buf3 = torch.empty(128 * 1024 *1024, device="cuda", dtype=torch.uint8)

# two CUDA streams for the concurrent prefill/decode baseline
# streams are separate queues of GPU work, so the kernels may overlap
s1=torch.cuda.Stream()
s2=torch.cuda.Stream()
main =torch.cuda.current_stream()

# GPU stopwatch for one kernel, or two kernels on separate CUDA streams
# f is the first operation. If g is given, we measure f and g together
def measure(f, g=None):
    # put the work on the GPU, without measuring anything inside this function
    def go(start=None):
        if g is None:
            f()
            return
        if start is not None:
            s1.wait_event(start)
            s2.wait_event(start)
        # prefill on the first stream
        with torch.cuda.stream(s1):
            f()
        # decode on the second stream
        with torch.cuda.stream(s2):
            g()
        # the end event should only happen after both GPU streams finish
        main.wait_stream(s1)
        main.wait_stream(s2)
    torch.cuda.synchronize()
    for i in range(WARMUP):
        go()
    torch.cuda.synchronize()
    times = []
    for i in range(REPEATS):
        # CUDA events are GPU stopwatch markers
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        # touch the big buffer before starting the stopwatch (try to evict L2)
        flush.add_(1)
        torch.cuda._sleep(500000)
        # start timing from the main CUDA stream
        start.record()
        # execute the requested method
        go(start)
        end.record()
        # wait for the GPU to finish before reading the elapsed time
        end.synchronize()
        times.append(start.elapsed_time(end))
    # p10 and p90 show how much timings varied, median is the main result
    q = statistics.quantiles(times, n=10)
    return statistics.median(times), q[0], q[-1]

# this runs one workload, for example chunk=1024, batch=64, ctx=4096
def run_one(chunk, batch, ctx):
    # prefill has chunk new query tokens, with keys for the whole prompt seen so far
    # here we use at least chunk tokens for prefill KV, even if ctx is smaller
    kv=max(ctx, chunk)
    # number of KV-cache pages for each decode sequence, e.g. 4096/16=256
    n=ctx// P
    # prefill tensors: queries [chunk,32,128], keys/values [kv,8,128]
    qp,kp,vp=rand(chunk, H, D), rand(kv, K, D), rand(kv, K, D)
    # decode:one new query token per sequence; [batch,32,128]
    qd=rand(batch, H, D)
    # paged KV cache for all decode sequences
    # [total pages, keys/values, 16 tokens per page, 8 KV heads, 128]
    cache=rand(batch*n,2,P,K,D)
    # page table: where each sequence starts in the list of page numbers
    indptr=torch.arange(0,batch*n+1, n, device="cuda", dtype=torch.int32)
    # actual page numbers. In our test they are just 0, 1, 2, ...
    indices=torch.arange(batch*n, device="cuda", dtype=torch.int32)
    # valid tokens in the last page of each sequence (all pages are full here)
    last = torch.full((batch,), P, device="cuda", dtype=torch.int32)
    # standalone decode has two choices: without and with tensor cores
    dec1 = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(buf1, "NHD", use_tensor_cores=False)
    dec2 = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(buf2, "NHD", use_tensor_cores=True)
    # POD runner: it will handle prefill and paged decode in one call
    pod = flashinfer.pod.PODWithPagedKVCacheWrapper(buf3, "NHD")
    # plan the decode page table and head dimensions before timing
    # planning is setup work, not included in the measured kernel time
    for w in [dec1, dec2, pod]:
        w.plan(indptr, indices, last, H, K, D, P, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    # normal prefill kernel for the current chunk
    def prefill():
        return flashinfer.prefill.single_prefill_with_kv_cache(qp, kp, vp, causal=True)
    # decode using the non-tensor-core implementation

    def decode_cuda():
        return dec1.run(qd, cache)

    # decode using the tensor-core implementation
    def decode_tensor():
        return dec2.run(qd, cache)
    # run prefill and decode through POD-Attention
    def run_pod():
        return pod.run(qp, kp, vp, qd, cache, causal_p=True)
    # get outputs first before doing any timing
    # compare POD against separate prefill/decode to make sure answers match
    p_ref = prefill()
    d_ref = decode_cuda()
    d_tensor = decode_tensor()
    # POD returns two outputs, one for prefill and one for decode
    p_pod, d_pod = run_pod()
    # wait until the GPU is done before comparing the outputs
    torch.cuda.synchronize()
    # all three comparisons should be close within the chosen tolerance
    ok = True
    for name, out, ref in [("pod prefill", p_pod, p_ref), ("pod decode", d_pod, d_ref), ("tensor decode", d_tensor, d_ref)]:
        try:
            # fail the check if values differ too much
            torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
        except AssertionError:
            ok = False
            print("  check failed:", name)
    # test both decode versions separately and pick the one with lower time
    # use that same version for sequential and streams baselines
    t_cuda = measure(decode_cuda)
    t_tensor = measure(decode_tensor)
    if t_tensor[0] < t_cuda[0]:
        decode, t_dec, dec_type = decode_tensor, t_tensor, "tensor"
    else:
        decode, t_dec, dec_type = decode_cuda, t_cuda, "cuda"
    # baseline: run prefill first and then decode on the same stream
    def sequential():
        prefill()
        decode()
    # measure each of the five methods for this one workload
    t = {}
    t["prefill"] = measure(prefill)
    t["decode"] = t_dec
    t["sequential"] = measure(sequential)
    t["streams"] = measure(prefill, decode)
    t["pod"] = measure(run_pod)
    # save GPU info, workload sizes, error and speedups in one CSV row
    # speedup > 1 means POD was faster than the baseline
    row = {"gpu": gpu, "versions": versions, "chunk": chunk, "batch": batch, "ctx": ctx, "prefill_kv": kv,
           "dec_type": dec_type, "cuda_dec_ms": t_cuda[0], "tensor_dec_ms": t_tensor[0],
           "pod_vs_seq": t["sequential"][0] / t["pod"][0], "pod_vs_streams": t["streams"][0] / t["pod"][0],
           "prefill_err": err(p_pod, p_ref), "decode_err": err(d_pod, d_ref), "ok": ok}
    # add each method's median, p10 and p90 to the same row
    for arm in ARMS:
        row[arm + "_ms"], row[arm + "_p10"], row[arm + "_p90"] = t[arm]
    # print the main results on screen; full numbers go into the CSV
    print("  seq", round(t["sequential"][0], 3), "streams", round(t["streams"][0], 3), "pod", round(t["pod"][0], 3), "ms")
    print("  speedup vs streams", round(row["pod_vs_streams"], 2), "vs seq", round(row["pod_vs_seq"], 2), "decode:", dec_type)
    print("  error", round(row["prefill_err"], 4), round(row["decode_err"], 4))
    return row

# use run 1, 2, 3 so each full sweep gets a separate CSV file
out = "week4_a100_"+mode+"_run"+str(args.run)+".csv"
fails = 0
# opening the CSV file and write the column names first
with open(out,"w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=cols)
    writer.writeheader()
    # looping through all chosen workloads, run and save one at a time
    for i, (chunk, batch, ctx) in enumerate(work):
        print(i + 1, "/", len(work), "chunk", chunk, "batch", batch, "ctx", ctx)
        row = run_one(chunk, batch, ctx)
        if not row["ok"]:
            fails += 1
        writer.writerow(row)
        # saving each row right away, so earlier results are kept if a later test stops
        f.flush()
# final messag
print("done,", fails, "failed checks, saved", out)
