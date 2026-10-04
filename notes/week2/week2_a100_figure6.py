"""
Recreating a experiment from the POD attention paper
"""

import csv # for results
import statistics # to compute median
import torch # used to create cuda tensors and measure gpu execution
import flashinfer # library that proides pod attention to benchmark

torch.manual_seed(0) # this is used to generate random numbers but fixed
d="cuda" #device check ( run the tensors and kernels on gpu)
dt=torch.float16 # this is the datatype of cuda tensors we build FP16

""" for week 2 we are trying to match Yi-6B attention shape from the paper
which uses 32 query heads and 4 kv heads on one A100
"""

H=32 # number of queryheads
K=4 # number of KV heads; 32 query heads / 4 KV heads = 8 query heads share each KV head
D=128 # head dimension
P=16 # page size for the paged kv cache

chunk_size=512 # long prompt is processed in chunks of 512 during prefill
decode_context=16384 # this means each decode request already has a kv cache corresponding to 16384 tokens
chunk_ids=[0,31] # a 16k prompt with 512 token chunks gives 32 chunks
decode_batches=[54,55] # we test 54 decode requests at once and then 55

warmup=5 # runs ignored before timing so gpu/kernel is warmed up
repeats=20 # number of measured runs; median is reported

#gpu stop watch to use later
def time_ms(fn):
    for _ in range(warmup):
        fn() # warming up the gpu
    torch.cuda.synchronize() #Wait until the GPU has finished all work submitted so far
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)

""" the same idea as time_ms timer but we now measure prefill and
decode running at the same time on cuda streams(a queue of gpu work)"""

def time_concurrent(prefill_fn, decode_fn): # two operations
    # two seperate cuda streams
    s1=torch.cuda.Stream() # may be prefil to s1
    s2=torch.cuda.Stream() # decode to s2
    for _ in range(warmup): #warming up without measuring
        with torch.cuda.stream(s1):
            prefill_fn()
        with torch.cuda.stream(s2):
            decode_fn() # different streams so they can overlap
    torch.cuda.synchronize() # synchronizing
    times=[] # using this list to store meausremennts
    main=torch.cuda.current_stream() # default cuda stream ( main stream as stopwatch controller s1 and s2 are their own streams)
    for _ in range(repeats): # repeating several times
        # start end timer markers
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record(main) # palcing the start marker on the main
        # make both cuda streams wait for the same start event
        # so prefill and decode in the concurrent baseline start from the same timing point
        s1.wait_event(start)
        s2.wait_event(start)
        # enqueuing prefill on stream 1
        with torch.cuda.stream(s1):
            prefill_fn()
        # enqueuing decode on stream 2
        with torch.cuda.stream(s2):
            decode_fn()
        main.wait_stream(s1)
        main.wait_stream(s2)
        end.record(main)#Record the END marker only after the main stream has waited for both streams.
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times) #Return the median runtime across repeated runs.

# just for debugging attached a screenshot
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("FlashInfer:", flashinfer.__version__)
print()

rows = [] # using this run four cases chunk 0 batch 54 ,chunk 31 batch 54,chunk 0 batch 55, chunk 31 batch 55

for B in decode_batches: # tryign each decode batch size : first 54 decode then 55
    for chunk_id in chunk_ids: # for each batch size, test the first and last prefill chunk
        # nUMBER of kv tokens available to the current prefill chunk
        # chunk 0 -> 512 kv tokens
        # chunk 31 -> 16384 KV tokens
        prefill_kv_len = (chunk_id + 1) * chunk_size
        # printing the workload currently being tested
        print(
            f"=== chunk={chunk_id}, "
            f"prefill_kv={prefill_kv_len}, "
            f"decode_batch={B} ==="
        )

        # prefill side
        # creating queries for the current 512 token prefill chunk
        # shape [512 tokens ,32 query heads, 128 values per head]
        q_p = torch.randn(
            chunk_size, H, D, device=d, dtype=dt
        ) * 0.1

        #creating keys for all prefill tokens seen up to this chunk
        # so for chunk 0 : [512,4,128]
        # for chunk 31: [16384, 4,128]
        k_p=torch.randn(
            prefill_kv_len,K,D,device=d,dtype=dt
        )*0.1

        #values have the same shape as the keys
        v_p=torch.randn_like(k_p)

        # Decode side:
        # Each decode sequence contributes one new query token
        # B is 54 or 55, so shape is [B, 32, 128]
        q_d=torch.randn(
            B,H,D,device=d,dtype=dt
        )*0.1

        # Each decode sequence already has a 16K-token KV cache
        # so With 16 tokens per page
        # 16384/16=1024 pages per sequence
        pages_per_seq=decode_context//P
        # Total pages needed for all decode sequences
        # Example:B=54->54*1024 pages
        total_pages=B*pages_per_seq
        # Creating the paged KV cache for all decode sequences
        # Shape:
        # [total pages,K/V,tokens per page,KV heads,head dimension]
        cache=torch.randn(
            total_pages,2,P,K,D,
            device=d,dtype=dt
        )*0.1
        # Points to the start/end of each decode sequence's page list
        # Each sequence has 1024 KV-cache pages
        indptr = torch.arange(
            0,
            total_pages + 1,
            pages_per_seq,
            device=d,
            dtype=torch.int32,
        )
        # physical kv cache page numbers
        # pages are assigned consecutively in this benchmark
        indices = torch.arange(
            total_pages,
            device=d,
            dtype=torch.int32,
        )
        # number of valid tokens in each sequence's final page
        # the 16k context exactly fills 16-token pages, so this 16 for all
        last = torch.full(
            (B,),
            P,
            device=d,
            dtype=torch.int32,
        )
        # 128 mb temporary workspace for stabdalone decode
        ws_d = torch.empty(
            128 * 1024 * 1024,
            device=d,
            dtype=torch.uint8,
        )
        #standalone flashinfer paged decode runner
        dec = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
            ws_d, "NHD"
        )
        # preparing decode using  the page table and attention dimensions
        dec.plan(
            indptr, indices, last,
            H, K, D, P,
            q_data_type=dt,
            kv_data_type=dt,
        )
        # 128mb temporary workspace for pod attention
        # POD-Attention
        ws_pod = torch.empty(
            128 * 1024 * 1024,
            device=d,
            dtype=torch.uint8,
        )
        # pod runner for executing prefill and decode together
        pod = flashinfer.pod.PODWithPagedKVCacheWrapper(
            ws_pod, "NHD"
        )
        # giving pod the same decode kv cache layout
        pod.plan(
            indptr, indices, last,
            H, K, D, P,
            q_data_type=dt,
            kv_data_type=dt,
        )
        # standalone prefill for the current 512 token chunk
        def prefill():
            return flashinfer.prefill.single_prefill_with_kv_cache(
                q_p, k_p, v_p, causal=True
            )
        # standalone decode one new token for each decode sequence
        def decode():
            return dec.run(q_d, cache)
        # pod run the prefuill workload and decode workload together
        def pod_run():
            return pod.run(
                q_p, k_p, v_p,
                q_d, cache,
                causal_p=True,
            )
        # baseline run prefill first and then decode
        def sequential():
            prefill()
            decode()
        #getting refeernce outputs from standalone prefill / decode
        # Correctness check before timing.
        p_ref = prefill()
        d_ref = decode()
        p_pod, d_pod = pod_run()

        # synchronizing and waiting for all the gpu work to fininsh before comparing
        torch.cuda.synchronize()

        # largest numerical difference between standalone and pod outputs
        p_diff = (
            p_ref.float() - p_pod.float()
        ).abs().max().item()

        d_diff = (
            d_ref.float() - d_pod.float()
        ).abs().max().item()

        # fail if pod's results differ too much from the reference
        torch.testing.assert_close(
            p_pod, p_ref,
            rtol=1e-2,
            atol=1e-2,
        )

        torch.testing.assert_close(
            d_pod, d_ref,
            rtol=1e-2,
            atol=1e-2,
        )

        #measure sequential, concurrent - stream and pod runtimes
        # Timing.
        sequential_ms=time_ms(sequential)
        concurrent_ms=time_concurrent(prefill, decode)
        pod_ms=time_ms(pod_run)

        # total new/query tokens: 512 prefill tokens + one token per decode sequence
        query_tokens=chunk_size+B

        # kernel-level query-token throughput, not end-to-end model serving throughput
        sequential_tput=query_tokens/(sequential_ms / 1000.0)
        concurrent_tput=query_tokens/(concurrent_ms / 1000.0)
        pod_tput=query_tokens/(pod_ms / 1000.0)

        pod_vs_sequential=sequential_ms / pod_ms
        pod_vs_concurrent=concurrent_ms / pod_ms

        # just printing the results
        print("prefill max diff:", p_diff)
        print("decode max diff :", d_diff)
        print(f"sequential: {sequential_ms:.3f} ms")
        print(f"concurrent: {concurrent_ms:.3f} ms")
        print(f"POD       : {pod_ms:.3f} ms")
        print(f"POD vs sequential: {pod_vs_sequential:.3f}x")
        print(f"POD vs concurrent: {pod_vs_concurrent:.3f}x")
        print()

        # saving the workload measurements
        rows.append({
            "chunk_id": chunk_id,
            "prefill_kv_length": prefill_kv_len,
            "decode_batch": B,
            "decode_context": decode_context,
            "sequential_ms": sequential_ms,
            "concurrent_ms": concurrent_ms,
            "pod_ms": pod_ms,
            "sequential_query_tokens_per_s": sequential_tput,
            "concurrent_query_tokens_per_s": concurrent_tput,
            "pod_query_tokens_per_s": pod_tput,
            "pod_vs_sequential": pod_vs_sequential,
            "pod_vs_concurrent": pod_vs_concurrent,
            "prefill_max_diff": p_diff,
            "decode_max_diff": d_diff,
        })

# writing the four work load resuts into csv
with open("week2_a100_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("PASS: Week 2 A100 Figure 6-style test completed")
print("Saved: week2_a100_results.csv")
