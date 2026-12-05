# greedy generation with top-5 logprobs at every step. run with VLLM_POD_DISPATCH=0 and =1, then compare_logprobs.py
import json, os, sys
from vllm import LLM, SamplingParams


def main():
    out_path = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-8B"
    backend = sys.argv[3] if len(sys.argv) > 3 else None

    words = ("river stone apple cloud engine silver paper garden window market rocket violin "
             "forest copper lantern harbor pencil desert orbit canvas").split()
    prompts = []
    for i in range(64):
        body = " ".join(f"{words[(i * 7 + j) % len(words)]}{j % 97}" for j in range(3000 + 40 * i))
        prompts.append(f"Here is a long list of tagged words:\n{body}\n\nWrite a short story that uses the "
                       f"first five tagged words in the list, then summarize it in one sentence.")

    llm = LLM(model=model, max_model_len=16384, max_num_batched_tokens=512, max_num_seqs=64,
              gpu_memory_utilization=0.9, enable_prefix_caching=False, seed=0, attention_backend=backend,
              **({"block_size": int(os.environ["VLLM_BLOCK_SIZE"])} if os.environ.get("VLLM_BLOCK_SIZE") else {}))
    res = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=256, logprobs=5))
    data = []
    for r in res:
        o = r.outputs[0]
        steps = [[[int(t), float(lp.logprob)] for t, lp in d.items()] for d in o.logprobs]
        data.append({"ids": list(o.token_ids), "steps": steps})
    json.dump(data, open(out_path, "w"))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
