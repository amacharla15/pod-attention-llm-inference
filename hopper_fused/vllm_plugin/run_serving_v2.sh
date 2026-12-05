#!/bin/bash
# usage: MODEL=Qwen/Qwen3-8B MODES="0 1" REPS=3 bash run_serving_v2.sh <max_num_batched_tokens> <input_len> <concurrency>
# mode 0 = stock FA3, 1 = POD dispatch, 2 = POD planning only (FA3 still runs), 3 = POD with output copies
# the order of modes is reversed on every other repeat, and every run gets its own result file
MNBT=$1
IN=$2
CONC=$3
NP=${NP:-200}
MODEL=${MODEL:-Qwen/Qwen3-8B}
MODES=${MODES:-"0 1"}
REPS=${REPS:-3}
TAG=$(basename $MODEL)_mnbt${MNBT}_in${IN}_c${CONC}
OUT=results_v2/$TAG
mkdir -p $OUT

for r in $(seq 1 $REPS); do
  ORDER=$MODES
  if [ $((r % 2)) -eq 0 ]; then ORDER=$(echo $MODES | tr ' ' '\n' | tac | tr '\n' ' '); fi
  for M in $ORDER; do
    VLLM_POD_DISPATCH=$M vllm serve $MODEL --max-model-len 20000 --max-num-batched-tokens $MNBT \
      --max-num-seqs 128 --gpu-memory-utilization 0.9 --no-enable-prefix-caching --attention-backend FLASH_ATTN ${VLLM_BLOCK_SIZE:+--block-size $VLLM_BLOCK_SIZE} \
      --port 8000 > $OUT/server_r${r}_m${M}.log 2>&1 &
    PID=$!
    until curl -s localhost:8000/health > /dev/null; do
      if ! kill -0 $PID 2>/dev/null; then echo "server died, see $OUT/server_r${r}_m${M}.log"; exit 1; fi
      sleep 5
    done
    vllm bench serve --model $MODEL --port 8000 --dataset-name random --random-input-len $IN \
      --random-output-len 512 --num-prompts $NP --max-concurrency $CONC --ignore-eos --seed 0 \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
      --save-result --result-dir $OUT --result-filename r${r}_m${M}.json > $OUT/bench_r${r}_m${M}.txt 2>&1
    grep "Output token throughput" $OUT/bench_r${r}_m${M}.txt | sed "s/^/rep $r mode $M: /"
    grep "\[pod-dispatch\]" $OUT/server_r${r}_m${M}.log | tail -1
    kill $PID
    wait $PID 2>/dev/null
    sleep 5
  done
done
python summarize.py $OUT
