#!/usr/bin/env bash
# s10b: transposed (swapAB) GQA decode math in the fused prefill+decode kernel. run from /workspace with nothing
# else on the GPU:   bash run_all_s10b.sh        (~12 min; needs fused_probe_s10b.py + fused_decode_sm90_v8.cuh)
# each step has a 10 minute limit. read s10b_summary.txt at the end; failures are listed there.
set -u
mkdir -p /workspace && cd /workspace
md5sum fused_probe_s10b.py fused_decode_sm90_v8.cuh run_all_s10b.sh | tee s10b_md5.txt
python -c "import flashinfer, sys; sys.exit(flashinfer.__version__ != '0.7.3')" 2>/dev/null \
  || pip install -q flashinfer-python==0.7.3
python -c "import torch, flashinfer; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'flashinfer', flashinfer.__version__)" | tee s10b_env.txt
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv | tee -a s10b_env.txt

step() {  # step <log> <args...>
  local log=$1; shift
  echo "=== $log $(date +%T)"
  timeout 600 python fused_probe_s10b.py "$@" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  [ "$rc" -eq 124 ] && echo "$log TIMED OUT (killed after 10 min)" | tee -a "$log"
  [ "$rc" -ne 0 ] && echo "$log exit status $rc" | tee -a "$log"
  return "$rc"
}

# correctness of the transposed math first (config 1); also compiles the kernel the full run reuses
step s10b_smoke_tma_real_t_ef.txt tma_real_t_ef smoke; T_OK=$?
for v in m_old m_t tma_real_ef tma_real_t_ef; do
  if [ "$v" = tma_real_t_ef ] && [ $T_OK -ne 0 ]; then
    echo "=== $v skipped: its smoke test failed" | tee "s10b_$v.txt"
    continue
  fi
  step "s10b_$v.txt" "$v"
done

grep -h "smoke OK\|repetitions\|fused_both=\|slowed\|TB/s while\|FAILED\|TIMED OUT\|exit status\|skipped" s10b_*.txt > s10b_summary.txt
tar czf s10b_results.tar.gz s10b_*.txt fused_probe_s10b.py fused_decode_sm90_v8.cuh run_all_s10b.sh
echo "done: /workspace/s10b_results.tar.gz -- paste s10b_summary.txt, then stop the pod"
