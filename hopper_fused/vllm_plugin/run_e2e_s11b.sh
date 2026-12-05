#!/bin/bash
# resume after run_e2e_s11.sh stopped at step 4 (fused kernel never used). skips the install and the kernel tests
# (they passed), prints how vLLM 0.34 lays out its KV cache, then reruns the logprob check and the serving benchmark
# with --block-size 16 for EVERY mode (FA3, POD and fused all get the same page size, so the comparison stays fair).
# usage: nohup bash run_e2e_s11b.sh > /workspace/e2e_s11b_console.txt 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
export HF_HOME=/workspace/hf
export FLASHINFER_WORKSPACE_BASE=/workspace/fi_ws_fused_vllm
export VLLM_FUSED_INCLUDE=/workspace/fi_include_fused_vllm
export VLLM_POD_LOG_EVERY=${VLLM_POD_LOG_EVERY:-200}
export VLLM_BLOCK_SIZE=${VLLM_BLOCK_SIZE:-16}
MODEL=${MODEL:-Qwen/Qwen3-4B}
LOG=/workspace/e2e_s11b_logs
mkdir -p $LOG
T0=$(date +%s)
step() { echo; echo "=== [$(( ($(date +%s) - T0) / 60 )) min] $*"; }
die() { echo; echo "STOPPED: $*"; echo "logs: $LOG"; tar czf /workspace/e2e_s11b_partial.tgz -C /workspace e2e_s11b_logs 2>/dev/null; exit 1; }

step "0/4 refresh plugin + show vLLM's KV cache layout and default block size"
pip install --no-deps -e . > $LOG/pip_plugin.txt 2>&1 || die "plugin install failed"
grep -oiE "block_size[=: ]+[0-9]+" /workspace/e2e_s11_logs/lp_m4.txt | sort | uniq -c
python - <<'EOF' 2>&1 | tee $LOG/kv_layout.txt
import inspect
from vllm.v1.attention.backends import flash_attn as fa
B = fa.FlashAttentionBackend
for name in ("get_kv_cache_shape", "get_kv_cache_stride_order", "get_supported_kernel_block_sizes"):
    f = getattr(B, name, None)
    print(f"--- {name}:", "missing" if f is None else "\n" + inspect.getsource(f))
try:
    print("--- shape(1000 blocks, 16, 8 heads, 128):", B.get_kv_cache_shape(1000, 16, 8, 128))
except Exception as e:
    print("--- shape call failed:", e)
src = inspect.getsource(fa.FlashAttentionImpl.forward)
print("--- forward lines that split the cache:")
print("\n".join(l for l in src.splitlines() if "kv_cache" in l and ("split" in l or "unbind" in l or "transpose" in l)))
EOF

step "1/4 logprob check on $MODEL with block size $VLLM_BLOCK_SIZE: FA3 (mode 0) vs fused (mode 4)"
VLLM_POD_DISPATCH=0 python check_logprobs.py $LOG/lp_m0.json $MODEL FLASH_ATTN > $LOG/lp_m0.txt 2>&1 \
  || die "mode 0 run failed, see $LOG/lp_m0.txt (tail: $(tail -3 $LOG/lp_m0.txt | tr '\n' ' '))"
VLLM_POD_DISPATCH=4 python check_logprobs.py $LOG/lp_m4.json $MODEL FLASH_ATTN > $LOG/lp_m4.txt 2>&1 \
  || die "mode 4 run failed, see $LOG/lp_m4.txt"
grep "\[pod-dispatch\]" $LOG/lp_m4.txt | grep -v "^Processed" | tail -3
grep -o "\[pod-dispatch\] mode 4 steps.*" $LOG/lp_m4.txt | tail -1
FL=$(grep -o "fused_layers [0-9]*" $LOG/lp_m4.txt | tail -1 | awk '{print $2}')
[ "${FL:-0}" -gt 0 ] || die "fused kernel still not used (fused_layers 0) - paste $LOG/kv_layout.txt and the lines above"
python compare_logprobs.py $LOG/lp_m0.json $LOG/lp_m4.json | tee $LOG/lp_compare.txt

step "2/4 serving benchmark: modes 0 1 4, 3 repeats each, block size $VLLM_BLOCK_SIZE (~35-45 min)"
MODEL=$MODEL MODES="0 1 4" REPS=${REPS:-3} bash run_serving_v2.sh 1024 8192 48 2>&1 | tee $LOG/serving.txt
OUT=results_v2/$(basename $MODEL)_mnbt1024_in8192_c48
echo "fused kernel use in each mode-4 server (last stats line):"
for f in $OUT/server_r*_m4.log; do echo "$f: $(grep -o '\[pod-dispatch\] mode 4 steps.*' $f | tail -1)"; done

step "3/4 pack results"
cp -r $OUT $LOG/ 2>/dev/null
cp -r /workspace/e2e_s11_logs $LOG/first_attempt 2>/dev/null
tar czf /workspace/e2e_s11b_results.tgz -C /workspace e2e_s11b_logs
echo "done in $(( ($(date +%s) - T0) / 60 )) min. download /workspace/e2e_s11b_results.tgz, then STOP the pod."
