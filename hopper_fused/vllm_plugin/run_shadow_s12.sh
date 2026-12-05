#!/bin/bash
# correctness on real vLLM inputs (~10 min on the pod that ran run_e2e_s11b.sh; ~20 min on a fresh pod):
#  A) Qwen3-4B generation with the fused kernel; after every fused layer call vLLM's FA3 runs again on the same
#     inputs, and every 20th call a float32 exact reference checks a few rows -> errors of fused AND FA3 vs exact
#  B) control: FA3 vs BatchPOD forced on every mixed batch, same logprob comparison
# usage: nohup bash run_shadow_s12.sh > /workspace/shadow_s12_console.txt 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
export HF_HOME=/workspace/hf
export FLASHINFER_WORKSPACE_BASE=/workspace/fi_ws_fused_vllm
export VLLM_FUSED_INCLUDE=/workspace/fi_include_fused_vllm
export VLLM_POD_LOG_EVERY=200
export VLLM_BLOCK_SIZE=16
MODEL=${MODEL:-Qwen/Qwen3-4B}
LOG=/workspace/shadow_s12_logs
mkdir -p $LOG
die() { echo "STOPPED: $*"; tar czf /workspace/shadow_s12_partial.tgz -C /workspace shadow_s12_logs 2>/dev/null; exit 1; }

if ! python -c "import vllm, flashinfer" 2>/dev/null; then
  echo "=== fresh pod: installing"
  pip install vllm==0.34.0 > $LOG/pip_vllm.txt 2>&1 || die "vllm install"
  pip install --no-deps flashinfer-python==0.7.3 > $LOG/pip_fi.txt 2>&1 || die "flashinfer install"
fi
pip install --no-deps -e . > $LOG/pip_plugin.txt 2>&1 || die "plugin install"
python patch_flashinfer_pod.py
python -m vllm_pod_dispatch.fused_setup || die "fused_setup"

M0=/workspace/e2e_s11b_logs/lp_m0.json
if [ ! -f $M0 ]; then
  M0=$LOG/lp_m0.json
  echo "=== FA3 logprob run (mode 0)"
  VLLM_POD_DISPATCH=0 python check_logprobs.py $M0 $MODEL FLASH_ATTN > $LOG/lp_m0.txt 2>&1 || die "mode 0 run, see $LOG/lp_m0.txt"
fi

echo "=== A) fused kernel with shadow FA3 + float32 checks"
VLLM_POD_DISPATCH=4 VLLM_FUSED_SHADOW=20 python check_logprobs.py $LOG/lp_m4_shadow.json $MODEL FLASH_ATTN \
  > $LOG/lp_m4_shadow.txt 2>&1 || die "shadow run failed, see $LOG/lp_m4_shadow.txt"
grep -o "\[fused-shadow\].*" $LOG/lp_m4_shadow.txt | tail -1
grep -o "\[pod-dispatch\] mode 4 steps.*" $LOG/lp_m4_shadow.txt | tail -1
echo "--- FA3 vs fused (this run):"
python compare_logprobs.py $M0 $LOG/lp_m4_shadow.json | tee $LOG/cmp_m0_m4.txt

echo "=== B) control: FA3 vs BatchPOD on every mixed batch"
VLLM_POD_DISPATCH=1 VLLM_POD_RATIO=0 VLLM_POD_RATIO_MAX=1e9 VLLM_POD_MIN_DECODE_KV=0 \
  python check_logprobs.py $LOG/lp_m1.json $MODEL FLASH_ATTN > $LOG/lp_m1.txt 2>&1 || die "POD run failed"
grep -o "\[pod-dispatch\] mode 1 steps.*" $LOG/lp_m1.txt | tail -1
python compare_logprobs.py $M0 $LOG/lp_m1.json | tee $LOG/cmp_m0_m1.txt

tar czf /workspace/shadow_s12_results.tgz -C /workspace shadow_s12_logs
echo "done. download /workspace/shadow_s12_results.tgz (and e2e_s11b_results.tgz if not yet), then STOP the pod."
