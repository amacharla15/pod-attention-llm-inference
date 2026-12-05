#!/bin/bash
# one-shot end-to-end run on a FRESH H100 SXM pod (PyTorch 2.9 / CUDA 13 template):
#   install -> kernel correctness on vLLM's KV layout -> logprob check -> serving benchmark
#   (Qwen3-4B, 8K input, 512 output, 48 concurrent, max-num-batched-tokens 1024; modes 0 = FA3, 1 = POD, 4 = fused)
# usage (from the unzipped folder):  bash run_e2e_s11.sh 2>&1 | tee /workspace/e2e_s11_console.txt
# it stops early (and tells you why) if a correctness gate fails, so no GPU time goes into a broken benchmark.
set -uo pipefail
cd "$(dirname "$0")"
export HF_HOME=/workspace/hf
export FLASHINFER_WORKSPACE_BASE=/workspace/fi_ws_fused_vllm
export VLLM_FUSED_INCLUDE=/workspace/fi_include_fused_vllm
export VLLM_POD_LOG_EVERY=${VLLM_POD_LOG_EVERY:-200}
MODEL=${MODEL:-Qwen/Qwen3-4B}
LOG=/workspace/e2e_s11_logs
mkdir -p $LOG
T0=$(date +%s)
step() { echo; echo "=== [$(( ($(date +%s) - T0) / 60 )) min] $*"; }
die() { echo; echo "STOPPED: $*"; echo "logs: $LOG"; tar czf /workspace/e2e_s11_partial.tgz -C /workspace e2e_s11_logs 2>/dev/null; exit 1; }

step "1/6 install vLLM 0.34.0 + FlashInfer 0.7.3 + this plugin"
pip install vllm==0.34.0 > $LOG/pip_vllm.txt 2>&1 || die "vllm install failed, see $LOG/pip_vllm.txt"
pip install --no-deps flashinfer-python==0.7.3 > $LOG/pip_flashinfer.txt 2>&1 || die "flashinfer install failed"
pip install -e . > $LOG/pip_plugin.txt 2>&1 || die "plugin install failed"
python patch_flashinfer_pod.py || die "BatchPOD patch failed"
python -c "import torch, vllm, flashinfer; print('torch', torch.__version__, '| vllm', vllm.__version__, '| flashinfer', flashinfer.__version__, '|', torch.cuda.get_device_name())" \
  || die "imports failed"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv | tee $LOG/gpu.txt

step "2/6 patched FlashInfer include dir for the fused kernel"
python -m vllm_pod_dispatch.fused_setup || die "fused_setup failed"

step "3/6 correctness vs vLLM FA3 on vLLM's KV layout, then fused vs BatchPOD vs FA3 timings (compiles kernels first, ~10-15 min)"
python test_fused_layout.py 2>&1 | tee $LOG/test_fused_layout.txt
[ "${PIPESTATUS[0]}" -eq 0 ] || die "fused correctness test failed (see above) - do not benchmark"
python test_layout.py 2>&1 | tee $LOG/test_layout_pod.txt  # POD path (mode 1), also compiles BatchPOD

step "4/6 logprob check on $MODEL: stock FA3 (mode 0) vs fused (mode 4)"
VLLM_POD_DISPATCH=0 python check_logprobs.py $LOG/lp_m0.json $MODEL FLASH_ATTN > $LOG/lp_m0.txt 2>&1 \
  || die "mode 0 logprob run failed, see $LOG/lp_m0.txt"
VLLM_POD_DISPATCH=4 python check_logprobs.py $LOG/lp_m4.json $MODEL FLASH_ATTN > $LOG/lp_m4.txt 2>&1 \
  || die "mode 4 logprob run failed, see $LOG/lp_m4.txt"
grep "\[pod-dispatch\]" $LOG/lp_m4.txt | tail -2
FL=$(grep -o "fused_layers [0-9]*" $LOG/lp_m4.txt | tail -1 | awk '{print $2}')
[ "${FL:-0}" -gt 0 ] || die "mode 4 never ran the fused kernel (fused_layers 0) - the benchmark would only measure FA3"
python compare_logprobs.py $LOG/lp_m0.json $LOG/lp_m4.json | tee $LOG/lp_compare.txt

step "5/6 serving benchmark: modes 0 1 4, 3 repeats each (~35-45 min)"
MODEL=$MODEL MODES="0 1 4" REPS=${REPS:-3} bash run_serving_v2.sh 1024 8192 48 2>&1 | tee $LOG/serving.txt
OUT=results_v2/$(basename $MODEL)_mnbt1024_in8192_c48
echo "fused kernel use in each mode-4 server (last stats line):"
for f in $OUT/server_r*_m4.log; do echo "$f: $(grep '\[pod-dispatch\]' $f | tail -1)"; done

step "6/6 pack results"
cp -r $OUT $LOG/ 2>/dev/null
tar czf /workspace/e2e_s11_results.tgz -C /workspace e2e_s11_logs
echo "done in $(( ($(date +%s) - T0) / 60 )) min. download /workspace/e2e_s11_results.tgz, then STOP the pod."
