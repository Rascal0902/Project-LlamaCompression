#!/bin/bash
# Quick demo (~2 min): fine-tuned FP16 vs the final 4-bit GPTQ model, same prompt, vLLM INT4 kernels.
# Usage: bash demo.sh ["your prompt"]        logs: /tmp/xai634_demo_<model>.log
R=/home/rascal/Desktop/workspace/XAI634
VPY=/home/rascal/anaconda3/envs/xai614-vllm/bin/python
P=${1:-Once upon a time}
for m in ft_fp16 gptq_w4g128_ts-256_ao; do
  L=/tmp/xai634_demo_$m.log
  echo "[demo] loading $m ..."
  if flock /home/rascal/Desktop/workspace/.gpu.lock $VPY $R/code/demo.py $R/models/$m "$P" > $L 2>&1; then
    sed -n '/^=== /,/^(/p' $L | grep -v '^('; echo
  else
    echo "[demo] $m failed, last lines of $L:"; tail -5 $L
  fi
done
echo "Full numbers (PPL etc.): results/final/results_final.csv"
