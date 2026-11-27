#!/bin/bash
# Full pipeline: data -> E0 -> E1-E6 -> follow-ups -> 09_final stages -> RTN eval -> AWQ->GPTQ -> speed -> final tables.
# Steps skip work already done (rows in the results CSVs, saved model folders). GPU steps hold the workspace GPU lock.
# A failing step is logged to logs/run_all.log and the chain continues (except E0). Logs: logs/<step>.log
# usage: bash code/run_all.sh
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/code" || exit 1
mkdir -p "$ROOT/logs"
PY=/home/rascal/anaconda3/envs/xai614/bin/python
VPY=/home/rascal/anaconda3/envs/xai614-vllm/bin/python
VLIB=/home/rascal/anaconda3/envs/xai614-vllm/lib/python3.12/site-packages/nvidia/cu13/lib  # NVRTC for vLLM's 3-bit kernel
LOCK=/home/rascal/Desktop/workspace/.gpu.lock
FIN=$ROOT/results/final
LOG=$ROOT/logs/run_all.log
FAILED=0
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
run() {  # run <logname> <command...>
  local name=$1; shift
  say "START $name"
  if "$@" >> "$ROOT/logs/$name.log" 2>&1; then say "OK    $name"; else say "FAIL  $name (exit $?, see logs/$name.log)"; FAILED=$((FAILED+1)); fi
}
gpu() { local name=$1; shift; run "$name" flock "$LOCK" "$@"; }

# ---- data and models
{ [ -f "$ROOT/models/instruct_hf/config.json" ] && [ -f "$ROOT/data/raw/en/c4-validation.00000-of-00008.json.gz" ]; } ||
  run download $PY 00_download.py
[ -f "$ROOT/data/valid_eval.jsonl" ] || run prepare_data $PY 01_prepare_data.py

# ---- E0: LoRA fine-tuning (everything depends on it)
gpu e0_finetune $PY 02_finetune_lora.py
grep -q '^ft_fp16,' "$ROOT/results/results.csv" 2>/dev/null || { say "E0 FAILED - stopping"; exit 1; }

# ---- E1: bits x method (group 128, 256 TinyStories calibration); RTN as real checkpoints (E1 + the E5 Instruct row)
[ -f "$FIN/rtn_real_check.csv" ] || gpu rtn_pack $PY 03_rtn.py pack check
for b in 8 4 3; do
  gpu e1_gptq_w$b $PY 04_gptq.py --exp E1 --bits $b
  gpu e1_awq_w$b  $PY 05_awq.py  --exp E1 --bits $b
done
# ---- E2: group size (128 from E1; 0 = none)
for g in 32 64 0; do
  gpu e2_gptq_g$g $PY 04_gptq.py --exp E2 --bits 4 --group $g
  gpu e2_awq_g$g  $PY 05_awq.py  --exp E2 --bits 4 --group $g
done
# ---- E3: calibration domain x amount
for c in c4 ts; do for n in 16 512; do
  gpu e3_gptq_${c}$n $PY 04_gptq.py --exp E3 --bits 4 --calib $c --n $n
  gpu e3_awq_${c}$n  $PY 05_awq.py  --exp E3 --bits 4 --calib $c --n $n
done; done
# ---- E4: GPTQ act-order
for b in 4 3; do gpu e4_gptq_ao_w$b $PY 04_gptq.py --exp E4 --bits $b --act_order 1; done
# ---- E5: Instruct model, chat vs plain calibration
gpu e5_instruct $PY 06_instruct.py --exp E5
# ---- E6: depth pruning + LoRA recovery + 4-bit
gpu e6_prune $PY 07_prune.py --exp E6

# ---- follow-ups: AWQ + auto_clip (W4, W3), C4-calibrated W3 pair, Instruct with C4 calibration
for st in w4 w3 w3c4 instruct; do gpu followup_$st $PY 08_followup.py --stage $st; done

# ---- 09_final: held-out C4 data, AWQ + clip rows (E1-E3, E5), E5 temperature fit, KL/top-1, C4 held-out eval
run final_prep $PY 09_final.py prep
for st in awq e5 fid hyp; do gpu final_$st $PY 09_final.py $st; done

# ---- RTN eval (needs fidelity.csv from 09_final fid; replaces the RTN rows there)
gpu rtn_eval $PY 03_rtn.py eval

# ---- AWQ scaling -> GPTQ (eval rewrites results_awq_gptq.csv, so the block runs once)
if grep -q ln_maxdiff_vs_ft "$FIN/results_awq_gptq.csv" 2>/dev/null; then
  say "SKIP  awq_gptq (results_awq_gptq.csv already built)"
else
  for bc in "4 0" "3 0" "3 1"; do  # bits, clip
    gpu awq_gptq_smooth_${bc// /_} $PY 10_awq_gptq.py smooth $bc
    gpu awq_gptq_gptq_${bc// /_}   $PY 10_awq_gptq.py gptq $bc
  done
  gpu awq_gptq_vllm $VPY 10_awq_gptq.py vllm
  gpu awq_gptq_eval $PY 10_awq_gptq.py eval
fi

# ---- speed and memory: transformers, then vLLM INT kernels
gpu speed_hf $PY 11_speed.py
gpu speed_vllm env LD_LIBRARY_PATH=$VLIB:$LD_LIBRARY_PATH $VPY 12_vllm_speed.py

# ---- final tables and graphs (CPU)
[ -f "$FIN/results_rtn_real.csv" ] || run rtn_real_collect $PY 03_rtn.py collect
run build_final $PY 13_build_tables.py
# not run here: 14_prune_size_check.py (optional pruning size-trend check)
say "ALL DONE (failed steps: $FAILED)"
