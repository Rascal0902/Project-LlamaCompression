# LlamaCompression

Compression of a Llama-3.2-1B model fine-tuned on TinyStories: low-bit quantization (RTN, GPTQ, AWQ) and depth
pruning.

XAI634 course project. Llama-3.2-1B is first fine-tuned with LoRA on TinyStoriesV2, then compressed in several ways.
Every model is measured with the same functions: perplexity (PPL) on held-out TinyStories stories, checkpoint size,
GPU memory, and generation speed in transformers and in vLLM. The final model is 4-bit GPTQ with group size 128 and
act-order.

## 1. Setup

You need an NVIDIA GPU. Two conda environments are used: `xai614` for fine-tuning, compression and evaluation
(llm-compressor / transformers), and `xai614-vllm` for the vLLM speed runs and the demo.

```bash
# fine-tuning, compression, PPL, transformers speed
conda create -n xai614 python=3.11 -y
conda activate xai614
pip install torch transformers peft datasets accelerate llmcompressor

# vLLM speed runs and demo
conda create -n xai614-vllm python=3.12 -y
conda activate xai614-vllm
pip install vllm
```

Tested on Ubuntu 22.04, NVIDIA RTX 5060 Ti (16 GB), PyTorch 2.11 (CUDA 12.8), transformers 5.17, peft 0.22,
llm-compressor 0.14, compressed-tensors 0.19 and vLLM 0.34.

The shell scripts call the two environments' Pythons by absolute path (`PY`, `VPY`) and hold a GPU lock file
(`LOCK`, via `flock`). Change these lines at the top of `code/run_all.sh` and `demo.sh` if your paths differ.

The models and data are not in this repository. `code/00_download.py` downloads them into `models/` and `data/`
(ungated mirrors of Llama-3.2-1B and -Instruct, TinyStoriesV2, one C4 validation shard).

## 2. Run

```bash
bash code/run_all.sh          # full pipeline: data -> fine-tuning -> E1-E6 -> follow-ups -> speed -> final tables
```

Steps that already have a results row or a saved model folder are skipped, so the script can be started again after
a failure. Logs go to `logs/`, results to `results/`.

```bash
bash demo.sh                       # about 2 min: fine-tuned FP16 vs the final 4-bit GPTQ model in vLLM
bash demo.sh "The little dog"      # same with your own prompt
```

The demo prints, for both models, the size, the tokens/s and the generated story.

---

## 3. Details

### 3.1 Experiments

| Experiment | What is compared |
|---|---|
| E0 | original Llama-3.2-1B vs. the LoRA fine-tuned model (FP16) |
| E1 | RTN, GPTQ and AWQ at 8, 4 and 3 bits (group size 128) |
| E2 | group size 32, 64, 128 and none (per channel) at 4 bits |
| E3 | calibration data: TinyStories vs. C4, 16 to 512 samples |
| E4 | GPTQ with act-order |
| E5 | Llama-3.2-1B-Instruct without fine-tuning: AWQ with chat-formatted vs. plain-text calibration |
| E6 | depth pruning: remove 4 of 16 blocks, LoRA recovery, then 4-bit quantization |

### 3.2 Scripts in run order

All scripts are in `code/`. `code/run_all.sh` runs them in this order, except `03_rtn.py`, which runs after
`09_final.py` because it uses helpers from it.

| Script | Purpose |
|---|---|
| `00_download.py` | download the models (Llama-3.2-1B and -Instruct) and the raw data (TinyStoriesV2, one C4 shard) |
| `01_prepare_data.py` | fix all data splits once (seed 0): fine-tuning, calibration, pruning and evaluation sets |
| `02_finetune_lora.py` | E0: evaluate the original model, LoRA fine-tune it, merge into `models/ft_fp16`, evaluate it |
| `03_rtn.py` | RTN (E1, E5) as real low-bit checkpoints in the compressed-tensors format |
| `04_gptq.py` | E1-E4: GPTQ with llm-compressor, asymmetric INT weights |
| `05_awq.py` | E1-E3: AWQ with llm-compressor, asymmetric INT weights |
| `06_instruct.py` | E5: Llama-3.2-1B-Instruct, FP16 vs. AWQ 4-bit with chat-formatted vs. plain-text calibration |
| `07_prune.py` | E6: depth pruning by per-block PPL increase, LoRA recovery, 4-bit quantization |
| `08_followup.py` | follow-up runs on GPTQ vs. AWQ (AWQ with the AutoAWQ auto_clip search, C4 calibration) and on E5 |
| `09_final.py` | further experiments: AWQ re-runs with auto_clip, KL and top-1 agreement to FP16, GPTQ vs. AWQ on held-out C4 |
| `10_awq_gptq.py` | AWQ scaling followed by GPTQ rounding, as two separate runs |
| `11_speed.py` | memory and tokens/s with transformers |
| `12_vllm_speed.py` | tokens/s and weight memory with vLLM (real INT kernels) |
| `13_build_tables.py` | build `results/final/results_final.csv` and the four graphs |
| `14_prune_size_check.py` | size-trend check for depth pruning: does a smaller model lose more when 25% of its blocks go? |

Shared code: `common.py` (paths, data, metrics, results logging, our RTN, GPTQ/AWQ calls, LoRA fine-tuning),
`plots.py` (the four graphs), `demo.py` (one model in vLLM, used by `demo.sh`).

### 3.3 Measurement

- PPL: on 2,000 TinyStoriesV2 validation stories (`valid_eval`), the same tokenizer and maximum length for every
  model.
- Size: the saved checkpoint in MB.
- Speed: prompt "Once upon a time", greedy, batch 1, exactly 128 new tokens, one warm-up and several timed runs on an
  otherwise idle GPU; once with transformers and once with vLLM.

### 3.4 Results

From `results/final/results_final.csv`.

| Model | Size (MB) | PPL | tok/s, transformers | tok/s, vLLM |
|---|---|---|---|---|
| fine-tuned FP16 | 2357.1 | 3.116 | 123.7 | 160.0 |
| GPTQ W4, group 128, act-order | 983.3 | 3.167 | 109.4 | 332.2 |

The 4-bit model is 2.4x smaller and 2.1x faster in vLLM, at +0.05 PPL. In transformers it is slower than FP16.
All other runs are in `results/final/results_final.csv`,
and the graphs for E1, E2, E3 and E6 are in `results/final/graph*.png`.

### 3.5 Project structure

```
XAI634/
├── demo.sh                      # quick demo: fine-tuned FP16 vs. final 4-bit model in vLLM
├── code/
│   ├── run_all.sh               # full pipeline
│   ├── 00_download.py ... 14_prune_size_check.py
│   ├── common.py, plots.py, demo.py
└── results/
    ├── results.csv              # main runs (E0-E6)
    ├── results_followup.csv     # follow-up runs
    └── final/                   # results_final.csv, speed and fidelity tables, graph1-4
```
