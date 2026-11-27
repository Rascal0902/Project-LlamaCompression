"""Quick demo: one model in vLLM, greedy 128 new tokens after a prompt; prints size, tok/s and the story.
usage (env xai614-vllm): python code/demo.py models/<name> ["prompt"]   (called by ../demo.sh)"""
import os
import sys
import time

from vllm import LLM, SamplingParams

path = sys.argv[1]
prompt = sys.argv[2] if len(sys.argv) > 2 else "Once upon a time"
llm = LLM(model=path, dtype="float16", gpu_memory_utilization=0.5, max_model_len=1024, seed=0,
          enable_prefix_caching=False)
sp = SamplingParams(temperature=0.0, max_tokens=128, min_tokens=128, ignore_eos=True)
llm.generate([prompt], sp, use_tqdm=False)  # warm-up
t0 = time.perf_counter()
out = llm.generate([prompt], sp, use_tqdm=False)
dt = time.perf_counter() - t0
mib = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".safetensors")) / 2**20
print(f"\n=== {os.path.basename(path.rstrip('/'))} | weights {mib:.1f} MiB | "
      f"{len(out[0].outputs[0].token_ids) / dt:.1f} tok/s ===")
print(prompt + out[0].outputs[0].text, flush=True)
