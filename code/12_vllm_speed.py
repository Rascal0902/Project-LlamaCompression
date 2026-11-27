"""tokens/s and weight memory with vLLM (real INT kernels for the compressed-tensors checkpoints), env xai614-vllm
(vllm 0.34.0), on an otherwise idle GPU. Same protocol as common.tokens_per_sec: prompt "Once upon a time", greedy,
batch 1, exactly 128 new tokens, 1 warm-up + `runs` timed runs -> mean and std. Each model runs in its own child
process (log: logs/vllm/<name>.log); weight memory = vLLM's "Model loading took X GiB" line.
Rows -> results/final/speed_vllm.csv (models already measured cleanly are skipped).
usage: python 12_vllm_speed.py [--only name1,name2] [--runs 5] [--out csv]
       (3-bit kernels need LD_LIBRARY_PATH=<xai614-vllm>/lib/python3.12/site-packages/nvidia/cu13/lib, see run_all.sh)"""
import argparse, csv, json, os, re, statistics, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = f"{ROOT}/models"
MODELS = [  # name, folder
    ("ft_fp16", f"{M}/ft_fp16"),
    ("gptq_w4g128_ts-256", f"{M}/gptq_w4g128_ts-256"),
    ("gptq_w4g128_ts-256_ao", f"{M}/gptq_w4g128_ts-256_ao"),
    ("awq_w4g128_ts-256_clip", f"{M}/followup/awq_w4g128_ts-256_clip"),
    ("gptq_w8g128_ts-256", f"{M}/gptq_w8g128_ts-256"),
    ("gptq_w3g128_ts-256", f"{M}/gptq_w3g128_ts-256"),
    ("gptq_w3g128_ts-256_ao", f"{M}/gptq_w3g128_ts-256_ao"),
    ("awq_w3g128_ts-256_clip", f"{M}/followup/awq_w3g128_ts-256_clip"),
    ("pruned_lora", f"{M}/pruned_lora"),
    ("pruned_lora_gptq_w4g128_ts-256", f"{M}/pruned_lora_gptq_w4g128_ts-256"),
    ("rtn_w8g128", f"{M}/rtn_w8g128"), ("rtn_w4g128", f"{M}/rtn_w4g128"), ("rtn_w3g128", f"{M}/rtn_w3g128"),
    ("instruct_rtn_w4g128", f"{M}/instruct_rtn_w4g128"),
]
FIELDS = ["name", "engine", "status", "weights_gib", "tok_s", "tok_s_std", "runs", "other_gpu_apps", "sample", "error"]


def one(path, runs, util):
    from vllm import LLM, SamplingParams
    llm = LLM(model=path, dtype="float16", gpu_memory_utilization=util, max_model_len=1024, seed=0,
              enable_prefix_caching=False)
    sp = SamplingParams(temperature=0.0, max_tokens=128, min_tokens=128, ignore_eos=True)
    prompt = "Once upon a time"
    llm.generate([prompt], sp, use_tqdm=False)  # warm-up
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = llm.generate([prompt], sp, use_tqdm=False)
        times.append(time.perf_counter() - t0)
    n = len(out[0].outputs[0].token_ids)
    assert n == 128, n
    tps = [n / t for t in times]
    print("VLLM_RESULT " + json.dumps(dict(tok_s=statistics.mean(tps), tok_s_std=statistics.stdev(tps) if runs > 1 else 0.0,
                                          runs=runs, sample=out[0].outputs[0].text[:300])), flush=True)


def other_apps():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.split()
        return len(out)
    except Exception:
        return -1


def main(a):
    os.makedirs(f"{ROOT}/logs/vllm", exist_ok=True)
    out_csv = a.out
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    sel = [m for m in MODELS if not a.only or m[0] in a.only.split(",")]
    new = not os.path.exists(out_csv)
    if not new:  # skip models already measured cleanly (status ok, no other GPU process)
        clean = {r["name"] for r in csv.DictReader(open(out_csv)) if r["status"] == "ok" and r["other_gpu_apps"] == "0"}
        sel = [m for m in sel if m[0] not in clean]
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for name, path in sel:
            busy = other_apps()
            log = f"{ROOT}/logs/vllm/{name}.log"
            with open(log, "w") as lf:
                r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", path, "--runs", str(a.runs),
                                    "--util", str(a.util)], stdout=lf, stderr=subprocess.STDOUT, timeout=1200)
            txt = open(log, errors="replace").read()
            row = dict(name=name, engine="vllm", runs=a.runs, other_gpu_apps=busy)
            res = re.findall(r"VLLM_RESULT (\{.*\})", txt)
            mem = re.findall(r"Model loading took ([\d.]+) ?GiB", txt)
            if mem:
                row["weights_gib"] = float(mem[-1])
            if r.returncode == 0 and res:
                d = json.loads(res[-1])
                row.update(status="ok", tok_s=round(d["tok_s"], 1), tok_s_std=round(d["tok_s_std"], 2),
                           sample=d["sample"].replace("\n", " "))
            else:
                errs = [l for l in txt.splitlines() if re.search(r"Error|error:|not supported|NotImplemented", l)]
                row.update(status=f"fail(rc={r.returncode})", error=(errs[-1] if errs else txt[-300:]).strip()[:300])
            w.writerow(row); f.flush()
            print(name, row.get("status"), row.get("tok_s"), row.get("weights_gib"), row.get("error", ""), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--one", default=None, help="(internal) measure one model folder")
    p.add_argument("--only", default=None, help="comma-separated subset of model names")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--util", type=float, default=0.35, help="vLLM gpu_memory_utilization")
    p.add_argument("--out", default=f"{ROOT}/results/final/speed_vllm.csv")
    a = p.parse_args()
    one(a.one, a.runs, a.util) if a.one else main(a)
