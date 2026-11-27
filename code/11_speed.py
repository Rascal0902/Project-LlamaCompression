"""Memory and tokens/s with transformers (the loader used for every PPL here), on an otherwise idle GPU. Per model:
  weights_ct_mb   : memory right after from_pretrained, before the first forward (compressed-tensors checkpoints:
                    packed INT weights + scales + FP16 embedding; the first forward decompresses them)
  weights_mb      : memory after the first forward (weights as used for inference)
  gen_peak_mb     : peak memory during generation (batch 1, prompt "Once upon a time", 128 new tokens)
  tok_s, tok_s_std: greedy, exactly 128 new tokens, 1 warm-up + 5 runs (as common.tokens_per_sec)
  hooked_modules  : modules with a forward hook or a patched forward (loader overhead)
Rows -> results/final/speed_hf.csv (appended; models already measured are skipped).
usage: python 11_speed.py [--only name1,name2] [--redo_shared]"""
import argparse, csv, os, statistics, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = f"{RESULTS}/final/speed_hf.csv"
FIELDS = ["name", "weights_ct_mb", "weights_mb", "gen_peak_mb", "tok_s", "tok_s_std", "runs", "hooked_modules",
          "other_gpu_apps", "sample", "time"]
M = MODELS


def models():
    L = [("base_fp16", BASE), ("ft_fp16", FT)]
    L += [(n, f"{M}/{n}") for n in ("rtn_w8g128", "rtn_w4g128", "rtn_w3g128", "instruct_rtn_w4g128")]
    for n in ("gptq_w8g128_ts-256", "gptq_w4g128_ts-256", "gptq_w4g128_ts-256_ao", "gptq_w3g128_ts-256",
              "gptq_w3g128_ts-256_ao", "awq_w4g128_ts-256", "pruned_raw", "pruned_lora", "pruned_lora_gptq_w4g128_ts-256"):
        L.append((n, f"{M}/{n}"))
    for n in ("awq_w4g128_ts-256_clip", "awq_w3g128_ts-256_clip", "awq_w8g128_ts-256_clip"):
        p = f"{M}/followup/{n}" if os.path.exists(f"{M}/followup/{n}") else f"{M}/final/{n}"
        L.append((n, p))
    L.append(("gptq_w4g128_ts-256_dequant_fp16", f"{M}/final/gptq_w4g128_ts-256_dequant_fp16"))
    return L


def other_gpu_apps():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.split()
    return sum(1 for p in out if p.strip() and int(p) != os.getpid())


@torch.no_grad()
def measure(name, path, runs=5):
    from transformers import AutoModelForCausalLM
    free(); torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, device_map="cuda").eval()
    torch.cuda.synchronize()
    ct = (torch.cuda.memory_allocated() - base) / 2**20
    tok = load_tok(path)
    m(input_ids=torch.tensor([[m.config.bos_token_id]], device="cuda"))  # fires the decompress hook (CT models)
    free(); torch.cuda.synchronize()
    w = (torch.cuda.memory_allocated() - base) / 2**20
    hooked = sum(1 for mod in m.modules() if mod._forward_hooks or mod._forward_pre_hooks or "forward" in mod.__dict__)
    busy0 = other_gpu_apps()
    enc = tok("Once upon a time", return_tensors="pt").to("cuda")
    kw = dict(max_new_tokens=128, min_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id,
              temperature=None, top_p=None)
    torch.cuda.reset_peak_memory_stats()
    out = m.generate(**enc, **kw)  # warm-up
    times = []
    for _ in range(runs):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = m.generate(**enc, **kw)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
    assert out.shape[1] - enc["input_ids"].shape[1] == 128
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    tps = [128 / t for t in times]
    text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    row = dict(name=name, weights_ct_mb=round(ct, 1), weights_mb=round(w, 1), gen_peak_mb=round(peak, 1),
               tok_s=round(statistics.mean(tps), 1), tok_s_std=round(statistics.stdev(tps), 2), runs=runs,
               hooked_modules=hooked, other_gpu_apps=max(busy0, other_gpu_apps()),
               sample=text[:300].replace("\n", " "), time=time.strftime("%m-%d %H:%M"))
    del m, out; free()
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", default=None)
    p.add_argument("--redo_shared", action="store_true", help="drop rows measured while another GPU app ran, redo them")
    a = p.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if a.redo_shared and os.path.exists(OUT):
        rows = list(csv.DictReader(open(OUT)))
        with open(OUT, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
            w.writerows(r for r in rows if r["other_gpu_apps"] == "0")
    done_names = {r["name"] for r in csv.DictReader(open(OUT))} if os.path.exists(OUT) else set()
    for name, path in models():
        if name in done_names or (a.only and name not in a.only.split(",")) or not os.path.exists(path):
            continue
        try:
            row = measure(name, path)
        except Exception:
            traceback.print_exc(); print("FAILED", name, flush=True); free(); continue
        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        print("SPEED", {k: row[k] for k in FIELDS if k != "sample"}, flush=True)
