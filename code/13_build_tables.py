"""Build results/final/results_final.csv and the four graphs (via plots.py). CPU only, idempotent;
results/results.csv is never modified. results_final.csv = the main rows of results/results.csv, with:
  - AWQ rows (E1-E3, E5): the AWQ + auto_clip re-runs (awq_variant=clip), same names
  - RTN rows: the real checkpoints of 03_rtn.py (PPL/time/notes from rtn_real_eval.csv)
  - size_mb: safetensors bytes only (MiB)
  - gpu_mem_mb: weights memory with transformers (11_speed.py); the PPL-eval peak is kept as ppl_eval_peak_mb
  - tok_s: transformers tokens/s from 11_speed.py where measured, else the main-run value (speed_src says which);
    vllm_*: vLLM INT kernels (12_vllm_speed.py)
  - kl_to_fp16 / top1_to_fp16: from fidelity.csv (FT-FP16 reference; Instruct-FP16 for E5)
Inputs: results/results.csv, results/results_followup.csv, results/final/{results_clip, speed_hf, speed_vllm,
fidelity, rtn_real_eval}.csv (missing ones are skipped) and the model folders (sizes).
usage: python 13_build_tables.py [--out DIR]   (default results/final)"""
import argparse, os, subprocess, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R, M = f"{ROOT}/results", f"{ROOT}/models"
F = f"{R}/final"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=F, help="output folder (inputs are always read from results/final)")
OUT = ap.parse_args().out
os.makedirs(OUT, exist_ok=True)


def rd(p):
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def last_by_name(df):
    return df.drop_duplicates("name", keep="last").set_index("name") if len(df) else df


def st_mib(path):
    if not os.path.isdir(path):
        return float("nan")
    return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".safetensors")) / 2**20


def clip_folder(name):
    for p in (f"{M}/followup/{name}", f"{M}/final/{name}"):
        if os.path.exists(f"{p}/quant_time_s.txt"):
            return p
    return None


main = pd.read_csv(f"{R}/results.csv")
fup, clip_new = rd(f"{R}/results_followup.csv"), rd(f"{F}/results_clip.csv")
clip_rows = last_by_name(pd.concat([fup, clip_new], ignore_index=True)) if len(clip_new) else last_by_name(fup)
spd, vll, fid = last_by_name(rd(f"{F}/speed_hf.csv")), rd(f"{F}/speed_vllm.csv"), rd(f"{F}/fidelity.csv")
rtn_real = last_by_name(rd(f"{F}/rtn_real_eval.csv"))
miss = [n for n in rtn_real.index if n not in set(main.name)]
if miss:  # no RTN rows in results.csv: take them from rtn_real_eval.csv, after ft_fp16
    i = int(main.index[main.name == "ft_fp16"][0]) + 1 if (main.name == "ft_fp16").any() else len(main)
    add = rtn_real.loc[miss].reset_index().reindex(columns=main.columns)
    main = pd.concat([main.iloc[:i], add, main.iloc[i:]], ignore_index=True)
vll = last_by_name(vll[vll.status == "ok"]) if len(vll) else vll

FOLDER = {"base_fp16": f"{M}/base_hf", "ft_fp16": f"{M}/ft_fp16", "instruct_fp16": f"{M}/instruct_hf"}
rows = []
for _, r in main.iterrows():
    r = r.copy()
    name = r["name"]
    r["ppl_eval_peak_mb"] = r["gpu_mem_mb"]
    r["awq_variant"], r["speed_src"], key = "", "", name
    if r["method"] == "awq":
        cn = name + "_clip"
        if cn in clip_rows.index and clip_folder(cn):
            c = clip_rows.loc[cn]
            for k in ("ppl", "time_s", "notes"):
                r[k] = c[k]
            r["ppl_eval_peak_mb"] = c["gpu_mem_mb"]
            r["awq_variant"], key = "clip", cn
            FOLDER[name] = clip_folder(cn)
        else:
            r["awq_variant"] = "no clip (re-run missing)"
    if r["method"] == "rtn" and name in rtn_real.index:  # real RTN checkpoint (03_rtn.py)
        for k in ("ppl", "time_s", "notes"):
            r[k] = rtn_real.loc[name, k]
        r["ppl_eval_peak_mb"] = rtn_real.loc[name, "gpu_mem_mb"]
    folder = FOLDER.get(name, f"{M}/{name}")
    s = st_mib(folder)
    if s == s:  # folder exists (not NaN)
        r["size_mb"] = round(s, 1)
    if key in spd.index:
        s = spd.loc[key]
        r["gpu_mem_mb"], r["weights_ct_mb"], r["gen_peak_mb"] = s["weights_mb"], s["weights_ct_mb"], s["gen_peak_mb"]
        r["tok_s"], r["tok_s_std"] = s["tok_s"], s["tok_s_std"]
        # speed_src label keeps the old script names of the stored results_final.csv on purpose
        r["speed_src"] = "15_rtn_real.sh (09_speed.py, GPU lock)" if r["method"] == "rtn" else "run_speed (idle GPU)"
    else:
        r["gpu_mem_mb"] = float("nan")
        r["speed_src"] = "main run 11-23 (idle GPU" + (", original AWQ row: same format" if r["awq_variant"] == "clip" else "") + ")"
        if r["awq_variant"] == "clip":
            r["notes"] = str(r["notes"]) + "; tok_s from the no-clip row"
    if key in vll.index:
        v = vll.loc[key]
        r["vllm_tok_s"], r["vllm_tok_s_std"], r["vllm_weights_mib"] = v["tok_s"], v["tok_s_std"], round(v["weights_gib"] * 1024, 1)
    if len(fid):
        ref = "instruct_fp16" if r["exp"] == "E5" else "ft_fp16"
        f = fid[(fid.name == key) & (fid.ref == ref)]
        if len(f):
            r["kl_to_fp16"], r["top1_to_fp16"] = round(f.iloc[-1]["kl"], 5), round(f.iloc[-1]["top1"], 4)
    rows.append(r)
final = pd.DataFrame(rows)
cols = list(main.columns) + ["awq_variant", "ppl_eval_peak_mb", "weights_ct_mb", "gen_peak_mb", "tok_s_std", "speed_src",
                             "vllm_tok_s", "vllm_tok_s_std", "vllm_weights_mib", "kl_to_fp16", "top1_to_fp16"]
final = final.reindex(columns=cols)
final.to_csv(f"{OUT}/results_final.csv", index=False)
print("results_final.csv", len(final), "rows;", (final.awq_variant == "clip").sum(), "AWQ rows with clip")
subprocess.run([sys.executable, f"{ROOT}/code/plots.py", f"{OUT}/results_final.csv", OUT], check=False)
