"""AWQ scaling followed by GPTQ rounding (AWQ first, as in the AWQ paper).
Two oneshot runs instead of one [AWQModifier, GPTQModifier] recipe: in a single llm-compressor 0.14 run GPTQ's
Hessians come from the layer inputs before smoothing (X, not X/s); two runs give GPTQ the smoothed model's Hessians.
  smooth B C : AWQ scale search (W{B} g128, + auto_clip port if C=1) as our AWQ rows; keep only the smoothed FP16
               weights (nothing rounded) -> models/awq_gptq_w{B}g128_ts-256[_clip]_smooth_fp16 + verify.json
  gptq B C   : the final GPTQ setting (act-order, 256 calib_ts) on that checkpoint -> models/awq_gptq_w{B}g128_ts-256_ao[_clip]
  vllm       : (env xai614-vllm) load the W4 checkpoint in vLLM and generate once
  eval       : PPL, safetensors MiB, KL / top-1 vs FT-FP16 (09_final.scan) -> results/final/results_awq_gptq.csv (run last)
usage: python 10_awq_gptq.py smooth|gptq <bits> <clip 0|1> | vllm | eval"""
import importlib, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

RES = f"{RESULTS}/final/results_awq_gptq.csv"
NOTE = "speed not measured (same storage format as GPTQ); "
RUNS = ((4, 0), (3, 0), (3, 1))


def names(bits, clip):
    t = "_clip" if clip else ""
    return f"awq_gptq_w{bits}g128_ts-256{t}_smooth_fp16", f"awq_gptq_w{bits}g128_ts-256_ao{t}"


def awq_row_ckpt(bits, clip):
    """Checkpoint of the existing AWQ row with the same scale search (layer norms there = AWQ-smoothed, FP16)."""
    if not clip:
        return f"{MODELS}/awq_w{bits}g128_ts-256"  # llm-compressor default AWQ (results/results.csv)
    n = f"awq_w{bits}g128_ts-256_clip"
    return f"{MODELS}/followup/{n}" if os.path.exists(f"{MODELS}/followup/{n}") else f"{MODELS}/final/{n}"


def ln_maxdiff(a, b):
    from safetensors import safe_open
    def ln(p):
        d = {}
        for f in os.listdir(p):
            if f.endswith(".safetensors"):
                with safe_open(f"{p}/{f}", "pt") as s:
                    d.update({k: s.get_tensor(k).float() for k in s.keys() if k.endswith("layernorm.weight")})
        return d
    A, B = ln(a), ln(b)
    assert A and A.keys() == B.keys()
    return max((A[k] - B[k]).abs().max().item() for k in A)


def stage_smooth(bits, clip):
    sm, _ = names(bits, clip)
    out = f"{MODELS}/{sm}"
    if os.path.exists(f"{out}/verify.json"):
        print("skip", sm); return
    from transformers import AutoModelForCausalLM
    model, _, dt = llmc_quantize(FT, None, "awq", bits, 128, calib_texts("ts", 256),
                                 awq=dict(clip=True) if clip else None)
    qsd = model.state_dict()
    ref = AutoModelForCausalLM.from_pretrained(FT, dtype=torch.float16, device_map="cpu")
    ft = {k: v.clone() for k, v in ref.state_dict().items()}
    new = {k: qsd[k].detach().to("cpu", torch.float16) for k in ft}  # original keys only: weight_scale/zp dropped
    del model, qsd; free()
    kinds = {}  # tensor kind -> [n, n changed vs FT, max |diff|]
    for k in ft:
        c = kinds.setdefault(k.split(".")[-2] if k.startswith("model.layers.") else k, [0, 0, 0.0])
        c[0] += 1
        if not torch.equal(ft[k], new[k]):
            c[1] += 1; c[2] = max(c[2], (ft[k].float() - new[k].float()).abs().max().item())
    # rounding check: distinct values per 128-group (first 64 rows of every linear); a W{bits} grid has <= 2^bits
    dist = []
    for k in ft:
        if k.startswith("model.layers.") and k.endswith("proj.weight"):
            s = new[k][:64].float().view(64, -1, 128).sort(-1).values
            dist.append(((s[..., 1:] != s[..., :-1]).sum(-1) + 1).flatten())
    dist = torch.cat(dist).float()
    on_grid = (dist <= 2 ** bits).float().mean().item()
    assert on_grid < 0.01, f"smoothed weights look rounded ({on_grid:.3f} of groups on a {bits}-bit grid)"
    ref.load_state_dict(new, strict=True)
    ref.save_pretrained(out)
    for f in os.listdir(FT):
        if f.startswith("tokenizer"):
            shutil.copy(f"{FT}/{f}", out)
    v = dict(awq_time_s=dt, changed_by_kind=kinds, distinct_per_group_median=dist.median().item(),
             distinct_per_group_min=dist.min().item(), frac_groups_on_grid=on_grid,
             ln_maxdiff_vs_ft=ln_maxdiff(out, FT), ln_maxdiff_vs_awq_row=ln_maxdiff(out, awq_row_ckpt(bits, clip)),
             awq_row_ckpt=awq_row_ckpt(bits, clip))
    json.dump(v, open(f"{out}/verify.json", "w"), indent=1)
    print("VERIFY", json.dumps(v), flush=True)


def stage_gptq(bits, clip):
    if os.path.exists(RES):
        assert open(RES).readline().strip().split(",") == FIELDS, "eval already rewrote RES; run eval last"
    sm, q = names(bits, clip)
    v = json.load(open(f"{MODELS}/{sm}/verify.json"))
    run_quant("gptq", bits, 128, "ts", 256, True, "AG", model_path=f"{MODELS}/{sm}", out_root=MODELS, results=RES,
              name=q, speed=False, notes=NOTE + f"AWQ scaling{' + auto_clip port' if clip else ''} "
              f"(AWQModifier defaults, {v['awq_time_s']:.0f} s) then GPTQ act-order on {sm}; ")


def stage_vllm():
    from vllm import LLM, SamplingParams
    _, q = names(4, 0)
    llm = LLM(model=f"{MODELS}/{q}", dtype="float16", gpu_memory_utilization=0.35, max_model_len=1024, seed=0,
              enable_prefix_caching=False)
    o = llm.generate(["Once upon a time"], SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
    txt = o[0].outputs[0].text
    assert len(o[0].outputs[0].token_ids) > 0
    msg = f"vLLM loaded + generated {len(o[0].outputs[0].token_ids)} tok: {txt[:120]!r}"
    open(f"{MODELS}/{q}/vllm_check.txt", "w").write(msg + "\n")
    print("VLLM_OK", msg, flush=True)


def stage_eval():
    import pandas as pd
    F = importlib.import_module("09_final")  # same scan / summarize / st_mib as fidelity.csv
    texts, tok = load_texts("valid_eval"), load_tok(FT)
    m = load_model(FT)
    r = F.scan(m, tok, texts, False, keep_h=True)
    ref = (r["H"], m.lm_head.weight.detach().clone())
    s0 = F.summarize(r)
    rows = [dict(name="ft_fp16", exp="ref", method="fp16", ppl=s0["ppl"], ppl_scan=s0["ppl"], kl_to_fp16=0.0,
                 top1_to_fp16=1.0, entropy=s0["entropy"], ntok=s0["ntok"], size_mib=F.st_mib(FT),
                 notes="reference (scan); fidelity.csv ft_fp16 ppl 3.115955")]
    del m, r; free()
    raw = pd.read_csv(RES).set_index("name")
    for bits, clip in RUNS:
        sm, q = names(bits, clip)
        if q not in raw.index:
            continue
        v = json.load(open(f"{MODELS}/{sm}/verify.json"))
        var = "scale+clip" if clip else "scale"
        for name, path in ((sm, f"{MODELS}/{sm}"), (q, f"{MODELS}/{q}")):
            m = load_model(path)
            s = F.summarize(F.scan(m, tok, texts, False, ref=ref))
            del m; free()
            row = dict(name=name, exp="AG", awq_variant=var, bits=bits, group=128, calib_src="ts", n_calib=256,
                       size_mib=F.st_mib(path), kl_to_fp16=s["kl"], top1_to_fp16=s["top1"], entropy=s["entropy"],
                       ppl_scan=s["ppl"], ntok=s["ntok"], awq_time_s=round(v["awq_time_s"], 1))
            if name == sm:
                row.update(method="awq_smooth_fp16", act_order="", ppl=s["ppl"], ln_maxdiff_vs_ft=v["ln_maxdiff_vs_ft"],
                           ln_maxdiff_vs_prev=v["ln_maxdiff_vs_awq_row"],
                           notes=f"FP16 after AWQ {var} (before GPTQ); ln_maxdiff_vs_prev = vs layer norms of "
                                 f"{os.path.relpath(v['awq_row_ckpt'], ROOT)}; distinct values per group median "
                                 f"{v['distinct_per_group_median']:.0f} (not rounded)")
            else:
                g = raw.loc[q]
                base = f"{MODELS}/gptq_w{bits}g128_ts-256_ao/recipe.yaml"
                vc = f"{path}/vllm_check.txt"
                row.update(method="awq_gptq", act_order=1, ppl=g["ppl"], gpu_mem_mb=g["gpu_mem_mb"],
                           gptq_time_s=g["time_s"], ln_maxdiff_vs_ft=ln_maxdiff(path, FT),
                           ln_maxdiff_vs_prev=ln_maxdiff(path, f"{MODELS}/{sm}"),
                           gptq_recipe_identical=int(open(f"{path}/recipe.yaml").read() == open(base).read()),
                           vllm_check=open(vc).read().strip() if os.path.exists(vc) else "",
                           notes=g["notes"] + "; ln_maxdiff_vs_prev = vs the smoothed FP16 input")
            rows.append(row)
            print("ROW", json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in row.items()}), flush=True)
    cols = ["name", "exp", "method", "awq_variant", "bits", "group", "calib_src", "n_calib", "act_order", "ppl",
            "size_mib", "kl_to_fp16", "top1_to_fp16", "entropy", "ppl_scan", "ntok", "gpu_mem_mb", "awq_time_s",
            "gptq_time_s", "ln_maxdiff_vs_ft", "ln_maxdiff_vs_prev", "gptq_recipe_identical", "vllm_check", "notes"]
    pd.DataFrame(rows).reindex(columns=cols).to_csv(RES, index=False)
    print("WROTE", RES, flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("smooth", "gptq", "vllm", "eval"):
        print(__doc__); sys.exit(0)
    st, args = sys.argv[1], [int(x) for x in sys.argv[2:]]
    print("STAGE START", st, args, time.strftime("%H:%M:%S"), flush=True)
    globals()[f"stage_{st}"](*args)
    print("STAGE DONE", st, args, time.strftime("%H:%M:%S"), flush=True)
