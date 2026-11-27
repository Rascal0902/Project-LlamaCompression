"""RTN (E1, and the E5 Instruct row) as real low-bit checkpoints. Our RTN (common.rtn_qparams: groups of 128
inputs, asymmetric min/max, round to nearest, FP16 scales) is packed into the compressed-tensors pack-quantized
format used by GPTQ/AWQ, so the size is real and vLLM's INT kernels run it. Every Linear in the decoder blocks;
embedding/lm_head stay FP16; no calibration data.
  pack    (GPU): llm-compressor QuantizationModifier attaches the scheme ("rtn" recipe), then our codes, scales and
                 zero points are written into every module -> models/<name>
  check   (GPU): checkpoint reloaded and compared per Linear with rtn_qparams -> results/final/rtn_real_check.csv
  eval    (GPU): PPL on valid_eval -> results/final/rtn_real_eval.csv; KL/top-1 to FT-FP16 and the E5 temperature
                 fit with the 09_final.py code -> rows of fidelity.csv replaced in place (run after 09_final.py fid)
  collect (CPU): results/final/results_rtn_real.csv (old fake-quant values side by side if the *_pre_rtn_real
                 files exist)
usage: python 03_rtn.py pack check   after 09_final.py fid: python 03_rtn.py eval
       after 11_speed.py / 12_vllm_speed.py: python 03_rtn.py collect"""
import argparse, csv, importlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

FIN_R = f"{RESULTS}/final"
CHECK, EVAL, OUT = f"{FIN_R}/rtn_real_check.csv", f"{FIN_R}/rtn_real_eval.csv", f"{FIN_R}/results_rtn_real.csv"
FID, SPD, VLL = f"{FIN_R}/fidelity.csv", f"{FIN_R}/speed_hf.csv", f"{FIN_R}/speed_vllm.csv"
G = 128
JOBS = [("rtn_w8g128", "E1", FT, 8), ("rtn_w4g128", "E1", FT, 4), ("rtn_w3g128", "E1", FT, 3),
        ("instruct_rtn_w4g128", "E5", INSTRUCT, 4)]
NOTE = "real checkpoint (compressed-tensors pack-quantized; our RTN codes, FP16 scales, zero points)"


def pre(f):
    """Copy of a results/final file with the earlier fake-quant RTN values."""
    b, e = os.path.splitext(f)
    return f"{FIN_R}/{b}_pre_rtn_real{e}"


def linears(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".layers." in n]


def st_mib(path):
    return sum(os.path.getsize(f"{path}/{f}") for f in os.listdir(path) if f.endswith(".safetensors")) / 2**20


# ---------------------------------------------------------------- pack
def oneshot_rtn(src, bits):
    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float16, device_map="cuda")
    w0 = {n: l.weight.detach().clone() for n, l in linears(m)}
    oneshot(model=m, recipe=llmc_recipe("rtn", bits, G))  # no dataset: weight-only, data-free
    assert len(w0) == 112 and all(torch.equal(w0[n], l.weight) for n, l in linears(m)), "oneshot changed weights"
    return m


def stage_pack():
    for name, exp, src, bits in JOBS:
        out = f"{MODELS}/{name}"
        if os.path.exists(f"{out}/quant_time_s.txt"):
            print("skip (exists)", out, flush=True); continue
        tok = load_tok(src)
        m = oneshot_rtn(src, bits)  # llm-compressor's scheme/format, our RTN written into every module
        off = 2 ** (bits - 1)  # compressed-tensors keeps signed codes and zero points: ours - 2^(bits-1)
        torch.cuda.synchronize(); t0 = time.time()
        for n, l in linears(m):
            q, s, z = rtn_qparams(l.weight.data, bits, G)
            # weight = our dequantized RTN (on the grid); the compressor's round(w/s + zp) then gives back our codes
            l.weight.data.copy_(((q - z) * s).reshape(l.weight.shape).to(l.weight.dtype))
            l.weight_scale.data.copy_(s.squeeze(-1))
            l.weight_zero_point.data.copy_(z.squeeze(-1) - off)
            assert torch.equal(l.weight_scale.float(), s.squeeze(-1)) and torch.equal(
                l.weight_zero_point.float(), z.squeeze(-1) - off)
        torch.cuda.synchronize(); dt = time.time() - t0
        m.save_pretrained(out, save_compressed=True); tok.save_pretrained(out)
        with open(f"{out}/quant_time_s.txt", "w") as f:
            f.write(f"{dt:.1f}\n")
        json.dump(dict(method="own RTN (code/common.py rtn_qparams)", bits=bits, group=G, source=src,
                       note="codes, FP16 scales and zero points are ours; the 'observer' field in config.json is only "
                            "llm-compressor's placeholder (its min/max values were overwritten)"),
                  open(f"{out}/rtn_source.json", "w"), indent=1)
        print("saved", out, f"rtn {dt:.2f}s", f"{st_mib(out):.1f} MiB", flush=True)
        del m; free()


# ---------------------------------------------------------------- check
def old_rtn_q(W, bits):
    """Earlier fake-quant RTN (scale kept FP32) -> codes, dequantized FP16 weight."""
    qmax = 2 ** bits - 1
    Wg = W.float().reshape(W.shape[0], -1, G)
    wmin, wmax = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    s = ((wmax - wmin) / qmax).clamp(min=1e-8)
    z = torch.round(-wmin / s).clamp(0, qmax)
    q = torch.clamp(torch.round(Wg / s) + z, 0, qmax)
    return q, ((q - z) * s).reshape(W.shape).to(W.dtype)


@torch.no_grad()
def stage_check():
    from safetensors import safe_open
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
    rows = []
    for name, exp, src, bits in JOBS:
        off = 2 ** (bits - 1)
        fp, mine = load_model(src), load_model(f"{MODELS}/{name}")
        sf, sm = fp.state_dict(), mine.state_dict()
        lin = {n + ".weight" for n, _ in linears(fp)}
        other_eq = all(torch.equal(sm[k], v) for k, v in sf.items() if k not in lin)  # embedding/lm_head/norms
        Mm = dict(linears(mine))
        fm = safe_open(f"{MODELS}/{name}/model.safetensors", "pt", device="cuda")

        def packed(f, n, shape):
            c = unpack_from_int32(f.get_tensor(n + ".weight_packed"), bits, shape).float()
            zp = unpack_from_int32(f.get_tensor(n + ".weight_zero_point"), bits, (shape[0], shape[1] // G),
                                   packed_dim=0).float()
            return c.reshape(shape[0], -1, G), zp.unsqueeze(-1), f.get_tensor(n + ".weight_scale").float().unsqueeze(-1)

        for n, l in linears(fp):
            W = l.weight.data
            q, s, z = rtn_qparams(W, bits, G)
            new = ((q - z) * s).reshape(W.shape).to(W.dtype)  # = common.rtn_quantize_ output
            q_old, old = old_rtn_q(W, bits)
            cm, zm, sm_ = packed(fm, n, W.shape)
            Wg = W.float().reshape(W.shape[0], -1, G)
            rows.append(dict(
                model=name, layer=n.replace("model.layers.", ""), bits=bits,
                max_abs_ckpt_vs_rtn=(Mm[n].weight.float() - new.float()).abs().max().item(),
                n_code_diff_ckpt=int((cm != q - off).sum()), n_zp_diff_ckpt=int((zm != z - off).sum()),
                n_scale_diff_ckpt=int((sm_ != s).sum()),
                frac_groups_without_0=((Wg.amin(-1) > 0) | (Wg.amax(-1) < 0)).float().mean().item(),
                max_abs_old_vs_rtn=(old.float() - new.float()).abs().max().item(),
                frac_code_diff_old=(q_old - q).ne(0).float().mean().item(),
                other_tensors_equal=other_eq))
        r = [x for x in rows if x["model"] == name]
        print(f"CHECK {name}: ckpt vs our RTN max|diff| {max(x['max_abs_ckpt_vs_rtn'] for x in r):.3g}, packed code/zp/"
              f"scale mismatches {sum(x['n_code_diff_ckpt'] + x['n_zp_diff_ckpt'] + x['n_scale_diff_ckpt'] for x in r)}, "
              f"other tensors equal {other_eq}, groups w/o 0 in range "
              f"{sum(x['frac_groups_without_0'] for x in r) / len(r):.4%} | old FP32-scale RTN: max|diff| "
              f"{max(x['max_abs_old_vs_rtn'] for x in r):.3g}, codes differ "
              f"{sum(x['frac_code_diff_old'] for x in r) / len(r):.4%}", flush=True)
        del fp, mine, sf, sm, Mm, fm; free()
    with open(CHECK, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("saved", CHECK, flush=True)


# ---------------------------------------------------------------- eval
def fid_is_new(name, ref):
    return os.path.exists(FID) and any(r["name"] == name and r["ref"] == ref and NOTE in r["notes"]
                                       for r in csv.DictReader(open(FID)))


def fid_replace(row):
    """Replace the (name, ref) row of fidelity.csv in place (other rows untouched), append if missing."""
    rows = list(csv.DictReader(open(FID)))
    cols = list(rows[0].keys())
    new = {k: row.get(k, "") for k in cols}
    hit = [i for i, r in enumerate(rows) if r["name"] == row["name"] and r["ref"] == row["ref"]]
    if hit:
        rows[hit[0]] = new
        rows = [r for i, r in enumerate(rows) if i not in hit[1:]]
    else:
        rows.append(new)
    with open(FID, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print("FID", json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)


def stage_eval():
    fin = importlib.import_module("09_final")  # same scan / fit_T / summarize as the other fidelity rows
    texts = load_texts("valid_eval")
    for name, exp, src, bits in JOBS:  # PPL exactly like the main-run rows (eval_and_log)
        path = f"{MODELS}/{name}"
        if exp == "E1" and not done(name, EVAL):
            eval_and_log(path, dict(name=name, exp=exp, method="rtn", bits=bits, group=G, act_order=0,
                                    time_s=float(open(f"{path}/quant_time_s.txt").read()),
                                    notes=NOTE + "; reloaded from saved folder"),
                         results=EVAL, size_mb=st_mib(path))
    ft_jobs = [j for j in JOBS if j[1] == "E1" and not fid_is_new(j[0], "ft_fp16")]
    if ft_jobs:  # KL / top-1 to FT-FP16 on valid_eval (09_final.stage_fid)
        tok = load_tok(FT)
        m = load_model(FT)
        r = fin.scan(m, tok, texts, False, keep_h=True)
        print("ref ft_fp16", fin.summarize(r)["ppl"], flush=True)
        ref = (r["H"], m.lm_head.weight.detach().clone())
        del m, r; free()
        for name, exp, src, bits in ft_jobs:
            m = load_model(f"{MODELS}/{name}")
            r = fin.scan(m, tok, texts, False, ref=ref)
            fin.per_story_save("ft_fp16", name, r)
            fid_replace(dict(name=name, exp=exp, ref="ft_fp16", eval_set="valid_eval", **fin.summarize(r), notes=NOTE))
            del m, r; free()
        del ref; free()
    for name, exp, src, bits in JOBS:  # E5 (09_final.stage_e5): Instruct-FP16 reference, T fitted on held-out
        if exp != "E5" or fid_is_new(name, "instruct_fp16"):
            continue
        tok = load_tok(INSTRUCT)
        held = load_texts("calib_ts")[256:512]
        m = load_model(INSTRUCT)
        r = fin.scan(m, tok, texts, True, keep_h=True)
        ref = (r["H"], m.lm_head.weight.detach().clone())
        del m, r; free()
        m = load_model(f"{MODELS}/{name}")
        T, h1, hT, edge = fin.fit_T(m, tok, held, True)
        r = fin.scan(m, tok, texts, True, ref=ref, temps=(1.0, T))
        fin.per_story_save("instruct_fp16", name, r)
        fid_replace(dict(name=name, exp="E5", ref="instruct_fp16", eval_set="valid_eval(chat)", **fin.summarize(r),
                         T_fit=round(T, 3), ppl_Tfit=math.exp(r["nll"][:, 1].sum() / r["ntok"].sum()),
                         heldout_nll_T1=h1, heldout_nll_Tfit=hT,
                         notes="T fitted on calib_ts[256:512] chat (held out); " + NOTE + ("; T at grid edge" if edge else "")))
        del m, r, ref; free()


# ---------------------------------------------------------------- collect
def stage_collect():
    import pandas as pd
    last = lambda df: df.drop_duplicates("name", keep="last").set_index("name")
    ev, fid, spd = last(pd.read_csv(EVAL)), pd.read_csv(FID), last(pd.read_csv(SPD))
    vl = pd.read_csv(VLL); vl = last(vl[vl.status == "ok"])
    old = lambda f: pd.read_csv(pre(f)) if os.path.exists(pre(f)) else pd.DataFrame(columns=["name", "ref"])
    old_fin, old_fid, old_spd = old("results_final.csv").set_index("name"), old("fidelity.csv"), last(old("speed_hf.csv"))
    chk = pd.read_csv(CHECK)
    rows = []
    for name, exp, src, bits in JOBS:
        ref = "instruct_fp16" if exp == "E5" else "ft_fp16"
        f = fid[(fid.name == name) & (fid.ref == ref)].iloc[-1]
        of = old_fid[(old_fid.name == name) & (old_fid.ref == ref)]
        o = lambda k: of.iloc[-1][k] if len(of) else float("nan")
        c = chk[chk.model == name]
        g = lambda df, k: df.loc[name, k] if name in df.index else float("nan")
        rows.append(dict(
            name=name, exp=exp, bits=bits, group=G, ref=ref,
            ppl=g(ev, "ppl") if exp == "E1" else f["ppl"],  # E1: common.perplexity like the main table; E5: chat, T=1
            size_mb=round(st_mib(f"{MODELS}/{name}"), 1),
            gpu_mem_mb=g(spd, "weights_mb"), weights_ct_mb=g(spd, "weights_ct_mb"), gen_peak_mb=g(spd, "gen_peak_mb"),
            ppl_eval_peak_mb=g(ev, "gpu_mem_mb"),
            kl_to_fp16=round(f["kl"], 5), top1_to_fp16=round(f["top1"], 4),
            T_fit=f["T_fit"], ppl_Tfit=f["ppl_Tfit"],
            tok_s=g(spd, "tok_s"), tok_s_std=g(spd, "tok_s_std"), other_gpu_apps_hf=g(spd, "other_gpu_apps"),
            vllm_tok_s=g(vl, "tok_s"), vllm_tok_s_std=g(vl, "tok_s_std"),
            vllm_weights_mib=round(g(vl, "weights_gib") * 1024, 1), other_gpu_apps_vllm=g(vl, "other_gpu_apps"),
            time_s=float(open(f"{MODELS}/{name}/quant_time_s.txt").read()),
            max_abs_ckpt_vs_own_rtn=c.max_abs_ckpt_vs_rtn.max(),
            packed_mismatches=int((c.n_code_diff_ckpt + c.n_zp_diff_ckpt + c.n_scale_diff_ckpt).sum()),
            old_ppl=g(old_fin, "ppl") if exp == "E1" else o("ppl"),
            old_size_mb=g(old_fin, "size_mb") if exp == "E1" else 983.3,  # E5 old: computed like rtn_w4g128
            old_kl=round(o("kl"), 5), old_top1=round(o("top1"), 4), old_T_fit=o("T_fit"),
            old_tok_s=g(old_fin, "tok_s"), old_gpu_mem_mb=g(old_spd, "weights_mb"),
            notes=NOTE + f"; models/{name}"))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows)[["name", "ppl", "old_ppl", "size_mb", "kl_to_fp16", "top1_to_fp16", "tok_s",
                              "vllm_tok_s", "max_abs_ckpt_vs_own_rtn", "packed_mismatches"]].to_string(), flush=True)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+", choices=["pack", "check", "eval", "collect"])
    a = p.parse_args()
    os.makedirs(FIN_R, exist_ok=True)  # pack/check run before 09_final.py creates it
    for st in a.stages:
        print("STAGE START", st, time.strftime("%H:%M:%S"), flush=True)
        globals()[f"stage_{st}"]()
        print("STAGE DONE", st, time.strftime("%H:%M:%S"), flush=True)
