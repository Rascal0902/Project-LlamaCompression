"""Experiments on top of the main runs; outputs under results/final/ and models/final/.
Stages:
  prep  (CPU) : held-out C4 docs (not in calib_c4) and the GPTQ w4 model saved as a plain FP16 checkpoint
                (loader-overhead check in 11_speed.py)
  awq         : AWQ rows of E1-E3 and E5 with the auto_clip port -> results_clip.csv (follow-up models are reused)
  e5          : Instruct: temperature T fitted on held-out chat stories (calib_ts[256:512]), valid PPL at T=1 and
                at the fitted T, KL(P_fp16||P_q) and top-1 agreement with Instruct-FP16 -> fidelity.csv
  fid         : FT family on valid_eval: PPL, KL to FT-FP16, top-1 agreement -> fidelity.csv
  hyp         : GPTQ vs AWQ on 500 held-out C4 docs -> hyp_c4_eval.csv
03_rtn.py and 10_awq_gptq.py import scan / fit_T / summarize / per_story_save / st_mib from this file.
usage: python 09_final.py <stage> [<stage> ...]"""
import argparse, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
import pandas as pd

FIN_M, FIN_R = f"{MODELS}/final", f"{RESULTS}/final"
FUP = f"{MODELS}/followup"
RES_CLIP = f"{FIN_R}/results_clip.csv"
FID = f"{FIN_R}/fidelity.csv"
NOTE = "speed not measured (shared GPU); "
CPU_KW = dict(model_device="cpu")  # model on CPU, layers onloaded one at a time (memory only, same arithmetic)
T_GRID = [round(1.0 + 0.01 * k, 2) for k in range(101)]  # 1.00 .. 2.00
DEQ = f"{FIN_M}/gptq_w4g128_ts-256_dequant_fp16"


def clip_path(name):
    """AWQ+clip folder: models/followup if 08_followup.py made it, else models/final."""
    return f"{FUP}/{name}" if os.path.exists(f"{FUP}/{name}") else f"{FIN_M}/{name}"


# ---------------------------------------------------------------- prep (CPU)
def stage_prep():
    import gzip
    if not os.path.exists(f"{DATA}/eval_c4_heldout.jsonl"):
        with gzip.open(f"{DATA}/raw/en/c4-validation.00000-of-00008.json.gz", "rt", encoding="utf-8") as f:
            c4 = [json.loads(l)["text"] for l in f]
        used = set(random.Random(0).sample(range(len(c4)), 512))  # = calib_c4 (01_prepare_data.py)
        rest = [i for i in range(len(c4)) if i not in used]
        with open(f"{DATA}/eval_c4_heldout.jsonl", "w", encoding="utf-8") as f:
            for i in random.Random(1).sample(rest, 500):
                f.write(json.dumps({"text": c4[i]}, ensure_ascii=False) + "\n")
        calib = set(load_texts("calib_c4"))
        assert not calib & set(load_texts("eval_c4_heldout")), "overlap with calib_c4"
        print("eval_c4_heldout: 500 docs, disjoint from calib_c4", flush=True)
    if not os.path.exists(f"{DEQ}/model.safetensors"):
        from transformers import AutoModelForCausalLM
        src = f"{MODELS}/gptq_w4g128_ts-256"
        m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float16, device_map="cpu")
        with torch.no_grad():
            m(input_ids=torch.tensor([[m.config.bos_token_id]]))  # fires the compressed-tensors decompress hook
        plain = AutoModelForCausalLM.from_pretrained(FT, dtype=torch.float16, device_map="cpu")
        sd = m.state_dict()
        plain.load_state_dict({k: sd[k] for k in plain.state_dict()}, strict=True)
        plain.save_pretrained(DEQ)
        load_tok(src).save_pretrained(DEQ)
        print("saved", DEQ, flush=True)


# ---------------------------------------------------------------- AWQ + clip
def awq_clip(bits, group, calib, n, exp, cpu=False, **kw):
    name = quant_name("awq", bits, group, calib, n) + "_clip"
    if os.path.exists(f"{FUP}/{name}/quant_time_s.txt"):
        print("reuse follow-up model", name, flush=True); return
    awq = dict(clip=True)
    # try on the GPU first, then with model and AWQ cache on the CPU (cpu=True: CPU only)
    for attempt in ((True,) if cpu else (False, True)):
        try:
            run_quant("awq", bits, group, calib, n, False, exp, out_root=FIN_M, results=RES_CLIP, name=name,
                      awq=dict(awq, offload_device="cpu") if attempt else awq, speed=False,
                      notes=NOTE + "AWQ + auto_clip (AutoAWQ port); " + ("model+cache on CPU (memory only); " if attempt else ""),
                      **(CPU_KW if attempt else {}), **kw)
            return
        except Exception:
            traceback.print_exc()
            print("FAILED", name, "cpu" if attempt else "cuda", flush=True)


def stage_awq():
    awq_clip(8, 128, "ts", 256, "E1")
    awq_clip(4, 32, "ts", 256, "E2")
    awq_clip(4, 64, "ts", 256, "E2")
    awq_clip(4, 128, "ts", 16, "E3")
    awq_clip(4, 128, "c4", 16, "E3")
    awq_clip(4, 128, "ts", 512, "E3", cpu=True)
    awq_clip(4, 128, "c4", 512, "E3", cpu=True)
    tok = load_tok(INSTRUCT)
    stories = calib_texts("ts", 256)
    for tag, texts, label, cc in (("chat", [chat_text(tok, t) for t in stories], "ts_chat", True),
                                  ("plain", stories, "ts_plain", False)):
        name = f"instruct_awq_w4g128_{tag}256_clip"
        for attempt in (False, True):
            try:
                run_quant("awq", 4, 128, "ts", 256, False, "E5", INSTRUCT, FIN_M, RES_CLIP, name=name, texts=texts,
                          chat=True, calib_label=label, chat_calib=cc, speed=False,
                          awq=dict(clip=True, offload_device="cpu") if attempt else dict(clip=True),
                          notes=NOTE + "AWQ + auto_clip; " + ("model+cache on CPU; " if attempt else ""),
                          **(CPU_KW if attempt else {}))
                break
            except Exception:
                traceback.print_exc()
                print("FAILED", name, flush=True)


# ---------------------------------------------------------------- one scoring pass (same order/batching as perplexity)
def seqs_of(tok, texts, chat):
    return [chat_ids(tok, t) if chat else (tok(t, truncation=True, max_length=MAX_LEN)["input_ids"], 1) for t in texts]


@torch.no_grad()
def scan(model, tok, texts, chat, ref=None, keep_h=False, temps=(1.0,), bs=16, chunk=128):
    """Per story: NLL sum for every T in temps, token count, entropy sum (T=1); with ref=(H, W_ref):
    KL(P_ref || P_model) sum and top-1 agreement count (both at T=1). keep_h: return the final hidden states of the
    scored positions (CPU fp16) so this model can serve as the reference (logits_ref = h @ W_ref^T)."""
    seqs = seqs_of(tok, texts, chat)
    N = len(seqs)
    order = sorted(range(N), key=lambda i: -len(seqs[i][0]))
    nll = np.zeros((N, len(temps))); ntok = np.zeros(N, dtype=int)
    kl, top1, ent = np.zeros(N), np.zeros(N), np.zeros(N)
    H = [None] * N if keep_h else None
    for b in range(0, N, bs):
        idx = order[b:b + bs]
        L = max(len(seqs[i][0]) for i in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for j, i in enumerate(idx):
            ids[j, :len(seqs[i][0])] = torch.tensor(seqs[i][0]); att[j, :len(seqs[i][0])] = 1
        h = model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False).last_hidden_state
        for j, i in enumerate(idx):
            s, start = seqs[i]
            hs = h[j, start - 1:len(s) - 1]
            tgt = torch.tensor(s[start:], device="cuda")
            if keep_h:
                H[i] = hs.cpu()
            acc = torch.zeros(len(temps) + 3, device="cuda")
            for c in range(0, len(tgt), chunk):
                z = model.lm_head(hs[c:c + chunk]).float()
                t = tgt[c:c + chunk]
                if len(temps) == 1:
                    acc[0] += torch.nn.functional.cross_entropy(z / temps[0], t, reduction="sum")
                else:
                    for k, T in enumerate(temps):
                        acc[k] += torch.nn.functional.cross_entropy(z / T, t, reduction="sum")
                lp = z.log_softmax(-1)
                acc[-3] += -(lp.exp() * lp).sum()
                if ref is not None:
                    zr = (ref[0][i][c:c + chunk].cuda() @ ref[1].T).float()
                    lpr = zr.log_softmax(-1)
                    acc[-2] += (lpr.exp() * (lpr - lp)).sum()
                    acc[-1] += (zr.argmax(-1) == z.argmax(-1)).sum()
            a = acc.cpu().numpy()
            nll[i], ent[i], kl[i], top1[i], ntok[i] = a[:len(temps)], a[-3], a[-2], a[-1], len(tgt)
    return dict(nll=nll, ntok=ntok, kl=kl, top1=top1, ent=ent, H=H)


def fid_done(name, ref):
    return os.path.exists(FID) and ((pd.read_csv(FID)[["name", "ref"]] == [name, ref]).all(1)).any()


FID_COLS = ["name", "exp", "ref", "eval_set", "ppl", "kl", "top1", "entropy", "ntok", "T_fit", "ppl_Tfit",
            "heldout_nll_T1", "heldout_nll_Tfit", "notes"]


def fid_log(row):
    new = not os.path.exists(FID)
    with open(FID, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FID_COLS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FID_COLS})
    print("FID", json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)


def per_story_save(ref, name, r):
    """Per-story NLL column of `name` -> results/final/per_story_nll_<ref>.csv."""
    p = f"{FIN_R}/per_story_nll_{ref}.csv"
    df = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame({"ntok": r["ntok"]})
    assert (df["ntok"].values == r["ntok"]).all()
    df[name] = r["nll"][:, 0]
    df.to_csv(p, index=False)


def summarize(r, k=0):
    n = r["ntok"].sum()
    return dict(ppl=math.exp(r["nll"][:, k].sum() / n), kl=r["kl"].sum() / n, top1=r["top1"].sum() / n,
                entropy=r["ent"].sum() / n, ntok=int(n))


def fit_T(model, tok, texts, chat):
    """Held-out mean NLL on the T grid -> argmin, refined by a parabola through the 3 points around it."""
    r = scan(model, tok, texts, chat, temps=T_GRID)
    m = r["nll"].sum(0) / r["ntok"].sum()
    k = int(np.argmin(m))
    T = T_GRID[k]
    if 0 < k < len(T_GRID) - 1:
        d = m[k - 1] - 2 * m[k] + m[k + 1]
        if d > 0:
            T += 0.01 * 0.5 * (m[k - 1] - m[k + 1]) / d
    return float(T), float(m[0]), float(m[k]), k in (0, len(T_GRID) - 1)


def st_mib(path):
    return sum(os.path.getsize(f"{path}/{f}") for f in os.listdir(path) if f.endswith(".safetensors")) / 2**20


def fid_models():
    """(name, exp, loader) for the FT family; loader returns (model, notes). RTN rows come from 03_rtn.py."""
    def hf(path):
        return lambda: (load_model(path), "")

    L = []
    for b in (8, 4, 3):
        L.append((f"gptq_w{b}g128_ts-256", "E1", hf(f"{MODELS}/gptq_w{b}g128_ts-256")))
        L.append((f"awq_w{b}g128_ts-256_clip", "E1", hf(clip_path(f"awq_w{b}g128_ts-256_clip"))))
    for b in (4, 3):
        L.append((f"gptq_w{b}g128_ts-256_ao", "E4", hf(f"{MODELS}/gptq_w{b}g128_ts-256_ao")))
    for c in ("c4-16", "c4-512", "ts-16", "ts-512"):
        L.append((f"gptq_w4g128_{c}", "E3", hf(f"{MODELS}/gptq_w4g128_{c}")))
        L.append((f"awq_w4g128_{c}_clip", "E3", hf(clip_path(f"awq_w4g128_{c}_clip"))))
    for g in ("32", "64", "none"):
        L.append((f"gptq_w4g{g}_ts-256", "E2", hf(f"{MODELS}/gptq_w4g{g}_ts-256")))
        L.append((f"awq_w4g{g}_ts-256_clip", "E2", hf(clip_path(f"awq_w4g{g}_ts-256_clip"))))
    L += [("pruned_lora", "E6", hf(f"{MODELS}/pruned_lora")),
          ("pruned_lora_gptq_w4g128_ts-256", "E6", hf(f"{MODELS}/pruned_lora_gptq_w4g128_ts-256")),
          ("gptq_w4g128_ts-256_dequant_fp16", "chk", hf(DEQ))]
    return L


def stage_fid():
    texts = load_texts("valid_eval")
    tok = load_tok(FT)
    m = load_model(FT)
    r = scan(m, tok, texts, False, keep_h=True)
    ref = (r["H"], m.lm_head.weight.detach().clone())
    if not fid_done("ft_fp16", "ft_fp16"):
        per_story_save("ft_fp16", "ft_fp16", r)
        fid_log(dict(name="ft_fp16", exp="E0", ref="ft_fp16", eval_set="valid_eval", **dict(summarize(r), top1=1.0)))
    del m, r; free()
    for name, exp, loader in fid_models():
        if fid_done(name, "ft_fp16"):
            continue
        try:
            m, notes = loader()
            r = scan(m, tok, texts, False, ref=ref)
            per_story_save("ft_fp16", name, r)
            fid_log(dict(name=name, exp=exp, ref="ft_fp16", eval_set="valid_eval", **summarize(r), notes=notes))
            del m, r; free()
        except Exception:
            traceback.print_exc(); print("FAILED fid", name, flush=True); free()


def stage_e5():
    tok = load_tok(INSTRUCT)
    texts, held = load_texts("valid_eval"), load_texts("calib_ts")[256:512]  # E5 calibrated on calib_ts[:256]
    models = [("instruct_fp16", None),
              ("instruct_awq_w4g128_chat256", f"{MODELS}/instruct_awq_w4g128_chat256"),
              ("instruct_awq_w4g128_plain256", f"{MODELS}/instruct_awq_w4g128_plain256"),
              ("instruct_awq_w4g128_chat256_clip", f"{FIN_M}/instruct_awq_w4g128_chat256_clip"),
              ("instruct_awq_w4g128_plain256_clip", f"{FIN_M}/instruct_awq_w4g128_plain256_clip"),
              ("instruct_awq_w4g128_c4-256", f"{FUP}/instruct_awq_w4g128_c4-256")]
    ref = None
    for name, path in models:
        if fid_done(name, "instruct_fp16") and name != "instruct_fp16":
            continue
        try:
            if name != "instruct_fp16" and ref is None:
                raise RuntimeError("no FP16 reference")
            m = load_model(INSTRUCT if path is None else path)
            if name == "instruct_fp16":
                r = scan(m, tok, texts, True, keep_h=True)
                ref = (r["H"], m.lm_head.weight.detach().clone())
                if fid_done(name, "instruct_fp16"):
                    del m, r; free(); continue
            T, h1, hT, edge = fit_T(m, tok, held, True)
            r = scan(m, tok, texts, True, ref=None if name == "instruct_fp16" else ref, temps=(1.0, T))
            per_story_save("instruct_fp16", name, r)
            s = summarize(r)
            if name == "instruct_fp16":
                s["top1"] = 1.0
            fid_log(dict(name=name, exp="E5", ref="instruct_fp16", eval_set="valid_eval(chat)", **s,
                         T_fit=round(T, 3), ppl_Tfit=math.exp(r["nll"][:, 1].sum() / r["ntok"].sum()),
                         heldout_nll_T1=h1, heldout_nll_Tfit=hT,
                         notes="T fitted on calib_ts[256:512] chat (held out)" + ("; T at grid edge" if edge else "")))
            del m, r; free()
        except Exception:
            traceback.print_exc(); print("FAILED e5", name, flush=True); free()


# ---------------------------------------------------------------- GPTQ vs AWQ on held-out C4
def stage_hyp():
    out = f"{FIN_R}/hyp_c4_eval.csv"
    done_names = set(pd.read_csv(out)["name"]) if os.path.exists(out) else set()
    texts = load_texts("eval_c4_heldout")
    tok = load_tok(FT)
    L = [("ft_fp16", FT), ("gptq_w4g128_ts-256", f"{MODELS}/gptq_w4g128_ts-256"),
         ("awq_w4g128_ts-256_clip", clip_path("awq_w4g128_ts-256_clip")),
         ("gptq_w3g128_ts-256", f"{MODELS}/gptq_w3g128_ts-256"),
         ("awq_w3g128_ts-256_clip", clip_path("awq_w3g128_ts-256_clip")),
         ("gptq_w3g128_c4-256", f"{FUP}/gptq_w3g128_c4-256"),
         ("awq_w3g128_c4-256_clip", f"{FUP}/awq_w3g128_c4-256_clip")]
    for name, path in L:
        if name in done_names:
            continue
        try:
            m = load_model(path)
            p = perplexity(m, tok, texts)
            pd.DataFrame([dict(name=name, eval_set="eval_c4_heldout(500)", ppl=p)]).to_csv(
                out, mode="a", header=not os.path.exists(out), index=False)
            print("C4EVAL", name, round(p, 4), flush=True)
            del m; free()
        except Exception:
            traceback.print_exc(); print("FAILED c4 eval", name, flush=True); free()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+", choices=["prep", "awq", "e5", "fid", "hyp"])
    a = p.parse_args()
    os.makedirs(FIN_M, exist_ok=True); os.makedirs(FIN_R, exist_ok=True)
    for st in a.stages:
        print("STAGE START", st, time.strftime("%H:%M:%S"), flush=True)
        try:
            globals()[f"stage_{st}"]()
        except Exception:
            traceback.print_exc(); print("STAGE FAILED", st, flush=True)
        print("STAGE DONE", st, time.strftime("%H:%M:%S"), flush=True)
