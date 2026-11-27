"""Follow-up runs on GPTQ vs AWQ and on E5. Rows -> results/results_followup.csv, models -> models/followup/.
  w3 / w4  : AWQ + our port of the AutoAWQ auto_clip search (llm-compressor 0.14's AWQ has none)
  w3c4     : the 3-bit GPTQ / AWQ+clip pair calibrated on C4 instead of TinyStories
  instruct : Instruct RTN 4-bit (no calibration data), AWQ with C4 calibration, PPL of softmax(logits/T)
             and mean NLL vs mean entropy
No speed measured here.
usage: python 08_followup.py --stage w3|w4|w3c4|instruct"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

OUT = f"{MODELS}/followup"
RES = f"{RESULTS}/results_followup.csv"
NOTE = "speed not measured (shared GPU); "
TEMPS = (1.0, 1.05, 1.1, 1.2)
# C4 samples are ~2.5x longer than stories; these settings only move memory
CPU_NOTE = "model on CPU + AWQ cache on CPU, layers onloaded to GPU one at a time (memory only)"


def ft_quant(method, bits, group, tag, desc, awq=None, calib="ts", model_device="cuda"):
    name = quant_name(method, bits, group, calib, 256) + tag
    try:
        run_quant(method, bits, group, calib, 256, False, "F1", out_root=OUT, results=RES, name=name,
                  awq=awq, notes=NOTE + desc + "; ", speed=False, model_device=model_device)
    except Exception:
        traceback.print_exc()
        print("FAILED", name, flush=True)


@torch.no_grad()
def temp_stats(model, tok, texts, chat, temps=TEMPS, bs=16):
    """Same scored tokens and batching as common.perplexity, one forward: PPL of softmax(logits/T) for every T,
    plus mean NLL and mean predictive entropy at T=1 (NLL > entropy = the model is more sure than it is right)."""
    seqs = [chat_ids(tok, t) if chat else (tok(t, truncation=True, max_length=MAX_LEN)["input_ids"], 1)
            for t in texts]
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][0]))
    nll = {T: 0.0 for T in temps}
    ent, n = 0.0, 0
    for b in range(0, len(order), bs):
        batch = [seqs[i] for i in order[b:b + bs]]
        L = max(len(s) for s, _ in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for j, (s, _) in enumerate(batch):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
        h = model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False).last_hidden_state
        for j, (s, start) in enumerate(batch):
            logits = model.lm_head(h[j, start - 1:len(s) - 1]).float()  # predicts tokens start..len-1
            tgt = torch.tensor(s[start:], device=logits.device)
            for T in temps:
                nll[T] += torch.nn.functional.cross_entropy(logits / T, tgt, reduction="sum").item()
            lp = logits.log_softmax(-1)
            ent += -(lp.exp() * lp).sum().item()
            n += len(tgt)
    return {T: math.exp(nll[T] / n) for T in temps}, nll[1.0] / n, ent / n


def log_temps(model, tok, name, method, bits, group, chat, exp="F2"):
    if done(f"{name}_T1.00", RES):
        return
    texts = load_texts("valid_eval")
    ppl, mnll, ment = temp_stats(model, tok, texts, chat)
    for T, p in ppl.items():
        log_row(dict(name=f"{name}_T{T:.2f}", exp=exp, method=method, bits=bits, group=group, ppl=p,
                     notes=NOTE + f"PPL of softmax(logits/T), T={T}"
                     + (f"; at T=1: mean NLL={mnll:.4f}, mean entropy={ment:.4f}" if T == 1.0 else "")), RES)


def stage_instruct():
    tok = load_tok(INSTRUCT)
    # (ii) FP16 temperature + overconfidence
    if not done("instruct_rtn_w4g128_T1.00", RES):
        m = load_model(INSTRUCT)
        log_temps(m, tok, "instruct_fp16", "fp16", 16, "", True)
        # (i) RTN 4-bit g128: no calibration data at all
        n_w, n_g = rtn_quantize_(m, 4, 128)
        eval_and_log(INSTRUCT, dict(name="instruct_rtn_w4g128", exp="F2", method="rtn", bits=4, group=128,
                                    act_order=0, notes=NOTE + "Instruct, no calibration data; chat eval; size computed"),
                     results=RES, chat=True, model=m, tok=tok, size_mb=computed_size_mb(m, 4, n_w, n_g), speed=False)
        log_temps(m, tok, "instruct_rtn_w4g128", "rtn", 4, 128, True)
        del m; free()
    # (i) AWQ with C4 (general web text) calibration instead of TinyStories
    run_quant("awq", 4, 128, "c4", 256, False, "F2", INSTRUCT, OUT, RES, name="instruct_awq_w4g128_c4-256",
              chat=True, calib_label="c4", speed=False, awq=dict(offload_device="cpu"), model_device="cpu",
              notes=NOTE + "Instruct, C4 plain-text calibration; " + CPU_NOTE + "; ")
    for path, name in [(f"{OUT}/instruct_awq_w4g128_c4-256", "instruct_awq_w4g128_c4-256"),
                       (f"{MODELS}/instruct_awq_w4g128_chat256", "instruct_awq_w4g128_chat256"),
                       (f"{MODELS}/instruct_awq_w4g128_plain256", "instruct_awq_w4g128_plain256")]:
        m = load_model(path)
        log_temps(m, tok, name, "awq", 4, 128, True)
        del m; free()
    # control: the fine-tuned FP16 model on its own plain-text eval
    m = load_model(FT)
    log_temps(m, load_tok(FT), "ft_fp16", "lora_ft", 16, "", False)
    del m; free()


def stage_bits(bits):
    ft_quant("awq", bits, 128, "_clip", "AWQ + auto_clip (AutoAWQ port), duo_scaling=True",
             awq=dict(clip=True))
    if bits == 4:
        ft_quant("awq", bits, None, "_clip", "AWQ + auto_clip, per-channel (no group)", awq=dict(clip=True))


def stage_w3c4():
    # same pair with out-of-domain C4 calibration
    ft_quant("gptq", 3, 128, "", "GPTQ, C4 calibration (out of domain)", calib="c4")
    ft_quant("awq", 3, 128, "_clip", "AWQ + auto_clip, C4 calibration (out of domain); " + CPU_NOTE,
             awq=dict(clip=True, offload_device="cpu"), calib="c4", model_device="cpu")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["w3", "w4", "w3c4", "instruct"])
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"w3": lambda: stage_bits(3), "w4": lambda: stage_bits(4), "w3c4": stage_w3c4, "instruct": stage_instruct}[a.stage]()
    print("STAGE DONE", a.stage, flush=True)
