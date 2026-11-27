"""Shared helpers: paths, data, metrics (PPL, size, memory, tokens/s), results.csv logging, our RTN,
GPTQ/AWQ via llm-compressor (+ AWQ auto_clip port), LoRA fine-tuning. Every model is measured with the same
functions (same tokenizer, eval stories, max_len).
usage: from common import *      (internal: python common.py quantize <job.json>, started by run_quant)"""
import csv, gc, json, math, os, subprocess, sys, time, traceback
import torch

# optional GPU memory cap (fraction); the quantization child process inherits it
if os.environ.get("XAI634_GPU_FRAC") and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["XAI634_GPU_FRAC"]))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, MODELS, RESULTS, LOGS = (f"{ROOT}/{d}" for d in ("data", "models", "results", "logs"))
BASE = f"{MODELS}/base_hf"          # NousResearch/Llama-3.2-1B (sha256-identical to meta-llama)
INSTRUCT = f"{MODELS}/instruct_hf"  # alpindale/Llama-3.2-1B-Instruct (sha256-identical)
FT = f"{MODELS}/ft_fp16"
RESULTS_CSV = f"{RESULTS}/results.csv"
FIELDS = ["name", "exp", "method", "bits", "group", "calib_src", "n_calib", "act_order",
          "ppl", "size_mb", "gpu_mem_mb", "tok_s", "time_s", "notes"]
MAX_LEN = 512
SEED = 0
CHAT_USER = "Write a short story."
CHAT_DATE = "26 Jul 2024"  # fixed date for the Llama-3 chat template (otherwise it inserts today's date)


# ---------------------------------------------------------------- data
def load_texts(name, n=None):
    with open(f"{DATA}/{name}.jsonl", encoding="utf-8") as f:
        texts = [json.loads(l)["text"] for l in f]
    return texts[:n] if n else texts


def calib_texts(src, n):
    """src: 'ts' (TinyStories train) or 'c4'. Always the first n of the fixed seed-0 sample."""
    return load_texts({"ts": "calib_ts", "c4": "calib_c4"}[src], n)


def chat_messages(story):
    return [{"role": "user", "content": CHAT_USER}, {"role": "assistant", "content": story}]


def chat_ids(tok, story, max_len=MAX_LEN):
    """Chat-formatted ids + index where the assistant (story) tokens start."""
    full = tok.apply_chat_template(chat_messages(story), tokenize=True, date_string=CHAT_DATE)
    prompt = tok.apply_chat_template(chat_messages(story)[:1], tokenize=True, add_generation_prompt=True,
                                     date_string=CHAT_DATE)
    full, prompt = _ids(full), _ids(prompt)
    assert full[:len(prompt)] == prompt
    return full[:max_len], len(prompt)


def chat_text(tok, story):
    return tok.apply_chat_template(chat_messages(story), tokenize=False, date_string=CHAT_DATE)


def _ids(x):
    if isinstance(x, dict) or hasattr(x, "keys"):
        x = x["input_ids"]
    return list(x)


# ---------------------------------------------------------------- model io
def load_tok(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path, dtype=torch.float16):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map="cuda")
    m.eval()
    if hasattr(m, "ct_decompress_hook"):
        # compressed-tensors decompress on the first top-level forward; perplexity() calls model.model, so run one
        with torch.no_grad():
            m(input_ids=torch.tensor([[m.config.bos_token_id]], device="cuda"))
    return m


def free():
    """Callers `del` their references first; this collects cycles and returns cached blocks to the GPU."""
    gc.collect()
    torch.cuda.empty_cache()


def dir_size_mb(path):
    out = subprocess.run(["du", "-sb", path], capture_output=True, text=True, check=True).stdout
    return int(out.split()[0]) / 2**20


# ---------------------------------------------------------------- metrics
@torch.no_grad()
def perplexity(model, tok, texts, max_len=MAX_LEN, bs=16, chat=False):
    """Token-weighted mean NLL over all scored tokens -> exp.
    plain: BOS + story (truncated to max_len), every token after BOS is scored.
    chat : chat template, only assistant tokens (story + end-of-turn) are scored.
    Batched with right padding (pad = eos); padded positions are masked out of the loss."""
    seqs = []
    for t in texts:
        if chat:
            ids, start = chat_ids(tok, t, max_len)
        else:
            ids, start = tok(t, truncation=True, max_length=max_len)["input_ids"], 1
        seqs.append((ids, start))
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][0]))  # less padding
    dev = next(model.parameters()).device
    nll, n = 0.0, 0
    for b in range(0, len(order), bs):
        batch = [seqs[i] for i in order[b:b + bs]]
        L = max(len(s[0]) for s in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        for j, (s, start) in enumerate(batch):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
            lab[j, start:len(s)] = ids[j, start:len(s)]
        ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
        h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        for j in range(len(batch)):  # lm_head per sample keeps the fp32 logits small
            logits = model.lm_head(h[j, :-1]).float()
            nll += torch.nn.functional.cross_entropy(logits, lab[j, 1:], ignore_index=-100,
                                                     reduction="sum").item()
            n += int((lab[j, 1:] != -100).sum())
    return math.exp(nll / n)


@torch.no_grad()
def tokens_per_sec(model, tok, prompt="Once upon a time", new_tokens=128, runs=5):
    """Greedy, batch 1, exactly `new_tokens` new tokens (EOS cannot stop early). 1 warm-up + mean of runs."""
    dev = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt").to(dev)
    kw = dict(max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
              pad_token_id=tok.pad_token_id, temperature=None, top_p=None)
    out = model.generate(**enc, **kw)  # warm-up
    times = []
    for _ in range(runs):
        torch.cuda.synchronize(); t0 = time.time()
        out = model.generate(**enc, **kw)
        torch.cuda.synchronize(); times.append(time.time() - t0)
    assert out.shape[1] - enc["input_ids"].shape[1] == new_tokens
    text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return new_tokens / (sum(times) / len(times)), text


def evaluate(model, tok, n_eval=None, chat=False, eval_set="valid_eval", speed=True):
    """Returns dict(ppl, gpu_mem_mb, tok_s, sample). Peak memory = max_memory_allocated over PPL eval + generation."""
    texts = load_texts(eval_set, n_eval)
    free(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ppl = perplexity(model, tok, texts, chat=chat)
    tok_s, sample = (tokens_per_sec(model, tok) if speed else (float("nan"), ""))
    mem = torch.cuda.max_memory_allocated() / 2**20
    return dict(ppl=ppl, gpu_mem_mb=mem, tok_s=tok_s, sample=sample)


# ---------------------------------------------------------------- results.csv
def done(name, results=RESULTS_CSV):
    if not os.path.exists(results):
        return False
    with open(results) as f:
        return any(r["name"] == name for r in csv.DictReader(f))


def read_rows(results=RESULTS_CSV):
    if not os.path.exists(results):
        return []
    with open(results) as f:
        return list(csv.DictReader(f))


def log_row(row, results=RESULTS_CSV):
    os.makedirs(os.path.dirname(results), exist_ok=True)
    new = not os.path.exists(results)
    row = {k: row.get(k, "") for k in FIELDS}
    for k in ("ppl", "size_mb", "gpu_mem_mb", "tok_s", "time_s"):
        if isinstance(row[k], float):
            row[k] = f"{row[k]:.4f}" if k == "ppl" else f"{row[k]:.1f}"
    with open(results, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print("RESULT", json.dumps(row), flush=True)


def eval_and_log(path, row, n_eval=None, results=RESULTS_CSV, chat=False, size_mb=None, model=None, tok=None,
                 eval_set="valid_eval", speed=True):
    """Reload `path` from disk (unless an in-memory model is given), measure, append one row.
    speed=False: no tokens/s, tok_s left empty."""
    own = model is None
    tok = tok or load_tok(path)
    model = model or load_model(path)
    m = evaluate(model, tok, n_eval=n_eval, chat=chat, eval_set=eval_set, speed=speed)
    row = dict(row, ppl=m["ppl"], gpu_mem_mb=m["gpu_mem_mb"], tok_s=m["tok_s"] if speed else "",
               size_mb=size_mb if size_mb is not None else dir_size_mb(path))
    print("SAMPLE", repr(m["sample"][:300]), flush=True)
    log_row(row, results)
    if own:
        del model; free()
    return m


def add_common_args(p):
    p.add_argument("--model", default=FT, help="input FP16 model folder")
    p.add_argument("--n_eval", type=int, default=None, help="limit eval stories (smoke tests)")
    p.add_argument("--results", default=RESULTS_CSV)
    p.add_argument("--out_root", default=MODELS)
    p.add_argument("--exp", default="")
    p.add_argument("--name", default=None)
    return p


# ---------------------------------------------------------------- RTN (own implementation)
def rtn_qparams(W, bits, group):
    """Our RTN for one weight matrix [out, in]: per group of `group` inputs, asymmetric min/max range,
    round to nearest. Returns integer codes q in [0, 2^bits-1] ([out, in/g, g]), scale s and zero point z
    ([out, in/g, 1], float32 holding the exact values); dequantized weight = (q - z) * s.
    The scale is rounded to the weight dtype (FP16) before z and q are computed, as the checkpoint stores it in FP16."""
    qmax = 2 ** bits - 1
    out_f, in_f = W.shape
    g = in_f if group is None else group
    assert in_f % g == 0
    Wg = W.float().reshape(out_f, in_f // g, g)
    wmin, wmax = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    s = ((wmax - wmin) / qmax).clamp(min=1e-8).to(W.dtype).float()
    assert (s > 0).all(), "zero scale after rounding to the weight dtype"
    z = torch.round(-wmin / s).clamp(0, qmax)
    q = torch.clamp(torch.round(Wg / s) + z, 0, qmax)
    return q, s, z


def rtn_quantize_(model, bits, group):
    """Fake-quant in place with our RTN (rtn_qparams): every nn.Linear inside the decoder blocks,
    dequantized back to the original dtype. group=None -> one (scale, zero) per output row.
    Bit-identical to the dequantized real checkpoint written by 03_rtn.py.
    Returns the number of quantized weights and groups (for the computed size)."""
    n_w = n_g = 0
    for layer in model.model.layers:
        for mod in layer.modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            W = mod.weight.data
            q, s, z = rtn_qparams(W, bits, group)
            mod.weight.data = ((q - z) * s).reshape(W.shape).to(W.dtype)
            n_w += W.numel(); n_g += q.shape[0] * q.shape[1]
    return n_w, n_g


def computed_size_mb(model, bits, n_w, n_g):
    """Size if the quantized weights were packed: bits per weight + per group an fp16 scale and a
    `bits`-wide zero point; every other tensor (embedding/tied lm_head, norms) stays fp16.
    Tied embeddings are counted once (as on disk)."""
    total = sum(p.numel() for p in model.parameters())  # parameters() de-duplicates tied weights
    other = total - n_w
    return (other * 16 + n_w * bits + n_g * (16 + bits)) / 8 / 2**20


# ---------------------------------------------------------------- GPTQ / AWQ via llm-compressor
def llmc_recipe(method, bits, group, act_order=False, observer=None, awq=None, ignore=None):
    """observer: weight observer for the final scales/zero-points (None = llm-compressor default min/max;
    "mse" = per-group shrink search of the range). awq: extra AWQModifier kwargs (e.g. duo_scaling) plus
    clip=True for the original AWQ weight-clipping search (see _awq_clip_cls). ignore: extra layers kept FP16
    (e.g. ["re:.*o_proj$"]), lm_head is always kept."""
    ign = ["lm_head"] + list(ignore or [])
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    wargs = dict(num_bits=bits, type="int", symmetric=False)  # asymmetric (zero-point), like our RTN
    if observer:
        wargs["observer"] = observer
    if group is None:
        wargs["strategy"] = "channel"
    else:
        wargs.update(strategy="group", group_size=group)
    scheme = QuantizationScheme(targets=["Linear"], weights=QuantizationArgs(**wargs))
    cg = {"group_0": scheme}
    if method == "gptq":
        from llmcompressor.modifiers.gptq import GPTQModifier
        # act-order is on by default in llm-compressor 0.14; "weight" = reorder columns by the Hessian diagonal
        return [GPTQModifier(config_groups=cg, ignore=ign, actorder="weight" if act_order else None)]
    from llmcompressor.modifiers.quantization import QuantizationModifier
    if method == "rtn":  # data-free: only attaches the scheme + min/max qparams (03_rtn.py writes ours)
        return [QuantizationModifier(config_groups=cg, ignore=ign)]
    from llmcompressor.modifiers.transform.awq import AWQModifier
    awq = dict(awq or {})
    if isinstance(awq.get("offload_device"), str):  # from the JSON job file
        awq["offload_device"] = torch.device(awq["offload_device"])
    cls = _awq_clip_cls() if awq.pop("clip", False) else AWQModifier
    return [cls(**awq), QuantizationModifier(config_groups=cg, ignore=ign)]


@torch.no_grad()
def _awq_clip_(module, x, scales, n_grid=20, max_shrink=0.5, n_sample_token=512):
    """AutoAWQ `_compute_best_clip` + `apply_clip` for one linear (asymmetric min/max fake-quant as in AutoAWQ's
    pseudo_quantize_tensor). x: calibration inputs [tokens, in] seen BEFORE smoothing; divided by the AWQ
    scales here so they match the smoothed weight (AutoAWQ does the same in apply_scale(input_feat_dict))."""
    W = module.weight
    args = module.quantization_scheme.weights
    oc, ic = W.shape
    gs = args.group_size if args.group_size else ic  # channel strategy: one group = whole row
    ng, qmax = ic // gs, 2 ** args.num_bits - 1
    x = x[::max(1, x.shape[0] // n_sample_token)].to(W.device, torch.float32)
    if scales is not None:
        x = x / scales.to(W.device, torch.float32).view(1, -1)
    xg = x.view(-1, ng, gs)
    new = torch.empty_like(W)
    ratios = []
    for o in range(0, oc, 256):
        w = W[o:o + 256].float().view(-1, ng, gs)
        org = torch.einsum("tgk,bgk->btg", xg, w)
        amax = w.abs().amax(-1, keepdim=True)
        best_err = torch.full(w.shape[:2], float("inf"), device=W.device)
        best_m = amax.clone()
        for i in range(int(max_shrink * n_grid)):
            mv = amax * (1 - i / n_grid)
            cw = torch.clamp(w, -mv, mv)
            mx, mn = cw.amax(-1, keepdim=True), cw.amin(-1, keepdim=True)
            s = (mx - mn).clamp(min=1e-5) / qmax
            z = (-torch.round(mn / s)).clamp(0, qmax)
            q = (torch.clamp(torch.round(cw / s) + z, 0, qmax) - z) * s
            err = (torch.einsum("tgk,bgk->btg", xg, q) - org).pow(2).mean(1)
            better = err < best_err
            best_err[better] = err[better]
            best_m[better] = mv[better]
        new[o:o + 256] = torch.clamp(w, -best_m, best_m).view(-1, ic).to(W.dtype)
        ratios.append((best_m / amax.clamp(min=1e-12)).flatten())
    from compressed_tensors.utils import update_offload_parameter
    update_offload_parameter(module, "weight", new)
    return torch.cat(ratios).mean().item(), x.shape[0]


_AWQ_CLIP = None


def _awq_clip_cls():
    """AWQModifier + the original AWQ weight-clipping search (llm-awq / AutoAWQ `auto_clip`, on by default
    there), which llm-compressor 0.14 does not have. Per decoder layer, after the scale search and smoothing:
    for every quantized linear except q_proj/k_proj (AutoAWQ skips them), per output row and group try
    max|w|*(1-i/20), i=0..9, clamp w to [-m, m], fake-quantize, keep the m with the smallest error of the
    group's partial output on ~512 calibration tokens. The QuantizationModifier (min/max) then quantizes the
    clamped weights (AutoAWQ order: apply_scale -> apply_clip -> quantize)."""
    global _AWQ_CLIP
    if _AWQ_CLIP is None:
        import re
        from pydantic import PrivateAttr
        from llmcompressor.modifiers.transform.awq import AWQModifier

        class AWQClipModifier(AWQModifier):
            clip_n_grid: int = 20
            clip_max_shrink: float = 0.5
            _clip_x: dict = PrivateAttr(default_factory=dict)   # linear -> [sampled inputs]
            _clip_n: dict = PrivateAttr(default_factory=dict)   # linear -> tokens seen (uniform subsample)
            _clip_s: dict = PrivateAttr(default_factory=dict)   # balance linear -> its AWQ scales

            def on_calibration_start(self, state, event, **kwargs):
                super().on_calibration_start(state, event, **kwargs)
                for name, m in state.model.named_modules():
                    if (isinstance(m, torch.nn.Linear) and hasattr(m, "quantization_scheme")
                            and not re.search(r"\.(q_proj|k_proj)$", name)):
                        self.register_hook(m, self._clip_hook(m), "forward_pre")

            def _clip_hook(self, m):
                def hook(_, args):  # keep every 8th token of the concatenated calibration stream
                    x = args[0].detach().reshape(-1, args[0].shape[-1])
                    n0 = self._clip_n.get(m, 0)
                    self._clip_n[m] = n0 + x.shape[0]
                    keep = (torch.arange(x.shape[0], device=x.device) + n0) % 8 == 0
                    self._clip_x.setdefault(m, []).append(x[keep].cpu())
                return hook

            def _compute_best_scale(self, mapping, fp16_outputs, orig_layer_weights):
                s = super()._compute_best_scale(mapping, fp16_outputs, orig_layer_weights)
                for b in mapping.balance_layers:
                    self._clip_s[b] = s
                return s

            def on_sequential_epoch_end(self, state, event, **kwargs):
                super().on_sequential_epoch_end(state, event, **kwargs)  # scale search + smoothing
                stats = [_awq_clip_(m, torch.cat(self._clip_x.pop(m)), self._clip_s.pop(m, None),
                                    self.clip_n_grid, self.clip_max_shrink) for m in list(self._clip_x)]
                self._clip_n.clear()
                print(f"AWQ_CLIP {len(stats)} linears, mean kept range " +
                      " ".join(f"{r:.3f}" for r, _ in stats) + f", tokens {stats[0][1] if stats else 0}", flush=True)

        _AWQ_CLIP = AWQClipModifier
    return _AWQ_CLIP


def llmc_quantize(model_path, out_dir, method, bits, group, texts, act_order=False, add_bos=True, observer=None,
                  awq=None, model_device="cuda", ignore=None):
    """Run oneshot GPTQ/AWQ with the given calibration texts, save compressed (out_dir=None: keep in memory).
    Plain stories get BOS like in evaluation; chat-template texts already contain it (add_bos=False)."""
    from datasets import Dataset
    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM
    tok = load_tok(model_path)
    # model_device="cpu": layers are onloaded to the GPU one at a time (same arithmetic, less GPU memory)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16, device_map=model_device)
    ds = Dataset.from_dict({"text": texts}).map(
        lambda ex: tok(ex["text"], truncation=True, max_length=MAX_LEN, add_special_tokens=add_bos),
        remove_columns=["text"])
    t0 = time.time()
    oneshot(model=model, dataset=ds, recipe=llmc_recipe(method, bits, group, act_order, observer, awq, ignore),
            num_calibration_samples=len(texts), max_seq_length=MAX_LEN, shuffle_calibration_samples=False)
    dt = time.time() - t0
    if out_dir:
        model.save_pretrained(out_dir, save_compressed=True)
        tok.save_pretrained(out_dir)
    return model, tok, dt


def quant_name(method, bits, group, calib, n, act_order=False):
    return f"{method}_w{bits}g{group if group else 'none'}_{calib}-{n}" + ("_ao" if act_order else "")


def run_quant(method, bits, group, calib, n, act_order, exp, model_path=FT, out_root=MODELS,
              results=RESULTS_CSV, n_eval=None, name=None, texts=None, chat=False, calib_label=None, chat_calib=False,
              observer=None, awq=None, notes="", speed=True, model_device="cuda", ignore=None):
    """Quantize (unless the folder already exists), reload from disk, evaluate, log one row.
    If reloading fails, the in-memory model is evaluated instead and the size is computed from bits."""
    name = name or quant_name(method, bits, group, calib, n, act_order)
    if done(name, results):
        print("skip (already in results):", name); return
    out = f"{out_root}/{name}"
    row = dict(name=name, exp=exp, method=method, bits=bits, group=group or "none",
               calib_src=calib_label or calib, n_calib=n, act_order=int(bool(act_order)))
    texts = texts if texts is not None else calib_texts(calib, n)
    model = tok = None
    dt = float("nan")
    if not os.path.exists(f"{out}/quant_time_s.txt"):
        # child process: llm-compressor keeps model references that would inflate the memory measurement here
        os.makedirs(out_root, exist_ok=True)
        job = f"{out}.job.json"
        json.dump(dict(model_path=model_path, out_dir=out, method=method, bits=bits, group=group, texts=texts,
                       act_order=act_order, add_bos=not chat_calib, observer=observer, awq=awq,
                       model_device=model_device, ignore=ignore),
                  open(job, "w"))
        subprocess.run([sys.executable, os.path.abspath(__file__), "quantize", job], check=True)
        os.remove(job)
    dt = float(open(f"{out}/quant_time_s.txt").read())
    row["time_s"] = dt
    try:
        eval_and_log(out, dict(row, notes=notes + "reloaded from saved folder"), n_eval, results, chat=chat,
                     speed=speed)
    except Exception as e:
        traceback.print_exc()
        print("reload failed -> evaluating in-memory quantized model", flush=True)
        model, tok, _ = llmc_quantize(model_path, None, method, bits, group, texts, act_order,
                                      add_bos=not chat_calib, observer=observer, awq=awq,
                                      model_device=model_device, ignore=ignore)
        lin = [m for l in model.model.layers for m in l.modules() if isinstance(m, torch.nn.Linear)]
        n_w = sum(m.in_features * m.out_features for m in lin)
        n_g = sum(m.out_features * (m.in_features // (group or m.in_features)) for m in lin)
        eval_and_log(out, dict(row, notes=notes + f"reload failed ({type(e).__name__}); in-memory eval; size from bits"),
                     n_eval, results, chat=chat, model=model, tok=tok, speed=speed,
                     size_mb=computed_size_mb(model, bits, n_w, n_g))
        del model; free()


# ---------------------------------------------------------------- LoRA fine-tuning (E0, E6 recovery)
def train_lora_and_merge(base_path, out_dir, texts, log_dir, per_device_bs=4, grad_accum=8, max_steps=-1, lr=2e-4,
                         save_steps=100):
    """LoRA r=16, alpha=32, dropout=0.05 on q,k,v,o,gate,up,down; bf16; gradient checkpointing; 1 epoch.
    Data are packed: stories (BOS + story + EOS) concatenated and cut into 512-token blocks (no padding).
    Merge in fp32, save fp16."""
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, default_data_collator
    tok = load_tok(base_path)
    torch.manual_seed(SEED)
    stream = []
    for t in texts:
        stream += tok(t)["input_ids"] + [tok.eos_token_id]
    nblk = len(stream) // MAX_LEN
    blocks = [stream[i * MAX_LEN:(i + 1) * MAX_LEN] for i in range(nblk)]
    print(f"packed {len(texts)} stories = {len(stream)} tokens -> {nblk} blocks of {MAX_LEN}", flush=True)
    ds = Dataset.from_dict({"input_ids": blocks, "labels": blocks})
    model = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    args = TrainingArguments(
        output_dir=f"{out_dir}_trainer", per_device_train_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum, num_train_epochs=1, max_steps=max_steps,
        learning_rate=lr, lr_scheduler_type="cosine", warmup_steps=0.03, weight_decay=0.0,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, save_strategy="steps", save_steps=save_steps, save_total_limit=2,  # checkpoints -> resumable
        report_to=[], seed=SEED,
        dataloader_num_workers=2)
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=default_data_collator)
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    ckpt = get_last_checkpoint(args.output_dir) if os.path.isdir(args.output_dir) else None
    prev = 0.0
    if ckpt:
        print("resuming from", ckpt, flush=True)
        if os.path.exists(f"{ckpt}/elapsed_s.txt"):
            prev = float(open(f"{ckpt}/elapsed_s.txt").read())
    t0 = time.time()

    class Elapsed(TrainerCallback):  # store cumulative training time in each checkpoint (time_s survives a resume)
        def on_save(self, a_, state, control, **kw):
            d = f"{a_.output_dir}/checkpoint-{state.global_step}"
            if os.path.isdir(d):
                open(f"{d}/elapsed_s.txt", "w").write(f"{prev + time.time() - t0:.1f}\n")

    trainer.add_callback(Elapsed())
    res = trainer.train(resume_from_checkpoint=ckpt)
    dt = prev + time.time() - t0  # training wall time summed over runs (time lost after the last checkpoint not counted)
    del trainer
    print("train result", res, f"peak_alloc_GB={torch.cuda.max_memory_allocated()/2**30:.2f}",
          f"peak_reserved_GB={torch.cuda.max_memory_reserved()/2**30:.2f}", flush=True)
    model.save_pretrained(f"{out_dir}_adapter")
    del model; free()
    # merge in fp32 for precision, then store fp16
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.float32, device_map="cpu")
    merged = PeftModel.from_pretrained(base, f"{out_dir}_adapter").merge_and_unload()
    merged = merged.to(torch.float16)
    merged.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    del base, merged; free()
    return dt


if __name__ == "__main__" and sys.argv[1:2] == ["quantize"]:
    j = json.load(open(sys.argv[2]))
    _, _, dt = llmc_quantize(**j)
    with open(f"{j['out_dir']}/quant_time_s.txt", "w") as f:
        f.write(f"{dt:.1f}\n")
