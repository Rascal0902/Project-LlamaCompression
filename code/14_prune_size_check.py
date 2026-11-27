"""Size-trend check for depth pruning (no recovery): does a smaller model lose more when 25% of its blocks go?
Same scoring as 07_prune.py: drop each block alone, PPL on prune_calib (10 TinyStories train stories), remove the
cheapest k blocks at once. PPL with common.perplexity on the first 200 valid_eval stories (BOS + story, trunc 512).
Base (not fine-tuned) FP16 models of two families; our TinyStories-FT 1B is added as a reference row.
Qwen2.5 tokenizers add no BOS -> '<|endoftext|>' is prepended so the first story token is scored like for Llama.
Writes results/final/prune_size_check.csv (+ _scores.json with every drop-one PPL).
usage: python 14_prune_size_check.py [--n_eval 200] [--only label1,label2]"""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

MODELS_TO_CHECK = [  # (label, path or HF repo, family)
    ("Llama-3.2-1B", BASE, "Llama-3.2"),
    ("Llama-3.2-3B", "unsloth/Llama-3.2-3B", "Llama-3.2"),  # ungated mirror of meta-llama/Llama-3.2-3B
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B", "Qwen2.5"),
    ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B", "Qwen2.5"),
    ("Qwen2.5-3B", "Qwen/Qwen2.5-3B", "Qwen2.5"),
    ("Llama-3.2-1B TS-FT (ours)", FT, "Llama-3.2"),
]
FRACS = [0.125, 0.25]
OUT = f"{RESULTS}/final/prune_size_check.csv"
FIELDS_OUT = ["model", "family", "params_b", "n_blocks", "frac", "n_removed", "removed", "dtype",
              "ppl_before", "ppl_after", "ratio", "drop1_median_ratio_calib", "n_eval", "time_s"]

p = argparse.ArgumentParser()
p.add_argument("--n_eval", type=int, default=200)
p.add_argument("--only", default=None, help="comma-separated labels")
a = p.parse_args()


def set_layers(model, keep):
    """Same as 07_prune.set_layers: keep blocks `keep` (original indices), re-index layer_idx from 0."""
    layers = torch.nn.ModuleList([model.model.layers[i] for i in keep])
    for new_i, layer in enumerate(layers):
        layer.self_attn.layer_idx = new_i
    model.model.layers = layers
    model.config.num_hidden_layers = len(keep)
    if isinstance(getattr(model.config, "layer_types", None), list):
        model.config.layer_types = [model.config.layer_types[i] for i in keep]


def with_bos(tok, texts):
    """common.perplexity scores every token after position 0; make position 0 a BOS-like token for every model."""
    first = tok("Once")["input_ids"][0]
    if tok.bos_token_id is not None and first == tok.bos_token_id:
        return texts
    return [tok.eos_token + t for t in texts]  # Qwen2.5: <|endoftext|> (its document separator)


def done_labels():
    if not os.path.exists(OUT):
        return set()
    return {r["model"] for r in csv.DictReader(open(OUT))}


def run(label, path, family):
    t0 = time.time()
    tok = load_tok(path)
    calib, ev = with_bos(tok, load_texts("prune_calib")), with_bos(tok, load_texts("valid_eval", a.n_eval))
    dtype = torch.float16
    model = load_model(path, dtype)
    base = perplexity(model, tok, ev)
    if not math.isfinite(base):  # fp16 overflow guard (not expected for these sizes)
        del model; free(); dtype = torch.bfloat16
        model = load_model(path, dtype); base = perplexity(model, tok, ev)
    n = len(model.model.layers)
    params_b = sum(x.numel() for x in model.parameters()) / 1e9
    all_layers, orig_types = list(model.model.layers), getattr(model.config, "layer_types", None)

    def restore():
        model.model.layers = torch.nn.ModuleList(all_layers)
        for j, l in enumerate(all_layers):
            l.self_attn.layer_idx = j
        model.config.num_hidden_layers = n
        if orig_types is not None:
            model.config.layer_types = orig_types

    base_calib = perplexity(model, tok, calib)
    scores = {}
    for i in range(n):
        set_layers(model, [j for j in range(n) if j != i])
        scores[i] = perplexity(model, tok, calib)
        restore()
    order = sorted(scores, key=scores.get)
    med = sorted(scores.values())[n // 2] / base_calib
    rows = []
    for frac in FRACS:
        k = round(frac * n)
        removed = sorted(order[:k])
        set_layers(model, [j for j in range(n) if j not in removed])
        after = perplexity(model, tok, ev)
        restore()
        rows.append(dict(model=label, family=family, params_b=f"{params_b:.2f}", n_blocks=n, frac=frac, n_removed=k,
                         removed=" ".join(map(str, removed)), dtype=str(dtype).split(".")[-1],
                         ppl_before=f"{base:.4f}", ppl_after=f"{after:.4f}", ratio=f"{after / base:.3f}",
                         drop1_median_ratio_calib=f"{med:.3f}", n_eval=a.n_eval, time_s=f"{time.time() - t0:.0f}"))
        print(label, rows[-1], flush=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS_OUT)
        if new:
            w.writeheader()
        w.writerows(rows)
    sj = f"{RESULTS}/final/prune_size_check_scores.json"
    allsc = json.load(open(sj)) if os.path.exists(sj) else {}
    allsc[label] = dict(base_ppl_calib=base_calib, drop_one_ppl_calib=scores)
    json.dump(allsc, open(sj, "w"), indent=1)
    del model, all_layers
    free()


only = set(a.only.split(",")) if a.only else None
for label, path, family in MODELS_TO_CHECK:
    if label in done_labels() or (only and label not in only):
        continue
    run(label, path, family)
