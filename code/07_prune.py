"""E6: depth pruning. Score each of the 16 blocks by the PPL on prune_calib (10 train stories) when that block
alone is removed -> remove the 4 blocks with the smallest PPL increase at once -> LoRA recovery (20k ft_train
stories, same LoRA settings) -> merge -> 4-bit g128 with whichever of GPTQ/AWQ had the lower 4-bit PPL in E1.
Models -> models/pruned_*, rows -> results/results.csv, block scores -> results/pruned_block_scores.json.
usage: python 07_prune.py --exp E6"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

p = add_common_args(argparse.ArgumentParser())
p.add_argument("--n_remove", type=int, default=4)
p.add_argument("--n_recover", type=int, default=20000)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--n", type=int, default=256, help="calibration samples for the final quantization")
p.add_argument("--prefix", default="pruned")
a = p.parse_args()
exp = a.exp or "E6"
raw, rec = f"{a.out_root}/{a.prefix}_raw", f"{a.out_root}/{a.prefix}_lora"


def set_layers(model, keep):
    """Keep only the blocks in `keep` (original indices), re-index layer_idx from 0 (KV cache uses it)."""
    layers = torch.nn.ModuleList([model.model.layers[i] for i in keep])
    for new_i, layer in enumerate(layers):
        layer.self_attn.layer_idx = new_i
    model.model.layers = layers
    model.config.num_hidden_layers = len(keep)
    if isinstance(getattr(model.config, "layer_types", None), list):
        model.config.layer_types = [model.config.layer_types[i] for i in keep]


# 1) block scores + removal, inside a function so no block stays referenced (clean memory measurement below)
def score_and_remove():
    tok, model = load_tok(a.model), load_model(a.model)
    calib = load_texts("prune_calib")
    n_layers = len(model.model.layers)
    all_layers = list(model.model.layers)
    orig_types = getattr(model.config, "layer_types", None)
    t0 = time.time()
    base_ppl = perplexity(model, tok, calib)
    scores = {}
    for i in range(n_layers):
        set_layers(model, [j for j in range(n_layers) if j != i])
        scores[i] = perplexity(model, tok, calib)
        print(f"drop block {i:2d}: ppl {scores[i]:.4f} (+{scores[i] - base_ppl:.4f})", flush=True)
        model.model.layers = torch.nn.ModuleList(all_layers)  # restore (re-index below)
        for j, l in enumerate(all_layers):
            l.self_attn.layer_idx = j
        model.config.num_hidden_layers = n_layers
        if orig_types is not None:
            model.config.layer_types = orig_types
    removed = sorted(sorted(scores, key=scores.get)[:a.n_remove])
    keep = [j for j in range(n_layers) if j not in removed]
    set_layers(model, keep)
    after_ppl = perplexity(model, tok, calib)
    dt = time.time() - t0
    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{os.path.dirname(a.results)}/{a.prefix}_block_scores.json", "w") as f:
        json.dump(dict(base_ppl_prune_calib=base_ppl, drop_one_ppl=scores, removed=removed, keep=keep,
                       ppl_prune_calib_after_removal=after_ppl), f, indent=1)
    print("removed blocks", removed, "prune_calib ppl", base_ppl, "->", after_ppl, flush=True)
    model.save_pretrained(raw); tok.save_pretrained(raw)
    open(f"{raw}/prune_info.json", "w").write(json.dumps(dict(removed=removed, time_s=dt)))
    del model, all_layers


if not os.path.exists(f"{raw}/config.json"):
    score_and_remove()
    free()
info = json.load(open(f"{raw}/prune_info.json"))
if not done(f"{a.prefix}_raw", a.results):
    eval_and_log(raw, dict(name=f"{a.prefix}_raw", exp=exp, method="prune", bits=16, group="", calib_src="prune_calib",
                           n_calib=10, act_order=0, time_s=info["time_s"],
                           notes=f"removed blocks {info['removed']} (right after removal, no recovery)"), a.n_eval, a.results)

# 2) LoRA recovery
if not os.path.exists(f"{rec}/config.json"):
    dt = train_lora_and_merge(raw, rec, load_texts("ft_train", a.n_recover), LOGS, max_steps=a.max_steps)
    open(f"{rec}/train_time_s.txt", "w").write(f"{dt:.1f}\n")
if not done(f"{a.prefix}_lora", a.results):
    eval_and_log(rec, dict(name=f"{a.prefix}_lora", exp=exp, method="prune+lora", bits=16, group="", calib_src="ft_train",
                           n_calib=a.n_recover, act_order=0, time_s=float(open(f"{rec}/train_time_s.txt").read()),
                           notes=f"removed {info['removed']}; LoRA recovery merged; time_s=train"), a.n_eval, a.results)

# 3) 4-bit with the better E1 method (lower 4-bit g128 PPL on TinyStories calibration)
cands = [r for r in read_rows(a.results) if r["method"] in ("gptq", "awq") and r["bits"] == "4" and r["group"] == "128"
         and r["calib_src"] == "ts" and r["act_order"] == "0" and r["exp"] in ("E1", "smoke") and r["ppl"]]
best = min(cands, key=lambda r: float(r["ppl"]))["method"] if cands else "awq"
print("E1 4-bit candidates:", [(r["name"], r["ppl"]) for r in cands], "-> using", best, flush=True)
run_quant(best, 4, 128, "ts", a.n, False, exp, rec, a.out_root, a.results, a.n_eval,
          name=f"{a.prefix}_lora_{best}_w4g128_ts-{a.n}")
