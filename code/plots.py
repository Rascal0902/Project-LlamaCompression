"""The four graphs (graph1-4*.png: E1 bits, E2 group size, E3 calibration, E6 pruning) from a results table;
missing runs are left out.
usage: python plots.py                          results/results.csv -> results/
       python plots.py <results.csv> <out_dir>  (as called by 13_build_tables.py)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import RESULTS, RESULTS_CSV
if any(x in ("-h", "--help") for x in sys.argv[1:]):
    print(__doc__); sys.exit(0)
if len(sys.argv) > 2:
    RESULTS_CSV, RESULTS = sys.argv[1], sys.argv[2]

COL = {"rtn": "#8c8c8c", "gptq": "#1f77b4", "awq": "#d62728"}
df = pd.read_csv(RESULTS_CSV)
R = df.set_index("name")
LAB = {m: m.upper() for m in COL}
if "awq_variant" in df.columns and (df[df.method == "awq"].awq_variant == "clip").any():
    LAB["awq"] = "AWQ+clip"  # results_final: AWQ rows with the auto_clip port (others marked "no clip")


def get(name, col="ppl"):
    return float(R.loc[name, col]) if name in R.index and pd.notna(R.loc[name, col]) else None


def save(fig, name):
    fig.savefig(f"{RESULTS}/{name}", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


ft = get("ft_fp16")

# Graph 1 (E1): bits vs PPL
fig, ax = plt.subplots(figsize=(5, 3.6))
for m in ("rtn", "gptq", "awq"):
    pts = [(b, get(f"rtn_w{b}g128" if m == "rtn" else f"{m}_w{b}g128_ts-256")) for b in (8, 4, 3)]
    pts = [p for p in pts if p[1] is not None]
    if pts:
        ax.plot(*zip(*pts), "o-", color=COL[m], label=LAB[m])
if ft:
    ax.axhline(ft, ls="--", color="k", lw=1, label="FT-FP16")
ax.set_xticks([8, 4, 3]); ax.invert_xaxis(); ax.set_yscale("log")
ax.set_xlabel("weight bits (group 128)"); ax.set_ylabel("PPL (TinyStories valid, 2k)")
ax.set_title("E1: bits vs PPL"); ax.legend(); ax.grid(alpha=.3, which="both")
save(fig, "graph1_e1_bits_ppl.png")

# Graph 2 (E2): size vs PPL per group size
fig, ax = plt.subplots(figsize=(5, 3.6))
for m in ("gptq", "awq"):
    pts = []
    for g in ("32", "64", "128", "none"):
        n = f"{m}_w4g{g}_ts-256"
        if get(n) is not None:
            pts.append((get(n, "size_mb"), get(n), g))
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=COL[m], label=LAB[m])
        for x, y, g in pts:
            ax.annotate(f"g{g}", (x, y), textcoords="offset points", xytext=(4, 3), fontsize=8, color=COL[m])
ax.set_xlabel("model size (MiB)"); ax.set_ylabel("PPL"); ax.set_title("E2: group size (4-bit)")
ax.legend(); ax.grid(alpha=.3)
save(fig, "graph2_e2_group_size.png")

# Graph 3 (E3): calibration domain x amount
conds = [("c4", 16), ("c4", 512), ("ts", 16), ("ts", 512)]
fig, ax = plt.subplots(figsize=(5.5, 3.6))
w = 0.38
for k, m in enumerate(("gptq", "awq")):
    ys = [get(f"{m}_w4g128_{c}-{n}") or 0 for c, n in conds]
    bars = ax.bar([i + (k - .5) * w for i in range(len(conds))], ys, w, color=COL[m], label=LAB[m])
    ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
    if m == "awq" and "awq_variant" in df.columns:
        for b, (c, n) in zip(bars, conds):
            nm = f"awq_w4g128_{c}-{n}"
            if nm in R.index and R.loc[nm, "awq_variant"] != "clip":
                ax.annotate("no clip", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 9),
                            textcoords="offset points", ha="center", fontsize=6, color=COL[m])
if ft:
    ax.axhline(ft, ls="--", color="k", lw=1, label="FT-FP16")
ax.set_xticks(range(len(conds)), [f"{'C4' if c == 'c4' else 'TinyStories'}\n{n}" for c, n in conds])
lo = min([v for v in [ft] + [get(f"{m}_w4g128_{c}-{n}") for m in ("gptq", "awq") for c, n in conds] if v] or [0])
ax.set_ylim(lo * 0.97, None)
ax.set_ylabel("PPL"); ax.set_title("E3: calibration data (4-bit g128)"); ax.legend(fontsize=8)
save(fig, "graph3_e3_calibration.png")

# Graph 4 (E6): FT-FP16 / 4-bit / pruned / pruned+4-bit
q = [n for n in R.index if n.startswith("pruned_lora_") and "_w4" in n]
best = q[0].split("_")[2] if q else "awq"
models = [("FT-FP16", "ft_fp16"), (f"4-bit {best.upper()}", f"{best}_w4g128_ts-256"),
          ("pruned+LoRA", "pruned_lora"), ("pruned+4-bit", q[0] if q else "")]
panels = [("size_mb", "size (MiB)"), ("tok_s", "tokens/s (transformers)")]
if "vllm_tok_s" in df.columns and df["vllm_tok_s"].notna().any():  # results_final: real INT4 kernels (vLLM)
    panels.append(("vllm_tok_s", "tokens/s (vLLM)"))
panels.append(("ppl", "PPL"))
fig, axs = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.2))
for ax, (col, lab) in zip(axs, panels):
    vals = [get(n, col) or 0 for _, n in models]
    bars = ax.bar(range(4), vals, color=["#555", COL.get(best, "#d62728"), "#2ca02c", "#9467bd"])
    ax.bar_label(bars, fmt="%.1f" if col != "ppl" else "%.3f", fontsize=7)
    ax.set_xticks(range(4), [m for m, _ in models], rotation=20, fontsize=8); ax.set_title(lab)
fig.suptitle("E6: depth pruning + 4-bit", y=1.06)
save(fig, "graph4_e6_pruning.png")
