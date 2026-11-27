"""E1-E4: GPTQ with llm-compressor (GPTQModifier), asymmetric INT weights, lm_head/embeddings untouched.
Model -> models/<name>, row -> results/results.csv.
usage: python 04_gptq.py --exp E1 --bits 4 [--group 128 (0 = none)] [--calib ts|c4] [--n 256] [--act_order 0|1]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

p = add_common_args(argparse.ArgumentParser())
p.add_argument("--bits", type=int, default=4)
p.add_argument("--group", type=int, default=128, help="0 = none (per output channel)")
p.add_argument("--calib", default="ts", choices=["ts", "c4"])
p.add_argument("--n", type=int, default=256)
p.add_argument("--act_order", type=int, default=0)
a = p.parse_args()
run_quant("gptq", a.bits, a.group or None, a.calib, a.n, bool(a.act_order), a.exp, a.model, a.out_root,
          a.results, a.n_eval, a.name)
