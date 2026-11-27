"""E1-E3: AWQ with llm-compressor (AWQModifier scale search + QuantizationModifier), asymmetric INT weights.
Model -> models/<name>, row -> results/results.csv.
usage: python 05_awq.py --exp E1 --bits 4 [--group 128 (0 = none)] [--calib ts|c4] [--n 256]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

p = add_common_args(argparse.ArgumentParser())
p.add_argument("--bits", type=int, default=4)
p.add_argument("--group", type=int, default=128, help="0 = none (per output channel)")
p.add_argument("--calib", default="ts", choices=["ts", "c4"])
p.add_argument("--n", type=int, default=256)
a = p.parse_args()
run_quant("awq", a.bits, a.group or None, a.calib, a.n, False, a.exp, a.model, a.out_root,
          a.results, a.n_eval, a.name)
