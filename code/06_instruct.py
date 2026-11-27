"""E5: Llama-3.2-1B-Instruct (no fine-tuning). FP16 vs AWQ 4-bit g128 with chat-formatted calibration vs
plain-text calibration. Evaluation: valid stories wrapped as user "Write a short story." -> assistant = story;
only assistant tokens are scored. Rows -> results/results.csv.
usage: python 06_instruct.py --exp E5"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

p = add_common_args(argparse.ArgumentParser())
p.add_argument("--n", type=int, default=256)
p.set_defaults(model=INSTRUCT)
a = p.parse_args()
exp = a.exp or "E5"
if not done("instruct_fp16", a.results):
    eval_and_log(a.model, dict(name="instruct_fp16", exp=exp, method="fp16", bits=16, group="", act_order=0,
                               notes="Instruct, chat-formatted eval (assistant tokens only)"), a.n_eval, a.results, chat=True)
tok = load_tok(a.model)
stories = calib_texts("ts", a.n)
run_quant("awq", 4, 128, "ts", a.n, False, exp, a.model, a.out_root, a.results, a.n_eval,
          name=f"instruct_awq_w4g128_chat{a.n}", texts=[chat_text(tok, t) for t in stories], chat=True,
          calib_label="ts_chat", chat_calib=True)
run_quant("awq", 4, 128, "ts", a.n, False, exp, a.model, a.out_root, a.results, a.n_eval,
          name=f"instruct_awq_w4g128_plain{a.n}", texts=stories, chat=True, calib_label="ts_plain")
