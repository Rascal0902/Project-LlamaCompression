"""E0: evaluate the original Llama-3.2-1B, LoRA fine-tune it on ft_train, merge -> models/ft_fp16, evaluate it.
Rows -> results/results.csv. Training resumes from the last checkpoint.
usage: python 02_finetune_lora.py [--n_train 50000]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

p = add_common_args(argparse.ArgumentParser())
p.add_argument("--n_train", type=int, default=50000)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--bs", type=int, default=4)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--out", default=FT)
p.add_argument("--save_steps", type=int, default=100, help="checkpoint interval (training auto-resumes from the last one)")
a = p.parse_args()

if not done("base_fp16", a.results):
    eval_and_log(BASE, dict(name="base_fp16", exp="E0", method="fp16", bits=16, group="", act_order=0,
                            notes="original Llama-3.2-1B (sha256-identical mirror)"), a.n_eval, a.results)
if not os.path.exists(f"{a.out}/config.json"):
    dt = train_lora_and_merge(BASE, a.out, load_texts("ft_train", a.n_train), LOGS, a.bs, a.accum, a.max_steps,
                              save_steps=a.save_steps)
    open(f"{a.out}/train_time_s.txt", "w").write(f"{dt:.1f}\n")
if not done("ft_fp16", a.results):
    dt = float(open(f"{a.out}/train_time_s.txt").read())
    eval_and_log(a.out, dict(name="ft_fp16", exp="E0", method="lora_ft", bits=16, group="", act_order=0, time_s=dt,
                             calib_src="ft_train", n_calib=a.n_train,
                             notes=f"LoRA r16 a32 packed-512 bs{a.bs}x{a.accum}, merged fp32->fp16; time_s=train"),
                 a.n_eval, a.results)
