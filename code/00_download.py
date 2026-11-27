"""Download the models (ungated mirrors of Llama-3.2-1B and -Instruct) -> models/base_hf, models/instruct_hf, and the raw
data (TinyStoriesV2 train/valid, one C4 en validation shard) -> data/raw/.
usage: python 00_download.py [models] [data]   (default: both)"""
import os, sys
from huggingface_hub import hf_hub_download, snapshot_download
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
what = sys.argv[1:] or ["models", "data"]
if set(what) - {"models", "data"}:
    sys.exit(__doc__)
if "models" in what:
    for repo, name in [("NousResearch/Llama-3.2-1B", "base_hf"), ("alpindale/Llama-3.2-1B-Instruct", "instruct_hf")]:
        snapshot_download(repo, local_dir=f"{ROOT}/models/{name}", token=False,
                          allow_patterns=["*.json", "*.safetensors", "*.jinja"])
        print("downloaded", repo, flush=True)
if "data" in what:
    raw = f"{ROOT}/data/raw"
    for f in ["TinyStoriesV2-GPT4-valid.txt", "TinyStoriesV2-GPT4-train.txt"]:
        hf_hub_download("roneneldan/TinyStories", f, repo_type="dataset", local_dir=raw, token=False)
        print("downloaded", f, flush=True)
    hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset", local_dir=raw, token=False)
    print("downloaded c4 shard", flush=True)
