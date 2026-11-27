"""Fix all data splits ONCE (seed 0) and save as jsonl in data/.
ft_train 50,000 / calib_ts 512 / prune_calib 10 : disjoint stories from TinyStoriesV2 train
valid_eval 2,000 (+ valid_full = all) : TinyStoriesV2 valid (evaluation only)
calib_c4 512 : random docs from one C4 en validation shard (calibration only)
usage: python 01_prepare_data.py   (after 00_download.py)"""
import gzip, json, os, random
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, OUT = f"{ROOT}/data/raw", f"{ROOT}/data"

def stories(path):
    with open(path, encoding="utf-8") as f:
        parts = f.read().split("<|endoftext|>")
    return [s.strip() for s in parts if s.strip()]

def dump(name, texts):
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    print(f"{name}: {len(texts)}")

train = stories(f"{RAW}/TinyStoriesV2-GPT4-train.txt")
valid = stories(f"{RAW}/TinyStoriesV2-GPT4-valid.txt")
print("train stories", len(train), "valid stories", len(valid))
idx = random.Random(0).sample(range(len(train)), 50000 + 512 + 10)
dump("ft_train", [train[i] for i in idx[:50000]])
dump("calib_ts", [train[i] for i in idx[50000:50512]])
dump("prune_calib", [train[i] for i in idx[50512:]])
vidx = random.Random(0).sample(range(len(valid)), 2000)
dump("valid_eval", [valid[i] for i in vidx])
dump("valid_full", valid)
with gzip.open(f"{RAW}/en/c4-validation.00000-of-00008.json.gz", "rt", encoding="utf-8") as f:
    c4 = [json.loads(l)["text"] for l in f]
dump("calib_c4", [c4[i] for i in random.Random(0).sample(range(len(c4)), 512)])
