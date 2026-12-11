#!/usr/bin/env python3
"""
Download only the BDD100K 100k images needed for pretraining, from the Hugging Face mirror
dronefreak/BDD100K.

Selection uses the official 2018 labels already in <root>/100k/{train,val}/*.json
(http://128.32.162.150/bdd100k/bdd100k_labels.zip): frames whose timeofday is in --times and that
contain a person or rider, plus a deterministic --empty-keep share of the remaining frames
(same rule as build_pretrain.py). Images land in <root>/data/images_100k/100k/<split>/shard_*/.

    python fetch_bdd100k.py --root /mnt/datasets/Maria_preprocess/bdd100k
"""

import argparse
import glob
import json
import os
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

from huggingface_hub import hf_hub_download

REPO = "dronefreak/BDD100K"
PREFIX = "data/images_100k/100k"
PERSON = {"person", "pedestrian", "rider"}


def keep_empty(name, p):
    return (zlib.crc32(name.encode()) % 10000) < p * 10000


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--root", required=True)
    a.add_argument("--times", default="night")
    a.add_argument("--empty-keep", type=float, default=0.05)
    a.add_argument("--workers", type=int, default=32)
    args = a.parse_args()
    times = set(args.times.split(","))

    want = {}
    for split in ("train", "val"):
        for jf in glob.glob(os.path.join(args.root, "100k", split, "*.json")):
            d = json.load(open(jf))
            if d.get("attributes", {}).get("timeofday") not in times:
                continue
            name = os.path.splitext(os.path.basename(jf))[0] + ".jpg"
            has = any(o.get("category") in PERSON for fr in d.get("frames", [d])
                      for o in fr.get("objects", fr.get("labels", [])))
            if has or keep_empty(name, args.empty_keep):
                want[(split, name)] = None
    print(f"selected {len(want)} images", flush=True)

    # file name -> shard, from the mirror's per-shard metadata.jsonl
    for split in ("train", "val"):
        for shard in range(20):
            rel = f"{PREFIX}/{split}/shard_{shard:03d}/metadata.jsonl"
            try:
                p = hf_hub_download(REPO, rel, repo_type="dataset", local_dir=args.root)
            except Exception:
                continue
            for line in open(p):
                fn = json.loads(line)["file_name"]
                if (split, fn) in want:
                    want[(split, fn)] = f"{PREFIX}/{split}/shard_{shard:03d}/{fn}"
    todo = [r for r in want.values() if r and not os.path.exists(os.path.join(args.root, r))]
    print(f"found in mirror {sum(v is not None for v in want.values())}, to download {len(todo)}", flush=True)

    done = failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(hf_hub_download, REPO, r, repo_type="dataset", local_dir=args.root): r for r in todo}
        for f in as_completed(futs):
            try:
                f.result(); done += 1
            except Exception as e:
                failed += 1
                print(f"FAIL {futs[f]}: {e}", flush=True)
            if (done + failed) % 500 == 0:
                print(f"{done + failed}/{len(todo)}", flush=True)
    print(f"DONE downloaded {done}, failed {failed}")


if __name__ == "__main__":
    main()
