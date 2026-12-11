#!/usr/bin/env python3
"""
Add detector findings to the ignore regions of a pretraining set.

A detection from audit_unlabeled.py becomes an ignore box if conf >= --conf, its IoU with every
labelled person is < --match-iou, it is not inside an existing ignore region and the frame has labelled
people.
M3FD shares one set of labels between branches, so its findings go to both branches.
Frames that are not in the set are skipped.

    python add_detections_to_ignore.py --pretrain pretrain_v3 --audit audit

Boxes are appended to <pretrain>/<branch>/ignore/<split>/<stem>.txt (YOLO format, class 0).
Writes <pretrain>/ignore_detections.json; refuses to run twice on the same set.
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict

from PIL import Image


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--pretrain", required=True)
    a.add_argument("--audit", required=True, help="folder with detections.csv and frames.csv")
    a.add_argument("--conf", type=float, default=0.5)
    a.add_argument("--match-iou", type=float, default=0.3)
    args = a.parse_args()

    done = os.path.join(args.pretrain, "ignore_detections.json")
    if os.path.exists(done):
        raise SystemExit(f"{done} exists: findings were already added to this set")

    labelled = {(r["branch"], r["split"], r["name"]) for r in csv.DictReader(open(os.path.join(args.audit, "frames.csv")))
                if int(r["n_gt"]) > 0}
    boxes = defaultdict(set)  # (branch, split, name) -> {(x0, y0, x1, y1)}
    for r in csv.DictReader(open(os.path.join(args.audit, "detections.csv"))):
        key = (r["branch"], r["split"], r["name"])
        if (key not in labelled or float(r["conf"]) < args.conf or float(r["best_iou"]) >= args.match_iou
                or r["inside_ignore"] != "0"):
            continue
        box = tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1"))
        branches = ("rgb", "ir") if r["source"] == "m3fd" else (r["branch"],)
        for b in branches:
            boxes[(b, r["split"], os.path.splitext(r["name"])[0])].add(box)

    stats = Counter()
    frames = []
    for (branch, split, stem), bx in sorted(boxes.items()):
        img_dir = os.path.join(args.pretrain, branch, "images", split)
        img = next((os.path.join(img_dir, stem + e) for e in (".jpg", ".png", ".jpeg")
                    if os.path.exists(os.path.join(img_dir, stem + e))), None)
        if img is None:
            stats[f"{branch}_not_in_set"] += 1
            continue
        w, h = Image.open(img).size
        lines = []
        for x0, y0, x1, y1 in sorted(bx):
            x0, x1 = max(0.0, x0), min(float(w), x1)
            y0, y1 = max(0.0, y0), min(float(h), y1)
            if x1 > x0 and y1 > y0:
                lines.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
        ign = os.path.join(args.pretrain, branch, "ignore", split, stem + ".txt")
        with open(ign, "a") as f:
            f.write("".join(l + "\n" for l in lines))
        stats[f"{branch}_frames"] += 1
        stats[f"{branch}_boxes"] += len(lines)
        frames.append({"branch": branch, "split": split, "name": stem, "boxes": len(lines)})

    with open(done, "w") as f:
        json.dump({"args": vars(args), "stats": dict(stats), "frames": frames}, f, indent=1)
    for k, v in sorted(stats.items()):
        print(f"{k:20s} {v}")


if __name__ == "__main__":
    main()
