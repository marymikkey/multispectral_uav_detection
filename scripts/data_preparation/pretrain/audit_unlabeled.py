#!/usr/bin/env python3
"""
Estimate how many people are missing from the labels of the built pretraining set.

A COCO-trained YOLO person detector is run over every image of <pretrain>/{rgb,ir}/images/{train,val}.
Each detection is compared with the labelled person boxes of the frame (IoU) and its ignore regions.
A detection is "unmatched" if its IoU with every labelled person is below --match-iou and less than half
of it lies inside an ignore region.
The detector's recall of the labelled people (IoU >= 0.5) is reported too.

    python audit_unlabeled.py --pretrain /mnt/datasets/Maria_preprocess/pretrain --out audit --weights yolo11x.pt

Output:
  <out>/detections.csv  every detection with conf >= --min-conf: branch, split, source, name, x0..y1 (px),
                        conf, best IoU with a labelled person, inside_ignore
  <out>/frames.csv      per frame: n_gt, n_gt_found, n_unmatched@0.5, max unmatched conf
  <out>/summary.csv, summary.md   per branch / source / split (recomputable from detections.csv)
"""

import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np
from ultralytics import YOLO


def read_yolo(path, w, h):
    out = []
    if os.path.exists(path):
        for l in open(path):
            p = l.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(out, dtype=float).reshape(-1, 4)


def iou(a, b):
    """a: (N,4), b: (M,4) -> (N,M)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-6)


def inside_frac(a, b):
    """share of each box of a lying inside its best box of b -> (N,)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(len(a))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = np.maximum((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), 1e-6)
    return (inter / aa[:, None]).max(1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--pretrain", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--weights", default="yolo11x.pt")
    a.add_argument("--imgsz", type=int, default=1024)
    a.add_argument("--min-conf", type=float, default=0.25, help="detections stored in detections.csv")
    a.add_argument("--conf", type=float, default=0.5, help="threshold for the summary")
    a.add_argument("--match-iou", type=float, default=0.3)
    a.add_argument("--min-h", type=float, default=12, help="detections lower than this (px) are not counted")
    a.add_argument("--batch", type=int, default=64)
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)

    items = []
    for branch in ("rgb", "ir"):
        for split in ("train", "val"):
            for img in sorted(glob.glob(os.path.join(args.pretrain, branch, "images", split, "*"))):
                stem = os.path.splitext(os.path.basename(img))[0]
                items.append((branch, split, stem.split("_")[0], img,
                              os.path.join(args.pretrain, branch, "labels", split, stem + ".txt"),
                              os.path.join(args.pretrain, branch, "ignore", split, stem + ".txt")))
    print(f"{len(items)} images", flush=True)

    model = YOLO(args.weights)
    det_f = open(os.path.join(args.out, "detections.csv"), "w", newline="")
    det_w = csv.writer(det_f)
    det_w.writerow(["branch", "split", "source", "name", "x0", "y0", "x1", "y1", "conf", "best_iou", "inside_ignore"])
    fr_f = open(os.path.join(args.out, "frames.csv"), "w", newline="")
    fr_w = csv.writer(fr_f)
    fr_w.writerow(["branch", "split", "source", "name", "n_gt", "n_gt_found", "n_unmatched", "max_unmatched_conf"])
    S = defaultdict(lambda: defaultdict(float))
    for i in range(0, len(items), args.batch):
        chunk = items[i:i + args.batch]
        res = model.predict([c[3] for c in chunk], classes=[0], conf=args.min_conf, imgsz=args.imgsz,
                            verbose=False, half=True)
        for (branch, split, src, img, lbl, ignp), r in zip(chunk, res):
            h, w = r.orig_shape
            gt, ign = read_yolo(lbl, w, h), read_yolo(ignp, w, h)
            d = r.boxes.xyxy.cpu().numpy().reshape(-1, 4); c = r.boxes.conf.cpu().numpy()
            keep = (d[:, 3] - d[:, 1]) >= args.min_h
            d, c = d[keep], c[keep]
            m = iou(d, gt)
            best = m.max(1) if len(gt) else np.zeros(len(d))
            ins = inside_frac(d, ign)
            name = os.path.basename(img)
            for (x0, y0, x1, y1), cc, b, f in zip(d, c, best, ins):
                det_w.writerow([branch, split, src, name, round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1),
                                round(float(cc), 3), round(float(b), 3), int(f > 0.5)])
            strong = c >= args.conf
            unm = strong & (best < args.match_iou) & (ins <= 0.5)
            found = int((iou(gt, d[strong]).max(1) >= 0.5).sum()) if len(gt) and strong.any() else 0
            fr_w.writerow([branch, split, src, name, len(gt), found, int(unm.sum()),
                           round(float(c[unm].max()), 3) if unm.any() else ""])
            k = S[(branch, src, split)]
            k["frames"] += 1
            k["gt"] += len(gt); k["gt_found"] += found
            k["unmatched"] += int(unm.sum())
            if len(gt) == 0:
                k["bg_frames"] += 1; k["bg_flagged"] += int(unm.any())
            else:
                k["lab_frames"] += 1; k["lab_flagged"] += int(unm.any())
        if (i // args.batch) % 50 == 0:
            print(f"{i + len(chunk)}/{len(items)}", flush=True)
    det_f.close(); fr_f.close()

    cols = ["branch", "source", "split", "frames", "bg_frames", "bg_flagged", "bg_flagged_%", "lab_frames",
            "lab_flagged", "lab_flagged_%", "gt", "unmatched", "unmatched_per_100_gt", "detector_recall_%"]
    rows = []
    for (branch, src, split), k in sorted(S.items()):
        rows.append({"branch": branch, "source": src, "split": split, "frames": int(k["frames"]),
                     "bg_frames": int(k["bg_frames"]), "bg_flagged": int(k["bg_flagged"]),
                     "bg_flagged_%": round(100 * k["bg_flagged"] / max(1, k["bg_frames"]), 1),
                     "lab_frames": int(k["lab_frames"]), "lab_flagged": int(k["lab_flagged"]),
                     "lab_flagged_%": round(100 * k["lab_flagged"] / max(1, k["lab_frames"]), 1),
                     "gt": int(k["gt"]), "unmatched": int(k["unmatched"]),
                     "unmatched_per_100_gt": round(100 * k["unmatched"] / max(1, k["gt"]), 1),
                     "detector_recall_%": round(100 * k["gt_found"] / max(1, k["gt"]), 1)})
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader(); wr.writerows(rows)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(f"conf >= {args.conf}, unmatched: IoU < {args.match_iou} with every labelled person, "
                f"not inside an ignore region, height >= {args.min_h}px\n\n")
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    print(open(os.path.join(args.out, "summary.md")).read())
    print("done:", args.out)


if __name__ == "__main__":
    main()
