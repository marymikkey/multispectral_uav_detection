#!/usr/bin/env python3
"""
Build single-modality person-detection sets for pretraining, in YOLO format.

    rgb: NightOwls + FLIR ADAS v2 RGB + BDD100K (night by default) + M3FD visible + CAMEL visible [+ CrowdHuman]
    ir:  FLIR ADAS v2 thermal + ZUT + M3FD infrared + CAMEL infrared

One class, 0 = person. Riders count as person, as in LLVIP. Every source except NightOwls and FLIR
is optional (pass its root to include it).

Ignore regions (NightOwls "ignore", CrowdHuman mask/ignore, ZUT Body-parts/Unknowns) are written to
<out>/{rgb,ir}/ignore/<split>/<name>.txt (YOLO format) and listed in <out>/ignore_manifest.json.
--ignore-mode loss (default): every image is a symlink to its source, the ignore boxes are for a loss
that skips them. --ignore-mode grey: frames with ignore regions are written as copies with those regions
filled with grey (114), never over a labelled person; use a separate --out. Sources are never modified.
FLIR boxes flagged as reflections are dropped; boxes tagged "spt" are ignore regions; FLIR frames
without any annotation are kept as background unless they are blank. --exclude drops listed frames.
--zut-no-background drops ZUT frames without labelled people.

Splits:
    NightOwls, FLIR, BDD100K, CrowdHuman, M3FD: official train / val.
    ZUT: one country (--zut-val-country, default Lithuania) is val, the rest is train.
    CAMEL: train only (no official split); every --camel-step-th frame.
Frames with neither people nor ignore regions from ZUT, BDD100K and CAMEL are
kept with probability --empty-keep (deterministic, by file name).

    python build_pretrain.py \\
        --nightowls /mnt/datasets/Maria_preprocess/nightowls \\
        --flir /mnt/datasets/Maria_preprocess/flir_v2 \\
        --bdd /mnt/datasets/Maria_preprocess/bdd100k \\
        --camel /mnt/datasets/Maria_preprocess/camel \\
        --zut /mnt/datasets/Maria_preprocess/zut \\
        --m3fd /mnt/datasets/Maria_preprocess/m3fd \\
        --out /mnt/datasets/Maria_preprocess/pretrain

Output: <out>/{rgb,ir}/{images,labels,ignore}/{train,val}, <out>/{rgb,ir}.yaml, <out>/summary.json,
<out>/ignore_manifest.json.
Image names get a source prefix. Re-running rebuilds the output.
"""

import argparse
import glob
import json
import os
import shutil
import zlib
from collections import Counter, defaultdict

import cv2

GREY = 114
NIGHTOWLS_PERSON = {"pedestrian", "bicycledriver", "motorbikedriver"}
NIGHTOWLS_SPLITS = {"train": "training", "val": "validation"}
FLIR_SPLITS = {"train": "train", "val": "val"}
FLIR_PERSON_ID = 1
BLANK_STD = 8  # grey-level std below which a frame counts as blank
M3FD_PERSON_CLS = "0"
BDD_PERSON = {"person", "pedestrian", "rider"}
CAMEL_PERSON_CLS = "1"
ZUT_PERSON = {"0", "1", "3", "4", "5"}  # Pedestrian, Occluded, Cyclist, Motorcyclist, Scooterist
ZUT_IGNORE = {"2", "6"}                 # Body-parts, Unknowns?  (7 Baby_carriage, 8 Pets dropped)
ZUT_SIZE = (640, 480)


def yolo_line(x, y, w, h, iw, ih):
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(iw), x + w), min(float(ih), y + h)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return f"0 {(x0 + x1) / 2 / iw:.6f} {(y0 + y1) / 2 / ih:.6f} {(x1 - x0) / iw:.6f} {(y1 - y0) / ih:.6f}"


def write_labels(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def grey_fill(src, dst, ignore_boxes, person_boxes):
    im = cv2.imread(src)
    keep = im.copy()
    h, w = im.shape[:2]
    for x, y, bw, bh in ignore_boxes:
        x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(w, int(x + bw + 0.5)), min(h, int(y + bh + 0.5))
        im[y0:y1, x0:x1] = GREY
    for x, y, bw, bh in person_boxes:  # never paint over a labelled person
        x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(w, int(x + bw + 0.5)), min(h, int(y + bh + 0.5))
        im[y0:y1, x0:x1] = keep[y0:y1, x0:x1]
    cv2.imwrite(dst, im)

def keep_empty(name, p):
    return (zlib.crc32(name.encode()) % 10000) < p * 10000


# --ignore-mode and the list of frames that have ignore regions, filled in by main()
IGNORE_MODE = {"mode": "loss"}
EXCLUDE = set()  # (branch, output file name) of frames to leave out, from --exclude
MANIFEST = []


def excluded(out, name, s):
    """True if the frame <name> of branch <out> is on the --exclude list (counted in stats)."""
    if (os.path.basename(out.rstrip(os.sep)), name) in EXCLUDE:
        s["excluded"] += 1
        return True
    return False


def emit(out, split, prefix, src, w, h, persons, ignores, s):
    """Write one image and its labels. Boxes are (x, y, w, h) in pixels.
    Ignore regions are written to <out>/ignore/<split>/<name>.txt (YOLO format, class 0) in both modes;
    in mode 'grey' the image is also a grey-filled copy, otherwise every image is a symlink to the source."""
    stem, ext = os.path.splitext(os.path.basename(src))
    name = f"{prefix}_{stem}"
    if excluded(out, name, s):
        return
    if ignores and IGNORE_MODE["mode"] == "grey":
        dst = os.path.join(out, "images", split, name + ".jpg")
        grey_fill(src, dst, ignores, persons)
        s["grey_filled"] += 1
    else:
        dst = os.path.join(out, "images", split, name + ext)
        link(src, dst)
    lines = [l for l in (yolo_line(*b, w, h) for b in persons) if l]
    write_labels(os.path.join(out, "labels", split, name + ".txt"), lines)
    if ignores:
        ign = [l for l in (yolo_line(*b, w, h) for b in ignores) if l]
        write_labels(os.path.join(out, "ignore", split, name + ".txt"), ign)
        s["with_ignore"] += 1
        s["ignore_boxes"] += len(ign)
        MANIFEST.append({"split": split, "image": os.path.relpath(dst, out), "source": os.path.abspath(src),
                         "ignore_boxes": len(ign), "grey_filled": IGNORE_MODE["mode"] == "grey"})
    s["images"] += 1
    s["boxes"] += len(lines)
    s["empty"] += not lines


def add_nightowls(root, out, split, stats):
    name = NIGHTOWLS_SPLITS[split]
    ann = json.load(open(os.path.join(root, f"nightowls_{name}.json")))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    img_dir = os.path.join(root, "images", name)
    present = set(os.listdir(img_dir))
    persons, ignores = defaultdict(list), defaultdict(list)
    for a in ann["annotations"]:
        cname = cats.get(a["category_id"])
        if a.get("ignore", False) or cname == "ignore":
            ignores[a["image_id"]].append(a["bbox"])
        elif cname in NIGHTOWLS_PERSON:
            persons[a["image_id"]].append(a["bbox"])
    s = stats[f"nightowls_{split}"]
    for im in ann["images"]:
        fname = os.path.basename(im["file_name"])
        if fname not in present:
            continue
        emit(out, split, "nightowls", os.path.join(img_dir, fname), im["width"], im["height"],
             persons[im["id"]], ignores[im["id"]], s)


def add_flir(root, spectrum, out, split, stats):
    """FLIR ADAS v2: person boxes (category 1). Boxes flagged extra_info.reflection are dropped,
    boxes with specify_if_human_or_not = "spt" become ignore regions."""
    d = os.path.join(root, f"images_{spectrum}_{FLIR_SPLITS[split]}")
    c = json.load(open(os.path.join(d, "coco.json")))
    by_img = defaultdict(list)
    for a in c["annotations"]:
        by_img[a["image_id"]].append(a)
    s = stats[f"flir_{spectrum}_{split}"]
    for im in c["images"]:
        anns = by_img.get(im["id"]) or []
        if not anns:
            # frames without any annotation are kept as background,
            # except near-uniform ones (e.g. white first frames of a recording before auto-exposure)
            g = cv2.imread(os.path.join(d, im["file_name"]), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            if g is None or g.std() < BLANK_STD:
                s["skipped_unannotated"] += 1
                continue
        per, ign = [], []
        for a in anns:
            if a["category_id"] != FLIR_PERSON_ID:
                continue
            info = a.get("extra_info") or {}
            refl = str(info.get("reflection", "no")).lower()
            human = str(info.get("specify_if_human_or_not", "human")).lower()
            s["reflection_values"][refl] += 1
            s["human_values"][human] += 1
            if refl not in ("no", "none", "false", "0", ""):
                s["dropped_boxes"] += 1
            elif human != "human":
                ign.append(a["bbox"])
            else:
                per.append(a["bbox"])
        emit(out, split, "flir", os.path.join(d, im["file_name"]), im["width"], im["height"], per, ign, s)


def add_m3fd(root, modality, out, split, stats):
    """M3FD 4-channel TIFFs (visible + infrared, registered); one set of YOLO labels fits both.
    Frames come in several sizes; labels are normalized, so they are copied as they are."""
    img_dir, lbl_dir = os.path.join(root, split, "images"), os.path.join(root, split, "labels")
    s = stats[f"m3fd_{modality}_{split}"]
    for fname in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(fname)
        if ext.lower() not in (".tif", ".tiff"):
            continue
        if excluded(out, f"m3fd_{stem}", s):
            continue
        im = cv2.imread(os.path.join(img_dir, fname), cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] != 4:
            s["skipped_bad_image"] += 1
            continue
        if modality == "rgb":
            cv2.imwrite(os.path.join(out, "images", split, f"m3fd_{stem}.jpg"), im[..., :3],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            cv2.imwrite(os.path.join(out, "images", split, f"m3fd_{stem}.png"), im[..., 3])
        lines = []
        lbl = os.path.join(lbl_dir, stem + ".txt")
        if os.path.exists(lbl):
            for l in open(lbl):
                parts = l.split()
                if len(parts) == 5 and parts[0] == M3FD_PERSON_CLS:
                    lines.append("0 " + " ".join(parts[1:]))
        write_labels(os.path.join(out, "labels", split, f"m3fd_{stem}.txt"), lines)
        s["images"] += 1
        s["boxes"] += len(lines)


def add_bdd(root, out, split, stats, times, empty_keep):
    """BDD100K: 2018 per-image JSON labels <root>/100k/<split>/<name>.json (attributes.timeofday,
    frames[].objects[] with category and box2d), images anywhere under <root>/data/images_100k/100k/<split>/."""
    paths = {os.path.basename(p): p for p in
             glob.glob(os.path.join(root, "data", "images_100k", "100k", split, "**", "*.jpg"), recursive=True)}
    s = stats[f"bdd_{split}"]
    for jf in sorted(glob.glob(os.path.join(root, "100k", split, "*.json"))):
        d = json.load(open(jf))
        if d.get("attributes", {}).get("timeofday") not in times:
            continue
        img = paths.get(os.path.splitext(os.path.basename(jf))[0] + ".jpg")
        if img is None:
            s["missing_image"] += 1
            continue
        per = []
        for fr in d.get("frames", [d]):
            for o in fr.get("objects", fr.get("labels", [])):
                b = o.get("box2d")
                if o.get("category") in BDD_PERSON and b:
                    per.append((b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]))
        if not per and not keep_empty(os.path.basename(img), empty_keep):
            continue
        emit(out, split, "bdd", img, 1280, 720, per, [], s)


def add_crowdhuman(root, out, split, stats):
    """CrowdHuman: annotation_<split>.odgt, <split>/Images/<ID>.jpg; person = visible box (vbox),
    mask and ignore-flagged boxes (full box) are grey-filled."""
    s = stats[f"crowdhuman_{split}"]
    for line in open(os.path.join(root, f"annotation_{split}.odgt")):
        r = json.loads(line)
        p = os.path.join(root, split, "Images", r["ID"] + ".jpg")
        if not os.path.exists(p):
            s["missing_image"] += 1
            continue
        h, w = cv2.imread(p, cv2.IMREAD_GRAYSCALE).shape[:2]
        per, ign = [], []
        for g in r["gtboxes"]:
            if g["tag"] == "mask" or g.get("extra", {}).get("ignore"):
                ign.append(g["fbox"])
            elif g["tag"] == "person":
                per.append(g["vbox"])
        emit(out, split, "crowdhuman", p, w, h, per, ign, s)


def add_camel(root, modality, out, stats, step, empty_keep):
    """CAMEL: seqNN/{vis,ir}/<frame>.jpg, seqNN/{vis,ir}.txt with <frame> <track> <class> x y w h;
    class 1 = person. Train only; every step-th frame."""
    mod = "vis" if modality == "rgb" else "ir"
    s = stats[f"camel_{modality}_train"]
    for seq in sorted(glob.glob(os.path.join(root, "seq*"))):
        ann, img_dir = os.path.join(seq, f"{mod}.txt"), os.path.join(seq, mod)
        if not (os.path.exists(ann) and os.path.isdir(img_dir)):
            continue
        boxes = defaultdict(list)
        for line in open(ann, errors="ignore"):
            p = line.replace("\r", "").split()
            if len(p) >= 7 and p[2] == CAMEL_PERSON_CLS:
                boxes[int(float(p[0]))].append(tuple(float(v) for v in p[3:7]))
        if not boxes:
            continue
        files = sorted((int(os.path.splitext(f)[0]), f) for f in os.listdir(img_dir)
                       if f.lower().endswith((".jpg", ".png")) and os.path.splitext(f)[0].isdigit())
        if not files:
            continue
        h, w = cv2.imread(os.path.join(img_dir, files[0][1])).shape[:2]
        tag = os.path.basename(seq)
        for idx, f in files[::step]:
            src = os.path.join(img_dir, f)
            per = boxes.get(idx, [])
            if not per and not keep_empty(f"{tag}_{f}", empty_keep):
                continue
            stem, ext = os.path.splitext(f)
            name = f"camel_{tag}_{stem}"
            if excluded(out, name, s):
                continue
            link(src, os.path.join(out, "images", "train", name + ext))
            lines = [l for l in (yolo_line(*b, w, h) for b in per) if l]
            write_labels(os.path.join(out, "labels", "train", name + ".txt"), lines)
            s["images"] += 1
            s["boxes"] += len(lines)
            s["empty"] += not lines


def add_zut(root, out, stats, val_country, empty_keep, no_background=False):
    """ZUT FIR ADAS: <country>/<route>/<recording>/annotations/*.jpg + YOLO .txt (640x480).
    Person = Pedestrian, Occluded, Cyclist, Motorcyclist, Scooterist; Body-parts and Unknowns are
    grey-filled; Baby_carriage and Pets are dropped. One country is val."""
    w, h = ZUT_SIZE
    for jpg in sorted(glob.glob(os.path.join(root, "*", "*", "*", "annotations", "*.jpg"))):
        country = os.path.relpath(jpg, root).split(os.sep)[0]
        split = "val" if country == val_country else "train"
        s = stats[f"zut_{split}"]
        per, ign = [], []
        lbl = os.path.splitext(jpg)[0] + ".txt"
        if os.path.exists(lbl):
            for l in open(lbl):
                p = l.split()
                if len(p) < 5 or p[0] not in ZUT_PERSON | ZUT_IGNORE:
                    continue
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                box = ((cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h)
                (per if p[0] in ZUT_PERSON else ign).append(box)
        if not per and not ign and not keep_empty(jpg, empty_keep):
            continue
        if not per and no_background:
            s["excluded"] += 1
            continue
        emit(out, split, "zut", jpg, w, h, per, ign, s)


def write_yaml(out_root, modality):
    with open(os.path.join(out_root, f"{modality}.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(os.path.join(out_root, modality))}\n"
                "train: images/train\nval: images/val\n\nnc: 1\nnames: [\"person\"]\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nightowls", required=True)
    p.add_argument("--flir", required=True)
    p.add_argument("--bdd")
    p.add_argument("--bdd-time", default="night", help="comma list of BDD100K timeofday values")
    p.add_argument("--crowdhuman")
    p.add_argument("--camel")
    p.add_argument("--camel-step", type=int, default=10)
    p.add_argument("--zut")
    p.add_argument("--zut-val-country", default="Lithuania")
    p.add_argument("--zut-no-background", action="store_true",
                   help="drop ZUT frames without labelled people (counted as excluded)")
    p.add_argument("--m3fd")
    p.add_argument("--empty-keep", type=float, default=0.05,
                   help="share of frames without people kept from ZUT, BDD100K and CAMEL")
    p.add_argument("--ignore-mode", choices=("loss", "grey"), default="loss",
                   help="loss: keep images as they are, ignore boxes only in ignore/; grey: also grey-fill them")
    p.add_argument("--exclude", help="CSV with columns branch,name: frames to leave out")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.exclude:
        import csv
        for r in csv.DictReader(open(args.exclude)):
            name = os.path.splitext(r["name"])[0]
            # M3FD labels are shared by both branches
            for b in (("rgb", "ir") if name.startswith("m3fd_") else (r["branch"],)):
                EXCLUDE.add((b, name))
        print(f"excluding {len(EXCLUDE)} frames listed in {args.exclude}", flush=True)
    IGNORE_MODE["mode"] = args.ignore_mode

    stats = defaultdict(lambda: {"images": 0, "boxes": 0, "empty": 0, "with_ignore": 0, "ignore_boxes": 0,
                                 "grey_filled": 0, "dropped_boxes": 0,
                                 "skipped_unannotated": 0, "skipped_bad_image": 0, "missing_image": 0, "excluded": 0,
                                 "reflection_values": Counter(), "human_values": Counter()})
    for modality in ("rgb", "ir"):
        mod_dir = os.path.join(args.out, modality)
        if os.path.isdir(mod_dir):
            shutil.rmtree(mod_dir)
        for split in ("train", "val"):
            os.makedirs(os.path.join(mod_dir, "images", split))
            os.makedirs(os.path.join(mod_dir, "labels", split))
            os.makedirs(os.path.join(mod_dir, "ignore", split))
            print(f"{modality} {split} ...", flush=True)
            if modality == "rgb":
                add_nightowls(args.nightowls, mod_dir, split, stats)
                add_flir(args.flir, "rgb", mod_dir, split, stats)
                if args.bdd:
                    add_bdd(args.bdd, mod_dir, split, stats, set(args.bdd_time.split(",")), args.empty_keep)
                if args.crowdhuman:
                    add_crowdhuman(args.crowdhuman, mod_dir, split, stats)
            else:
                add_flir(args.flir, "thermal", mod_dir, split, stats)
            if args.m3fd:
                add_m3fd(args.m3fd, modality, mod_dir, split, stats)
        if args.camel:
            add_camel(args.camel, modality, mod_dir, stats, args.camel_step, args.empty_keep)
        if args.zut and modality == "ir":
            add_zut(args.zut, mod_dir, stats, args.zut_val_country, args.empty_keep, args.zut_no_background)
        write_yaml(args.out, modality)

    summary = {k: {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in v.items()}
               for k, v in stats.items()}
    summary["_args"] = vars(args)
    with open(os.path.join(args.out, "ignore_manifest.json"), "w") as f:
        json.dump(MANIFEST, f, indent=1)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for k, v in summary.items():
        if k.startswith("_"):
            continue
        print(f"{k:22s} images {v['images']:6d}  boxes {v['boxes']:7d}  empty {v['empty']:5d}  "
              f"with_ignore {v['with_ignore']:5d}  grey_filled {v['grey_filled']:5d}  dropped {v['dropped_boxes']:4d}  "
              f"skipped_unannotated {v['skipped_unannotated']:4d}  missing {v['missing_image']:3d}  "
              f"excluded {v['excluded']:3d}")
        if v["reflection_values"]:
            print(f"{'':22s} reflection {v['reflection_values']}  human {v['human_values']}")


if __name__ == "__main__":
    main()
