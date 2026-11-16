#!/usr/bin/env python3
"""
PART 1 — DATA PROCESSING: convert UA-DETRAC to Ultralytics YOLO format.

What it does
  * Splits the 60 official TRAIN sequences into train / val *by sequence*
    (consecutive frames are near-duplicates, so a random frame split would leak).
    Val is stratified by weather so night/rainy scenes appear in both.
  * Uses the 40 official TEST sequences as the held-out test set.
  * Keeps every Nth frame (--train-stride / --test-stride) to cut redundancy.
  * Blacks out each sequence's "ignored regions" (unlabeled distant traffic) so
    the model isn't penalised for detecting cars that have no label.
  * Writes images/, labels/, dataset.yaml and sequences.csv (metadata used by
    evaluate.py for the per-weather breakdown).

Output layout
  <out>/images/{train,val,test}/MVI_20011_img00001.jpg
  <out>/labels/{train,val,test}/MVI_20011_img00001.txt   (class xc yc w h, normalised)
  <out>/dataset.yaml
  <out>/sequences.csv

Usage
  python prepare_data.py --root D:\\vehicle_tracking\\dataset --out D:\\vehicle_tracking\\yolo_detrac
  python prepare_data.py --single-class          # one 'vehicle' class instead of car/bus/van/others
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

from common import (ANN_DIRS, CLASS_TO_ID, CLASSES, DEFAULT_OUT, DEFAULT_ROOT,
                    IMAGE_DIR, find_dir, frame_number, parse_sequence)


def choose_val(train_seqs: list[dict], val_frac: float, seed: int) -> set[str]:
    """Pick validation sequences, stratified by weather."""
    rng = random.Random(seed)
    by_weather = defaultdict(list)
    for s in train_seqs:
        by_weather[s["weather"]].append(s["name"])
    val = set()
    for names in by_weather.values():
        names = sorted(names)
        rng.shuffle(names)
        k = max(1, round(len(names) * val_frac)) if len(names) > 1 else 0
        val.update(names[:k])
    if not val and len(train_seqs) > 1:  # guarantee a non-empty val split
        val.add(sorted(s["name"] for s in train_seqs)[-1])
    return val


def convert_sequence(seq: dict, split: str, img_dir: Path, out: Path,
                     stride: int, mask: bool, single_class: bool) -> dict:
    """Write images + YOLO labels for one sequence. Runs in a worker process."""
    out_img = out / "images" / split
    out_lbl = out / "labels" / split
    frames = sorted(img_dir.glob("img*.jpg"))[::stride]
    n_boxes, cls_counts = 0, Counter()

    for img_path in frames:
        stem = f"{seq['name']}_{img_path.stem}"
        dst = out_img / f"{stem}.jpg"

        if mask and seq["ignored"]:
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            for l, t, bw, bh in seq["ignored"]:
                cv2.rectangle(img, (int(l), int(t)), (int(l + bw), int(t + bh)), (0, 0, 0), -1)
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            shutil.copyfile(img_path, dst)
            h, w = 540, 960  # all UA-DETRAC frames are 960x540

        lines = []
        for vtype, l, t, bw, bh, _tid in seq["frames"].get(frame_number(img_path), []):
            # clip to image bounds
            x1, y1 = max(0.0, l), max(0.0, t)
            x2, y2 = min(float(w), l + bw), min(float(h), t + bh)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            cls = 0 if single_class else CLASS_TO_ID.get(vtype, CLASS_TO_ID["others"])
            lines.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            cls_counts[vtype] += 1
        (out_lbl / f"{stem}.txt").write_text("\n".join(lines))
        n_boxes += len(lines)

    return {"sequence": seq["name"], "split": split, "weather": seq["weather"],
            "camera_state": seq["camera_state"], "n_images": len(frames),
            "n_boxes": n_boxes, "n_ignored_regions": len(seq["ignored"]),
            **{f"n_{c}": cls_counts.get(c, 0) for c in CLASSES}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert UA-DETRAC to YOLO format.")
    ap.add_argument("--root", default=DEFAULT_ROOT, help="UA-DETRAC root folder")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output folder for the YOLO dataset")
    ap.add_argument("--val-frac", type=float, default=0.15, help="Fraction of train sequences used for val")
    ap.add_argument("--train-stride", type=int, default=5, help="Keep every Nth frame in train/val")
    ap.add_argument("--test-stride", type=int, default=5, help="Keep every Nth frame in test (1 = all)")
    ap.add_argument("--no-mask", action="store_true", help="Don't black out ignored regions")
    ap.add_argument("--single-class", action="store_true", help="Merge all vehicle types into 'vehicle'")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="Delete existing output folder first")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    if out.exists() and args.overwrite:
        shutil.rmtree(out)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    image_root = find_dir(root, IMAGE_DIR)

    # --- parse annotations & assign splits ------------------------------------------
    print("Parsing annotations...")
    seqs = {s: [parse_sequence(p) for p in sorted(find_dir(root, d).glob("*.xml"))]
            for s, d in ANN_DIRS.items()}
    val_names = choose_val(seqs["train"], args.val_frac, args.seed)

    jobs = []
    for official_split, seq_list in seqs.items():
        for seq in seq_list:
            img_dir = image_root / seq["name"]
            if not img_dir.is_dir():
                print(f"  ! no image folder for {seq['name']}, skipping")
                continue
            if official_split == "test":
                split, stride = "test", args.test_stride
            else:
                split = "val" if seq["name"] in val_names else "train"
                stride = args.train_stride
            jobs.append((seq, split, img_dir, out, stride, not args.no_mask, args.single_class))

    # --- convert in parallel ----------------------------------------------------------
    print(f"Converting {len(jobs)} sequences with {args.workers} workers...")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(convert_sequence, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            print(f"  [{i:3d}/{len(jobs)}] {r['sequence']:<10} {r['split']:<5} "
                  f"{r['n_images']:5d} imgs {r['n_boxes']:6d} boxes")
    rows.sort(key=lambda r: (r["split"], r["sequence"]))

    # --- metadata + dataset.yaml ------------------------------------------------------
    with open(out / "sequences.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    names = ["vehicle"] if args.single_class else CLASSES
    yaml = [f"path: {out.resolve().as_posix()}",
            "train: images/train", "val: images/val", "test: images/test",
            f"nc: {len(names)}", "names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "dataset.yaml").write_text("\n".join(yaml) + "\n")

    # --- summary ----------------------------------------------------------------------
    print("\nSplit summary:")
    for split in ("train", "val", "test"):
        sr = [r for r in rows if r["split"] == split]
        weathers = Counter(r["weather"] for r in sr)
        print(f"  {split:<5} {len(sr):3d} seqs  {sum(r['n_images'] for r in sr):7,d} imgs  "
              f"{sum(r['n_boxes'] for r in sr):8,d} boxes  {dict(weathers)}")
    print(f"\nDataset written to {out}\nNext: python train.py --data {out / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
