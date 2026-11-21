#!/usr/bin/env python3
"""
PART 3 — EVALUATION: score a trained model on the UA-DETRAC test split.

Reports
  * mAP@0.5, mAP@0.5:0.95 (COCO-style) and AP@0.7 — the IoU threshold the
    official UA-DETRAC detection benchmark uses for vehicles.
  * Class-agnostic AP@0.5 / AP@0.7 / AP@0.5:0.95: every vehicle is treated as one
    class (labels and predictions mapped to "vehicle", agnostic NMS), which is
    how the official UA-DETRAC benchmark scores detection. AP70_agnostic is the
    number to compare against published UA-DETRAC results.
  * Per-class AP (car / bus / van / others).
  * Per-weather breakdown (sunny / cloudy / rainy / night) using sequences.csv.
  * Inference speed (ms per image).
  * A few annotated test images for a visual sanity check.

Results are saved to <out>/metrics.json and <out>/summary.csv so baseline and
later runs (distillation, new models) can be compared side by side.

Usage
  python evaluate.py --weights runs/detrac/baseline/weights/best.pt
  python evaluate.py --weights best.pt --split val --no-weather
  python evaluate.py --weights best.pt --no-agnostic   # skip the extra single-class pass
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from common import DEFAULT_OUT

AP70_INDEX = 4  # Ultralytics evaluates IoU 0.50,0.55,...,0.95 -> index 4 is 0.70


def read_yaml_names(yaml_path: Path) -> tuple[Path, dict]:
    import yaml
    cfg = yaml.safe_load(yaml_path.read_text())
    return Path(cfg["path"]), cfg


def run_val(model, data: str, split: str, args, name: str, n_images: int) -> dict:
    m = model.val(data=data, split=split, imgsz=args.imgsz, batch=args.batch,
                  conf=0.001, iou=0.7, device=args.device, plots=(name == "all"),
                  project=args.out, name=f"val_{name}", exist_ok=True, verbose=False)
    box = m.box
    all_ap = box.all_ap  # shape (n_classes_present, 10)
    names = m.names
    per_class = {}
    for i, c in enumerate(box.ap_class_index):
        per_class[names[int(c)]] = {
            "AP50": float(all_ap[i, 0]),
            "AP70": float(all_ap[i, AP70_INDEX]),
            "AP50_95": float(all_ap[i].mean()),
        }
    return {
        "subset": name,
        "images": n_images,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP70": float(all_ap[:, AP70_INDEX].mean()) if len(all_ap) else 0.0,
        "mAP50_95": float(box.map),
        "per_class": per_class,
        "speed_ms": {k: round(v, 2) for k, v in m.speed.items()},
    }


def run_val_agnostic(model, data: str, split: str, args, name: str) -> dict:
    """Class-agnostic pass: single_cls=True maps every GT label and prediction to one
    class and turns on agnostic NMS, so a bus predicted as a van still counts as a hit."""
    m = model.val(data=data, split=split, imgsz=args.imgsz, batch=args.batch,
                  conf=0.001, iou=0.7, device=args.device, single_cls=True, plots=False,
                  project=args.out, name=f"val_{name}_agnostic", exist_ok=True, verbose=False)
    box = m.box
    all_ap = box.all_ap  # shape (1, 10) — a single "vehicle" class
    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "AP50": float(box.map50),
        "AP70": float(all_ap[:, AP70_INDEX].mean()) if len(all_ap) else 0.0,
        "AP50_95": float(box.map),
    }


def evaluate_subset(model, data: str, split: str, args, name: str, n_images: int) -> dict:
    r = run_val(model, data, split, args, name, n_images)
    if not args.no_agnostic:
        r["agnostic"] = run_val_agnostic(model, data, split, args, name)
    return r


def weather_subsets(ds_root: Path, cfg: dict, split: str, out: Path) -> dict[str, tuple[str, int]]:
    """Build one temporary dataset yaml per weather condition (image list files)."""
    meta = ds_root / "sequences.csv"
    if not meta.exists():
        return {}
    with open(meta) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    img_dir = ds_root / "images" / split
    subsets = {}
    for weather in sorted({r["weather"] for r in rows}):
        seqs = {r["sequence"] for r in rows if r["weather"] == weather}
        imgs = sorted(p for p in img_dir.glob("*.jpg") if p.name.rsplit("_img", 1)[0] in seqs)
        if not imgs:
            continue
        lst = out / f"{split}_{weather}.txt"
        lst.write_text("\n".join(str(p.resolve()) for p in imgs))
        ycfg = out / f"{split}_{weather}.yaml"
        names = "\n".join(f"  {k}: {v}" for k, v in cfg["names"].items())
        ycfg.write_text(f"path: {ds_root.resolve().as_posix()}\n"
                        f"train: {lst.resolve().as_posix()}\nval: {lst.resolve().as_posix()}\n"
                        f"{split}: {lst.resolve().as_posix()}\nnames:\n{names}\n")
        subsets[weather] = (str(ycfg), len(imgs))
    return subsets


def save_samples(model, ds_root: Path, split: str, out: Path, n: int, imgsz: int, device) -> None:
    imgs = sorted((ds_root / "images" / split).glob("*.jpg"))
    if not imgs or n <= 0:
        return
    pick = random.Random(0).sample(imgs, min(n, len(imgs)))
    model.predict(pick, imgsz=imgsz, conf=0.25, device=device, save=True,
                  project=str(out), name="samples", exist_ok=True, verbose=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a YOLO model on UA-DETRAC.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(Path(DEFAULT_OUT) / "dataset.yaml"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="eval/baseline", help="Where to write metrics + plots")
    ap.add_argument("--no-weather", action="store_true", help="Skip per-weather breakdown")
    ap.add_argument("--no-agnostic", action="store_true",
                    help="Skip the class-agnostic (single 'vehicle' class) pass")
    ap.add_argument("--samples", type=int, default=12, help="Annotated sample images to save")
    args = ap.parse_args()

    from ultralytics import YOLO

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ds_root, cfg = read_yaml_names(Path(args.data))
    model = YOLO(args.weights)

    n_all = len(list((ds_root / "images" / args.split).glob("*.jpg")))
    results = [evaluate_subset(model, args.data, args.split, args, "all", n_all)]
    if not args.no_weather:
        for weather, (ycfg, n) in weather_subsets(ds_root, cfg, args.split, out).items():
            results.append(evaluate_subset(model, ycfg, args.split, args, weather, n))
    agn = not args.no_agnostic

    save_samples(model, ds_root, args.split, out, args.samples, args.imgsz, args.device)

    # --- save ----------------------------------------------------------------------
    report = {"weights": str(Path(args.weights).resolve()), "data": args.data,
              "split": args.split, "imgsz": args.imgsz, "results": results}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        header = ["subset", "images", "precision", "recall", "mAP50", "mAP70", "mAP50_95"]
        if agn:
            header += ["AP50_agnostic", "AP70_agnostic", "AP50_95_agnostic"]
        w.writerow(header + ["inference_ms"])
        for r in results:
            row = [r["subset"], r["images"], f"{r['precision']:.4f}", f"{r['recall']:.4f}",
                   f"{r['mAP50']:.4f}", f"{r['mAP70']:.4f}", f"{r['mAP50_95']:.4f}"]
            if agn:
                a = r["agnostic"]
                row += [f"{a['AP50']:.4f}", f"{a['AP70']:.4f}", f"{a['AP50_95']:.4f}"]
            w.writerow(row + [r["speed_ms"].get("inference")])

    # --- print ---------------------------------------------------------------------
    print(f"\n=== UA-DETRAC {args.split} — {Path(args.weights).name} ===")
    agn_hdr = f"{'AP70-agn':>10}" if agn else ""
    print(f"{'subset':<10}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP70':>8}{'mAP50-95':>10}"
          f"{agn_hdr}{'ms/img':>8}")
    for r in results:
        agn_val = f"{r['agnostic']['AP70']:10.3f}" if agn else ""
        print(f"{r['subset']:<10}{r['precision']:8.3f}{r['recall']:8.3f}{r['mAP50']:8.3f}"
              f"{r['mAP70']:8.3f}{r['mAP50_95']:10.3f}{agn_val}"
              f"{r['speed_ms'].get('inference', 0):8.1f}")
    if agn:
        a = results[0]["agnostic"]
        print(f"\nClass-agnostic (all, single 'vehicle' class): AP50={a['AP50']:.3f}  "
              f"AP70={a['AP70']:.3f}  AP50-95={a['AP50_95']:.3f}  "
              f"P={a['precision']:.3f}  R={a['recall']:.3f}")
    print("\nPer-class (all):")
    for c, v in results[0]["per_class"].items():
        print(f"  {c:<8} AP50={v['AP50']:.3f}  AP70={v['AP70']:.3f}  AP50-95={v['AP50_95']:.3f}")
    print(f"\nSaved: {out / 'metrics.json'}, {out / 'summary.csv'}, sample images in {out / 'samples'}")


if __name__ == "__main__":
    main()
