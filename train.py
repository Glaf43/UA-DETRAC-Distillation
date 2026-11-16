#!/usr/bin/env python3
"""
PART 2 — MODEL TRAINING: fine-tune an Ultralytics YOLO model on UA-DETRAC.

Starts from COCO-pretrained weights (COCO already knows car/bus/truck, so it
converges fast). Default is YOLO26-s at 960 px — UA-DETRAC frames are 960x540,
so training at native width keeps small, distant vehicles visible.

Usage
  python train.py --data D:\\vehicle_tracking\\yolo_detrac\\dataset.yaml
  python train.py --model yolo26n.pt --epochs 30 --batch 32      # faster / smaller
  python train.py --model yolo26m.pt --name yolo26m_baseline      # bigger
  python train.py --resume runs/detrac/baseline/weights/last.pt   # continue a stopped run

Outputs (Ultralytics default): <project>/<name>/weights/best.pt, results.csv, plots
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_OUT


def main() -> None:
    ap = argparse.ArgumentParser(description="Train YOLO on UA-DETRAC.")
    ap.add_argument("--data", default=str(Path(DEFAULT_OUT) / "dataset.yaml"))
    ap.add_argument("--model", default="yolo26s.pt",
                    help="Any Ultralytics detection weights, e.g. yolo26n/s/m/l/x.pt or yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto-fit GPU memory")
    ap.add_argument("--device", default="0", help="'0', '0,1', or 'cpu'")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=15, help="Early-stop after N epochs w/o val gain")
    ap.add_argument("--project", default="runs/detrac")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--cache", default="false", choices=["false", "ram", "disk"],
                    help="Cache decoded images (ram is fastest if you have the memory)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", help="Path to last.pt to resume an interrupted run")
    args = ap.parse_args()

    from ultralytics import YOLO

    if args.resume:
        YOLO(args.resume).train(resume=True)
        return

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        cache=False if args.cache == "false" else args.cache,
        seed=args.seed,
        deterministic=True,
        exist_ok=False,
        plots=True,
        # Augmentation: Ultralytics defaults (mosaic, HSV, flip-LR) suit fixed
        # traffic cameras. No vertical flip — cars are never upside-down.
        fliplr=0.5,
        flipud=0.0,
    )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\nBest weights: {best}\nNext: python evaluate.py --weights {best} --data {args.data}")


if __name__ == "__main__":
    main()
