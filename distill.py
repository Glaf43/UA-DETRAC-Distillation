#!/usr/bin/env python3
"""
PART 5 — KNOWLEDGE DISTILLATION: train a small student (default yolo26s) with
guidance from a larger teacher already trained on UA-DETRAC (part 2).

Ultralytics matches the three neck feature maps that feed the Detect head
(score-weighted L2 loss, 1x1-conv projector for channel differences). Only the
student is saved, so inference cost is unchanged. Training logs gain a dis_loss
column.

Teacher requirements
  * an Ultralytics .pt with a YOLO26 Detect head (YOLOv8 / YOLO11 teachers fail),
  * features at the same strides as the student (8 / 16 / 32),
  * trained on this dataset with the same classes.
Recommended pairs (Ultralytics): n <- s, s <- m, m <- x, l <- x.

Usage
  python distill.py --teacher runs/detrac/yolo26m/weights/best.pt
  python distill.py --teacher teacher.pt --student yolo26n.pt --dis 8 --name n_from_s
  python distill.py --teacher teacher.pt --check     # 1 short epoch on 1% of data: does the pair work?
Then score the student with part 3:
  python evaluate.py --weights runs/detrac/s_distilled/weights/best.pt --out eval/yolo26s_distilled
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_OUT


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill a YOLO26 teacher into a smaller student.")
    ap.add_argument("--teacher", required=True, help="Teacher weights trained on UA-DETRAC (part 2)")
    ap.add_argument("--student", default="yolo26s.pt", help="Student start weights (COCO-pretrained)")
    ap.add_argument("--data", default=str(Path(DEFAULT_OUT) / "dataset.yaml"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto (teacher also uses GPU memory)")
    ap.add_argument("--dis", type=float, default=6.0, help="Distillation loss weight")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default=None, help="ram / disk / None")
    ap.add_argument("--project", default="runs/detrac")
    ap.add_argument("--name", default="s_distilled")
    ap.add_argument("--resume", action="store_true", help="Resume <project>/<name>/weights/last.pt")
    ap.add_argument("--check", action="store_true",
                    help="Compatibility test: 1 epoch on 1%% of the data, then exit")
    args = ap.parse_args()

    from ultralytics import YOLO

    teacher = Path(args.teacher)
    if not teacher.exists():
        raise SystemExit(f"Teacher weights not found: {teacher}")

    if args.resume:  # the teacher is rebuilt from the distill_model path stored in the checkpoint
        last = Path(args.project) / args.name / "weights" / "last.pt"
        YOLO(str(last)).train(resume=True)
        return

    kw = dict(data=args.data, imgsz=args.imgsz, batch=args.batch, device=args.device,
              workers=args.workers, distill_model=str(teacher), dis=args.dis,
              project=args.project, exist_ok=True)
    if args.cache:
        kw["cache"] = args.cache
    if args.check:
        kw.update(epochs=1, fraction=0.01, name=f"{args.name}_check", plots=False, val=False)
    else:
        kw.update(epochs=args.epochs, name=args.name)

    YOLO(args.student).train(**kw)

    if args.check:
        csv_path = Path(args.project) / f"{args.name}_check" / "results.csv"
        msg = "Pair works: training ran with distillation enabled."
        if csv_path.exists():
            head = csv_path.read_text().splitlines()
            cols = [c.strip() for c in head[0].split(",")]
            dis_col = next((i for i, c in enumerate(cols) if "dis" in c), None)
            if dis_col is not None and len(head) > 1:
                val = float(head[-1].split(",")[dis_col])
                msg += f" dis_loss={val:.4f}" + ("" if val > 0 else
                                                " (zero — check the teacher/data match)")
        print("\n" + msg)
    else:
        out = Path(args.project) / args.name / "weights" / "best.pt"
        print(f"\nStudent saved to {out}\nScore it: python evaluate.py --weights {out} "
              f"--out eval/{args.name}")


if __name__ == "__main__":
    main()
