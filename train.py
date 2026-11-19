"""Train YOLO26 - standard backbone by default, DINOv3 backbone with --backbone dinov3.

Standard YOLO (default; starts from COCO-pretrained yolo26{scale}.pt):
  python train.py --data DETRAC.yaml --scale l --epochs 80

DINOv3 backbone (two-stage recipe):
  stage 1: freeze the ViT, train adapter + neck + head        (fast, stable)
  stage 2: unfreeze, fine-tune everything with ViT LR x 0.1   (best accuracy)
  python train.py --data DETRAC.yaml --scale l --backbone dinov3 --epochs1 30 --epochs2 50
  python train.py --data DETRAC.yaml --backbone dinov3 --stage2-only --epochs2 80   # skip frozen stage

Tip: give both runs the same total epochs, imgsz and batch for a fair comparison.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def train_standard(a, common):
    """Plain YOLO with its own CNN backbone - Ultralytics' default recipe."""
    src = f"yolo{a.version}{a.scale}.yaml" if a.scratch else f"yolo{a.version}{a.scale}.pt"
    model = YOLO(src)
    model.train(epochs=a.epochs, name=f"yolo{a.version}{a.scale}", **common)


def train_dinov3(a, common):
    """YOLO26 with a DINOv3 ViT backbone - two-stage fine-tuning."""
    import dinov3_yolo  # noqa: F401  (registers DINOv3 / SimpleFeaturePyramid; needs `transformers`)
    from dinov3_yolo import make_trainer

    # "yolo26-dinov3.yaml" + scale "l" -> "yolo26l-dinov3.yaml" (Ultralytics reads the scale from the name)
    cfg = Path(a.cfg)
    cfg_scaled = str(cfg.with_name(cfg.name.replace("yolo26", f"yolo26{a.scale}", 1)))

    vit_common = dict(
        optimizer="AdamW",  # ViTs fine-tune poorly with SGD at YOLO's default lr0=0.01
        weight_decay=0.05,
        warmup_epochs=3,
        warmup_bias_lr=0.0,
        cos_lr=True,
        **common,
    )

    model = YOLO(cfg_scaled)
    weights = None

    if not a.stage2_only:
        # freeze=1 freezes layer model.0 = the DINOv3 ViT; adapter (model.1) + neck + head train.
        model.train(epochs=a.epochs1, lr0=a.lr, freeze=1, name=f"yolo26{a.scale}-dinov3_stage1", **vit_common)
        weights = Path(model.trainer.best)

    if a.epochs2 > 0:
        if weights is not None:
            model = YOLO(str(weights))
        model.train(
            epochs=a.epochs2,
            lr0=a.lr * 0.5 if weights else a.lr,
            trainer=make_trainer(a.vit_lr_mult),
            name=f"yolo26{a.scale}-dinov3_stage2",
            **vit_common,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Ultralytics dataset yaml")
    ap.add_argument("--backbone", default="yolo", choices=["yolo", "dinov3"], help="yolo = standard (default)")
    ap.add_argument("--scale", default="l", choices="nsmlx", help="model scale")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="e.g. 0, 0,1 or cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--project", default="runs/dinov3_yolo26")

    std = ap.add_argument_group("standard YOLO (--backbone yolo)")
    std.add_argument("--version", default="26", help="YOLO version, e.g. 26 or 11")
    std.add_argument("--epochs", type=int, default=80)
    std.add_argument("--scratch", action="store_true", help="train from scratch instead of COCO weights")

    vit = ap.add_argument_group("DINOv3 backbone (--backbone dinov3)")
    vit.add_argument("--cfg", default=str(HERE / "yolo26-dinov3.yaml"))
    vit.add_argument("--epochs1", type=int, default=30, help="frozen-ViT epochs")
    vit.add_argument("--epochs2", type=int, default=50, help="full fine-tune epochs")
    vit.add_argument("--lr", type=float, default=1e-3, help="AdamW lr for neck/head")
    vit.add_argument("--vit-lr-mult", type=float, default=0.1, help="ViT lr = lr * this in stage 2")
    vit.add_argument("--stage2-only", action="store_true")
    a = ap.parse_args()

    common = dict(
        data=a.data,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        project=a.project,
        amp=True,
    )

    if a.backbone == "dinov3":
        train_dinov3(a, common)
    else:
        train_standard(a, common)


if __name__ == "__main__":  # required on Windows (DataLoader workers spawn new processes)
    main()
