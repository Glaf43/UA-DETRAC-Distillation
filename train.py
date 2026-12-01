"""Train YOLO26 - standard backbone by default, DINOv3 backbone with --backbone dinov3.

Standard YOLO (default; starts from COCO-pretrained yolo26{scale}.pt):
  python train.py --data DETRAC.yaml --scale l --epochs 80

DINOv3 backbone (two-stage recipe):
  stage 1: freeze the ViT, train adapter + neck + head        (fast, stable)
  stage 2: unfreeze, fine-tune everything with ViT LR x 0.1   (best accuracy)
  python train.py --data DETRAC.yaml --scale l --backbone dinov3 --epochs1 30 --epochs2 50
  python train.py --data DETRAC.yaml --backbone dinov3 --stage2-only --epochs2 80   # skip frozen stage

Resume after an interruption (Spot VM preempted, SSH dropped, Kaggle session limit, ...):
  re-run the exact same command with --resume added. For DINOv3 it figures out which stage to continue.

Quick smoke test on 5% of the data:
  python train.py --data DETRAC.yaml --scale s --epochs 1 --fraction 0.05

Tip: give both runs the same total epochs, imgsz and batch for a fair comparison.
Run folders are fixed (<project>/<run name>), so starting a run WITHOUT --resume overwrites a previous one.
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent


def run_state(run_dir: Path) -> str:
    """Return 'none' (never started), 'partial' (interrupted, resumable) or 'done' for a run folder."""
    last = run_dir / "weights" / "last.pt"
    if not last.exists():
        return "none"
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    # Ultralytics strips the optimizer from last.pt when training finishes normally.
    return "done" if ckpt.get("optimizer") is None else "partial"


def train_standard(a, common):
    """Plain YOLO with its own CNN backbone - Ultralytics' default recipe."""
    name = f"yolo{a.version}{a.scale}"
    run_dir = Path(common["project"]) / name

    if a.resume:
        state = run_state(run_dir)
        if state == "partial":
            YOLO(str(run_dir / "weights" / "last.pt")).train(resume=True)
            return
        if state == "done":
            print(f"{run_dir} already finished - nothing to resume.")
            return
        print(f"No interrupted run in {run_dir} - starting fresh.")

    src = f"yolo{a.version}{a.scale}.yaml" if a.scratch else f"yolo{a.version}{a.scale}.pt"
    YOLO(src).train(epochs=a.epochs, name=name, patience=a.patience, **common)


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
    name1, name2 = f"yolo26{a.scale}-dinov3_stage1", f"yolo26{a.scale}-dinov3_stage2"
    dir1, dir2 = Path(common["project"]) / name1, Path(common["project"]) / name2
    trainer2 = make_trainer(a.vit_lr_mult)
    run_stage1 = not a.stage2_only

    if a.resume:
        s1 = run_state(dir1) if run_stage1 else "done"
        s2 = run_state(dir2)
        if s2 == "done":
            print(f"{dir2} already finished - nothing to resume.")
            return
        if s2 == "partial":  # interrupted during stage 2
            YOLO(str(dir2 / "weights" / "last.pt")).train(resume=True, trainer=trainer2)
            return
        if s1 == "partial":  # interrupted during stage 1 -> finish it, then fall through to stage 2
            YOLO(str(dir1 / "weights" / "last.pt")).train(resume=True)
            run_stage1 = False
        elif s1 == "done":  # stage 1 finished, stage 2 never started
            run_stage1 = False
        else:
            print("No interrupted DINOv3 run found - starting fresh.")

    if run_stage1:
        # freeze=1 freezes layer model.0 = the DINOv3 ViT; adapter (model.1) + neck + head train.
        YOLO(cfg_scaled).train(epochs=a.epochs1, lr0=a.lr, freeze=1, name=name1, **vit_common)

    if a.epochs2 > 0:
        best1 = dir1 / "weights" / "best.pt"
        from_stage1 = not a.stage2_only and best1.exists()
        model = YOLO(str(best1)) if from_stage1 else YOLO(cfg_scaled)
        model.train(
            epochs=a.epochs2,
            lr0=a.lr * 0.5 if from_stage1 else a.lr,
            patience=a.patience,  # early stop stage 2 only; stage 1 keeps its full cosine schedule
            trainer=trainer2,
            name=name2,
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
    ap.add_argument("--project", default="runs", help="output folder")
    ap.add_argument("--fraction", type=float, default=1.0, help="train on this fraction of the train set")
    ap.add_argument("--cache", default=None, choices=["ram", "disk"], help="cache images to speed up loading")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run (same command + --resume)")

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

    ap.add_argument("--patience", type=int, default=100, help="early stop after N epochs without val improvement (stage 2 for DINOv3)")
    ap.add_argument("--close-mosaic", type=int, default=10, help="turn off mosaic for the last N epochs")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    common = dict(
        data=a.data,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        close_mosaic=a.close_mosaic,
        seed=a.seed,
        deterministic=False,  # True is slower on GPU and can't be enforced for every op
        project=str(Path(a.project).resolve()),  # absolute -> run folders are exactly <project>/<name>
        exist_ok=True,  # fixed folder names so --resume can find them
        fraction=a.fraction,
        cache=a.cache or False,
        amp=True,
    )

    if a.backbone == "dinov3":
        train_dinov3(a, common)
    else:
        train_standard(a, common)


if __name__ == "__main__":  # required on Windows (DataLoader workers spawn new processes)
    main()
