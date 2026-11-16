# UA-DETRAC YOLO baseline

Three parts, run in order. Put all five files in the same folder.

| Part | Script | What it does |
|---|---|---|
| 1. Data processing | `prepare_data.py` | DETRAC XML → YOLO labels; train/val split by sequence (stratified by weather); frame stride; blacks out ignored regions; writes `dataset.yaml` + `sequences.csv` |
| 2. Model training | `train.py` | Fine-tunes a COCO-pretrained Ultralytics YOLO (default `yolo26s.pt`, 960 px) |
| 3. Evaluation | `evaluate.py` | Test-set mAP50, mAP@0.7 (DETRAC protocol), mAP50-95, per-class, per-weather, speed, sample images |

`common.py` holds the shared XML parser and class list.

## Setup

```bash
pip install ultralytics opencv-python pyyaml
# GPU: install the CUDA build of PyTorch first — https://pytorch.org/get-started/locally/
```

## Run

```bash
# 1. Data (~10–20 min; ~2.5 GB at stride 5)
python prepare_data.py --root D:\vehicle_tracking\dataset --out D:\vehicle_tracking\yolo_detrac

# 2. Train
python train.py --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --model yolo26s.pt --epochs 50

# 3. Evaluate
python evaluate.py --weights runs\detrac\baseline\weights\best.pt --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --out eval\yolo26s_baseline
```

## Useful knobs

- `--train-stride / --test-stride` (part 1): keep every Nth frame. 5 is a good trade-off; 1 uses all ~83k train frames.
- `--single-class` (part 1): one `vehicle` class instead of car/bus/van/others.
- `--model` (part 2): `yolo26n.pt` (fastest) … `yolo26x.pt` (most accurate). Any Ultralytics detection weights work.
- `--batch -1` (part 2): auto-size the batch to your GPU memory.
- `--cache ram` (part 2): much faster epochs if you have ~16 GB spare RAM.
- `--device cpu` (parts 2–3): works, but full training is impractical without a GPU.

## Notes

- Val sequences come from the official **train** set; the official **test** set is only touched in part 3.
- Ignored regions are blacked out in test images as well, approximating the official DETRAC rule that detections inside them don't count.
- Keep each run's `eval/<name>/summary.csv` — it's the comparison table for later experiments (distillation, bigger models, tracking).
