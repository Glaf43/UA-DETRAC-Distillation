# UA-DETRAC YOLO baseline

Five parts, run in order. Put all the files in the same folder.

| Part | Script | What it does |
|---|---|---|
| 1. Data processing | `prepare_data.py` | DETRAC XML → YOLO labels; train/val split by sequence (stratified by weather); frame stride; blacks out ignored regions; writes `dataset.yaml` + `sequences.csv` |
| 2. Model training | `train.py` | Fine-tunes a COCO-pretrained Ultralytics YOLO (default `yolo26s.pt`, 960 px) |
| 3. Evaluation | `evaluate.py` | Test-set mAP50, mAP@0.7 (DETRAC protocol), mAP50-95, **class-agnostic AP@0.7**, per-class, per-weather, speed, sample images |
| 4. Inference benchmark | `benchmark.py` | Latency / throughput across export formats (PyTorch, ONNX, TensorRT, OpenVINO, …), precisions (FP32/FP16/INT8) and devices; merges results from several machines |
| 5. Knowledge distillation | `distill.py` | Trains a small student (default `yolo26s.pt`) guided by a larger teacher trained in part 2; `--check` tests whether a teacher/student pair is compatible |

`common.py` holds the shared XML parser and class list.

## Setup

```bash
pip install ultralytics opencv-python pyyaml
# GPU: install the CUDA build of PyTorch first — https://pytorch.org/get-started/locally/
# Part 4 only: export backends (onnx, openvino, tensorrt, …) are installed by Ultralytics on first use.
#   If auto-install is blocked, install them yourself, e.g. pip install onnx onnxruntime-gpu openvino nncf
```

## Run

```bash
# 1. Data (~10–20 min; ~2.5 GB at stride 5)
python prepare_data.py --root D:\vehicle_tracking\dataset --out D:\vehicle_tracking\yolo_detrac

# 2. Train
python train.py --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --model yolo26s.pt --epochs 50

# 3. Evaluate
python evaluate.py --weights runs\detrac\baseline\weights\best.pt --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --out eval\yolo26s_baseline

# 4. Benchmark inference speed (run once per machine, then merge)
python benchmark.py --weights runs\detrac\baseline\weights\best.pt --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --formats torch,onnx,engine --precisions fp32,fp16 --devices 0,cpu --tag rtx-box
python benchmark.py --compare bench\*\benchmark.json --out bench

# 5. Distillation: train a teacher with part 2 (e.g. --model yolo26m.pt), then the student with it
python distill.py --teacher runs\detrac\<teacher run>\weights\best.pt --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --name s_distilled
python evaluate.py --weights runs\detrac\s_distilled\weights\best.pt --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --out eval\yolo26s_distilled
```

## Evaluation output (part 3)

Console table, plus `metrics.json`, `summary.csv`, plots and annotated samples in `--out`:

```
=== UA-DETRAC test — best.pt ===
subset           P       R   mAP50   mAP70  mAP50-95  AP70-agn  ms/img
all          0.812   0.703   0.742   0.611     0.528     0.664     6.4
cloudy       ...
night        ...
rainy        ...
sunny        ...
```

- **mAP70**: mean over the 4 classes at IoU 0.7.
- **AP70-agn** (class-agnostic AP@0.7): all vehicles treated as one class, with agnostic NMS. This is how the official DETRAC benchmark scores detection, so **use this number to compare with published results**. A large gap between `AP70-agn` and `mAP70` means the model finds vehicles but confuses their classes.
- The agnostic pass validates every subset a second time (roughly doubles eval time). Skip it with `--no-agnostic`.
- `ms/img` is model forward time only at the eval batch size. For deployment latency use part 4.

## Inference benchmark (part 4)

For every device × format × precision it exports the model (cached in `bench/<tag>/exports/`), times end-to-end `predict()` calls (preprocess + inference + NMS) on preloaded frames after warm-up, and reports cold start, median / p90 / p99 latency, images/s, model size, and speed-up vs PyTorch FP32 on the same device. Results go to `bench/<tag>/benchmark.json` and `benchmark.csv`, saved after each combination.

```bash
# Intel CPU: OpenVINO incl. INT8, pinned to 4 threads
python benchmark.py --weights best.pt --formats torch,onnx,openvino --precisions fp32,fp16,int8 --devices cpu --threads 4 --tag laptop

# Edge device without the dataset (e.g. Jetson): time on any folder of frames
python benchmark.py --weights best.pt --images frames\ --formats engine --precisions fp16 --devices 0 --tag jetson

# Speed + accuracy: also compute mAP on 500 test images for each combination
python benchmark.py --weights best.pt --val-images 500

# Merge all machines into one table (bench\compare.csv)
python benchmark.py --compare bench\*\benchmark.json --out bench
```

| Option | Meaning |
|---|---|
| `--formats` | `torch, torchscript, onnx, engine` (TensorRT), `openvino, coreml, tflite, ncnn` |
| `--precisions` | `fp32, fp16, int8` (INT8 calibrates on `--data`) |
| `--devices` | `0` (GPU), `cpu`, `mps` (Apple) — comma list |
| `--batch` | `1` = latency (default); `>1` = throughput |
| `--imgsz` | Default 960, same as training/eval |
| `--conf` | Default 0.25 — a realistic threshold; 0.001 would inflate NMS time |
| `--threads` | Pin CPU threads for comparable CPU numbers |
| `--val-images N` | Also report mAP50 / mAP70 per combination, to see what FP16 / INT8 costs in accuracy |
| `--tag` | Machine label (default: hostname) |

Notes:
- Impossible combinations (TensorRT on CPU, FP16 ONNX on CPU, CoreML off macOS, …) are skipped with a reason; a failing backend is logged and the run continues.
- TensorRT engines are tied to the GPU and TensorRT version that built them — don't copy `exports/` between machines.
- INT8 isn't automatically faster (ONNX Runtime INT8 on CPU is often slower than FP32). It usually pays off with TensorRT or OpenVINO — check speed **and** `--val-images` mAP before adopting it.
- For stable numbers: close other GPU jobs, plug laptops in, and on Jetson run `sudo nvpmodel -m 0 && sudo jetson_clocks` first.
- Works with both older (`half` / `int8`) and newer (`quantize`) Ultralytics export APIs.

## Choosing a model size

YOLO26 (COCO-pretrained). Params / FLOPs / mAP / T4 speed are from the Ultralytics docs (fused model, 640 px); file size and checkpoint params measured from the released `.pt` files.

| Model | `.pt` file | Params (fused) | FLOPs @640 | FLOPs @960 (est.) | COCO mAP50-95 | T4 TensorRT |
|---|---|---|---|---|---|---|
| yolo26n | 5.5 MB | 2.4 M | 5.5 B | ~12 B | 40.9 | 1.7 ms |
| yolo26s | 20.4 MB | 9.5 M | 20.9 B | ~47 B | 48.6 | 2.5 ms |
| yolo26m | 44.3 MB | 20.4 M | 68.4 B | ~154 B | 53.1 | 4.7 ms |
| yolo26l | 53.2 MB | 24.8 M | 86.8 B | ~195 B | 55.0 | 6.2 ms |
| yolo26x | 118.7 MB | 55.7 M | 194.4 B | ~437 B | 57.5 | 11.8 ms |

- Released checkpoints are FP16 and ~6% larger than the fused count (they keep the training-only one-to-many head). FP32 ONNX exports are ~2× the `.pt` size.
- Rough deployment guide: **n** for CPUs / small edge devices, **s** for Jetson Orin or a desktop GPU, **m** for server GPUs; drop back to n/s when one GPU serves many streams.
- For traffic cameras, resolution competes with model size: s at 960 px often beats m at 640 px, because distant vehicles are only a few pixels wide.
- Confirm on your own hardware with part 4.

## Knowledge distillation (part 5)

`distill.py` trains a smaller student with guidance from a frozen teacher, using Ultralytics' built-in distillation (`distill_model`). Ultralytics' recommended teacher for each student: n ← s, s ← m, m ← x, l ← x. The teacher must be trained on this same dataset (same 4 classes) first, with part 2.

```bash
# 1. Train the teacher (part 2)
python train.py --data D:\vehicle_tracking\yolo_detrac\dataset.yaml --model yolo26m.pt --epochs 50

# 2. Check the pair works (1 epoch on 1% of the data; prints dis_loss)
python distill.py --teacher runs\detrac\<teacher run>\weights\best.pt --check

# 3. Distill into yolo26s, then score it with part 3
python distill.py --teacher runs\detrac\<teacher run>\weights\best.pt --name s_distilled
python evaluate.py --weights runs\detrac\s_distilled\weights\best.pt --out eval\yolo26s_distilled

# Other students / weights
python distill.py --teacher <yolo26s teacher>.pt --student yolo26n.pt --name n_from_s
python distill.py --teacher <teacher>.pt --dis 8 --name s_dis8      # stronger distillation
python distill.py --teacher <teacher>.pt --name s_distilled --resume  # continue an interrupted run
```

| Option | Meaning |
|---|---|
| `--teacher` | Teacher weights trained on UA-DETRAC (required) |
| `--student` | Student start weights; default `yolo26s.pt` (COCO-pretrained) |
| `--dis` | Distillation loss weight (default 6.0); raise it if `dis_loss` is tiny |
| `--batch` | Default 16; the teacher also uses GPU memory, so lower it (or use `-1`) if you run out |
| `--check` | Compatibility test only: 1 epoch on 1% of the data |
| `--resume` | Resume `runs/detrac/<name>/weights/last.pt`; the teacher is reloaded automatically |
| `--epochs`, `--imgsz`, `--device`, `--cache`, `--name` | Same as part 2 (defaults 50, 960, `0`, none, `s_distilled`) |

- Only the student is saved/exported, so there is no extra inference cost. A `dis_loss` column appears in the training log.
- Training is slower than part 2: the teacher runs a forward pass on every batch.
- Distillation matches the three neck feature maps feeding the Detect head. A 1×1-conv projector fixes channel differences, but the teacher must:
  1. be an Ultralytics `.pt` with a **YOLO26** Detect head (YOLOv8 / YOLO11 teachers aren't supported);
  2. output features at the **same strides (8 / 16 / 32)** as the student;
  3. be trained on **UA-DETRAC with the same classes**.
- **DINOv3-backbone teacher** (e.g. YOLO26-L with a DINOv3 ViT backbone): works only if it's built as an Ultralytics YOLO26 model meeting the rules above. DEIMv2 or other non-Ultralytics detectors need custom distillation code (e.g. pseudo-labels). Check that the teacher actually beats yolo26l/x on part 3 (agnostic AP70, especially night / rainy) before using it, and check the DINOv3 licence before commercial use.
- Use `--check` on any new teacher first: if it trains and `dis_loss` is non-zero, the pair works.
- Suggested comparison, all evaluated with part 3 and kept in `eval/<name>/summary.csv`:

  | Run | Command |
  |---|---|
  | s baseline | part 2 with `--model yolo26s.pt` |
  | s ← m | `distill.py --teacher <m>.pt --name s_from_m` |
  | s ← l | `distill.py --teacher <l>.pt --name s_from_l` |
  | s ← DINOv3-L | `distill.py --teacher <dinov3>.pt --name s_from_dinov3` |

  Then tune `--dis` on the best pair, and check the winner's speed is unchanged with part 4.

## Useful knobs

- `--train-stride / --test-stride` (part 1): keep every Nth frame. 5 is a good trade-off; 1 uses all ~83k train frames.
- `--single-class` (part 1): one `vehicle` class instead of car/bus/van/others.
- `--model` (part 2): `yolo26n.pt` (fastest) … `yolo26x.pt` (most accurate). Any Ultralytics detection weights work.
- `--batch -1` (part 2): auto-size the batch to your GPU memory.
- `--cache ram` (part 2): much faster epochs if you have ~16 GB spare RAM.
- `--device cpu` (parts 2–3): works, but full training is impractical without a GPU.
- `--no-agnostic` (part 3): skip the class-agnostic pass for a faster eval.
- `--no-weather` (part 3): skip the per-weather breakdown.
- `--reexport` (part 4): ignore cached exports, e.g. after retraining with the same output path.
- `--dis` (part 5): distillation strength; try 4–10 around the default 6.0.
- `--check` (part 5): test a teacher/student pair before a full run.

## Notes

- Val sequences come from the official **train** set; the official **test** set is only touched in part 3.
- Ignored regions are blacked out in test images as well, approximating the official DETRAC rule that detections inside them don't count.
- Keep each run's `eval/<name>/summary.csv` — it's the comparison table for later experiments (distillation, bigger models, tracking). Likewise keep `bench/<tag>/benchmark.json` for speed comparisons.
- When comparing to published DETRAC results, use `AP70_agnostic` from part 3.
