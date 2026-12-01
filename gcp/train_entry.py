#!/usr/bin/env python3
"""
Vertex AI training entrypoint (runs inside the training container).

  1. Downloads the prepared dataset tarball from GCS (output of part 1) to local disk
     and points dataset.yaml at it.
  2. Trains (part 2, train.py) or distills (part 5, distill.py).
  3. Evaluates on the test split (part 3, evaluate.py).
  4. Exports the NMS-free ONNX model for serving.
  5. Optionally benchmarks on the job's GPU (part 4, benchmark.py — PyTorch / ONNX / TensorRT).
  6. Uploads results:
       $AIP_MODEL_DIR (…/model/)      model.onnx, best.pt, metrics.json, summary.csv, run_info.json
                                        -> small folder, registered in the Model Registry
       …/artifacts/                    full training run, eval plots/samples, benchmark

Spot-VM safe: the run folders are synced to $AIP_CHECKPOINT_DIR every few minutes. If the job
is restarted after a preemption, they are restored and the same train.py / distill.py command
is re-run with --resume (train.py works out which DINOv3 stage to continue). A finished run is
never retrained.

Runs are written to $WORK_DIR/runs, never to the project's own runs/ folder, so a local test
can't overwrite your existing runs.

Local test (no GCP):
  python gcp/train_entry.py --data-uri yolo_detrac.tar --output-dir out_local --scale s --epochs 1
Extra arguments after "--" are passed straight to train.py / distill.py.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # /app
import dinov3_yolo

WORK = Path(os.getenv("WORK_DIR", "/tmp/work")).resolve()
RUNS = WORK / "runs"  # --project for train.py / distill.py
APP = Path(__file__).resolve().parent  # in the image, the project scripts sit next to this file
if not (APP / "train.py").exists() and (APP.parent / "train.py").exists():
    APP = APP.parent  # running from the project folder: this file is in gcp/, scripts one level up



# ----------------------------------------------------------------------------------
# storage helpers: gs:// or local paths
# ----------------------------------------------------------------------------------
def is_gcs(p) -> bool:
    return str(p).startswith("gs://")


def _bucket_path(uri: str):
    from google.cloud import storage
    bucket, _, path = uri[5:].partition("/")
    return storage.Client().bucket(bucket), path


def download(uri: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not is_gcs(uri):
        shutil.copy2(uri, dest)
        return dest
    bucket, path = _bucket_path(uri)
    blob = bucket.blob(path)
    try:  # parallel ranged download: much faster for multi-GB tarballs
        from google.cloud.storage import transfer_manager
        transfer_manager.download_chunks_concurrently(blob, str(dest), chunk_size=64 * 1024 * 1024,
                                                      max_workers=8)
    except Exception as e:
        print(f"Parallel download unavailable ({e}); falling back to single stream", flush=True)
        blob.download_to_filename(str(dest))
    return dest


def try_download(uri: str, dest: Path) -> bool:
    try:
        if is_gcs(uri):
            bucket, path = _bucket_path(uri)
            if not bucket.blob(path).exists():
                return False
        elif not Path(uri).exists():
            return False
        download(uri, dest)
        return True
    except Exception as e:
        print(f"Could not fetch {uri}: {e}", flush=True)
        return False


def upload_file(local: Path, uri: str) -> None:
    if is_gcs(uri):
        bucket, path = _bucket_path(uri)
        bucket.blob(path).upload_from_filename(str(local))
    else:
        Path(uri).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, uri)


def download_prefix(uri: str, dest: Path) -> int:
    """Copy every file under a gs:// (or local) prefix into dest. Returns the file count."""
    uri = uri.rstrip("/")
    n = 0
    if is_gcs(uri):
        bucket, path = _bucket_path(uri)
        for blob in bucket.client.list_blobs(bucket, prefix=path + "/"):
            if blob.name.endswith("/"):
                continue
            out = dest / blob.name[len(path) + 1:]
            out.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(out))
            n += 1
    elif Path(uri).is_dir():
        for f in Path(uri).rglob("*"):
            if f.is_file():
                out = dest / f.relative_to(uri)
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out)
                n += 1
    return n


def upload_dir(local: Path, uri: str) -> None:
    if not local.exists():
        return
    for f in local.rglob("*"):
        if f.is_file():
            upload_file(f, f"{uri.rstrip('/')}/{f.relative_to(local).as_posix()}")


# ----------------------------------------------------------------------------------
# steps
# ----------------------------------------------------------------------------------
def banner(msg: str) -> None:
    print(f"\n{'=' * 80}\n{msg}\n{'=' * 80}", flush=True)


def run(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=APP)


def prepare_data(data_uri: str) -> Path:
    """Tarball (gs:// or local) -> WORK/data; returns the rewritten dataset.yaml."""
    import yaml
    root = WORK / "data"
    if Path(data_uri).is_dir():  # local folder (testing)
        root = Path(data_uri).resolve()
    elif not (root / ".ready").exists():
        banner(f"Downloading dataset {data_uri}")
        t0 = time.time()
        tar = download(data_uri, WORK / "dataset.tar")
        print(f"Downloaded {tar.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f}s", flush=True)
        root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar, "r:*") as tf:
            try:
                tf.extractall(root, filter="data")
            except TypeError:  # Python < 3.12
                tf.extractall(root)
        tar.unlink()
        (root / ".ready").touch()
        print(f"Extracted in {time.time() - t0:.0f}s total", flush=True)
    found = sorted(root.rglob("dataset.yaml"), key=lambda p: len(p.parts))
    if not found:
        raise FileNotFoundError(f"No dataset.yaml inside {data_uri}")
    yml = found[0]
    cfg = yaml.safe_load(yml.read_text())
    cfg["path"] = str(yml.parent.resolve())  # prepare_data.py wrote a Windows path; point it here
    yml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    n_imgs = sum(1 for _ in (yml.parent / "images").rglob("*.jpg"))
    print(f"Dataset ready: {yml} ({n_imgs} images)", flush=True)
    return yml


def newest(pattern: str) -> Path | None:
    hits = sorted(RUNS.glob(pattern), key=lambda p: p.stat().st_mtime) if RUNS.exists() else []
    return hits[-1] if hits else None


class CheckpointSync(threading.Thread):
    """Mirrors the run folders (weights, args, results) to the checkpoint dir so a preempted
    job can be resumed with the training script's own --resume."""

    def __init__(self, ckpt_uri: str, every_s: int):
        super().__init__(daemon=True)
        self.ckpt_uri, self.every_s = ckpt_uri, every_s
        self.seen: dict[str, float] = {}
        self.lock = threading.Lock()

    def sync(self) -> None:
        if not RUNS.exists():
            return
        with self.lock:
            changed = 0
            for f in RUNS.rglob("*"):
                if not f.is_file() or f.suffix in {".jpg", ".png"}:  # plots aren't needed to resume
                    continue
                key, mtime = f.relative_to(RUNS).as_posix(), f.stat().st_mtime
                if self.seen.get(key) == mtime:
                    continue
                try:
                    upload_file(f, f"{self.ckpt_uri}/runs/{key}")
                    self.seen[key] = mtime
                    changed += 1
                except Exception as e:
                    print(f"[checkpoint] sync of {key} failed: {e}", flush=True)
            if changed:
                print(f"[checkpoint] synced {changed} file(s) -> {self.ckpt_uri}/runs/", flush=True)

    def run(self) -> None:
        while True:
            time.sleep(self.every_s)
            self.sync()


def export_onnx(best: Path, imgsz: int) -> Path:
    from ultralytics import YOLO
    try:  # NMS-free YOLO26 head: output (1, 300, 6), no NMS needed at serving time
        path = YOLO(str(best)).export(format="onnx", imgsz=imgsz, nms=False, simplify=True)
    except Exception as e:
        print(f"nms=False export failed ({e}); exporting with defaults", flush=True)
        path = YOLO(str(best)).export(format="onnx", imgsz=imgsz, simplify=True)
    return Path(path)


def gpu_name() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                       text=True).strip()
    except Exception:
        return "none"


# ----------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="UA-DETRAC training job for Vertex AI")
    ap.add_argument("--mode", choices=["train", "distill"], default="train")
    ap.add_argument("--data-uri", required=True, help="gs://…/yolo_detrac.tar (output of part 1)")
    ap.add_argument("--backbone", choices=["yolo", "dinov3"], default="yolo", help="train mode")
    ap.add_argument("--scale", choices=list("nsmlx"), default="s", help="train mode: model scale")
    ap.add_argument("--epochs1", type=int, help="DINOv3: frozen-ViT epochs (train.py default if unset)")
    ap.add_argument("--epochs2", type=int, help="DINOv3: full fine-tune epochs")
    ap.add_argument("--model", default="yolo26s.pt", help="distill mode: student weights")
    ap.add_argument("--teacher-uri", help="gs://…/best.pt of the teacher (distill mode)")
    ap.add_argument("--epochs", type=int, default=50, help="standard YOLO / distill epochs")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=0, help="0 = script default")
    ap.add_argument("--name", default="run")
    ap.add_argument("--device", default="0", help="Passed to train / distill / evaluate")
    ap.add_argument("--output-dir", help="Used only when AIP_MODEL_DIR isn't set (local tests)")
    ap.add_argument("--benchmark", action="store_true", help="Also run benchmark.py on this GPU")
    ap.add_argument("--sync-every", type=int, default=600, help="Checkpoint sync interval, seconds")
    args, extra = ap.parse_known_args()
    extra = [a for a in extra if a != "--"]
    t_start = time.time()

    # Vertex AI sets these when base_output_dir is given; otherwise use --output-dir
    model_dir = os.getenv("AIP_MODEL_DIR")
    if model_dir:
        base = model_dir.rstrip("/").rsplit("/", 1)[0]
        ckpt_dir = os.getenv("AIP_CHECKPOINT_DIR", f"{base}/checkpoints").rstrip("/")
    elif args.output_dir:
        base = args.output_dir.rstrip("/")
        model_dir, ckpt_dir = f"{base}/model", f"{base}/checkpoints"
    else:
        sys.exit("No AIP_MODEL_DIR (not on Vertex AI) — pass --output-dir for a local run.")
    artifacts_dir = f"{base}/artifacts"
    model_dir = model_dir.rstrip("/")

    what = (f"backbone={args.backbone} scale={args.scale}" if args.mode == "train"
            else f"student={args.model}")
    banner(f"UA-DETRAC {args.mode} | {what} | GPU={gpu_name()} | output={base}")
    try:
        print(f"/dev/shm: {shutil.disk_usage('/dev/shm').total / 1e9:.1f} GB "
              "(dataloader workers need shared memory; lower --workers via extra args if it crashes)",
              flush=True)
    except OSError:
        pass

    data_yaml = prepare_data(args.data_uri)

    teacher = None
    if args.mode == "distill":
        if not args.teacher_uri:
            sys.exit("--teacher-uri is required in distill mode")
        teacher = WORK / "teacher" / "teacher.pt"
        if not teacher.exists():
            banner(f"Downloading teacher {args.teacher_uri}")
            download(args.teacher_uri, teacher)

    # ---- train / distill (resumable) ---------------------------------------------------
    if args.mode == "train":
        cmd = [sys.executable, "train.py", "--data", str(data_yaml), "--backbone", args.backbone,
               "--scale", args.scale, "--imgsz", str(args.imgsz), "--device", args.device,
               "--project", str(RUNS)]
        if args.backbone == "yolo":
            cmd += ["--epochs", str(args.epochs)]
        else:
            if args.epochs1 is not None:
                cmd += ["--epochs1", str(args.epochs1)]
            if args.epochs2 is not None:
                cmd += ["--epochs2", str(args.epochs2)]
    else:
        cmd = [sys.executable, "distill.py", "--teacher", str(teacher), "--student", args.model,
               "--data", str(data_yaml), "--epochs", str(args.epochs), "--imgsz", str(args.imgsz),
               "--name", args.name, "--project", str(RUNS), "--device", args.device]
    if args.batch:
        cmd += ["--batch", str(args.batch)]
    cmd += extra

    done_best = WORK / "resume" / "best.pt"
    if try_download(f"{ckpt_dir}/DONE", WORK / "resume" / "DONE") and \
            try_download(f"{ckpt_dir}/best.pt", done_best):
        banner("Training already finished in an earlier attempt — skipping to evaluation")
        best = done_best
        # this machine is new: bring back the run folders (results.csv, args.yaml, weights)
        # so they still end up in artifacts/train
        try:
            n = download_prefix(f"{ckpt_dir}/runs", RUNS)
            print(f"Restored {n} run file(s) from {ckpt_dir}/runs for the artifacts upload", flush=True)
        except Exception as e:
            print(f"Could not restore run folders ({e}); artifacts/train will be incomplete", flush=True)
    else:
        restored = 0 if RUNS.exists() and any(RUNS.rglob("last.pt")) else \
            download_prefix(f"{ckpt_dir}/runs", RUNS)
        resuming = restored > 0 or (RUNS.exists() and any(RUNS.rglob("last.pt")))
        syncer = CheckpointSync(ckpt_dir, args.sync_every)
        syncer.start()
        if resuming:
            banner(f"Resuming from checkpoint ({restored} file(s) restored from {ckpt_dir}/runs)")
            run(cmd + ["--resume"])
        else:
            banner("Training (part 2)" if args.mode == "train" else "Distilling (part 5)")
            run(cmd)
        syncer.sync()
        best = newest("**/weights/best.pt")
        if best is None:
            sys.exit("Training finished but no best.pt was found under runs/")
        upload_file(best, f"{ckpt_dir}/best.pt")
        (WORK / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        upload_file(WORK / "DONE", f"{ckpt_dir}/DONE")
    t_train = time.time()

    # ---- evaluate ------------------------------------------------------------------
    banner("Evaluating on the test split (part 3)")
    eval_dir = WORK / "eval" / args.name
    run([sys.executable, "evaluate.py", "--weights", str(best), "--data", str(data_yaml),
         "--imgsz", str(args.imgsz), "--device", args.device, "--out", str(eval_dir)])

    # ---- export --------------------------------------------------------------------
    banner("Exporting ONNX for serving")
    onnx = export_onnx(best, args.imgsz)

    # ---- optional GPU benchmark ----------------------------------------------------------
    bench_dir = WORK / "bench"
    if args.benchmark:
        banner("Benchmarking on this GPU (part 4)")
        try:
            run([sys.executable, "benchmark.py", "--weights", str(best), "--data", str(data_yaml),
                 "--formats", "torch,onnx,engine", "--precisions", "fp32,fp16", "--devices", "0",
                 "--imgsz", str(args.imgsz), "--tag", f"vertex-{gpu_name().replace(' ', '-')}",
                 "--out", str(bench_dir)])
        except subprocess.CalledProcessError as e:
            print(f"Benchmark failed ({e}); continuing", flush=True)

    # ---- upload --------------------------------------------------------------------
    banner(f"Uploading results to {base}")
    metrics = json.loads((eval_dir / "metrics.json").read_text())
    overall = metrics["results"][0]
    info = {
        "name": args.name, "mode": args.mode,
        "model": (f"yolo26{args.scale}" + ("-dinov3" if args.backbone == "dinov3" else "")
                  if args.mode == "train" else args.model),
        "backbone": args.backbone if args.mode == "train" else None,
        "teacher": args.teacher_uri,
        "data_uri": args.data_uri, "epochs": args.epochs, "imgsz": args.imgsz, "extra_args": extra,
        "gpu": gpu_name(), "image": os.getenv("IMAGE_URI", ""),
        "train_minutes": round((t_train - t_start) / 60, 1),
        "total_minutes": round((time.time() - t_start) / 60, 1),
        "test": {k: overall.get(k) for k in ("mAP50", "mAP70", "mAP50_95", "precision", "recall")},
        "test_agnostic": overall.get("agnostic"),
        "per_weather_mAP70": {r["subset"]: r["mAP70"] for r in metrics["results"][1:]},
    }
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    (eval_dir / "run_info.json").write_text(json.dumps(info, indent=2))

    upload_file(onnx, f"{model_dir}/model.onnx")
    upload_file(best, f"{model_dir}/best.pt")
    for f in ("metrics.json", "summary.csv", "run_info.json"):
        upload_file(eval_dir / f, f"{model_dir}/{f}")
    upload_dir(RUNS, f"{artifacts_dir}/train")  # every run folder (both DINOv3 stages if used)
    upload_dir(eval_dir, f"{artifacts_dir}/eval")
    upload_dir(bench_dir, f"{artifacts_dir}/bench")

    banner("Done")
    print(json.dumps(info, indent=2))
    print(f"\nModel folder (register this): {model_dir}", flush=True)


if __name__ == "__main__":
    main()
