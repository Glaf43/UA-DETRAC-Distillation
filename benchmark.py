#!/usr/bin/env python3
"""
PART 4 — INFERENCE BENCHMARK: latency / throughput of a trained model across export
formats, precisions and devices, measured on real UA-DETRAC frames.

For every (device x format x precision) combination it
  * exports the model (cached under <out>/<tag>/exports/, so re-runs are fast),
  * times end-to-end predict() calls (preprocess + inference + NMS) on preloaded
    frames, after warm-up, with GPU synchronisation so timings are honest,
  * reports cold-start, mean / median / p90 / p99 latency, images/s, and the
    preprocess / inference / postprocess split from Ultralytics,
  * records model size, export time and (optionally) mAP on a test subset, so you
    can see what FP16 / INT8 costs in accuracy, not just what it saves in time,
  * records the machine (CPU, GPU, OS, library versions) so runs from different
    machines can be merged with --compare.

Combinations that can't work (TensorRT on CPU, FP16 ONNX on CPU, CoreML off macOS...)
are skipped with a reason; failures are logged and the run continues.
Ultralytics installs export dependencies (onnx, openvino, tensorrt...) on first use.

For stable numbers: close other GPU jobs, plug laptops in, and on Jetson run
`sudo nvpmodel -m 0 && sudo jetson_clocks` first.

Usage
  # GPU machine: PyTorch vs ONNX vs TensorRT, FP32/FP16, on GPU and CPU
  python benchmark.py --weights best.pt --formats torch,onnx,engine --precisions fp32,fp16 --devices 0,cpu

  # Intel CPU box: OpenVINO including INT8, pinned to 4 threads
  python benchmark.py --weights best.pt --formats torch,onnx,openvino --precisions fp32,int8 --devices cpu --threads 4

  # Edge device without the dataset: use any folder of frames
  python benchmark.py --weights best.pt --images frames/ --formats engine --precisions fp16 --devices 0

  # Speed + accuracy (mAP on 500 test images per combination)
  python benchmark.py --weights best.pt --val-images 500

  # Merge results from several machines into one table
  python benchmark.py --compare bench/*/benchmark.json --out bench
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

FORMATS = {  # our name -> Ultralytics export format (None = run the .pt directly)
    "torch": None, "torchscript": "torchscript", "onnx": "onnx", "engine": "engine",
    "openvino": "openvino", "coreml": "coreml", "tflite": "tflite", "ncnn": "ncnn",
}
PRECISIONS = ("fp32", "fp16", "int8")
AP70_INDEX = 4  # IoU 0.50,0.55,...,0.95 -> index 4 is 0.70
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CSV_COLS = ["tag", "hardware", "device", "format", "precision", "batch", "imgsz", "status",
            "cold_ms", "mean_ms", "median_ms", "p90_ms", "p99_ms", "std_ms", "ms_per_img",
            "img_per_s", "pre_ms", "infer_ms", "post_ms", "gpu_mem_mb", "size_mb", "export_s",
            "mAP50", "mAP70", "mAP50_95", "speedup_vs_torch_fp32"]


# ----------------------------------------------------------------------------------
# platform info
# ----------------------------------------------------------------------------------
def _cpu_name() -> str:
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[1].strip()
        elif sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _pkg_version(name: str) -> str | None:
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def platform_info(tag: str) -> dict:
    import torch
    info = {
        "tag": tag,
        "host": socket.gethostname(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": _cpu_name(),
        "cpu_cores": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if torch.cuda.is_available() else [],
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    tegra = Path("/etc/nv_tegra_release")
    if tegra.exists():
        info["jetson"] = tegra.read_text().splitlines()[0].strip()
    info["packages"] = {p: v for p in ("ultralytics", "onnxruntime", "onnxruntime-gpu",
                                       "openvino", "tensorrt", "coremltools", "tensorflow",
                                       "ncnn") if (v := _pkg_version(p))}
    return info


def hardware_label(info: dict, device: str) -> str:
    if device == "cpu":
        return clean_cpu_name(info["cpu"])
    if device == "mps":
        return f"{clean_cpu_name(info['cpu'])} (MPS)"
    gpus = info.get("gpus") or []
    idx = int(device) if device.isdigit() else 0
    return gpus[idx] if idx < len(gpus) else f"cuda:{device}"


# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------
def is_cuda(device: str) -> bool:
    return device not in ("cpu", "mps")


def new_quant_api() -> bool:
    """Ultralytics >= 8.4 replaced half=/int8= with quantize= (16 / 8)."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        return "quantize" in DEFAULT_CFG_DICT
    except Exception:
        return False


def precision_kwargs(prec: str) -> dict:
    """Export kwargs for a precision, in whichever API this Ultralytics version uses."""
    if prec == "fp32":
        return {}
    if new_quant_api():
        return {"quantize": 16 if prec == "fp16" else 8}
    return {"half": True} if prec == "fp16" else {"int8": True}


def predict_half_kwargs(fmt: str, prec: str) -> dict:
    """FP16 at predict/val time only matters for PyTorch; exported models carry their precision."""
    if fmt != "torch" or prec != "fp16":
        return {}
    return {"quantize": 16} if new_quant_api() else {"half": True}


def export_format_name(fmt: str) -> str:
    """'tflite' was renamed 'litert' in newer Ultralytics; use whichever is available."""
    name = FORMATS[fmt]
    if fmt == "tflite":
        try:
            from ultralytics.engine.exporter import export_formats
            if "litert" in export_formats()["Argument"]:
                return "litert"
        except Exception:
            pass
    return name


def clean_cpu_name(name: str) -> str:
    for junk in ("(R)", "(TM)", "(tm)", " CPU", " Processor", "  "):
        name = name.replace(junk, " " if junk == "  " else "")
    return " ".join(name.split())


def device_unavailable(device: str) -> str | None:
    import torch
    if is_cuda(device) and not torch.cuda.is_available():
        return "no CUDA GPU available"
    if device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return "MPS not available"
    return None


def skip_reason(fmt: str, prec: str, device: str, has_data: bool) -> str | None:
    if device == "mps" and fmt != "torch":
        return "MPS is only used by PyTorch here"
    if fmt == "engine" and not is_cuda(device):
        return "TensorRT needs a CUDA GPU"
    if fmt == "coreml" and platform.system() != "Darwin":
        return "CoreML inference needs macOS"
    if fmt in ("openvino", "tflite", "ncnn", "coreml") and device != "cpu":
        return f"{fmt} is benchmarked with --devices cpu"
    int8_unsupported = ("torch", "torchscript") if new_quant_api() else ("torch", "torchscript", "onnx")
    if prec == "int8" and fmt in int8_unsupported:
        return f"no INT8 export for {fmt} in this Ultralytics version"
    if prec == "int8" and not has_data:
        return "INT8 calibration needs --data (dataset yaml)"
    if prec == "fp16" and fmt in ("torch", "torchscript", "onnx") and device == "cpu":
        return f"FP16 {fmt} needs a GPU"
    return None


def path_size_mb(p: Path) -> float:
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    return p.stat().st_size / 1e6 if p.exists() else 0.0


def sync(device: str) -> None:
    import torch
    if is_cuda(device) and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def export_model(weights: Path, fmt: str, prec: str, device: str, args, out: Path) -> tuple[str, float]:
    """Export (or reuse a cached export). Returns (model path, export seconds)."""
    if FORMATS[fmt] is None:
        return str(weights), 0.0
    from ultralytics import YOLO
    d = out / "exports" / f"{fmt}_{prec}_b{args.batch}_{args.imgsz}"
    meta = d / "export.json"
    if meta.exists() and not args.reexport:
        m = json.loads(meta.read_text())
        if Path(m["path"]).exists():
            return m["path"], m["export_s"]
    d.mkdir(parents=True, exist_ok=True)
    src = d / "model.pt"  # export from a copy so each variant gets its own folder
    shutil.copy2(weights, src)
    needs_gpu = fmt == "engine" or (prec == "fp16" and fmt in ("torchscript", "onnx"))
    kw = dict(format=export_format_name(fmt), imgsz=args.imgsz, batch=args.batch,
              device=device if needs_gpu else "cpu", **precision_kwargs(prec))
    if prec == "int8":
        kw["data"] = args.data  # calibration images
    t0 = time.perf_counter()
    path = YOLO(str(src)).export(**kw)
    dt = round(time.perf_counter() - t0, 1)
    meta.write_text(json.dumps({"path": str(path), "export_s": dt, "kwargs": kw}, indent=2))
    return str(path), dt


def time_predict(model, frames: list, device: str, half_kw: dict, args) -> dict:
    import numpy as np
    import torch
    kw = dict(imgsz=args.imgsz, conf=args.conf, device=device, verbose=False, **half_kw)
    b = args.batch

    def call(i: int):
        sel = [frames[(i * b + j) % len(frames)] for j in range(b)]
        t0 = time.perf_counter()
        res = model.predict(sel[0] if b == 1 else sel, **kw)
        sync(device)
        return (time.perf_counter() - t0) * 1000, res

    track_mem = is_cuda(device) and torch.cuda.is_available()
    if track_mem:
        torch.cuda.reset_peak_memory_stats()
    cold, _ = call(0)
    for i in range(args.warmup):
        call(i)
    wall, pre, inf, post = [], [], [], []
    for i in range(args.runs):
        ms, res = call(i)
        wall.append(ms)
        s = res[0].speed  # Ultralytics: per-image ms
        pre.append(s.get("preprocess") or 0.0)
        inf.append(s.get("inference") or 0.0)
        post.append(s.get("postprocess") or 0.0)
    w = np.asarray(wall)
    median = float(np.median(w))
    return {
        "cold_ms": round(cold, 2),
        "mean_ms": round(float(w.mean()), 2),
        "median_ms": round(median, 2),
        "p90_ms": round(float(np.percentile(w, 90)), 2),
        "p99_ms": round(float(np.percentile(w, 99)), 2),
        "std_ms": round(float(w.std()), 2),
        "ms_per_img": round(median / b, 2),
        "img_per_s": round(1000 * b / median, 1),
        "pre_ms": round(float(np.mean(pre)), 2),
        "infer_ms": round(float(np.mean(inf)), 2),
        "post_ms": round(float(np.mean(post)), 2),
        # only meaningful for PyTorch backends; ORT/TensorRT allocate outside torch
        "gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if track_mem else None,
    }


def build_val_subset(data_yaml: Path, split: str, n: int, out: Path) -> str:
    """A dataset yaml pointing at n random images of the split (fixed seed)."""
    import yaml
    cfg = yaml.safe_load(data_yaml.read_text())
    root = Path(cfg["path"])
    imgs = sorted((root / "images" / split).glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"No images in {root / 'images' / split}")
    pick = sorted(random.Random(0).sample(imgs, min(n, len(imgs))))
    lst = out / f"val_subset_{split}_{len(pick)}.txt"
    lst.write_text("\n".join(str(p.resolve()) for p in pick))
    names = "\n".join(f"  {k}: {v}" for k, v in cfg["names"].items())
    ycfg = out / f"val_subset_{split}_{len(pick)}.yaml"
    ycfg.write_text(f"path: {root.resolve().as_posix()}\ntrain: {lst.resolve().as_posix()}\n"
                    f"val: {lst.resolve().as_posix()}\ntest: {lst.resolve().as_posix()}\n"
                    f"names:\n{names}\n")
    return str(ycfg)


def run_accuracy(model, yaml_path: str, device: str, half_kw: dict, args, out: Path, name: str) -> dict:
    m = model.val(data=yaml_path, split="val", imgsz=args.imgsz, batch=args.batch, conf=0.001,
                  iou=0.7, device=device, plots=False, project=str((out / "val").resolve()),
                  name=name, exist_ok=True, verbose=False, **half_kw)
    all_ap = m.box.all_ap
    return {"mAP50": round(float(m.box.map50), 4),
            "mAP70": round(float(all_ap[:, AP70_INDEX].mean()), 4) if len(all_ap) else 0.0,
            "mAP50_95": round(float(m.box.map), 4)}


def add_speedup(rows: list[dict]) -> None:
    """Speed-up of each row vs PyTorch FP32 on the same machine + device."""
    base = {(r["tag"], r["device"]): r["median_ms"] for r in rows
            if r.get("status") == "ok" and r["format"] == "torch" and r["precision"] == "fp32"}
    for r in rows:
        b = base.get((r["tag"], r["device"]))
        r["speedup_vs_torch_fp32"] = (round(b / r["median_ms"], 2)
                                      if b and r.get("status") == "ok" else None)


def print_table(rows: list[dict]) -> None:
    ok = [r for r in rows if r.get("status") == "ok"]
    has_map = any(r.get("mAP50") is not None for r in ok)
    hdr = (f"{'hardware':<30}{'format':<12}{'prec':<6}{'b':>3}{'median':>9}{'p90':>8}{'p99':>8}"
           f"{'infer':>8}{'img/s':>8}{'MB':>7}{'x':>6}")
    if has_map:
        hdr += f"{'mAP50':>7}{'mAP70':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in ok:
        sp = r.get("speedup_vs_torch_fp32")
        line = (f"{r['hardware'][:29]:<30}{r['format']:<12}{r['precision']:<6}{r['batch']:>3}"
                f"{r['median_ms']:>9.2f}{r['p90_ms']:>8.2f}{r['p99_ms']:>8.2f}{r['infer_ms']:>8.2f}"
                f"{r['img_per_s']:>8.1f}{r['size_mb']:>7.1f}{(f'{sp:.2f}' if sp else '-'):>6}")
        if has_map:
            f = lambda v: f"{v:>7.3f}" if v is not None else f"{'-':>7}"
            line += f(r.get("mAP50")) + f(r.get("mAP70"))
        print(line)
    other = [r for r in rows if r.get("status") != "ok"]
    if other:
        print("\nSkipped / failed:")
        for r in other:
            print(f"  {r['device']:<5} {r['format']:<12} {r['precision']:<5} {r['status']}")
    print("\nTimes in ms per batch (end-to-end: preprocess + inference + NMS). "
          "'infer' = model forward only, per image. 'x' = speed-up vs PyTorch FP32 on the same device.")


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ----------------------------------------------------------------------------------
# modes
# ----------------------------------------------------------------------------------
def compare(files: list[str], out: Path) -> None:
    rows = []
    for f in files:
        rep = json.loads(Path(f).read_text())
        rows += [dict(r, tag=rep["platform"]["tag"]) for r in rep["results"]]
    add_speedup(rows)
    rows.sort(key=lambda r: (r.get("status") != "ok", r["tag"], r["device"],
                             r.get("median_ms") or 1e9))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out / "compare.csv")
    print_table(rows)
    print(f"\nSaved: {out / 'compare.csv'}")


def run(args) -> None:
    import cv2
    import yaml
    from ultralytics import YOLO

    tag = args.tag or socket.gethostname()
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    weights = Path(args.weights).resolve()
    data_yaml = Path(args.data)
    has_data = data_yaml.exists()

    # frames to time on: a fixed random sample, preloaded so disk I/O isn't timed
    if args.images:
        img_dir = Path(args.images)
    elif has_data:
        img_dir = Path(yaml.safe_load(data_yaml.read_text())["path"]) / "images" / args.split
    else:
        sys.exit(f"Dataset yaml {data_yaml} not found — pass --images <folder of frames>.")
    paths = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not paths:
        sys.exit(f"No images found in {img_dir}")
    paths = random.Random(0).sample(paths, min(args.n_images, len(paths)))
    frames = [f for f in (cv2.imread(str(p)) for p in paths) if f is not None]
    print(f"Timing on {len(frames)} frames from {img_dir} at imgsz={args.imgsz}, batch={args.batch}")

    val_yaml = None
    if args.val_images > 0:
        if not has_data:
            sys.exit("--val-images needs the dataset yaml (--data).")
        val_yaml = build_val_subset(data_yaml, args.split, args.val_images, out)

    info = platform_info(tag)
    report = {"platform": info, "weights": str(weights),
              "settings": {k: v for k, v in vars(args).items() if k != "compare"}, "results": []}
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
    for f in formats:
        if f not in FORMATS:
            sys.exit(f"Unknown format '{f}'. Choose from: {', '.join(FORMATS)}")
    for p in precisions:
        if p not in PRECISIONS:
            sys.exit(f"Unknown precision '{p}'. Choose from: {', '.join(PRECISIONS)}")

    for device in devices:
        if (why := device_unavailable(device)):
            print(f"[{device}] skipped — {why}")
            report["results"].append({"tag": tag, "device": device, "hardware": device,
                                      "format": "*", "precision": "*", "batch": args.batch,
                                      "imgsz": args.imgsz, "status": f"skipped: {why}"})
            continue
        for fmt in formats:
            for prec in precisions:
                row = {"tag": tag, "device": device, "format": fmt, "precision": prec,
                       "batch": args.batch, "imgsz": args.imgsz}
                try:
                    row["hardware"] = hardware_label(info, device)
                except Exception:
                    row["hardware"] = device
                reason = skip_reason(fmt, prec, device, has_data)
                label = f"[{device} | {fmt} | {prec}]"
                if reason:
                    row["status"] = f"skipped: {reason}"
                    print(f"{label} skipped — {reason}")
                    report["results"].append(row)
                    continue
                try:
                    print(f"{label} exporting / loading ...")
                    path, export_s = export_model(weights, fmt, prec, device, args, out)
                    model = YOLO(path, task="detect")
                    half_kw = predict_half_kwargs(fmt, prec)
                    print(f"{label} timing {args.warmup} warm-up + {args.runs} runs ...")
                    row.update(time_predict(model, frames, device, half_kw, args))
                    row.update(size_mb=round(path_size_mb(Path(path)), 1), export_s=export_s,
                               model_path=path)
                    if val_yaml:
                        print(f"{label} accuracy on {args.val_images} images ...")
                        row.update(run_accuracy(model, val_yaml, device, half_kw, args, out,
                                                f"{fmt}_{prec}_{device}"))
                    row["status"] = "ok"
                    print(f"{label} median {row['median_ms']} ms, {row['img_per_s']} img/s")
                except Exception as e:  # keep going: one broken backend shouldn't kill the run
                    row["status"] = f"error: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
                    if isinstance(e, ModuleNotFoundError) and e.name:
                        row["status"] += f"  (try: pip install {e.name.split('.')[0]})"
                    print(f"{label} FAILED — {row['status']}")
                finally:
                    model = None
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                report["results"].append(row)
                add_speedup(report["results"])
                (out / "benchmark.json").write_text(json.dumps(report, indent=2))  # save as we go
                write_csv(report["results"], out / "benchmark.csv")

    print(f"\n=== Inference benchmark — {weights.name} on {tag} ===")
    print(f"CPU: {info['cpu']} ({info['cpu_cores']} cores, torch threads={info['torch_threads']})"
          + (f" | GPU: {', '.join(info['gpus'])}" if info["gpus"] else ""))
    print_table(report["results"])
    print(f"\nSaved: {out / 'benchmark.json'}, {out / 'benchmark.csv'}")


def main() -> None:
    try:
        from common import DEFAULT_OUT
        default_data = str(Path(DEFAULT_OUT) / "dataset.yaml")
    except ImportError:
        default_data = "dataset.yaml"

    ap = argparse.ArgumentParser(description="Benchmark YOLO inference across formats/devices.")
    ap.add_argument("--weights", help="Trained .pt weights")
    ap.add_argument("--data", default=default_data, help="Dataset yaml (frames, INT8 calibration, mAP)")
    ap.add_argument("--images", help="Folder of frames to time on (instead of the dataset split)")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--formats", default="torch,onnx,engine",
                    help=f"Comma list from: {','.join(FORMATS)}")
    ap.add_argument("--precisions", default="fp32,fp16", help="Comma list from: fp32,fp16,int8")
    ap.add_argument("--devices", default="0,cpu", help="Comma list, e.g. 0,cpu or cpu or mps")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=1, help="1 = latency; >1 = throughput")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="Deployment-like threshold (0.001 would inflate NMS time)")
    ap.add_argument("--n-images", type=int, default=200, help="Frames preloaded for timing")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--threads", type=int, default=0, help="Pin CPU threads (0 = library default)")
    ap.add_argument("--val-images", type=int, default=0,
                    help="Also compute mAP on this many test images per combination (0 = off)")
    ap.add_argument("--reexport", action="store_true", help="Ignore cached exports")
    ap.add_argument("--tag", help="Machine label for the results (default: hostname)")
    ap.add_argument("--out", default="bench", help="Results root; each machine gets <out>/<tag>/")
    ap.add_argument("--compare", nargs="+", metavar="JSON",
                    help="Merge benchmark.json files from several machines and exit")
    args = ap.parse_args()

    if args.compare:
        compare(args.compare, Path(args.out))
        return
    if not args.weights:
        ap.error("--weights is required (unless using --compare)")
    if args.threads > 0:  # must be set before torch / onnxruntime / openvino initialise
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = str(args.threads)
        import torch
        torch.set_num_threads(args.threads)
    run(args)


if __name__ == "__main__":
    main()
