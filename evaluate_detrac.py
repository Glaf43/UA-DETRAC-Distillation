#!/usr/bin/env python3
"""
Official-style UA-DETRAC detection evaluation (class-agnostic AP @ IoU 0.7).

Unlike evaluate.py (which scores the prepared dataset, where ignored regions are blacked
out of the images), this script follows the benchmark's protocol more closely:

  * runs the model on the ORIGINAL, unmasked test frames,
  * drops every detection that lies mostly inside a sequence's ignored regions
    (they count as neither true nor false positives),
  * treats ground-truth boxes that lie mostly inside ignored regions as "don't care"
    (not counted as misses; a detection matching one is neither TP nor FP),
  * scores all vehicles as one class, IoU >= 0.7, and reports AP overall and per weather.

Predictions are cached, so re-scoring with other thresholds is instant (no re-inference).
--mask-ignored reproduces your training-pipeline setting (black ignored regions) on the
same frames, so you can see how much the masking itself changes the score.

Inputs (from the original UA-DETRAC download, not the prepared YOLO dataset):
  test images   …/Insight-MVT_Annotation_Test/MVI_xxxxx/img00001.jpg
  test XML      …/DETRAC-Test-Annotations-XML/MVI_xxxxx.xml
--root is searched for both automatically; override with --images-root / --xml-root.

Usage
  python evaluate_detrac.py --weights best.pt --root D:\\vehicle_tracking\\dataset
  python evaluate_detrac.py --weights best.pt --root D:\\vehicle_tracking\\dataset --stride 1      # every frame
  python evaluate_detrac.py --weights best.pt --root D:\\vehicle_tracking\\dataset --mask-ignored  # pipeline-style
  python evaluate_detrac.py --weights best.pt --root ... --stride 25 --device cpu                    # quick check

Note: this follows the published rules (IoU 0.7, class-agnostic, ignored regions excluded)
but is not the official MATLAB toolkit or evaluation server, so expect small differences
from server-scored numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

IMG_W, IMG_H = 960, 540  # UA-DETRAC frame size


# ----------------------------------------------------------------------------------
# annotations
# ----------------------------------------------------------------------------------
def parse_xml(path: Path) -> dict:
    """One sequence: weather, ignored regions, per-frame GT boxes (x1, y1, x2, y2)."""
    root = ET.parse(path).getroot()
    attr = root.find("sequence_attribute")
    weather = (attr.get("sence_weather") or attr.get("scene_weather") or "unknown") if attr is not None \
        else "unknown"
    ignored = []
    ign = root.find("ignored_region")
    if ign is not None:
        for b in ign.findall("box"):
            l, t, w, h = (float(b.get(k)) for k in ("left", "top", "width", "height"))
            ignored.append((l, t, l + w, t + h))
    frames = {}
    for fr in root.findall("frame"):
        boxes = []
        tl = fr.find("target_list")
        if tl is not None:
            for tgt in tl.findall("target"):
                b = tgt.find("box")
                l, t, w, h = (float(b.get(k)) for k in ("left", "top", "width", "height"))
                boxes.append((l, t, l + w, t + h))
        frames[int(fr.get("num"))] = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    return {"name": root.get("name") or path.stem, "weather": weather.lower(),
            "ignored": ignored, "frames": frames}


def ignore_integral(ignored: list) -> np.ndarray:
    """Summed-area table of the ignored-region mask, for O(1) box-overlap queries."""
    mask = np.zeros((IMG_H, IMG_W), dtype=np.float64)
    for x1, y1, x2, y2 in ignored:
        mask[max(0, int(np.floor(y1))):min(IMG_H, int(np.ceil(y2))),
             max(0, int(np.floor(x1))):min(IMG_W, int(np.ceil(x2)))] = 1.0
    ii = np.zeros((IMG_H + 1, IMG_W + 1), dtype=np.float64)
    ii[1:, 1:] = mask.cumsum(0).cumsum(1)
    return ii


def ignored_fraction(boxes: np.ndarray, ii: np.ndarray) -> np.ndarray:
    """Fraction of each box's area that lies inside the ignored regions."""
    if len(boxes) == 0:
        return np.zeros(0)
    x1 = np.clip(np.floor(boxes[:, 0]), 0, IMG_W).astype(int)
    y1 = np.clip(np.floor(boxes[:, 1]), 0, IMG_H).astype(int)
    x2 = np.clip(np.ceil(boxes[:, 2]), 0, IMG_W).astype(int)
    y2 = np.clip(np.ceil(boxes[:, 3]), 0, IMG_H).astype(int)
    inside = ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]
    area = np.maximum((x2 - x1) * (y2 - y1), 1)
    return inside / area


# ----------------------------------------------------------------------------------
# matching and AP
# ----------------------------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_frame(det_boxes, det_scores, gt_boxes, gt_ignore, iou_thr):
    """Greedy matching by score. Returns (scores, is_tp) for counted detections only,
    and the number of GT boxes that count (non-ignored)."""
    order = np.argsort(-det_scores)
    det_boxes, det_scores = det_boxes[order], det_scores[order]
    ious = iou_matrix(det_boxes, gt_boxes)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    keep_scores, keep_tp = [], []
    for i in range(len(det_boxes)):
        best, best_j = iou_thr, -1
        # prefer an unmatched, counted GT; fall back to an ignored GT
        for pass_ignored in (False, True):
            for j in range(len(gt_boxes)):
                if taken[j] or gt_ignore[j] != pass_ignored:
                    continue
                if ious[i, j] >= best:
                    best, best_j = ious[i, j], j
            if best_j >= 0:
                break
        if best_j >= 0:
            taken[best_j] = True
            if not gt_ignore[best_j]:
                keep_scores.append(det_scores[i]); keep_tp.append(True)
            # matched an ignored GT: neither TP nor FP
        else:
            keep_scores.append(det_scores[i]); keep_tp.append(False)
    return keep_scores, keep_tp, int((~gt_ignore).sum())


def average_precision(scores: np.ndarray, tp: np.ndarray, n_pos: int) -> dict:
    if n_pos == 0:
        return {"AP": float("nan"), "AP_101": float("nan"), "precision_at_max_recall": 0.0,
                "max_recall": 0.0, "n_gt": 0, "n_det": int(len(scores))}
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(np.float64)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_pos
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    # all-point interpolated AP (precision envelope)
    mrec = np.concatenate([[0.0], recall, [recall[-1] if len(recall) else 0.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    # COCO-style 101-point AP (what Ultralytics reports), for comparison with evaluate.py
    rs = np.linspace(0, 1, 101)
    ap101 = float(np.mean([mpre[np.searchsorted(mrec, r, side="left")] if r <= mrec[-1] else 0.0
                           for r in rs]))
    return {"AP": ap, "AP_101": ap101, "max_recall": float(recall[-1]) if len(recall) else 0.0,
            "precision_at_max_recall": float(precision[-1]) if len(precision) else 0.0,
            "n_gt": int(n_pos), "n_det": int(len(scores))}


# ----------------------------------------------------------------------------------
# inference
# ----------------------------------------------------------------------------------
def find_inputs(args) -> tuple[Path, Path]:
    if args.images_root and args.xml_root:
        return Path(args.images_root), Path(args.xml_root)
    root = Path(args.root)
    xmls = [p for p in root.rglob("MVI_*.xml") if "test" in str(p.parent).lower()]
    dirs = [p for p in root.rglob("MVI_*") if p.is_dir() and "test" in str(p.parent).lower()
            and next(p.glob("*.jpg"), None) is not None]
    if not xmls or not dirs:
        raise SystemExit(f"Couldn't find test XMLs and image folders under {root}. "
                         "Pass --images-root and --xml-root explicitly.")
    return (Path(args.images_root) if args.images_root else dirs[0].parent,
            Path(args.xml_root) if args.xml_root else xmls[0].parent)


def run_inference(args, seqs: dict, images_root: Path) -> dict:
    """{(seq, frame): (boxes Nx4, scores N)}; cached on disk per model + settings."""
    weights = Path(args.weights)
    key = hashlib.md5(json.dumps({
        "w": str(weights.resolve()), "mtime": weights.stat().st_mtime, "imgsz": args.imgsz,
        "stride": args.stride, "mask": args.mask_ignored, "conf": args.conf,
        "seqs": sorted(seqs)}).encode()).hexdigest()[:12]
    cache = Path(args.out) / f"preds_{weights.stem}_{key}.npz"
    if cache.exists() and not args.no_cache:
        print(f"Using cached predictions: {cache}")
        data = np.load(cache, allow_pickle=True)
        return data["preds"].item()

    import cv2
    from ultralytics import YOLO
    model = YOLO(str(weights), task="detect")
    items = []
    for name, s in sorted(seqs.items()):
        for num in sorted(s["frames"]):
            if (num - 1) % args.stride:
                continue
            img = images_root / name / f"img{num:05d}.jpg"
            if img.exists():
                items.append((name, num, img))
    print(f"Running {weights.name} on {len(items)} frames from {len(seqs)} sequences "
          f"(stride {args.stride}, imgsz {args.imgsz}, {'masked' if args.mask_ignored else 'unmasked'})")
    preds, t0 = {}, time.time()
    for start in range(0, len(items), args.batch):
        chunk = items[start:start + args.batch]
        frames = []
        for name, _, path in chunk:
            im = cv2.imread(str(path))
            if args.mask_ignored:
                for x1, y1, x2, y2 in seqs[name]["ignored"]:
                    im[max(0, int(y1)):int(np.ceil(y2)), max(0, int(x1)):int(np.ceil(x2))] = 0
            frames.append(im)
        results = model.predict(frames, imgsz=args.imgsz, conf=args.conf, iou=0.7, max_det=300,
                                device=args.device, verbose=False)
        for (name, num, _), r in zip(chunk, results):
            preds[(name, num)] = (r.boxes.xyxy.cpu().numpy().astype(np.float32),
                                  r.boxes.conf.cpu().numpy().astype(np.float32))
        done = start + len(chunk)
        if done % (args.batch * 20) < args.batch or done == len(items):
            rate = done / max(time.time() - t0, 1e-9)
            print(f"  {done}/{len(items)} frames  ({rate:.1f} img/s, "
                  f"~{(len(items) - done) / max(rate, 1e-9) / 60:.0f} min left)", flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, preds=np.array(preds, dtype=object))
    print(f"Cached predictions -> {cache}")
    return preds


# ----------------------------------------------------------------------------------
def evaluate(seqs: dict, preds: dict, iou_thr: float, ign_thr: float) -> dict:
    per_subset = defaultdict(lambda: {"scores": [], "tp": [], "n_pos": 0})
    dropped_dets = 0
    for name, s in seqs.items():
        ii = ignore_integral(s["ignored"])
        for num, gt in s["frames"].items():
            if (name, num) not in preds:
                continue
            boxes, scores = preds[(name, num)]
            # 1) drop detections that lie mostly in ignored regions
            keep = ignored_fraction(boxes, ii) < ign_thr
            dropped_dets += int((~keep).sum())
            boxes, scores = boxes[keep], scores[keep]
            # 2) GT boxes mostly inside ignored regions are "don't care"
            gt_ignore = ignored_fraction(gt, ii) >= ign_thr
            sc, tp, npos = match_frame(boxes, scores, gt, gt_ignore, iou_thr)
            for subset in ("all", s["weather"]):
                d = per_subset[subset]
                d["scores"].extend(sc); d["tp"].extend(tp); d["n_pos"] += npos
    out = {}
    for subset, d in per_subset.items():
        out[subset] = average_precision(np.array(d["scores"]), np.array(d["tp"], dtype=bool),
                                        d["n_pos"])
        out[subset]["frames"] = sum(1 for (n, f) in preds if subset in ("all", seqs[n]["weather"]))
    out["_dropped_detections_in_ignored_regions"] = dropped_dets
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Official-style UA-DETRAC evaluation (agnostic AP@0.7)")
    ap.add_argument("--weights", required=True, help=".pt or exported model (e.g. .onnx)")
    ap.add_argument("--root", help="Original UA-DETRAC folder (searched for test images + XML)")
    ap.add_argument("--images-root", help="…/Insight-MVT_Annotation_Test")
    ap.add_argument("--xml-root", help="…/DETRAC-Test-Annotations-XML")
    ap.add_argument("--stride", type=int, default=5, help="Every Nth frame (1 = all, official)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.001, help="Keep low for AP")
    ap.add_argument("--iou", type=float, default=0.7, help="Match IoU (benchmark uses 0.7)")
    ap.add_argument("--ignore-thr", type=float, default=0.5,
                    help="Box counts as 'in an ignored region' when this fraction of it is inside")
    ap.add_argument("--mask-ignored", action="store_true",
                    help="Black out ignored regions before inference (your training pipeline's setting)")
    ap.add_argument("--sequences", nargs="*", help="Only these sequences (e.g. MVI_39031)")
    ap.add_argument("--out", default="eval/detrac_official")
    ap.add_argument("--no-cache", action="store_true", help="Re-run inference even if cached")
    args = ap.parse_args()
    if not args.root and not (args.images_root and args.xml_root):
        ap.error("pass --root, or both --images-root and --xml-root")

    images_root, xml_root = find_inputs(args)
    xml_files = sorted(xml_root.glob("MVI_*.xml"))
    if args.sequences:
        xml_files = [p for p in xml_files if p.stem in set(args.sequences)]
    seqs = {s["name"]: s for s in map(parse_xml, xml_files)}
    seqs = {n: s for n, s in seqs.items() if (images_root / n).is_dir()}
    print(f"Test set: {len(seqs)} sequences | images {images_root} | XML {xml_root}")

    preds = run_inference(args, seqs, images_root)
    res = evaluate(seqs, preds, args.iou, args.ignore_thr)

    mode = "masked" if args.mask_ignored else "unmasked"
    print(f"\n=== UA-DETRAC official-style evaluation — {Path(args.weights).name} "
          f"({mode}, stride {args.stride}, IoU {args.iou}, class-agnostic) ===")
    print(f"{'subset':<10}{'frames':>8}{'GT':>9}{'AP@0.7':>9}{'AP101':>8}{'maxRec':>8}")
    order = ["all"] + sorted(k for k in res if not k.startswith("_") and k != "all")
    for k in order:
        r = res[k]
        print(f"{k:<10}{r['frames']:>8}{r['n_gt']:>9}{r['AP'] * 100:>8.2f}%{r['AP_101'] * 100:>7.2f}%"
              f"{r['max_recall'] * 100:>7.1f}%")
    print(f"\nDetections dropped inside ignored regions: {res['_dropped_detections_in_ignored_regions']}")
    print("AP@0.7 = all-point interpolated (benchmark-style); AP101 = COCO/Ultralytics-style, "
          "comparable with evaluate.py's AP70_agnostic.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"weights": str(Path(args.weights).resolve()), "mode": mode, "stride": args.stride,
              "imgsz": args.imgsz, "iou": args.iou, "ignore_thr": args.ignore_thr,
              "sequences": len(seqs), "results": {k: v for k, v in res.items()}}
    path = out / f"official_{Path(args.weights).stem}_{mode}_s{args.stride}.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
