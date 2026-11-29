"""
UA-DETRAC vehicle detector — HTTP inference service (Cloud Run / Vertex AI).

Runs an exported YOLO26 ONNX model with ONNX Runtime (no PyTorch / Ultralytics in
the image, so it's small and starts fast). Handles both export styles:
  * NMS-free end-to-end head (export nms=False): output (1, 300, 6)
  * raw head (default in some versions):           output (1, 4+nc, anchors) -> NMS here

Endpoints
  GET  /health                 liveness / readiness (also Vertex AI health route)
  POST /predict                Vertex AI format: {"instances": [{"b64": "<jpeg>"}], "parameters": {"conf": 0.25}}
  POST /detect                 multipart upload (field "file"); ?conf=0.25&annotate=true returns a JPEG

Environment
  MODEL_PATH    local ONNX path (default /app/model/model.onnx, baked into the image)
  MODEL_URI     gs://.../model.onnx or gs://.../dir/ to download at startup if MODEL_PATH is missing
  AIP_STORAGE_URI  set by Vertex AI to the model's artifact copy; used like MODEL_URI
  ORT_THREADS   intra-op threads (default: all CPUs of the instance)
  CONF          default confidence threshold (0.25)   IOU  NMS IoU for raw-head models (0.7)
"""
from __future__ import annotations

import ast
import base64
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response

log = logging.getLogger("detector")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DEFAULT_CONF = float(os.getenv("CONF", "0.25"))
DEFAULT_IOU = float(os.getenv("IOU", "0.7"))
MAX_DET = int(os.getenv("MAX_DET", "300"))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(20 * 1024 * 1024)))


# ----------------------------------------------------------------------------------
# model loading
# ----------------------------------------------------------------------------------
def _download_from_gcs(uri: str, dest: Path) -> Path:
    from google.cloud import storage
    bucket_name, _, blob_path = uri.removeprefix("gs://").partition("/")
    if not blob_path or blob_path.endswith("/"):  # a directory: look for model.onnx in it
        blob_path = f"{blob_path}model.onnx"
    dest.parent.mkdir(parents=True, exist_ok=True)
    storage.Client().bucket(bucket_name).blob(blob_path).download_to_filename(str(dest))
    log.info("Downloaded %s -> %s", f"gs://{bucket_name}/{blob_path}", dest)
    return dest


def resolve_model_path() -> Path:
    # On a Vertex AI endpoint, always serve the registry version that was deployed
    # (AIP_STORAGE_URI), even if the image also has a model baked in for Cloud Run.
    aip = os.getenv("AIP_STORAGE_URI")
    if aip and aip.startswith("gs://"):
        return _download_from_gcs(aip.rstrip("/") + "/", Path("/tmp/model/model.onnx"))
    path = Path(os.getenv("MODEL_PATH", "/app/model/model.onnx"))
    if path.exists():
        return path
    uri = os.getenv("MODEL_URI")
    if uri and uri.startswith("gs://"):
        return _download_from_gcs(uri, Path("/tmp/model/model.onnx"))
    raise FileNotFoundError(f"No model at {path} and no MODEL_URI / AIP_STORAGE_URI set")


class Detector:
    def __init__(self, path: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "0")) or (os.cpu_count() or 1)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape  # [1, 3, H, W]
        self.fp16 = self.session.get_inputs()[0].type == "tensor(float16)"
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = {int(k): v for k, v in ast.literal_eval(meta.get("names", "{}")).items()}
        imgsz = ast.literal_eval(meta["imgsz"]) if "imgsz" in meta else [shape[2], shape[3]]
        self.imgsz = (int(imgsz[0]), int(imgsz[1]))  # (h, w)
        out_shape = self.session.get_outputs()[0].shape
        self.end2end = meta.get("end2end") == "True" or (len(out_shape) == 3 and out_shape[-1] == 6)
        self.path = path
        log.info("Loaded %s | imgsz=%s | end2end=%s | classes=%s | providers=%s",
                 path.name, self.imgsz, self.end2end, list(self.names.values()),
                 self.session.get_providers())

    # Same letterbox as Ultralytics (centred padding, value 114) so boxes match training/eval
    def preprocess(self, img: np.ndarray):
        h0, w0 = img.shape[:2]
        H, W = self.imgsz
        r = min(H / h0, W / w0)
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        dw, dh = (W - nw) / 2, (H - nh) / 2
        if (w0, h0) != (nw, nh):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT,
                                 value=(114, 114, 114))
        x = img[:, :, ::-1].transpose(2, 0, 1)[None]  # BGR->RGB, HWC->NCHW
        x = np.ascontiguousarray(x, dtype=np.float16 if self.fp16 else np.float32) / 255.0
        return x, r, (left, top)

    def postprocess(self, out: np.ndarray, r: float, pad, shape, conf: float, iou: float):
        h0, w0 = shape
        if self.end2end:  # (1, N, 6): x1, y1, x2, y2, score, class
            det = out[0]
            det = det[det[:, 4] >= conf]
            boxes, scores, cls = det[:, :4].copy(), det[:, 4], det[:, 5].astype(int)
        else:  # (1, 4+nc, A): cx, cy, w, h, class scores
            pred = out[0].T
            cls_scores = pred[:, 4:]
            cls = cls_scores.argmax(1)
            scores = cls_scores[np.arange(len(cls)), cls]
            keep = scores >= conf
            pred, scores, cls = pred[keep], scores[keep], cls[keep]
            xywh = pred[:, :4]
            boxes = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
            if len(boxes):
                tlwh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1)
                idx = cv2.dnn.NMSBoxesBatched(tlwh.tolist(), scores.tolist(), cls.tolist(), conf, iou)
                idx = np.array(idx, dtype=int).reshape(-1)
                boxes, scores, cls = boxes[idx], scores[idx], cls[idx]
        order = np.argsort(-scores)[:MAX_DET]
        boxes, scores, cls = boxes[order], scores[order], cls[order]
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad[0]) / r).clip(0, w0)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad[1]) / r).clip(0, h0)
        return [{"box": [round(float(v), 1) for v in b], "score": round(float(s), 4),
                 "class_id": int(c), "class": self.names.get(int(c), str(int(c)))}
                for b, s, c in zip(boxes, scores, cls)]

    def __call__(self, img: np.ndarray, conf: float = DEFAULT_CONF, iou: float = DEFAULT_IOU) -> dict:
        t0 = time.perf_counter()
        x, r, pad = self.preprocess(img)
        t1 = time.perf_counter()
        out = self.session.run(None, {self.input_name: x})[0]
        t2 = time.perf_counter()
        dets = self.postprocess(out, r, pad, img.shape[:2], conf, iou)
        t3 = time.perf_counter()
        return {"detections": dets, "count": len(dets),
                "image_size": [int(img.shape[1]), int(img.shape[0])],
                "timing_ms": {"preprocess": round((t1 - t0) * 1e3, 2),
                              "inference": round((t2 - t1) * 1e3, 2),
                              "postprocess": round((t3 - t2) * 1e3, 2)}}


def decode_image(data: bytes) -> np.ndarray:
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"Image larger than {MAX_IMAGE_BYTES} bytes")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not decode image (send JPEG or PNG bytes)")
    return img


def draw(img: np.ndarray, dets: list[dict]) -> np.ndarray:
    colors = [(255, 56, 56), (56, 56, 255), (31, 200, 31), (0, 200, 255), (255, 0, 255),
              (255, 200, 0), (128, 0, 255), (0, 128, 255), (200, 200, 200), (0, 255, 128)]
    scale = max(0.5, img.shape[1] / 1200)
    thick = max(1, int(round(scale * 2)))
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        c = colors[d["class_id"] % len(colors)]
        label = f"{d['class']} {d['score']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick - 1))
        cv2.rectangle(img, (x1, y1), (x2, y2), c, thick)
        y_text = max(y1, th + 4)
        cv2.rectangle(img, (x1, y_text - th - 4), (x1 + tw + 2, y_text), c, -1)
        cv2.putText(img, label, (x1 + 1, y_text - 3), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), max(1, thick - 1), cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------------
# app
# ----------------------------------------------------------------------------------
app = FastAPI(title="UA-DETRAC vehicle detector")
detector: Detector | None = None


@app.on_event("startup")
def _load() -> None:
    global detector
    detector = Detector(resolve_model_path())
    detector(np.zeros((detector.imgsz[0], detector.imgsz[1], 3), np.uint8))  # warm-up


def health():
    if detector is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "model": detector.path.name, "imgsz": detector.imgsz,
            "end2end": detector.end2end, "classes": list(detector.names.values())}


async def predict(request: Request):
    """Vertex AI request/response format."""
    if detector is None:
        raise HTTPException(503, "Model not loaded")
    body = await request.json()
    params = body.get("parameters") or {}
    conf = float(params.get("conf", DEFAULT_CONF))
    iou = float(params.get("iou", DEFAULT_IOU))
    preds = []
    for inst in body.get("instances", []):
        if isinstance(inst, dict):
            b64 = inst.get("b64") or (inst.get("image_bytes") or {}).get("b64") or inst.get("image")
        else:
            b64 = inst
        if not b64:
            raise HTTPException(400, 'Each instance needs {"b64": "<base64 image>"}')
        preds.append(detector(decode_image(base64.b64decode(b64)), conf, iou))
    return {"predictions": preds}


# Register routes, plus any custom routes Vertex AI passes in through the environment
for route in {"/health", os.getenv("AIP_HEALTH_ROUTE", "/health")}:
    app.add_api_route(route, health, methods=["GET"])
for route in {"/predict", os.getenv("AIP_PREDICT_ROUTE", "/predict")}:
    app.add_api_route(route, predict, methods=["POST"])


@app.post("/detect")
async def detect(file: UploadFile = File(...), conf: float = Query(DEFAULT_CONF),
                 iou: float = Query(DEFAULT_IOU), annotate: bool = Query(False)):
    if detector is None:
        raise HTTPException(503, "Model not loaded")
    img = decode_image(await file.read())
    result = detector(img, conf, iou)
    if annotate:
        ok, jpg = cv2.imencode(".jpg", draw(img, result["detections"]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(jpg.tobytes(), media_type="image/jpeg",
                        headers={"X-Detections": str(result["count"]),
                                 "X-Inference-Ms": str(result["timing_ms"]["inference"])})
    return result
