import os, subprocess
from ultralytics import YOLO

BUCKET = "your-bucket"
RUN_DIR = f"/gcs/{BUCKET}/runs/yolo26n-dinov3-960"
CKPT = f"{RUN_DIR}/weights/checkpoints/runs/yolo26n-dinov3_stage2/weights/last.pt"

# Copy the dataset to local disk; the yaml should point at /data/detrac
subprocess.run(["gcloud", "storage", "cp", "-r",
                f"gs://{BUCKET}/datasets/detrac", "/data/"], check=True)
DATA = "/data/detrac/data.yaml"


try:
    YOLO(CKPT).train(resume=True)
except Exception as e:
    msg = str(e).lower()
    if "finished" in msg or "nothing to resume" in msg:
        print("Training already complete:", e)
    else:
        raise  # e.g. corrupt checkpoint; inspect before deciding to restart
